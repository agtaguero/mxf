"""Carry PhysX contact coefficients from a released object to its supports and grippers."""

from collections import Counter, defaultdict
from itertools import combinations, product
import math
import re


MODES = ("average", "min", "multiply", "max")
HULL = re.compile(r"/physx_hull_[0-9]+(?:_box_[0-9]+)?$")
# Positional recovery is independent of friction and restitution.
NORMAL_ERP = .2


def combine(left, right, key, mode):
    a, b = left[key], right[key]
    selected = max((left[mode], right[mode]), key=MODES.index)
    return {"average": (a + b) / 2, "min": min(a, b), "multiply": a * b, "max": max(a, b)}[selected]


def native_surfaces(stage, objects, robots, *, dynamic_supports=()):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    owners = {obj["prim_path"]: ("object" if obj["category"] == "Rigid" else "fixture")
              for obj in objects.values() if obj["category"] in ("Rigid", "Geometry")}
    owners.update((path, "support") for path in dynamic_supports)
    fingers = tuple(robot["prim_path"].replace("env_.*", "env_0") + "/" + finger + "/"
                    for robot in robots.values() for finger in robot["gripper_finger_links"])
    shapes, materials = {}, {}
    scenes = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
    default = None
    if len(scenes) == 1:
        default, _ = UsdShade.MaterialBindingAPI(scenes[0]).ComputeBoundMaterial("physics")
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        name = str(prim.GetPath())
        owner = next((p for p in owners if name == p or name.startswith(p + "/")), None)
        if owner:
            role = owners[owner]
        elif name.startswith(fingers):
            role = "finger"
        elif "/Table/" in name or "/Ground/" in name:
            role = "support"
        else:
            continue
        claim = prim
        while not claim.HasAPI(UsdPhysics.CollisionAPI):
            if claim.HasAPI(UsdPhysics.RigidBodyAPI):
                break
            claim = claim.GetParent()
            if not claim or claim.IsPseudoRoot() or claim.IsA(UsdGeom.Gprim):
                break
        if not claim or not claim.HasAPI(UsdPhysics.CollisionAPI) or claim.GetAttribute("physics:collisionEnabled").Get() is False:
            continue
        material, _ = UsdShade.MaterialBindingAPI(claim).ComputeBoundMaterial("physics")
        if not material or not material.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            material = default
        key = str(material.GetPath()) if material and material.GetPrim().HasAPI(UsdPhysics.MaterialAPI) else None
        shapes[name] = {"role": role, "material": key, "collision_source": str(claim.GetPath()),
                        **({"owner": owner} if owner else {})}
        if key is None or key in materials:
            continue
        src = material.GetPrim()
        values = {k: src.GetAttribute("physics:" + k).Get() for k in ("staticFriction", "dynamicFriction", "restitution")}
        material_api = UsdPhysics.MaterialAPI(src)
        # An unauthored USD scalar can have a schema fallback that differs from
        # the running PhysX material. Keep such pairs for independent measurement.
        values["authored"] = all(attr.HasAuthoredValueOpinion() for attr in
             (material_api.GetStaticFrictionAttr(), material_api.GetDynamicFrictionAttr(), material_api.GetRestitutionAttr()))
        for mode in ("frictionCombineMode", "restitutionCombineMode"):
            values[mode] = src.GetAttribute("physxMaterial:" + mode).Get() or "average"
        values["compliant"] = bool(src.GetAttribute("physxMaterial:compliantContactStiffness").Get())
        materials[key] = values
    return {"shapes": shapes, "materials": materials}


def sources_for_layout(directory, reference):
    recorded = reference["object_contact_surfaces"]
    if "conveyor_trace_sha256" not in reference:
        return recorded
    dynamic = reference.get("layout_object_inventory", {}).get("Dynamic", {})
    owners = {item["prim"] for item in dynamic.get("instances", ())}
    missing = owners.difference(s.get("owner") for s in recorded["shapes"].values())
    if not missing:
        return recorded
    # Older exports retain the original USD, including the conveyor materials.
    from pxr import Usd
    extra = native_surfaces(Usd.Stage.Open(str(directory / "scene.usdc")), {}, {}, dynamic_supports=missing)
    shapes = {k: v for k, v in extra["shapes"].items() if v.get("owner") in missing}
    materials = {v["material"] for v in shapes.values() if v["material"] is not None}
    return {"shapes": {**recorded["shapes"], **shapes},
            "materials": {**{k: extra["materials"][k] for k in materials}, **recorded["materials"]}}


def coefficients(a, b):
    if any(not m or not m["authored"] or m["compliant"] or m["staticFriction"] != m["dynamicFriction"] or
           not all(math.isfinite(m[k]) and m[k] >= 0 for k in ("dynamicFriction", "restitution")) or
           m["frictionCombineMode"] not in MODES or m["restitutionCombineMode"] not in MODES for m in (a, b)):
        return None
    return combine(a, b, "dynamicFriction", "frictionCombineMode"), combine(a, b, "restitution", "restitutionCombineMode")


def capture_grasp_offsets(surfaces, reference, physics):
    """Read the cooked shape offsets from the same live rigid bodies used for the grasp."""
    import numpy as np

    roots = [obj["prim_path"] for obj in reference["objects"].values() if obj["category"] == "Rigid"]
    for robot in reference["robots"].values():
        if robot["type"] == "support":
            roots.extend(robot["prim_path"].replace("env_.*", "env_0") + "/" + name
                         for name in robot["gripper_finger_links"])
    for root in roots:
        shapes = [v for s, v in surfaces["shapes"].items() if s.startswith(root + "/")]
        if not shapes:
            continue
        view = physics.create_rigid_body_view(root)
        if view.count != 1:
            raise ValueError(f"Expected one live rigid body for {root}")
        for key, values in (("contact_offset", view.get_contact_offsets()), ("rest_offset", view.get_rest_offsets())):
            values = np.asarray(values.cpu() if hasattr(values, "cpu") else values).ravel()
            if not values.size or not np.isfinite(values).all() or not np.all(values == values[0]):
                raise ValueError(f"No uniform {key} for the cooked shapes of {root}")
            for shape in shapes:
                shape[key] = float(values[0])


def contact_band(a, b):
    if any("contact_offset" not in s for s in (a, b)) or b["role"] != "finger":
        return None
    margin = a["contact_offset"] + b["contact_offset"]
    rest = a["rest_offset"] + b["rest_offset"]
    if not (math.isfinite(rest) and math.isfinite(margin) and margin >= max(0., rest)):
        raise ValueError("Invalid native contact and rest offsets")
    return margin, margin - rest


def bind(world, native, *, moving_surfaces=(), recover_penetration=False):
    from motrixsim import msd

    moving = set(moving_surfaces)
    solid_erp = NORMAL_ERP if recover_penetration else 0.
    groups = {"object": [], "environment": [], "fixture": []}
    solids = defaultdict(list)
    sources = native["shapes"]
    def collect(geoms):
        for geom in geoms:
            if not geom.name:
                continue
            source = HULL.sub("", geom.name)
            if source not in sources:
                continue
            mask = geom.collision_mask
            if mask.collide_group or mask.collide_with:
                role = sources[source]["role"]
                side = role if role in ("object", "fixture") else "environment"
                groups[side].append((geom, source, mask))
                material = native["materials"].get(sources[source]["material"])
                phys = geom.physics_material
                if (side != "environment" and sources[source].get("owner") and coefficients(material, material) is not None
                        and material["restitution"] == 0 and phys.condim == 3):
                    phys.friction = [material["dynamicFriction"], 0., 0.]
                    phys.contact_model = msd.ConstraintForceModel.hard(0., solid_erp)
                    geom.physics_material = phys
                    solids[source].append(geom.name)
        return geoms

    def visit(link):
        link.geoms = collect(link.geoms)
        link.children = [visit(child) for child in link.children]
        return link

    hierarchy = world.hierarchy
    hierarchy.geoms = collect(hierarchy.geoms)
    bodies = hierarchy.bodies
    for body in bodies:
        body.link = visit(body.link)
    hierarchy.bodies = bodies
    world.hierarchy = hierarchy
    registry = world.contact_pairs
    explicit = registry.pairs
    original = {frozenset(p.geoms) for p in explicit}
    planned, skipped = {}, Counter()
    for (a, first, ma), (b, second, mb) in product(groups["object"], groups["environment"]):
        # Explicit pairs can override geometry masks. Preserve the eligible
        # broadphase pairs; the compiler separately applies link/subtree excludes.
        if not ((ma.collide_group & mb.collide_with) or (mb.collide_group & ma.collide_with)):
            skipped["mask_filtered"] += 1
            continue
        if frozenset((a.name, b.name)) in original:
            skipped["existing_explicit_pair"] += 1
            continue
        coeff = coefficients(*(native["materials"].get(sources[s]["material"]) for s in (first, second)))
        if coeff is None or any(g.physics_material.condim != 3 for g in (a, b)):
            skipped["distinct_friction_or_contact_model"] += 1
            continue
        friction, bounce = coeff
        pair = msd.ContactPair()
        pair.name = f"robodojo_surface_{len(planned)}"
        pair.geoms, pair.condim = [a.name, b.name], 3
        pair.friction = [friction, friction, 0., 0., 0.]
        erp = NORMAL_ERP if b.name in moving else solid_erp
        pair.contact_model = msd.ConstraintForceModel.hard(bounce, erp)
        pair.margin, pair.gap = contact_band(sources[first], sources[second]) or (max(a.margin, b.margin), max(a.gap, b.gap))
        explicit.append(pair)
        planned[pair.name] = [first, second, a.name, b.name, erp]
    registry.pairs = explicit
    world.contact_pairs = registry
    mapped = {source for group in groups.values() for _, source, _ in group}
    return planned, dict(skipped), sorted(sources.keys() - mapped), solids, solid_erp


def compiled(model, binding):
    planned, skipped, unmapped, solids, solid_erp = binding
    pairs, missing = [], []
    pending = {frozenset((ga, gb)): (a, b, ga, gb, erp) for a, b, ga, gb, erp in planned.values()}
    if len(pending) != len(planned):
        raise ValueError("Repeated high-level geometry names in the material binding")
    low = model.low
    solid_overrides = set()
    for desc, _, low_pairs in low.explicit_contact_pairs:
        key = frozenset(desc.geoms)
        if solids:
            sources = tuple(sorted(HULL.sub("", name) for name in desc.geoms))
            if all(s in solids for s in sources):
                solid_overrides.add(sources)
        if key not in pending:
            continue
        a, b, ga, gb, erp = pending.pop(key)
        if (desc.condim != 3 or desc.contact_model.variant != "hard" or
                not math.isclose(desc.contact_model.value["erp"], erp, abs_tol=1e-6)):
            raise ValueError(f"Compiled surface pair differs from the two native collision shapes: {desc.name}")
        pairs.append({"source": [a, b], "geoms": [ga, gb], "solver_pairs": len(low_pairs),
                      "friction": list(desc.friction[:2]), "restitution": desc.contact_model.value["bounciness"],
                      **({"margin": desc.margin, "gap": desc.gap} if desc.margin or desc.gap else {})})
    for a, b, ga, gb, _ in pending.values():
        missing.append({"source": [a, b], "geoms": [ga, gb], "colliders_by_geometry":
                        [len(low.get_collider_indices(name) or []) for name in (ga, gb)]})
    readback = {}
    if solids:
        colliders = low.colliders
        for source, names in solids.items():
            indices = {name: low.get_collider_indices(name) or [] for name in names}
            material = set()
            for ids in indices.values():
                for idx in ids:
                    c = colliders[idx]
                    material.add((tuple(c.friction), str(c.contact_force.force_type), tuple(c.contact_force.coeff)))
            readback[source] = {"geometry_count": len(names), "colliders": sum(map(len, indices.values())),
                                "missing_colliders": [name for name, ids in indices.items() if not ids],
                                "materials": sorted(material)}
    return {"pairs": pairs, "skipped": skipped, "unmapped_source_shapes": unmapped,
            "unresolved_pairs": missing, "requested_pairs": len(planned), "normal_erp": solid_erp,
            **({"solid_materials": readback, "solid_pair_overrides": sorted(solid_overrides)} if solids else {})}


def verify(native, target):
    if target.get("normal_erp", 0.) not in (0., NORMAL_ERP):
        raise ValueError("Incorrect positional recovery for hard contacts")
    roles = Counter()
    seen = set()
    excluded = 0
    for p in target["pairs"]:
        a, b = (native["shapes"][s] for s in p["source"])
        band = contact_band(a, b)
        if band is not None and any(not math.isclose(p.get(k, 0.), x, abs_tol=1e-8)
                                    for k, x in zip(("margin", "gap"), band, strict=True)):
            raise ValueError(f"Incorrect compiled contact or rest distance for {p['geoms']}")
        friction, bounce = coefficients(*(native["materials"][row["material"]] for row in (a, b)))
        geoms = tuple(p["geoms"])
        names_match = len(geoms) == 2 and all(HULL.sub("", g) == s for g, s in zip(geoms, p["source"], strict=True))
        if (a["role"] != "object" or b["role"] not in ("finger", "support") or not names_match or geoms in seen or
                len(p["friction"]) != 2 or not all(math.isclose(x, friction, abs_tol=1e-6) for x in p["friction"]) or
                not math.isclose(p["restitution"], bounce, abs_tol=1e-6) or p["solver_pairs"] < 0):
            raise ValueError(f"Incorrect compiled PhysX contact coefficients for {geoms}")
        seen.add(geoms)
        roles[b["role"]] += p["solver_pairs"]
        excluded += int(p["solver_pairs"] == 0)
    if len(seen) + len(target["unresolved_pairs"]) != target["requested_pairs"]:
        raise ValueError("Unaccounted source material pairs")
    solid_pairs = []
    if "solid_materials" in target:
        eligible = set()
        overrides = set(map(tuple, target["solid_pair_overrides"]))
        for name, row in target["solid_materials"].items():
            source = native["shapes"][name]
            value = native["materials"][source["material"]]
            if (row["missing_colliders"] or row["colliders"] < row["geometry_count"] or len(row["materials"]) != 1
                    or value["restitution"] != 0):
                continue
            friction, model, params = row["materials"][0]
            # Older captures stored velocity-only solid materials.
            expected_erp = target.get("normal_erp", 0.)
            if (model != "ForceType.Hard" or len(params) < 2 or params[0] != 0 or any(params[2:]) or
                    not math.isclose(params[1], expected_erp, abs_tol=1e-6) or len(friction) != 3 or any(friction[1:]) or
                    not math.isclose(friction[0], value["dynamicFriction"], abs_tol=1e-6)):
                raise ValueError(f"Compiled contact material differs from the released solid {name}")
            eligible.add(name)
        for a, b in combinations(sorted(eligible), 2):
            x, y = (native["shapes"][n] for n in (a, b))
            if (a, b) in overrides or x["owner"] == y["owner"] or "object" not in (x["role"], y["role"]):
                continue
            left, right = (native["materials"][v["material"]] for v in (x, y))
            expected = coefficients(left, right)
            if expected == (left["dynamicFriction"], 0.) == (right["dynamicFriction"], 0.):
                solid_pairs.append({"shapes": [a, b], "friction": expected[0], "restitution": 0.})
    return {"configured_pairs": len(seen), "compiled_collider_pairs": dict(roles), "excluded_by_compiler": excluded,
            "unresolved_pairs": len(target["unresolved_pairs"]), "requested_pairs": target["requested_pairs"],
            "skipped": target["skipped"], "unmapped_source_shapes": target["unmapped_source_shapes"],
            **({"same_material_shape_pairs": solid_pairs} if "solid_materials" in target else {})}

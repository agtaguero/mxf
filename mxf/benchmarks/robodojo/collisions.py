"""Transfer released layout objects' original cooked PhysX convex pieces."""

import hashlib

import numpy as np

from mxf.records import file_sha256


def shape_names(piece):
    if "cover" in piece:
        return [piece["name"] + f"_box_{i}" for i in range(piece["cover"]["boxes"])]
    return [piece["name"]]


def mesh_linear(geom):
    value = geom.mesh_transform
    if value is None:
        return np.eye(3)
    array = np.asarray(value.value, dtype=float)
    return np.diag(array) if value.variant == "scale" else array.reshape(3, 3)


def frame_rotation(quat):
    from pxr import Gf
    x, y, z, w = map(float, quat)
    return np.asarray(Gf.Matrix3d(Gf.Quatd(w, x, y, z).GetNormalized())).T


def volume(vertices, faces):
    centered = vertices - vertices.mean(axis=0)
    a, b, c = centered[faces].transpose(1, 0, 2)
    return abs(float(np.sum(a * np.cross(b, c)))) / 6


def cooks_exactly(asset, transform):
    from motrixsim import msd
    world = msd.from_str('<mujoco><worldbody><geom name="piece" type="sphere" size=".01"/></worldbody></mujoco>')
    assets = world.assets
    assets.meshes = {"candidate": asset}
    world.assets = assets
    hierarchy = world.hierarchy
    geom, = hierarchy.geoms
    geom.shape, geom.mesh = msd.ShapeType.Mesh, "candidate"
    geom.mesh_transform, geom.collision_cooking = transform, msd.MeshCollisionCookPolicy.ConvexHull
    hierarchy.geoms = [geom]
    world.hierarchy = hierarchy
    model = msd.build(world)
    return len(model.low.get_collider_indices("piece") or []) == 1


def cover_geometry(geom, name, vertices, faces, linear):
    from motrixsim import msd
    from usd2msd.transform import rotation_matrix_to_quaternion
    from mxf.benchmarks.robodojo.convex_cover import ConvexCover

    cover = ConvexCover(vertices @ linear.T, faces)
    boxes = cover.boxes()
    frame = frame_rotation(geom.orientation)
    orient = rotation_matrix_to_quaternion(frame @ cover.axes)
    primitives = []
    for i, (center, half, _) in enumerate(boxes):
        part = msd.Geometry()
        part.name, part.shape, part.size = name + f"_box_{i}", msd.ShapeType.Box, half
        part.position = geom.position + frame @ (cover.origin + cover.axes @ center)
        part.orientation = orient
        primitives.append(part)
    return primitives, {"boxes": len(boxes), "max_outward_error_m": max(b[2] for b in boxes),
                        "mesh_linear": linear.tolist()}


def native_hulls(stage, reference, output):
    from omni.physx import get_physx_cooking_interface
    from omni.physx.bindings._physx import PhysxCollisionRepresentationResult
    from pxr import PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics, UsdUtils

    cooker = get_physx_cooking_interface()
    stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    shapes, arrays = {}, {}
    roots = [item["prim_path"] for item in reference["objects"].values()
             if item["category"] in ("Rigid", "Geometry", "Articulation")]
    reply_pieces = set()
    extensions = {}
    if reference.get("task") == "play_tic_tac_toe":
        reply_pieces = {item["prim_path"] for label, item in reference["objects"].items()
                        if label.startswith("opponent_piece")}
        for robot in reference["robots"].values():
            if robot.get("type") != "target":
                root = robot["prim_path"].replace("env_.*", "env_0")
                roots.extend(root + "/" + finger for finger in robot["gripper_finger_links"])
    for root in roots:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
            if (not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI) or
                    prim.GetAttribute("physics:collisionEnabled").Get() is False):
                continue
            mode = prim.GetAttribute("physics:approximation").Get()
            if mode not in ("convexHull", "convexDecomposition"):
                continue
            name = str(prim.GetPath())
            batches = []
            def receive(result, convexes):
                if result != PhysxCollisionRepresentationResult.RESULT_VALID:
                    return
                for part in convexes:
                    vertices = np.array([[v.x, v.y, v.z] for v in part.vertices], dtype="<f4")
                    triangles = []
                    for polygon in part.polygons:
                        start, size = polygon.index_base, polygon.num_vertices
                        face = part.indices[start:start + size]
                        triangles.extend((face[0], face[i], face[i+1]) for i in range(1, size-1))
                    faces = np.array(triangles, dtype="<u4").reshape(-1, 3)
                    if len(vertices) < 4 or not len(faces) or faces.max() >= len(vertices) or not np.isfinite(vertices).all():
                        raise ValueError(f"Invalid cooked PhysX hull under {name}")
                    key = hashlib.sha256(vertices.tobytes() + faces.tobytes()).hexdigest()
                    batches.append(key)
                    arrays[key + "_v"], arrays[key + "_f"] = vertices, faces
            cooker.request_convex_collision_representation(stage_id=stage_id,
                collision_prim_id=PhysicsSchemaTools.sdfPathToInt(prim.GetPath()), run_asynchronously=False, on_result=receive)
            keys = tuple(sorted(batches))
            shape = shapes[name] = {"approximation": mode, "hulls": list(keys)}
            if root in reply_pieces and mode == "convexDecomposition" and len(keys) > 1:
                # The distance certificate uses metres in the collision mesh frame.
                frame = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))[:3, :3]
                scale = frame * UsdGeom.GetStageMetersPerUnit(stage)
                if np.allclose(scale @ scale.T, np.eye(3), rtol=0, atol=1e-6):
                    from mxf.benchmarks.robodojo.convex_extension import interior_extensions
                    if keys not in extensions:
                        extensions[keys] = interior_extensions(keys, arrays)
                    shape["extensions"] = extensions[keys]
    path = output / "native-collision-hulls.npz"
    np.savez_compressed(path, **arrays)
    return {"source": "PhysXCooking.request_convex_collision_representation", "sha256": file_sha256(path), "shapes": shapes}


def bind_hulls(world, directory, receipt):
    from motrixsim import msd
    path = directory / "native-collision-hulls.npz"
    if file_sha256(path) != receipt["sha256"]:
        raise ValueError("Native convex pieces changed after scene export")
    mapped = {}
    assets = world.assets
    meshes = assets.meshes
    explicit = {name for pair in world.contact_pairs.pairs for name in pair.geoms}
    small_shapes = {}

    def geoms(original, packet):
        result = []
        for geom in original:
            result.append(geom)
            record = receipt["shapes"].get(geom.name)
            mask = geom.collision_mask
            if not record or not record["hulls"] or geom.name in explicit or not (mask.collide_group or mask.collide_with):
                continue
            if geom.mesh is None or geom.name in mapped:
                raise ValueError(f"Ambiguous native collider mapping at {geom.name}")
            mapped[geom.name] = []
            for i, key in enumerate(record["hulls"]):
                v, f = packet[key + "_v"], packet[key + "_f"]
                if hashlib.sha256(v.tobytes() + f.tobytes()).hexdigest() != key:
                    raise ValueError(f"Different native collision vertices or indices for {geom.name}")
                name = geom.name + f"/physx_hull_{i}"
                entry = {"name": name, "mesh_sha256": key, "vertices": len(v), "faces": len(f)}
                linear = mesh_linear(geom)
                extension = record.get("extensions", {}).get(key)
                solver_key = key
                if extension is not None and np.allclose(linear.T @ linear, np.eye(3), atol=1e-6, rtol=0):
                    solver_key = extension["mesh_sha256"]
                    v, f = packet[solver_key + "_v"], packet[solver_key + "_f"]
                    entry["extension"] = extension
                mesh_key = "physx_hull_" + solver_key
                if mesh_key not in meshes:
                    buffer = msd.MeshData()
                    buffer.name, buffer.vertices, buffer.triangles = mesh_key, v, f
                    asset = msd.MeshAsset()
                    asset.source = msd.MeshSource.buffer(buffer)
                    meshes[mesh_key] = asset
                stored = meshes[mesh_key].source.value["data"]
                if hashlib.sha256(stored.vertices.tobytes() + stored.triangles.tobytes()).hexdigest() != solver_key:
                    raise ValueError(f"The target mesh buffer differs for {geom.name}")
                # The 1.0.0 mesh cooker discards solids below f32::EPSILON cubic metres.
                cache_key = (solver_key, linear.tobytes())
                if volume(v @ linear.T, f) <= 2 * np.finfo(np.float32).eps and cache_key not in small_shapes:
                    small_shapes[cache_key] = cooks_exactly(meshes[mesh_key], geom.mesh_transform)
                if small_shapes.get(cache_key) is False:
                    # The box cover has its own error budget against the original solid.
                    if entry.pop("extension", None) is not None:
                        v, f = packet[key + "_v"], packet[key + "_f"]
                    pieces, entry["cover"] = cover_geometry(geom, name, v, f, linear)
                else:
                    piece = msd.Geometry()
                    piece.name, piece.shape, piece.mesh = name, msd.ShapeType.Mesh, mesh_key
                    piece.position, piece.orientation, piece.mesh_transform = geom.position, geom.orientation, geom.mesh_transform
                    piece.collision_cooking = msd.MeshCollisionCookPolicy.ConvexHull
                    pieces = [piece]
                for piece in pieces:
                    piece.collision_mask, piece.priority, piece.margin, piece.gap = mask, geom.priority, geom.margin, geom.gap
                    piece.physics_material = geom.physics_material
                    inertial = piece.inertial
                    inertial.mass = 0.
                    piece.inertial = inertial
                    visual = piece.visual
                    visual.group = 3
                    piece.visual = visual
                result.extend(pieces)
                mapped[geom.name].append(entry)
            # Keep the source render and inertia contribution on the original
            # geometry. Only its collision response moves to the cooked pieces.
            disabled = geom.collision_mask
            disabled.collide_group = disabled.collide_with = 0
            geom.collision_mask = disabled
            geom.collision_cooking = None
        return result

    def visit(link, packet):
        link.geoms = geoms(link.geoms, packet)
        link.children = [visit(child, packet) for child in link.children]
        return link

    hierarchy = world.hierarchy
    bodies = hierarchy.bodies
    with np.load(path, allow_pickle=False) as packet:
        hierarchy.geoms = geoms(hierarchy.geoms, packet)
        for body in bodies:
            body.link = visit(body.link, packet)
    hierarchy.bodies = bodies
    world.hierarchy = hierarchy
    assets.meshes = meshes
    world.assets = assets
    ignores = world.collision_ignores
    def expanded(endpoint):
        if endpoint.variant == "geom" and endpoint.value in mapped:
            return [endpoint, *(msd.Endpoint.geom(n) for p in mapped[endpoint.value] for n in shape_names(p))]
        return [endpoint]
    ignores.pairs = [[a, b] for left, right in ignores.pairs for a in expanded(left) for b in expanded(right)]
    world.collision_ignores = ignores
    return {"sha256": receipt["sha256"], "bound_shapes": mapped,
            "unresolved": sorted(set(receipt["shapes"]) - set(mapped))}


def hull_readback(directory, native, target):
    from mxf.benchmarks.robodojo.convex_cover import TOLERANCE
    source, bound = native["native_collision_hulls"], target["native_collision_hulls"]
    file = directory / "native-collision-hulls.npz"
    missing = set(source["shapes"]) - set(bound["bound_shapes"])
    if (file_sha256(file) != source["sha256"] or source["sha256"] != bound["sha256"] or
            not set(bound["bound_shapes"]) <= set(source["shapes"]) or sorted(missing) != bound["unresolved"]):
        raise ValueError("Incomplete native collision shape mapping")
    parts = 0
    with np.load(file, allow_pickle=False) as packet:
        for name, pieces in bound["bound_shapes"].items():
            keys = source["shapes"][name]["hulls"]
            if not keys or len(keys) != len(pieces):
                raise ValueError(f"Incomplete native convex decomposition on {name}")
            for i, (key, piece) in enumerate(zip(keys, pieces, strict=True)):
                v, f = packet[key + "_v"], packet[key + "_f"]
                if ({k: x for k, x in piece.items() if k not in ("cover", "extension")} !=
                        {"name": name + f"/physx_hull_{i}", "mesh_sha256": key, "vertices": len(v), "faces": len(f)}
                        or hashlib.sha256(v.tobytes() + f.tobytes()).hexdigest() != key):
                    raise ValueError(f"Changed native convex piece on {name}")
                if "extension" in piece:
                    ext = piece["extension"]
                    solver_key = ext["mesh_sha256"]
                    sv, sf = packet[solver_key + "_v"], packet[solver_key + "_f"]
                    if (ext != source["shapes"][name].get("extensions", {}).get(key) or
                            not 0 <= ext["max_outward_error_m"] <= TOLERANCE or
                            hashlib.sha256(sv.tobytes() + sf.tobytes()).hexdigest() != solver_key or
                            not set(map(tuple, v)) <= set(map(tuple, sv))):
                        raise ValueError(f"Invalid bounded convex extension on {name}")
                if "cover" in piece and not (piece["cover"]["boxes"] > 0 and 0 <= piece["cover"]["max_outward_error_m"] <= TOLERANCE):
                    raise ValueError("Unbounded replacement for a native convex piece")
            parts += len(pieces)
    return {"sha256": source["sha256"], "matched_shapes": len(bound["bound_shapes"]), "compiled_hulls": parts,
            **({"solver_shapes": bound["solver_shapes"]} if "solver_shapes" in bound else {}),
            "unverified_shapes": sorted(missing)}


def convex_overhang(points, solid, face_normals):
    """Upper bound on vertex distance to a convex solid with these face normals."""
    center = solid.mean(axis=0)
    axes = np.concatenate((face_normals, -face_normals)).T
    offsets = ((solid - center) @ axes).max(axis=0)
    if not np.isfinite(offsets).all() or np.any(offsets <= 0):
        raise ValueError("Invalid supporting planes for a compiled convex solid")
    rays = points - center
    # Radial projection reaches a point inside every supporting half-space.
    ratios = ((rays @ axes) / offsets).max(axis=1)
    return float(np.max(np.linalg.norm(rays, axis=1) * (1. - 1. / np.maximum(1., ratios))))


def solver_shapes(model, data, directory, bound):
    from motrixsim.low import ColliderShape
    from mxf.benchmarks.robodojo.convex_cover import ConvexCover, TOLERANCE

    exact = boxes = covered = extended = 0
    error = 0.
    low = model.low
    low_colliders = low_hulls = ()
    if any("extension" in p for pieces in bound["bound_shapes"].values() for p in pieces):
        low_colliders, low_hulls = low.colliders, low.convex_hulls
    with np.load(directory / "native-collision-hulls.npz", allow_pickle=False) as packet:
        for source, pieces in bound["bound_shapes"].items():
            original = model.get_geom(source)
            origin = original.get_pose(data)
            frame = frame_rotation(origin[3:])
            for p in pieces:
                names = shape_names(p)
                if any(len(low.get_collider_indices(n) or []) != 1 for n in names):
                    raise ValueError(f"Missing active collider for native PhysX solid {p['name']}")
                if "extension" in p:
                    collider = low_colliders[low.get_collider_indices(names[0])[0]]
                    if "cover" in p or collider.shape != ColliderShape.ConvexHull:
                        raise ValueError(f"Missing certified convex collider for {p['name']}")
                    solver_key = p["extension"]["mesh_sha256"]
                    v, f = packet[solver_key + "_v"], packet[solver_key + "_f"]
                    transform = original.mesh_transform
                    expected = v.astype(float) if transform is None else v @ np.asarray(transform, dtype=float).T
                    a, b, c = expected[f].transpose(1, 0, 2)
                    normals = np.cross(b - a, c - a)
                    hull = low_hulls[collider.asset_index]
                    solved = np.asarray(hull.points) * collider.mesh_scale
                    cooked_normals = np.asarray([plane.normal for plane in hull.bounding_planes]) / collider.mesh_scale
                    delta = max(convex_overhang(solved, expected, normals), convex_overhang(expected, solved, cooked_normals))
                    combined = p["extension"]["max_outward_error_m"] + delta
                    if not np.isfinite(combined) or combined > TOLERANCE:
                        raise ValueError(f"Compiled convex surface exceeds the source tolerance on {p['name']}")
                    extended += 1
                    error = max(error, combined)
                    continue
                if "cover" not in p:
                    exact += 1
                    continue
                linear = np.asarray(p["cover"]["mesh_linear"])
                actual_linear = original.mesh_transform
                if not np.allclose(linear, np.eye(3) if actual_linear is None else actual_linear, atol=1e-7, rtol=0):
                    raise ValueError(f"Compiled mesh frame differs from {source}")
                v, f = (packet[p["mesh_sha256"] + suffix] for suffix in ("_v", "_f"))
                source_cover = ConvexCover(v @ linear.T, f)
                for n, (center, half, e) in zip(names, source_cover.boxes(), strict=True):
                    g = model.get_geom(n)
                    pose = g.get_pose(data)
                    shift = np.linalg.norm(pose[:3] - (origin[:3] + frame @ (source_cover.origin + source_cover.axes @ center)))
                    angular = np.linalg.norm(frame_rotation(pose[3:]) - frame @ source_cover.axes, ord=2)
                    size = np.linalg.norm(g.half_extents - half)
                    actual_error = e + shift + angular * np.linalg.norm(half) + size
                    if shift > 2e-6 or angular > 2e-5 or size > 1e-7 or actual_error > TOLERANCE + 2e-6:
                        raise ValueError(f"Collision box differs from the native surface at {n}")
                    error = max(error, actual_error)
                boxes += len(names)
                covered += 1
    return {"exact_hulls": exact, "covered_native_hulls": covered, "box_colliders": boxes,
            **({"extended_native_hulls": extended} if extended else {}),
            "max_outward_error_m": error}


def cook_asset(asset, output):
    import importlib.metadata
    import os
    import sys
    import traceback
    from pathlib import Path
    from mxf.records import write_json
    from mxf.benchmarks.robodojo.rigid import launch_isaac

    os.chdir(output)
    launcher = launch_isaac(headless=True, enable_cameras=False, device="cpu")
    try:
        import omni.usd
        from pxr import UsdGeom, UsdPhysics

        context = omni.usd.get_context()
        context.new_stage()
        stage = context.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        root = stage.DefinePrim("/Asset")
        if not root.GetReferences().AddReference(str(asset)):
            raise ValueError("Cannot compose released object for PhysX cooking")
        if not root.GetChildren():
            raise ValueError(f"No object composed at {root.GetPath()} from {asset}")
        stage.SetDefaultPrim(root)
        UsdPhysics.Scene.Define(stage, "/PhysicsScene")
        launcher.app.update()
        source = native_hulls(stage, {"objects": {"asset": {"category": "Rigid", "prim_path": "/Asset"}}}, output)
        if not source["shapes"] or any(not shape["hulls"] for shape in source["shapes"].values()):
            raise ValueError("PhysX returned no cooked collision shape for the original USD")
        write_json(output / "native-collider.json", {"asset_sha256": file_sha256(asset), "isaacsim": importlib.metadata.version("isaacsim"),
                       "exporter_sha256": file_sha256(Path(__file__)), "native_collision_hulls": source})
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        launcher.app.close()

"""Bind SAPIEN's live collision materials to the MotrixSim ALOHA and task geometry."""

from collections import Counter, defaultdict
import hashlib
from itertools import combinations, product
import json
import math

import numpy as np


SCHEMA = "mxf.robotwin.contact-materials.v2"
# Without positional recovery a 50 g free box drifts through its support at the
# native 4 ms timestep. This setting also settles a 5 mm initial overlap.
NORMAL_ERP = .2


def mesh_asset(name, vertices, triangles, normal=None, uv=None):
    from motrixsim import msd

    data = msd.MeshData()
    data.name = name
    data.vertices = np.ascontiguousarray(vertices, dtype=np.float32)
    data.triangles = np.ascontiguousarray(triangles, dtype=np.uint32).reshape(-1, 3)
    if normal is not None and len(normal) == len(vertices):
        data.normal = np.ascontiguousarray(normal, dtype=np.float32)
    if uv is not None and len(uv) == len(vertices):
        data.texcoord = np.ascontiguousarray(uv, dtype=np.float32)
    asset = msd.MeshAsset()
    asset.source = msd.MeshSource.buffer(data)
    return asset


def hull_key(vertices, faces):
    return hashlib.sha256(vertices.astype("<f4").tobytes() + np.asarray(faces, "<u4").tobytes()).hexdigest()


def small_convex_rejections(components):
    """Build at most one temporary model for all small cooked shapes in this scene."""
    from motrixsim import msd
    from motrixsim.low import ColliderShape
    from mxf.benchmarks.robodojo.collisions import volume

    candidates, meshes, geoms = {}, {}, []
    for component in components:
        for shape in component.collision_shapes:
            if type(shape).__name__ != "PhysxCollisionShapeConvexMesh":
                continue
            vertices, faces = np.asarray(shape.vertices) * shape.scale, np.asarray(shape.triangles)
            if volume(vertices, faces) > 2 * np.finfo(np.float32).eps:
                continue
            key = hull_key(vertices, faces)
            if key in candidates:
                continue
            geom = msd.Geometry()
            geom.name, geom.shape, geom.mesh = key, msd.ShapeType.Mesh, key
            meshes[key] = mesh_asset(key, vertices, faces)
            geoms.append(geom)
            candidates[key] = vertices
    if not candidates:
        return set()
    world = msd.from_str('<mujoco><worldbody/></mujoco>')
    assets, hierarchy = world.assets, world.hierarchy
    assets.meshes, hierarchy.geoms = meshes, geoms
    world.assets, world.hierarchy = assets, hierarchy
    low = msd.build(world).low
    colliders, hulls = low.colliders, low.convex_hulls
    rejected = set(candidates)
    for key, vertices in candidates.items():
        ids = low.get_collider_indices(key) or []
        if len(ids) != 1 or (collider := colliders[ids[0]]).shape != ColliderShape.ConvexHull:
            continue
        solved = np.asarray(hulls[collider.asset_index].points) * collider.mesh_scale
        distances = np.linalg.norm(solved[:, None] - vertices[None, :], axis=-1)
        if max(distances.min(0).max(), distances.min(1).max()) < 1e-6:
            rejected.remove(key)
    return rejected


def small_convex_cover(geom, key, vertices, faces):
    from motrixsim import msd
    from transforms3d.quaternions import mat2quat, quat2mat
    from mxf.benchmarks.robodojo.convex_cover import ConvexCover

    cover = ConvexCover(vertices, faces)
    frame = quat2mat(geom.orientation[[3, 0, 1, 2]])
    orient = mat2quat(frame @ cover.axes)[[1, 2, 3, 0]]
    boxes = cover.boxes()
    pieces = []
    for index, (center, half, _) in enumerate(boxes):
        piece = msd.Geometry()
        piece.name, piece.shape, piece.size = f"{geom.name}_box_{index}", msd.ShapeType.Box, half
        piece.position, piece.orientation = geom.position + frame @ (cover.origin + cover.axes @ center), orient
        pieces.append(piece)
    return pieces, {"native_convex_sha256": key, "native_vertices": len(vertices), "native_triangles": len(faces),
                    "boxes": len(boxes), "max_outward_error_m": max(row[2] for row in boxes)}


class ContactMaterials:
    def __init__(self):
        self.shapes = {}
        self.pairs = {}

    def bind(self, geom, shape, owner, finger=False):
        from motrixsim import msd
        original = shape.physical_material
        static, sliding, bounce = original.static_friction, original.dynamic_friction, original.restitution
        if not math.isfinite(sliding) or sliding < 0 or not math.isclose(static, sliding, abs_tol=1e-7) or not 0 <= bounce <= 1:
            raise ValueError(f"Unsupported SAPIEN friction or restitution at {geom.name}: {static}, {sliding}, {bounce}")
        if not geom.name or geom.name in self.shapes:
            raise ValueError(f"Missing or duplicate RoboTwin collision geometry {geom.name}")
        contact, rest = shape.contact_offset, shape.rest_offset
        if not (math.isfinite(rest) and math.isfinite(contact) and contact >= 0 and rest <= contact):
            raise ValueError(f"Unsupported SAPIEN collision offsets on {geom.name}: {rest}, {contact}")
        # PhysX sums shape offsets. The implicit MSD pair uses the larger
        # authored threshold. Unequal offsets receive an explicit pair below.
        geom.margin, geom.gap = 2 * contact, 2 * (contact - rest)
        material = geom.physics_material
        material.condim = 3
        material.friction = [sliding, 0., 0.]
        material.contact_model = msd.ConstraintForceModel.hard(bounce, NORMAL_ERP)
        geom.physics_material = material
        mask = geom.collision_mask
        self.shapes[geom.name] = (owner, finger, sliding, bounce, mask.collide_group, mask.collide_with,
                                  geom.margin, geom.gap)

    def configure_pairs(self, world):
        from motrixsim import msd
        classes = defaultdict(list)
        for name, spec in self.shapes.items():
            classes[spec[2], spec[3], spec[6], spec[7]].append(name)
        registry = world.contact_pairs
        pairs = registry.pairs
        existing = {frozenset(p.geoms) for p in pairs}
        # PhysX uses the arithmetic mean for the materials created by SAPIEN.
        # Equal materials already have the correct individual solver coefficients.
        for (left, aa), (right, bb) in combinations(classes.items(), 2):
            friction, bounce, margin, gap = ((a + b) / 2 for a, b in zip(left, right, strict=True))
            for a, b in product(aa, bb):
                x, y = self.shapes[a], self.shapes[b]
                if x[0] == y[0] or not ((x[4] & y[5]) or (x[5] & y[4])):
                    continue
                if frozenset((a, b)) in existing:
                    raise ValueError(f"Unexpected explicit contact material on {a}/{b}")
                pair = msd.ContactPair()
                pair.name = f"sapien_surface_{len(self.pairs)}"
                pair.geoms, pair.condim = [a, b], 3
                pair.friction = [friction, friction, 0., 0., 0.]
                pair.contact_model = msd.ConstraintForceModel.hard(bounce, NORMAL_ERP)
                pair.margin, pair.gap = margin, gap
                pairs.append(pair)
                self.pairs[pair.name] = (a, b, friction, bounce, margin, gap)
        registry.pairs = pairs
        world.contact_pairs = registry

    def readback(self, world, model):
        # The 0.10.1 binding exposes individual low-level colliders. Its explicit
        # pair descriptors are available from the authored world used by msd.build.
        low = model.low
        colliders = low.colliders
        fingers, counts = {}, Counter()
        for name, (_, finger, mu, bounce, group, mask, margin, gap) in self.shapes.items():
            ids = low.get_collider_indices(name) or []
            if not ids and (group or mask):
                raise ValueError(f"Missing MotrixSim collision surface {name}")
            for idx in ids:
                c = colliders[idx]
                if (c.condim != 3 or not np.allclose(c.friction, [mu, 0, 0], atol=1e-6, rtol=0) or
                        str(c.contact_force.force_type) != "ForceType.Hard" or
                        not np.allclose([c.margin, c.gap], [margin, gap], atol=1e-7, rtol=0) or
                        not np.allclose(c.contact_force.coeff, [bounce, NORMAL_ERP, 0, 0, 0, 0, 0], atol=1e-6, rtol=0)):
                    raise ValueError(f"Different compiled contact material at {name}/{idx}")
            counts[mu, bounce] += len(ids)
            if finger:
                fingers[name] = {"colliders": len(ids), "sliding_friction": mu, "restitution": bounce}
        checked = set()
        for pair in world.contact_pairs.pairs:
            if pair.name not in self.pairs:
                continue
            a, b, mu, bounce, margin, gap = self.pairs[pair.name]
            if (list(pair.geoms) != [a, b] or pair.condim != 3 or pair.contact_model.variant != "hard" or
                    not np.allclose(pair.friction, [mu, mu, 0, 0, 0], atol=1e-6, rtol=0) or
                    not np.allclose([pair.margin, pair.gap, pair.contact_model.value["bounciness"],
                                     pair.contact_model.value["erp"]], [margin, gap, bounce, NORMAL_ERP], atol=1e-7, rtol=0)):
                raise ValueError(f"Different mixed surface pair for {a}/{b}")
            checked.add(pair.name)
        if len(checked) != len(self.pairs):
            raise ValueError("Missing mixed SAPIEN material pair")
        fingerprint = hashlib.sha256(json.dumps([SCHEMA, NORMAL_ERP, self.shapes, self.pairs], sort_keys=True).encode()).hexdigest()
        return {"schema": SCHEMA, "sha256": fingerprint, "shapes": len(self.shapes), "compiled_colliders": sum(counts.values()),
                "material_classes": [{"friction": mu, "restitution": bounce, "colliders": n} for (mu, bounce), n in sorted(counts.items())],
                "normal_erp": NORMAL_ERP, "pair_detection_distances_m": sorted({s[6] for s in self.shapes.values()}),
                "fingers": fingers, "authored_mixed_pairs": len(checked)}


def certified(record):
    return (record.get("schema") == SCHEMA and len(record.get("sha256", "")) == 64 and
            len(record.get("native_collision_sha256", "")) == 64 and bool(record.get("robot_drives")) and
            record.get("compiled_colliders", 0) >= record.get("shapes", 0) > 0 and
            len(record.get("fingers", {})) >= 4 and all(f["colliders"] > 0 for f in record["fingers"].values()))

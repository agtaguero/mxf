"""Read the imported RoboTwin scene back at its original settled SAPIEN state."""

from pathlib import Path
import numpy as np


def compiled_convex_cover(engine, name, shape, world_pose, colliders):
    from motrixsim.low import ColliderShape
    from transforms3d.quaternions import quat2mat
    from mxf.benchmarks.robodojo.convex_cover import ConvexCover, TOLERANCE
    from mxf.benchmarks.robotwin.surfaces import hull_key

    receipt = engine.collision_covers[name]
    vertices, faces = np.asarray(shape.vertices) * shape.scale, np.asarray(shape.triangles)
    cover = ConvexCover(vertices, faces)
    boxes = cover.boxes()
    if (receipt["native_convex_sha256"] != hull_key(vertices, faces) or receipt["boxes"] != len(boxes)
            or max(error for _, _, error in boxes) > TOLERANCE):
        raise ValueError(f"Different source hull or coverage bound for {name}")
    rotation = quat2mat(world_pose.q)
    expected_axes = rotation @ cover.axes
    # Vertices and face centres independently exercise the released surface in world space.
    samples = np.vstack([vertices, vertices[faces].mean(axis=1)]) @ rotation.T + world_pose.p
    enclosed = np.zeros(len(samples), dtype=bool)
    max_center, max_size = 0., 0.
    mask = tuple(shape.get_collision_groups()[:2])
    low = engine.model.low
    for index, (center, half, _) in enumerate(boxes):
        piece = f"{name}_box_{index}"
        ids = low.get_collider_indices(piece) or []
        geom = engine.model.get_geom(piece)
        if len(ids) != 1 or geom is None or colliders[ids[0]].shape != ColliderShape.Cuboid:
            raise ValueError(f"Missing compiled cover box {piece}")
        actual = geom.get_pose(engine.data)
        axes = quat2mat(actual[[6, 3, 4, 5]])
        size = np.asarray(colliders[ids[0]].size)
        expected_center = world_pose.p + rotation @ (cover.origin + cover.axes @ center)
        max_center = max(max_center, float(np.linalg.norm(actual[:3] - expected_center)))
        max_size = max(max_size, float(np.max(np.abs(size - half))))
        if ((geom.collision_group, geom.collision_affinity) != mask or max_center > 1e-5 or max_size > 1e-6
                or not np.allclose(axes, expected_axes, rtol=0., atol=1e-5)):
            raise ValueError(f"Different compiled cover mask, frame or extent for {piece}")
        enclosed |= np.all(np.abs((samples - actual[:3]) @ axes) <= size + 1e-6, axis=1)
    if not enclosed.all():
        raise ValueError(f"Native convex surface lies outside the compiled cover for {name}")
    return {**receipt, "checked_surface_points": len(samples), "max_center_error_m": max_center,
            "max_half_extent_error_m": max_size}


def scene_properties(engine):
    from motrixsim import msd
    from sapien import Pose, render
    from mxf.benchmarks.robotwin.scene import render_only_components
    from mxf.geometry import rigid_group_properties

    metrics, missing = {}, []
    mesh_count = 0
    measured_covers = {}
    colliders = engine.model.low.colliders if engine.collision_covers else []

    def sample(key, name, error):
        value = float(np.max(np.abs(error)))
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite RoboTwin measurement for {name}/{key}")
        row = metrics.setdefault(key, {"count": 0, "worst": name, "max": 0.})
        row["count"] += 1
        if value > row["max"]:
            row.update(worst=name, max=value)

    def compare_pose(name, original, imported):
        sample("position_m", name, imported[:3] - original.p)
        sample("rotation_one_minus_dot", name, 1 - min(1., abs(float(imported[3:] @ original.q[[1, 2, 3, 0]]))))

    def mesh(name, vertices, triangles, uv=None):
        nonlocal mesh_count
        geom = engine.model.get_geom(name)
        if geom is None or getattr(geom, "mesh_name", None) != name or name not in engine.meshes:
            missing.append("mesh/" + name)
            return
        data = engine.meshes[name].source.value["data"]
        if not np.array_equal(data.vertices, np.asarray(vertices, dtype=np.float32)) or not np.array_equal(
                np.asarray(data.triangles).reshape(-1, 3), np.asarray(triangles).reshape(-1, 3)):
            missing.append("mesh_buffer/" + name)
        if uv is not None and len(uv) and not np.array_equal(data.texcoord, np.asarray(uv, dtype=np.float32)):
            missing.append("mesh_uv/" + name)
        mesh_count += 1

    def geometry(name, entity, rigid):
        for index, shape in enumerate(rigid.collision_shapes):
            key = f"{name}_collision_{index}"
            if key in engine.collision_covers:
                measured_covers[key] = compiled_convex_cover(engine, key, shape, entity.pose * shape.local_pose, colliders)
                continue
            geom = engine.model.get_geom(key)
            if geom is None:
                missing.append("collider/" + key)
                continue
            if (geom.collision_group, geom.collision_affinity) != tuple(shape.get_collision_groups()[:2]):
                missing.append("collision_mask/" + key)
            kind = type(shape).__name__.removeprefix("PhysxCollisionShape")
            pose = entity.pose * shape.local_pose
            if kind in ("Plane", "Capsule", "Cylinder"):
                pose = pose * Pose(q=[2**-.5, 0, 2**-.5, 0])
            compare_pose(key, pose, geom.get_pose(engine.data))
            if kind == "Box":
                sample("primitive_size_m", key, np.ravel(geom.size)[:3] - shape.half_size)
            elif kind in ("Sphere", "Capsule", "Cylinder"):
                sizes = [shape.radius] if kind == "Sphere" else [shape.radius, shape.half_length]
                sample("primitive_size_m", key, np.ravel(geom.size)[:len(sizes)] - sizes)
            elif kind in ("TriangleMesh", "ConvexMesh"):
                mesh(key, np.asarray(shape.vertices) * shape.scale, shape.triangles)
        visual = entity.find_component_by_type(render.RenderBodyComponent)
        if visual is not None:
            visual_geometry(name, entity, visual)

    def visual_geometry(name, entity, visual):
        for index, shape in enumerate(visual.render_shapes):
            if isinstance(shape, render.RenderShapeBox):
                scale = shape.half_size
            elif isinstance(shape, render.RenderShapeCylinder):
                scale = [shape.half_length, shape.radius, shape.radius]
            elif isinstance(shape, render.RenderShapeSphere):
                scale = shape.radius
            else:
                scale = getattr(shape, "scale", 1.)
            for i, part in enumerate(shape.parts):
                key = f"{name}_visual_{index}_{i}"
                mesh(key, np.asarray(part.vertices) * scale, part.triangles, part.get_vertex_uv())
                geom = engine.model.get_geom(key)
                if geom is not None:
                    compare_pose(key, entity.pose * shape.local_pose, geom.get_pose(engine.data))
                    if geom.collision_group or geom.collision_affinity:
                        missing.append("visual_has_collision/" + key)
                material = engine.materials.get(key)
                if material is None:
                    missing.append("material/" + key)
                    continue
                sample("base_color", key, np.asarray(material.color) - part.material.base_color)
                sample("surface_parameters", key, [material.roughness - part.material.roughness, material.metallic - part.material.metallic])
                bitmap = part.material.base_color_texture
                if bitmap is not None:
                    path = engine.color_texture_path(bitmap)
                    expected = engine.texture_sources.get((path, bitmap.is_srgb))
                    texture = engine.textures.get(expected)
                    space = msd.ColorSpace.Srgb if bitmap.is_srgb else msd.ColorSpace.Linear
                    if (texture is None or material.texture_name != expected or texture.color_space != space
                            or texture.source.variant != "file" or Path(texture.source.value) != path):
                        missing.append("texture_binding/" + key)

    def movable_link(part, root_name, root_floats, robot=False):
        while not part.is_root and part.joint.type == "fixed":
            part = part.joint.parent_link
        if part.is_root:
            return root_name if root_floats else None
        return part.name if robot else f"{root_name}_{part.name}"

    bodies = [(name, rigid, True, name if name in engine.dynamic else None) for name, (_, rigid) in engine.actors.items()]
    for name, art in engine.articulations.items():
        bodies.extend((name if part.is_root else f"{name}_{part.name}", part, True,
                       movable_link(part, name, name in engine.dynamic)) for part in art.get_links())
    bodies.extend((name, part, False, movable_link(part, "", False, robot=True)) for name, part in engine.robot_links.items())
    groups = {}
    for name, rigid, inspect_geometry, group in bodies:
        link = engine.model.get_link(name)
        if link is None:
            missing.append("body/" + name)
            continue
        compare_pose(name, rigid.entity.pose, link.get_pose(engine.data))
        if hasattr(rigid, "mass"):
            axes = rigid.cmass_local_pose.to_transformation_matrix()[:3, :3]
            tensor = axes @ np.diag(rigid.inertia) @ axes.T
            xx, yy, zz, xy, xz, yz = link.get_inertia_override(engine.data)
            imported = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
            if group is None:
                sample("anchored_link_mass_kg", name, link.mass - rigid.mass)
                sample("anchored_link_com_m", name, link.center_of_mass - rigid.cmass_local_pose.p)
                sample("anchored_link_inertia_kg_m2", name, imported - tensor)
            else:
                native, target = groups.setdefault(group, ([], []))
                pose = rigid.entity.pose.to_transformation_matrix().astype(float)
                frame = link.get_rotation_mat(engine.data).astype(float)
                native.append((rigid.mass, pose[:3, 3] + pose[:3, :3] @ rigid.cmass_local_pose.p,
                               pose[:3, :3] @ tensor @ pose[:3, :3].T))
                target.append((link.mass, link.get_position(engine.data) + frame @ link.center_of_mass, frame @ imported @ frame.T))
        if inspect_geometry:
            geometry(name, rigid.entity, rigid)
        elif rigid.collision_shapes and not any(g.collision_group or g.collision_affinity for g in link.geoms):
            missing.append("robot_collider/" + name)
    visual_only = dict(render_only_components(engine.scene))
    for name, component in visual_only.items():
        link = engine.model.get_link(name)
        if link is None:
            missing.append("visual_entity/" + name)
        else:
            compare_pose(name, component.entity.pose, link.get_pose(engine.data))
            visual_geometry(name, component.entity, component)
    for name, (native, target) in groups.items():
        m, c, inertia = rigid_group_properties(native)
        other_mass, other_center, other_inertia = rigid_group_properties(target)
        sample("body_mass_kg", name, other_mass - m)
        sample("body_com_m", name, other_center - c)
        sample("body_inertia_kg_m2", name, other_inertia - inertia)
    for native in engine.robot.get_active_joints():
        imported = engine.model.get_joint(native.name)
        limits = np.ravel(native.limits)
        if np.isfinite(limits).all() and np.max(np.abs(limits)) < 1e20:
            sample("joint_limit", native.name, np.ravel(imported.range) - limits)
    return {"schema": "mxf.robotwin.physical-scene.v2", "bodies": len(bodies), "movable_groups": len(groups), "mesh_buffers": mesh_count,
            "visual_only_entities": len(visual_only), "missing": sorted(set(missing)), "metrics": metrics,
            "compiled_convex_covers": measured_covers}

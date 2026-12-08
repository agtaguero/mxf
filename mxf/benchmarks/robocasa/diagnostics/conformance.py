"""Compare a sampled kitchen with its MotrixSim import and exercise the original drawer rule."""

from mxf.paths import ROOT

import argparse
import contextlib
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import uuid
import xml.etree.ElementTree as ET

from mxf.geometry import rigid_group_properties, rotation
import numpy as np

from mxf.records import file_sha256, write_json
from mxf.runtime.memory import ensure_budget


def native_materials(model, tree, folder, target, hashes):
    import mujoco
    from PIL import Image

    compiler = tree.find("compiler")
    directory = compiler.get("texturedir", compiler.get("assetdir", "")) if compiler is not None else ""
    textures = {t.get("name"): t for t in tree.findall("asset/texture")}
    entries, cubes, errors = [], {}, []
    rgb = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
    for mat in sorted(set(map(int, model.geom_matid)) - {-1}):
        tex = int(model.mat_texid[mat, rgb])
        if tex < 0:
            continue
        name = model.texture(tex).name
        node = textures.get(name)
        if node is None or not node.get("file"):
            errors.append("native_texture_file/" + name)
            continue
        file = node.get("file")
        path = folder / directory / file
        checksum = hashes.get(file) or file_sha256(path)
        entries.append((model.material(mat).name, name, checksum))
        if model.tex_type[tex] != mujoco.mjtTexture.mjTEXTURE_CUBE or name in cubes:
            continue
        channels = int(model.tex_nchannel[tex])
        with Image.open(path) as image:
            modes = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}
            if channels not in modes:
                errors.append("native_texture_channels/" + name)
                continue
            pixels = image.convert(modes[channels])
            start = int(model.tex_adr[tex])
            source = pixels.tobytes()
            native = memoryview(model.tex_data)[start:start + len(source)]
            if pixels.size != (model.tex_width[tex], model.tex_height[tex]) or native != source:
                errors.append("native_cube_pixels/" + name)
                continue
            cubes[name] = hashlib.sha256(native).hexdigest()
    digest = hashlib.sha256(repr(sorted(entries)).encode()).hexdigest()
    if digest != target["binding_sha256"] or len(entries) != target["required_materials"]:
        errors.append("native_target_material_inventory")
    if set(cubes) != set(target["cube_textures"]):
        errors.append("native_target_cube_inventory")
    return {"bindings": len(entries), "binding_sha256": digest, "native_cube_pixel_sha256": cubes, "differences": errors}


def compiled_rigid_group(link, data, mapping, inertias):
    # The last solver link carries the welded group's inertia. Earlier links
    # in a multi-joint body are virtual. h/m also works for sub-epsilon masses
    # where Link.center_of_mass reports zero but the solver retains h.
    row = inertias[mapping.index + mapping.num - 1]
    mass = row[0]
    if mapping.ty != "link" or mass <= 0:
        raise ValueError(f"Missing moving rigid group for {link.name}")
    center = row[1:4] / mass
    xx, xy, xz, yy, yz, zz = row[4:]
    at_origin = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    at_center = at_origin - mass * ((center @ center) * np.eye(3) - np.outer(center, center))
    # l2h is the high-level link pose expressed in the solver frame.
    pose = np.asarray(mapping.l2h_transform)
    frame = link.get_rotation_mat(data).astype(float) @ rotation(pose[3:]).T
    return mass, frame @ (center - pose[:3]), frame @ at_center @ frame.T


def compare_scene(native, target, folder, asset_digests=None):
    import mujoco
    from motrixsim import GeomCuboid
    from mxf.benchmarks.robocasa.collision_surfaces import MAX_BOX_ERROR_M, box_corner_error
    from mxf.benchmarks.robocasa.diagnostics.preflight import scene_asset_hashes
    from mxf.runtime.mjcf import asset_references
    from mxf.benchmarks.robocasa.io import CAMERAS

    model, data = native.sim.model._model, native.sim.data._data
    # A MuJoCo reset can finish immediately after integration. Refresh the derived
    # world frames at the saved qpos before comparing against forward_kinematic.
    mujoco.mj_forward(model, data)
    positions, rotations, masses, centers, inertias, axes, limits = {}, {}, {}, {}, {}, {}, {}
    missing, collision, dimensions = [], [], {}
    source_names = set()
    mesh_frames = collision_geoms = 0
    fitted = {g.get("name"): g.get("mesh") for g in ET.parse(folder / "motrix.xml").iterfind(
        "worldbody//geom[@type='box'][@mesh]")}
    box_errors = {}
    verified_parts = set()
    low = target.model.low
    widths = {int(mujoco.mjtGeom.mjGEOM_BOX): 3, int(mujoco.mjtGeom.mjGEOM_SPHERE): 1,
              int(mujoco.mjtGeom.mjGEOM_CYLINDER): 2, int(mujoco.mjtGeom.mjGEOM_CAPSULE): 2,
              int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): 3}
    for i in range(model.ngeom):
        geom = model.geom(i)
        name = geom.name
        parts = target.collision_parts.get(name or i, ())
        if not name and not parts:
            continue
        if name:
            source_names.add(name)
            other = target.model.get_geom(name)
            if other is None:
                missing.append("geom/" + name)
                continue
            if parts and (other.collision_group or other.collision_affinity):
                collision.append(name)
        expected_mask = (int(model.geom_contype[i]), int(model.geom_conaffinity[i]))
        if model.geom_contype[i] or model.geom_conaffinity[i]:
            collision_geoms += 1
        for part in parts or (name,):
            actual = target.model.get_geom(part)
            if actual is None or (any(expected_mask) and not low.get_collider_indices(part)):
                missing.append("collider/" + part)
            elif (actual.collision_group, actual.collision_affinity) != expected_mask:
                collision.append(part)
            elif parts:
                verified_parts.add(part)
        if not name:
            continue
        kind = int(model.geom_type[i])
        if kind in widths:
            n = widths[kind]
            dimensions[name] = float(np.max(np.abs(geom.size[:n] - np.ravel(other.size)[:n])))
            pose = other.get_pose(target.data)
            positions["geom/" + name] = float(np.linalg.norm(pose[:3] - data.geom_xpos[i]))
            rotations["geom/" + name] = float(np.max(np.abs(rotation(pose[3:]) - data.geom_xmat[i].reshape(3, 3))))
        elif kind == int(mujoco.mjtGeom.mjGEOM_MESH):
            idx = int(model.geom_dataid[i])
            mesh_name = model.mesh(idx).name
            fitted_box = fitted.get(name) == mesh_name and isinstance(other, GeomCuboid)
            if not fitted_box and getattr(other, "mesh_name", None) != mesh_name:
                missing.append("mesh_binding/" + name)
                continue
            # MuJoCo stores the compiled mesh in its principal-axis frame.
            # Undo that compiler transform to obtain the authored mesh frame.
            compiled = rotation(model.mesh_quat[idx][[1, 2, 3, 0]])
            frame = data.geom_xmat[i].reshape(3, 3) @ compiled.T
            origin = data.geom_xpos[i] - frame @ model.mesh_pos[idx]
            if fitted_box:
                # Recover the physical vertices from MuJoCo's compiled arrays.
                # Check the target box center, extents, rotation and surface bound.
                adr = model.mesh_vertadr[idx]
                vertices = model.mesh_vert[adr:adr + model.mesh_vertnum[idx]] @ compiled.T + model.mesh_pos[idx]
                low_corner, high_corner = vertices.min(axis=0), vertices.max(axis=0)
                center = (low_corner + high_corner) / 2
                half_size = np.asarray(other.size)
                origin += frame @ center
                size_error = float(np.max(np.abs(half_size - (high_corner - low_corner) / 2)))
                dimensions["mesh_box/" + name] = size_error
                box_errors[name] = float(box_corner_error(vertices, center - half_size, center + half_size))
                if size_error > 1e-6 or box_errors[name] > MAX_BOX_ERROR_M + 1e-7:
                    missing.append("mesh_box_surface/" + name)
            pose = other.get_pose(target.data)
            positions["mesh/" + name] = float(np.linalg.norm(pose[:3] - origin))
            rotations["mesh/" + name] = float(np.max(np.abs(rotation(pose[3:]) - frame)))
            mesh_frames += 1
    link_maps = low.link_low_maps
    inertial_rows = np.asarray(low.link_inertias).reshape(-1, 10)
    for i in range(1, model.nbody):
        name = model.body(i).name
        if not name:
            continue
        link = target.model.get_link(name)
        if link is None:
            missing.append("body/" + name)
            continue
        positions["body/" + name] = float(np.linalg.norm(link.get_position(target.data) - data.xpos[i]))
        rotations["body/" + name] = float(np.max(np.abs(link.get_rotation_mat(target.data) - data.xmat[i].reshape(3, 3))))
        if model.body_dofnum[i]:
            # The engines may place mass on different fixed children. Compare
            # complete rigid groups in the same world-aligned local frame.
            members = np.flatnonzero(model.body_weldid == i)
            native_parts = []
            for child in members:
                frame = data.ximat[child].reshape(3, 3)
                native_parts.append((model.body_mass[child], data.xipos[child] - data.xpos[i],
                                     frame @ np.diag(model.body_inertia[child]) @ frame.T))
            mass, center, tensor = rigid_group_properties(native_parts)
            imported_mass, imported_center, imported_tensor = compiled_rigid_group(
                link, target.data, link_maps[link.index], inertial_rows)
            masses[name] = abs(imported_mass - mass)
            centers[name] = float(np.max(np.abs(imported_center - center)))
            inertias[name] = float(np.max(np.abs(imported_tensor - tensor)))
    for joint in target.model.joints:
        ref = model.joint(joint.name)
        if joint.num_dof_vel == 1:
            axes[joint.name] = float(np.max(np.abs(ref.axis - joint.axis)))
            if ref.limited.item():
                limits[joint.name] = float(np.max(np.abs(np.ravel(joint.range) - ref.range)))
    cameras = {}
    for name in CAMERAS:
        name = name.removeprefix("video.")
        i = model.camera(name).id
        camera = next(cam for cam in target.model.cameras if cam.name == name)
        pose = camera.get_pose(target.data)
        cameras[name] = {"position_m": float(np.linalg.norm(pose[:3] - data.cam_xpos[i])),
                         "rotation_entry": float(np.max(np.abs(rotation(pose[3:]) - data.cam_xmat[i].reshape(3, 3)))),
                         "fovy_deg": abs(camera.fovy - float(model.cam_fovy[i]))}
    for i in range(model.nsite):
        name = model.site(i).name
        if name:
            site = target.model.get_site(name)
            if site is None:
                missing.append("site/" + name)
            else:
                positions["site/" + name] = float(np.linalg.norm(site.get_position(target.data) - data.site_xpos[i]))
    tree = ET.parse(folder / "scene.xml")
    assets = {filename for _, _, filename in asset_references(tree)}
    if asset_digests is not None and set(asset_digests) != assets:
        raise ValueError("Imported asset paths differ from the sampled MJCF")
    manifest = sorted((asset_digests if asset_digests is not None else scene_asset_hashes(tree, folder)).items())

    def maximum(values):
        name = max(values, key=values.get)
        return {"count": len(values), "worst": name, "max": values[name]}

    # Aliases keep the original analytic geometry for planning and collision.
    # Only omit generated render surfaces for existing named primitives if the
    # independent model readback confirmed the mesh identity and zero masks.
    extra = set(filter(None, target.model.geom_names)) - source_names - verified_parts
    aliases = {"mxf_cube_visual_" + g.get("name") for g in tree.findall("worldbody//geom") if
               g.get("name") and g.get("type") in ("box", "cylinder")}
    render_only = extra.intersection(aliases)
    if len(render_only) == target.materials["cube_surfaces"] and not target.materials["differences"]:
        extra -= render_only
    native_textures = native_materials(model, tree, folder, target.materials, dict(manifest))
    return {"mass_comparison": "both_welded_groups.v1", "mesh_frames_checked": mesh_frames,
            "collision_geoms_checked": collision_geoms, "fitted_box_surface_error_bound_m": box_errors,
            "inertial_binding": json.loads((folder / "inertials.json").read_bytes()).get("schema", "legacy_named_positive"),
            "native_materials": native_textures, "material_readback": target.materials,
            "named_native_geoms": len(source_names), "extra_geoms": sorted(extra),
            "missing": missing, "collision_mask_mismatches": collision, "position_m": maximum(positions),
            "rotation_entry": maximum(rotations), "moving_body_mass_kg": maximum(masses),
            "moving_body_com_m": maximum(centers), "moving_body_inertia_kg_m2": maximum(inertias),
            "primitive_size_m": maximum(dimensions), "joint_axis": maximum(axes), "joint_limit": maximum(limits),
            "cameras": cameras, "asset_files": len(manifest), "asset_manifest_sha256": hashlib.sha256(
                json.dumps(manifest, separators=(",", ":")).encode()).hexdigest(), "reset": target.reset_checks}


def drawer_rule(native, target, folder, output):
    import mujoco
    from mxf.benchmarks.robocasa.evaluation import NativeDrawer
    from mxf.benchmarks.robocasa.scoring import KitchenScore

    config = target.config
    is_open = config["task"] == "OpenDrawer"
    boundary = 0.95 if is_open else 0.05
    travel = config["drawer_travel"]
    joint = config["drawer_joint"]
    other = next(name for name in config["joints"] if name != joint and name.endswith("_slidejoint"))
    action = np.zeros(12)
    native_action = np.zeros(native.env.action_dim)
    checks = []
    # The ability to set a state here tests scoring only. Interaction evidence
    # comes from measured finger contact and motion during a separate live episode.
    cases = [("negative", 0 if is_open else 1), ("wrong_drawer", 0 if is_open else 1),
             ("partial", 0.5), ("below_threshold", boundary - 0.0001), ("threshold", boundary),
             ("above_threshold", boundary + 0.0001), ("complete", 1 if is_open else 0),
             ("fresh_episode", 0 if is_open else 1)]
    scorer, fresh = None, None
    try:
        for label, fraction in cases:
            if label == "fresh_episode":
                fresh_folder = output / "fresh-native"
                fresh_folder.mkdir()
                fresh = NativeDrawer(fresh_folder, config["seed"], split=config["split"], task=config["task"])
                if fresh.config["initial_state_sha256"] != config["initial_state_sha256"]:
                    raise ValueError("Fresh native scorer received a different initial state")
                native = fresh
            if scorer is None or label == "fresh_episode":
                if scorer is not None:
                    scorer.close()
                    scorer = None
                scorer = KitchenScore(target, folder, sys.executable, output / (label + ".log"))
            commanded = {joint: -fraction * travel, other: config["joints"][other]["qpos"][0]}
            if label == "wrong_drawer":
                commanded[other] = float(native.env.sim.model._model.joint(other).range[0])
            for name, value in commanded.items():
                target_joint = target.model.get_joint(name)
                target_joint.set_dof_pos(target.data, [value])
                # Use the same representable physical state on both engines, including at equality.
                native.env.sim.data.set_joint_qpos(name, target_joint.get_dof_pos(target.data).item())
            target.model.forward_kinematic(target.data)
            sim = native.env.sim
            mujoco.mj_forward(sim.model._model, sim.data._data)
            native.env.timestep += 1
            native.env.cur_time += native.env.control_timestep
            _, done, _ = native.env._post_action(native_action)
            truth = bool(native.env._check_success())
            scored, stopped = scorer.step(action)
            checks.append({"case": label, "fraction": native.opening(), "requested_fraction": fraction,
                           "native": truth, "adapter": scored, "native_done": bool(done), "adapter_done": stopped})
    finally:
        if scorer is not None:
            scorer.close()
        if fresh is not None:
            fresh.close()
    return checks


def drawer_motion(folder, native_trace, output):
    from mxf.benchmarks.robocasa.drawer_feedback import run as feedback
    from mxf.benchmarks.robocasa.motrix import MotrixDrawer
    from mxf.benchmarks.robocasa.scoring import KitchenScore
    from mxf.benchmarks.robocasa.io import STATE_FIELDS

    prefix = []
    with contextlib.closing(MotrixDrawer(folder, cameras=False)) as target, native_trace.open() as trace:
        target.source_score = KitchenScore(target, folder, sys.executable, output / "replay-scorer.log")
        for _ in range(5):
            row = json.loads(next(trace))
            obs, _, _ = target.step(row["action"])
            actual = np.concatenate([obs[key] for key, _ in STATE_FIELDS])
            delta = actual - row["state_after"]
            prefix.append({"step": row["step"], "eef_m": float(np.linalg.norm(delta[:3])),
                           "base_m": float(np.linalg.norm(delta[7:10])),
                           "fingers_m": float(np.max(np.abs(delta[-2:])))})
    with contextlib.closing(MotrixDrawer(folder, cameras=False)) as target:
        target.source_score = KitchenScore(target, folder, sys.executable, output / "positive-scorer.log")
        feedback(target, SimpleNamespace(scene=folder, engine="motrixsim", output=output, video=False))
    return {"native_trace_sha256": file_sha256(native_trace),
            "same_actions": prefix, "positive": json.loads((output / "result.json").read_text())}


def run(args):
    from mxf.benchmarks.robocasa.motrix import MotrixDrawer
    from mxf.benchmarks.robocasa.evaluation import NativeDrawer
    from mxf.benchmarks.robocasa.diagnostics.preflight import file_hash

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        root = Path(tmp)
        sampled = root / "native"
        sampled.mkdir()
        scene = json.loads((args.scene / "scene.json").read_text())
        with contextlib.closing(NativeDrawer(sampled, scene["seed"], split=scene["split"], task=scene["task"])) as native:
            for field in ("xml_sha256", "initial_state_sha256", "instruction"):
                if native.config[field] != scene[field]:
                    raise ValueError(f"Resampled native case differs in {field}")
            saved_inputs = {name: file_hash(args.scene / name) for name in
                            ("scene.xml", "scene.json", "inertials.json", "reset-dynamics.npz")}
            saved_physics = None
            if saved_inputs["inertials.json"] != file_hash(sampled / "inertials.json"):
                historical = root / "episode-inputs"
                historical.mkdir()
                for name in saved_inputs:
                    shutil.copyfile(args.scene / name, historical / name)
                with contextlib.closing(MotrixDrawer(historical, cameras=False, ambient_scale=4)) as prior:
                    saved_physics = compare_scene(native.env, prior, historical)
                del prior
            with contextlib.closing(MotrixDrawer(sampled, cameras=False, ambient_scale=4)) as target:
                path = Path(inspect.getfile(type(native.env)))
                evidence = {"schema": "mxf.robocasa.conformance.v1", "task": scene["task"], "split": scene["split"],
                            "seed": scene["seed"], "source_sha256": file_hash(path), "xml_sha256": scene["xml_sha256"],
                            "initial_state_sha256": scene["initial_state_sha256"], "scene": compare_scene(native.env, target, sampled)}
                evidence["episode_import"] = {"files": saved_inputs, "current_inertials_sha256": file_hash(sampled / "inertials.json"),
                    "same_state_scene": saved_physics or evidence["scene"], "sampler": "independent_upstream_gym_reset"}
                if scene["task"] in ("OpenDrawer", "CloseDrawer"):
                    evidence["rule"] = drawer_rule(native, target, sampled, root)
                from mxf.benchmarks.robocasa.diagnostics.door_fixtures import DOOR_TASKS, replay_motion
                if scene["task"] in DOOR_TASKS:
                    for engine in ("mujoco", "motrixsim"):
                        folder = args.scene.parent / engine
                        if not (folder / "result.json").is_file():
                            continue
                        previous_episode = json.loads((folder / "result.json").read_bytes())
                        if previous_episode["success"] and previous_episode["initial_state_sha256"] == scene["initial_state_sha256"]:
                            evidence["door_motion"] = replay_motion(native, target, folder / "steps.jsonl", sampled,
                                                                    root / "door-replay-scorer.log")
                            break
        del native, target
        if scene["task"] == "OpenDrawer":
            evidence["motion"] = drawer_motion(sampled, args.scene.parent / "mujoco/steps.jsonl", root)
        write_json(args.output, evidence)
        print(scene["task"], scene["split"], args.output, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--project-root", type=Path, default=ROOT)
    run(p.parse_args())

"""Export a frozen RoboDojo rigid layout and inspect its MotrixSim import."""

from mxf.paths import ROOT

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import traceback

import numpy as np

from mxf.records import read_array, write_array, write_json
from mxf.benchmarks.robodojo.reward import capture_rules


def replay_native(env, reference, source, output):
    import torch

    result = json.loads((source / "result.json").read_text())
    for key in ("task", "seed", "layout", "layout_sha256", "dt"):
        if result[key] != reference[key]:
            raise ValueError(f"RoboDojo target replay differs in {key}")
    expected_steps = result["steps"]
    if result["mode"] != "physical_feedback" or expected_steps <= 0:
        raise ValueError("RoboDojo replay requires a complete physical feedback recording")
    robot_manager = env.robot_manager
    bodies = {robot.arm_name: body
              for robot, body in zip(robot_manager.robot_list, robot_manager.robot_key, strict=True)}
    layout = env.scene_manager.layout_manager
    interval = round(1 / (reference["control_hz"] * reference["dt"]))
    first_success = None
    step = 0
    with write_array(output / "steps.json") as append:
        for step, row in enumerate(read_array(source / "steps.json"), start=1):
            if row["step"] != step or step > expected_steps:
                raise ValueError("RoboDojo replay targets must use the recorded consecutive physics ticks")
            for side, body in bodies.items():
                target = torch.as_tensor([row["joint_targets"][side]], dtype=body.data.joint_pos.dtype, device=body.device)
                if target.shape != body.data.joint_pos.shape or not torch.isfinite(target).all():
                    raise ValueError(f"Invalid RoboDojo replay targets for {side}")
                body.set_joint_position_target(target)
            env.sim_step(render=False)
            if step % interval and step != expected_steps:
                continue
            env.reward_manager.step(env_idx_list=[0])
            reward = env.reward_manager.get_reward(final_check=step == expected_steps or not env.success[0])
            success = bool(reward[0] > 1 - 1e-3)
            score = float(env.reward_manager.get_score(reward)[0])
            if success and first_success is None:
                first_success = step
            append({
                "step": step, "success": success, "score": score, "joint_target": row["joint_targets"],
                "joint_position": {side: body.data.joint_pos[0].cpu().numpy() for side, body in bodies.items()},
                "objects": {label: [v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v)
                                    for v in layout.get_instance_pose(0, inst_name=spec["instance_name"], relative=False)]
                            for label, spec in reference["objects"].items()},
            })
        if step != expected_steps:
            raise ValueError(f"Incomplete RoboDojo replay: expected {expected_steps} ticks, received {step}")
    write_json(output / "result.json", {
        **{key: reference[key] for key in ("task", "seed", "layout", "layout_sha256", "dt")},
        "backend": "isaacsim", "isaacsim_version": importlib.metadata.version("isaacsim"),
        "mode": "fixed_joint_target_replay", "steps": step,
        "end_reason": "success" if success else "check_failed", "success": success, "first_success_at": first_success,
        "native_progress_score": score, "scoring_interval_physics_steps": interval,
    })


def replay_target(controller, reference, scene_directory, source):
    from mxf.records import file_sha256
    result = json.loads((source / "result.json").read_bytes())
    original = source.parent / "scene/native.json"
    if (file_sha256(original) != file_sha256(scene_directory / "native.json") or
            any(result[k] != reference[k] for k in ("task", "seed", "layout", "layout_sha256", "dt"))):
        raise ValueError("Target replay requires the original recorded scene and robot reset")
    if result.get("mode") not in ("independent_policy", "physical_feedback") or result["steps"] < 1:
        raise ValueError("Missing complete source episode for joint target replay")
    for tick, row in enumerate(read_array(source / "steps.json"), 1):
        if tick != row["step"] or tick > result["steps"] or set(row["joint_targets"]) != set(controller.targets):
            raise ValueError("Incomplete physical target stream")
        if "support" in row:
            raise ValueError("The saved auxiliary robot stream also requires its original action callbacks")
        for arm, target in row["joint_targets"].items():
            target = np.asarray(target, dtype=float)
            if target.shape != controller.targets[arm].shape or not np.isfinite(target).all():
                raise ValueError(f"Invalid physical target for {arm}")
            controller.targets[arm] = target
        controller.tick()
    if controller.step_count != result["steps"]:
        raise ValueError("Replay stopped before the final source physics tick")
    return {"mode": "fixed_joint_target_replay", "steps": controller.step_count,
            "source_revision": reference["source_revision"],
            "source_trace_sha256": file_sha256(source / "steps.json"), "source_result_sha256": file_sha256(source / "result.json"),
            "source_native_sha256": file_sha256(original)}


def launch_isaac(**settings):
    """Use the pinned Kit extensions, including during fully offline episodes."""
    from .kit import EXTENSIONS

    os.environ.update(
        XDG_DATA_HOME=str(ROOT / ".runtime/data"),
        XDG_CONFIG_HOME=str(ROOT / ".runtime/config"),
    )
    from isaaclab.app import AppLauncher
    from unittest.mock import patch

    # These offline workers must release their bounded scope when Kit exits.
    # Kit's structured telemetry can otherwise leave its transmitter running.
    argv = [*sys.argv, "--ext-folder", str(ROOT / EXTENSIONS), "--/app/extensions/registryEnabled=false",
            "--/structuredLog/enable=false"]
    with patch.object(sys, "argv", argv):
        return AppLauncher(**settings)


def native_config(source, task, seed, layout):
    from omegaconf import OmegaConf
    from task.RoboDojo import task_registry
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    config_path = source / "env_cfg"
    eval_cfg = load_yaml(str(config_path / "arx_x5.yml"))
    eval_cfg.update(task_name=task, seed=seed, num_envs=1)
    cfg = {key: load_yaml(str(config_path / key / (name + ".yml")))
           for key, name in eval_cfg["config"].items()}
    cfg["task_env"] = load_yaml(task_registry.task_config_path(
        str(source / "task/RoboDojo/config"), task
    ))
    cfg["eval_cfg"] = eval_cfg
    config, _ = process_config(process_randomization(OmegaConf.create(cfg)), task_name=task)
    config.sim.scene.num_envs = 1
    config.sim.seed = [layout]
    # Isaac's renderer and the upstream task's physics device are separate.
    config.sim.device = config.sim.get("device", "cpu")
    config.sim.use_fabric = False
    config.camera.default_frequency = eval_cfg["observation"]["collect_freq"]
    return config, eval_cfg


def native(args):
    sys.path.insert(0, str(args.source))
    os.chdir(args.output)
    device = os.environ.get("MXF_ISAAC_DEVICE", "cpu")
    launcher = launch_isaac(headless=True, enable_cameras=True, device=device)
    app = launcher.app
    env = None
    try:
        from isaacsim.core.utils.stage import get_current_stage
        from env.observation_manager.obs_manager import ObsManager
        from omegaconf import OmegaConf
        from task.RoboDojo import task_registry
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_config, process_randomization

        config, eval_cfg = native_config(args.source, args.task, args.seed, args.layout)
        _, task_class = task_registry.load_task_class(args.task)
        os.chdir(args.source)
        from .planner import planner_paths
        with planner_paths(args.source):
            env = task_class(config, app)
        env.eval_seed = eval_cfg["seed"]
        env.obs_manager = ObsManager(obs_config=eval_cfg["observation"], num_envs=1, dt=env.dt,
                                     task_name=args.task, description_cfg=eval_cfg.get("description", {}),
                                     seeds_per_env=env.env_seed_list)
        layout_path = args.layout_file or (
            args.source / "Assets/Eval_Layout/RoboDojo/arx_x5"
            / str(args.seed) / f"{args.task}_{args.layout}.json"
        )
        layout = layout_path.read_bytes()
        layout_value = json.loads(layout)
        from mxf.resources import source_revision as registered_revision
        source_revision = registered_revision("robodojo", args.source)
        manager = env.scene_manager.layout_manager
        manager.replay = True
        manager.set_saved_layout(0, layout_value)
        env.launch_sim(config.sim)
        env.scene_manager.post_init()
        env.obs_manager.initialize(env)
        env.success = [True]
        env.end_flag = [False]
        env.take_action_cnt = [0]
        env.reset(seed=[args.layout])
        env.obs_manager.reset()
        env.scene_manager.apply_saved_poses(env_idx_list=[0])
        stable, unstable = env.scene_manager.layout_manager.check_layout_stability(env)
        if not stable or unstable:
            write_json(args.output / "candidate-rejected.json", {"task": args.task, "seed": args.seed,
                       "layout": args.layout, "source_revision": source_revision, "layout_sha256": hashlib.sha256(layout).hexdigest(),
                       "reason": f"native stability check: {unstable}"})
            raise RuntimeError(f"RoboDojo layout stability check failed: {unstable}")
        from mxf.benchmarks.robodojo.particles import layout_points
        stage = get_current_stage()
        point_start = layout_points(stage, manager, layout_value)
        for _ in range(10):
            env.render()
        for tick in range(200):
            env.sim_step()
            if tick % 5 == 0:
                env.obs_manager.render_for_capture()
                env.obs_manager.get_obs()
        if getattr(env, "contact_monitor", None) is not None:
            env.contact_monitor.clear_buffers()
        env.robot_manager.set_origin_endpose()
        env.robot_manager.set_robot_init_state()
        env.reward_manager.init_state()
        env.run_reward()
        if hasattr(env, "get_score"):
            env.get_score()
        rules = capture_rules(env.reward_manager)
        instruction = str(env.obs_manager.instruction[0])
        initial = env.reward_manager.get_reward(final_check=False)
        monitor = getattr(env, "contact_monitor", None)
        pairs = list(monitor.contact_pairs) if monitor is not None else []
        last_gripper = {}
        for robot in env.robot_manager.robot_list:
            control = env.robot_manager.control_manager
            if hasattr(control, "get_last_commanded_gripper"):
                key = env.robot_manager.process_name(robot.gripper_name)
                last_gripper[robot.arm_name] = control.get_last_commanded_gripper(0, key)
        objects = {}
        from pxr import Usd, UsdPhysics

        inventory = {}
        for category in ("Rigid", "Articulation", "Geometry", "Dynamic", "Garment", "Fluid"):
            expected = sum(len(group) for group in layout_value.get(category, {}).values())
            instances = manager.get_layout_records(0, category)
            inventory[category] = {"requested": expected, "instances": [
                {"name": inst["inst_name"], "label": inst.get("label"), "prim": inst["prim_path"], "usd": inst["usd_path"]}
                for inst in instances]}
            names = [inst["name"] for inst in inventory[category]["instances"]]
            if len(names) != expected or len(set(names)) != expected:
                raise ValueError(f"Original layout requested {expected} {category} objects and instantiated {names}")
        for category in ("Rigid", "Articulation", "Geometry"):
            for instance in manager.get_layout_records(0, category):
                name = instance["inst_name"]
                label = instance.get("label") or name
                if label in objects:
                    raise ValueError(f"Duplicate logical object {label} in the live layout")
                obj = manager.get_scene_object(0, name)
                if obj is None:
                    raise ValueError(f"No active RoboDojo object for {label}: {name}")
                pos, quat = manager.get_instance_pose(0, inst_name=name, relative=False)
                record = {
                    "prim_path": obj.prim_path,
                    "instance_name": name, "category": category, "layout_record": dict(instance),
                    "metadata": manager.get_instance_metadata(0, inst_name=name),
                    "bbox_vertices": manager.get_instance_bbox_vertices(name, 0),
                    "position": pos.cpu().numpy() if hasattr(pos, "cpu") else np.asarray(pos),
                    "quaternion_wxyz": quat.cpu().numpy() if hasattr(quat, "cpu") else np.asarray(quat),
                }
                if category == "Rigid":
                    com, axes = obj.get_com()
                    measured = {"com": com, "com_orientation_wxyz": axes,
                                "inertia": obj._rigid_prim_view.get_inertias()[0],
                                "com_linear_velocity": obj.get_linear_velocity(), "angular_velocity": obj.get_angular_velocity()}
                    record["rigid_state"] = {k: np.asarray(v.cpu() if hasattr(v, "cpu") else v).ravel()
                                             for k, v in measured.items()}
                    record["rigid_state"]["mass"] = float(obj.get_mass())
                if category == "Articulation":
                    # The runtime articulation view can be rooted at a child
                    # link. Joints and sibling links belong to the whole asset.
                    record["prim_path"] = str(instance["prim_path"])
                    asset = stage.GetPrimAtPath(record["prim_path"])
                    prims = list(Usd.PrimRange(asset, Usd.TraverseInstanceProxies()))
                    by_name = {p.GetName(): str(p.GetPath()) for p in prims if p.IsA(UsdPhysics.Joint)}
                    positions = obj.get_all_joints_info()
                    if set(positions) - by_name.keys():
                        raise ValueError(f"Unresolved DOFs on {label} at {asset.GetPath()}, runtime {obj.prim_path}: "
                                         f"{sorted(set(positions) - by_name.keys())}, USD {sorted(by_name)}")
                    velocities = obj.get_joint_velocities()
                    record["articulation_joints"] = {
                        key: {**spec, "path": by_name[key], "velocity": float(velocities[spec["index"]])}
                        for key, spec in positions.items()
                    }
                    record["links"] = {p.GetName(): str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
                    record["native_link_poses_wxyz"] = {n: obj.get_link_pose(n).tolist() for n in record["links"]}
                    # Keep the object's placement frame relative to its physical root.
                    from mxf.benchmarks.robodojo.conformance import articulation_root
                    from utils.transformer import matrix_to_pose, pose_to_matrix
                    anchor = articulation_root(asset, prims, record["links"])
                    record["root_link"] = anchor
                    record["root_offset"] = matrix_to_pose(np.linalg.inv(pose_to_matrix(obj.get_link_pose(anchor)))
                        @ pose_to_matrix([*record["position"], *record["quaternion_wxyz"]]))
                objects[label] = record
        from mxf.benchmarks.robodojo.conformance import native_joint_paths
        robots = {}
        for robot, body in zip(env.robot_manager.robot_list, env.robot_manager.robot_key, strict=True):
            data = body.data
            view = body.root_physx_view
            robots[robot.arm_name] = {
                "prim_path": body.cfg.prim_path,
                "type": robot.type,
                "joint_names": body.joint_names,
                "joint_paths": native_joint_paths(stage, body.cfg.prim_path.replace("env_.*", "env_0"), body.joint_names),
                "joint_position": data.joint_pos[0].cpu().numpy(),
                "joint_velocity": data.joint_vel[0].cpu().numpy(),
                "joint_target": data.joint_pos_target[0].cpu().numpy(),
                "joint_velocity_target": data.joint_vel_target[0].cpu().numpy(),
                "root_pose_wxyz": data.root_pose_w[0].cpu().numpy(),
                "drive_properties": {key: np.asarray(values[0].cpu() if hasattr(values, "cpu") else values[0]) for key, values in (
                    ("kp", view.get_dof_stiffnesses()), ("kd", view.get_dof_dampings()),
                    ("armature", view.get_dof_armatures()), ("max_velocity", view.get_dof_max_velocities()),
                    ("limits", view.get_dof_limits()), ("max_force", view.get_dof_max_forces()))},
                "arm_indices": [int(i) for i in robot.arm_joint_indices],
                "gripper_indices": [int(i) for i in robot.gripper_joint_indices],
                "gripper_scale": list(robot.gripper_scale), "gripper_mimic": list(robot.gripper_move["mimic"][1:]),
                "gripper_finger_links": list(getattr(robot, "gripper_finger_links", ("link7", "link8"))),
                "eef_link": robot.ee_link_name,
            }
        usd = args.output / "scene.usdc"
        from .usd import export_stage
        export_stage(stage, usd)
        with usd.open("rb") as stream:
            usd_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        from mxf.benchmarks.robodojo.materials import native_guide_paths, source_colors
        camera_mdls, ground_mdls = {}, {}
        reference = {
            "task": args.task, "seed": args.seed, "layout": args.layout, "stable": True,
            "layout_sha256": hashlib.sha256(layout).hexdigest(),
            "usd_sha256": usd_sha256,
            "layout_types": sorted(k for k, values in layout_value.items() if values),
            "layout_object_inventory": inventory,
            "gltf_linear_colors": source_colors(stage, camera_mdls, ground_mdls), "camera_mdl_sources": camera_mdls,
            "ground_mdl_sources": ground_mdls,
            "inherited_guide_paths": native_guide_paths(stage),
            "dt": env.dt, "control_hz": config.camera.default_frequency,
            "env_origin": np.asarray(env.scene_manager.env_origins[0].cpu()),
            "reward_rules": rules, "instruction": instruction,
            "source_revision": source_revision, "native_horizon": int(env.step_lim),
            "contact_pairs": pairs,
            "contact_velocity_labels": list(monitor.velocity_labels) if monitor is not None else [],
            "interactive_action_hooks": [name for name in ("query_support_arm_traj", "check_support_arm_stable")
                                         if getattr(env, "interact", False) and callable(getattr(env, name, None))],
            "initial_contacts": [pair for pair in pairs if monitor.has_contacted(0, *pair)],
            "last_commanded_gripper": last_gripper,
            "robots": robots, "objects": objects, "native_success_at_reset": [bool(x) for x in initial],
        }
        if getattr(env, "placement_monitor", None) is not None:
            from mxf.benchmarks.robodojo.contacts import placement_settings
            reference["placement_monitor"] = placement_settings(env.placement_monitor)
        if reference["contact_velocity_labels"]:
            from env.scene_manager.contact_monitor import DEFAULT_MAX_CONTACT_COUNT
            reference["contact_monitor_settings"] = {"epoch": monitor.epoch, "max_samples": monitor.max_samples,
                                                      "max_contact_count": DEFAULT_MAX_CONTACT_COUNT,
                                                      "native_ready": monitor.is_env_ready(0)}
            if not reference["contact_monitor_settings"]["native_ready"]:
                raise ValueError("The original task's point-contact monitor is unavailable")
        if point_start:
            point_end = layout_points(stage, manager, layout_value)
            arrays, samples = {}, {}
            for i, (label, (kind, prim, before)) in enumerate(point_start.items()):
                end_kind, end_prim, after = point_end[label]
                if (end_kind, end_prim) != (kind, prim):
                    raise ValueError(f"Native particle object changed while settling {label}")
                arrays[f"before_{i}"], arrays[f"after_{i}"] = before, after
                samples[label] = {"category": kind, "prim": prim, "array_index": i,
                                  "before_points": len(before), "after_points": len(after)}
                from pxr import UsdGeom
                record, = [r for r in manager.get_layout_records(0, kind) if (r.get("label") or r["inst_name"]) == label]
                body = manager.get_scene_object(0, record["inst_name"])
                samples[label].update(instance_name=record["inst_name"], layout_record=dict(record),
                    world_from_local=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(prim))))
                if kind == "Fluid":
                    samples[label].update(particle_mass_kg=float(body.particle_mass),
                                          particle_density_kg_m3=float(body.particle_density),
                                          init_pos=np.asarray(body.init_pos), init_ori=np.asarray(body.init_ori))
                else:
                    samples[label]["metadata"] = manager.get_instance_metadata(0, inst_name=record["inst_name"])
            point_file = args.output / "particle-states.npz"
            np.savez_compressed(point_file, **arrays)
            from mxf.records import file_sha256
            reference["particle_states"] = {"physics_ticks": 200, "samples": samples, "sha256": file_sha256(point_file)}
        from mxf.benchmarks.robodojo.views import native_observation
        reference["reset_observation"] = native_observation(env, args.output)
        # Live tensor views can change when a fixture advances Isaac. Seal all
        # reset values before using the original scene for any control checks.
        from mxf.records import convert
        reference = json.loads(json.dumps(reference, default=convert, allow_nan=False))
        if args.replay is None and any(v["category"] in ("Rigid", "Geometry", "Articulation")
                                       for v in reference["objects"].values()):
            from mxf.benchmarks.robodojo.collisions import native_hulls
            reference["native_collision_hulls"] = native_hulls(stage, reference, args.output)
            from mxf.benchmarks.robodojo.surface_materials import native_surfaces
            reference["object_contact_surfaces"] = native_surfaces(
                stage, reference["objects"], reference["robots"],
                dynamic_supports=(item["prim"] for item in inventory["Dynamic"]["instances"]),
            )
            if args.task == "play_tic_tac_toe":
                from isaacsim.core.simulation_manager import SimulationManager
                from mxf.benchmarks.robodojo.surface_materials import capture_grasp_offsets
                capture_grasp_offsets(reference["object_contact_surfaces"], reference, SimulationManager.get_physics_sim_view())
        if "Dynamic" in reference["layout_types"] and args.replay is None:
            from mxf.benchmarks.robodojo.conveyor import native_probe
            reference["conveyor_trace_sha256"] = native_probe(env, stage, reference, args.output)
        if reference["interactive_action_hooks"] and args.replay is None:
            from mxf.benchmarks.robodojo.fixtures import native_support_prefix, support_schedule, support_stability_fixtures
            from mxf.benchmarks.robodojo.support import supports_fixed_schedule
            reference["support_queue"] = support_schedule(env, reference, args.output)
            if args.task == "play_tic_tac_toe":
                from mxf.benchmarks.robodojo.fixtures import board_hook_fixtures, reactive_support_bank
                reference["support_move_bank"] = reactive_support_bank(env, reference, args.output)
                reference["board_hook_sha256"] = board_hook_fixtures(env, reference, args.output)
            if supports_fixed_schedule(reference):
                reference["support_prefix_sha256"] = native_support_prefix(env, reference, args.output)
                reference["support_stability_sha256"] = support_stability_fixtures(env, reference, args.output)
        from mxf.benchmarks.robodojo.fixtures import AUTOMATIC_POSE_FIXTURES, verify
        if (args.verify_reward or (args.task == "play_Xylophone" and reference["contact_velocity_labels"])
                or (args.replay is None and args.task in AUTOMATIC_POSE_FIXTURES)):
            verify(env, reference, args.output, args.source)
        if args.replay is not None:
            replay_native(env, reference, args.replay, args.output)
        elif (args.task not in ("align_blocks", "stack_bowls", "play_Xylophone") and
                not reference["interactive_action_hooks"] and
                not any(side.startswith("support_arm") for side in reference["robots"])):
            from mxf.benchmarks.robodojo.fixtures import native_control_differential
            reference["control_rule_trace_sha256"] = native_control_differential(env, reference, args.output, args.source)
        # Some Kit versions exit successfully during close even after a Python
        # exception. Publish the native result only after every requested check.
        from mxf.paths import relative_metadata
        write_json(args.output / "native.json", relative_metadata(reference))
    except Exception:
        # Kit's close path may exit the interpreter before it prints a traceback.
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            app.close()


def import_layout(path, *, world_anchors=None, mdl_root=None):
    from motrixsim import msd
    from unittest.mock import patch
    from usd2msd import convert as convert_module
    from usd2msd.material import omni_pbr2msd, usd_preview_surface2smd
    from mxf.benchmarks.robodojo.conformance import unique_world_anchors
    from mxf.benchmarks.robodojo.materials import complete_material_subsets, gltf_materials, gltf_readback, guide_readback

    repairs = 0

    def texture_vector(value):
        nonlocal repairs
        if value is not None and np.ndim(value) == 0:
            repairs += 1
            return [float(value), float(value)]
        return value

    # Both shader families can provide a uniform scalar. MSD's material field
    # requires an explicit pair of U and V values.
    mappings = [
        entry for family in (omni_pbr2msd, usd_preview_surface2smd) for entry in family
        if getattr(getattr(entry, "in_", None), "name", None) in {"tex_repeat", "tex_translation"}
        and entry.func is None
    ]
    for entry in mappings:
        entry.func = texture_vector
    original_graph = convert_module.build_joint_graph
    anchors = [] if world_anchors is None else world_anchors
    def graph(stage, prims, source):
        return original_graph(stage, unique_world_anchors(prims, anchors), source)
    try:
        from mxf.benchmarks.robodojo.mdl import ground_readback, readback
        camera_mdls, ground_mdls = {}, {}
        with gltf_materials(camera_mdls, mdl_root, ground_mdls) as materials, complete_material_subsets() as guides, patch.object(convert_module, "build_joint_graph", graph):
            world = msd.from_file(path)
        return world, repairs, {**gltf_readback(world, materials), "camera_mdls": readback(world, camera_mdls),
                                "ground_mdls": ground_readback(world, ground_mdls), "guide_visibility": guide_readback(world, guides)}
    finally:
        for entry in mappings:
            entry.func = None


def cook_contact_surfaces(hierarchy, reference, usd, sdf):
    from motrixsim import msd
    from pxr import Usd, UsdGeom

    bowl_shapes = {obj["prim_path"] + "/collision/model" for label, obj in reference["objects"].items()
                   if obj.get("category", "Rigid") == "Rigid" and label.startswith("bowl")}
    finger_prefixes = tuple(
        robot["prim_path"].replace("env_.*", "env_0") + f"/link{n}/collisions/"
        for robot in reference["robots"].values() for n in (7, 8)
    )
    recooked = {"bowls": [], "fingers": [], "support": []}
    convex_support, table_sources = [], {}
    stage = None

    def modify(geometries):
        nonlocal stage
        for geom in geometries:
            name = geom.name or ""
            if geom.mesh is None:
                continue
            if not sdf:
                if "/env_0/Table/" not in name or geom.collision_cooking != msd.MeshCollisionCookPolicy.ConvexDecomposition:
                    continue
                if stage is None:
                    stage = Usd.Stage.Open(str(usd))
                mesh = UsdGeom.Mesh.Get(stage, name)
                if mesh:
                    # This upstream mesh tiles all six faces of a solid cuboid
                    # with 600 quads. Decomposition inflates its support height.
                    digest = hashlib.sha256()
                    for attr, dtype in ((mesh.GetPointsAttr(), "<f4"), (mesh.GetFaceVertexCountsAttr(), "<i4"),
                                        (mesh.GetFaceVertexIndicesAttr(), "<i4")):
                        digest.update(np.asarray(attr.Get(), dtype=dtype).tobytes())
                    table_sources[name] = digest.hexdigest()
                    if table_sources[name] == "2c22a794a49ae4e62f0a461f5746e6e2ca834bb7dbaff10a66663c60e748a0fe":
                        geom.collision_cooking = msd.MeshCollisionCookPolicy.ConvexHull
                        convex_support.append(name)
                continue
            if name in bowl_shapes:
                role = "bowls"
            elif name.startswith(finger_prefixes):
                role = "fingers"
            elif "/env_0/Table/" in name:
                role = "support"
            else:
                continue
            geom.collision_cooking = msd.MeshCollisionCookPolicy.Sdf
            recooked[role].append(name)
        return geometries

    def walk(link):
        link.geoms = modify(link.geoms)
        link.children = [walk(child) for child in link.children]
        return link

    bodies = hierarchy.bodies
    for body in bodies:
        body.link = walk(body.link)
    hierarchy.bodies = bodies
    hierarchy.geoms = modify(hierarchy.geoms)
    if sdf and (len(recooked["bowls"]) != len(bowl_shapes) or len(recooked["fingers"]) != 4 or not recooked["support"]):
        raise ValueError(f"Missing SDF contact surfaces in the frozen RoboDojo scene: {recooked}")
    return (recooked if sdf else {}), convex_support, table_sources


def fixed_object_frames(usd, model, data, objects):
    from pxr import Gf, Usd, UsdGeom
    from mxf.geometry import rotation
    from mxf.geometry import multiply

    fixed = {label: spec for label, spec in objects.items() if spec.get("category") == "Geometry"}
    if not fixed:
        return {}
    stage, cache = Usd.Stage.Open(str(usd)), UsdGeom.XformCache()
    frames = {}
    for label, spec in fixed.items():
        path = spec["prim_path"]
        subsets = {}
        for source_mesh in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
            if source_mesh.IsA(UsdGeom.Mesh):
                for child in source_mesh.GetFilteredChildren(Usd.TraverseInstanceProxies()):
                    if child.IsA(UsdGeom.Subset) and UsdGeom.Subset(child).GetElementTypeAttr().Get() == "face":
                        subsets[f"{source_mesh.GetPath()}_{child.GetName()}"] = source_mesh
        anchors = {}
        for name in model.geom_names:
            if not name or not (name == path or name.startswith(path + "/")):
                continue
            geom = model.get_geom(name)
            if not getattr(geom, "mesh_name", None):
                continue
            prim = subsets.get(name) or stage.GetPrimAtPath(name)
            if not prim or not prim.IsA(UsdGeom.Mesh):
                continue
            source = np.asarray(cache.GetLocalToWorldTransform(prim)).T
            if abs(np.linalg.det(source[:3, :3])) < 1e-12:
                continue
            pose = geom.get_pose(data)
            target = np.eye(4)
            linear = getattr(geom, "mesh_transform", None)
            if linear is None and getattr(geom, "mesh_scale", None) is not None:
                linear = np.diag(geom.mesh_scale)
            target[:3, :3] = rotation(pose[3:]) @ (np.eye(3) if linear is None else linear)
            target[:3, 3] = pose[:3]
            anchors[name] = target @ np.linalg.inv(source)
        if not anchors:
            link = model.get_link(path)
            if link is None:
                raise ValueError(f"No imported rigid frame or mesh anchor for fixed object {label}")
            pose = link.get_pose(data)
            measured = np.r_[pose[:3], pose[[6, 3, 4, 5]]]
            names = [link.name]
            error = 0.
        else:
            names = sorted(anchors)
            delta = anchors[names[0]]
            error = max(float(np.max(np.abs(value - delta))) for value in anchors.values())
            if error > 1e-4 or not np.allclose(delta[:3, :3].T @ delta[:3, :3], np.eye(3), rtol=0, atol=1e-4) or np.linalg.det(delta[:3, :3]) <= 0:
                raise ValueError(f"Inconsistent imported fixed geometry for {label}: {error}")
            q = Gf.Matrix3d(*delta[:3, :3].T.ravel()).ExtractRotation().GetQuat()
            orientation = multiply(np.r_[q.GetImaginary(), q.GetReal()], np.array(spec["quaternion_wxyz"])[[1, 2, 3, 0]])
            measured = np.r_[delta[:3, :3] @ spec["position"] + delta[:3, 3], orientation[[3, 0, 1, 2]]]
        frames[label] = {"pose_wxyz": measured, "anchors": names, "max_anchor_disagreement": error}
    return frames


def motrix(args):
    import motrixsim as mx
    from motrixsim import msd

    reference = json.loads((args.reference / "native.json").read_text())
    deformable = None
    if args.preview and reference.get("particle_states"):
        from mxf.benchmarks.robodojo.deformable import installed_probe
        deformable = installed_probe(args)
    from mxf.benchmarks.robodojo.support import SupportTrajectory, supports_fixed_schedule, supports_reactive_schedule
    reactive = supports_reactive_schedule(reference)
    support_schedule_ready = supports_fixed_schedule(reference) or reactive
    from .verified import missing_particle_feedback
    layout_types = reference.get("layout_types", ())
    specialized = set(missing_particle_feedback(layout_types))
    if "Dynamic" in layout_types and "conveyor_trace_sha256" not in reference:
        specialized.add("Dynamic")
    if args.policy_port is not None and specialized:
        raise ValueError(f"Missing live state for original scene categories: {sorted(specialized)}")
    if args.policy_port is not None and not support_schedule_ready and (reference.get("interactive_action_hooks") or
                                          any(side.startswith("support_arm") for side in reference["robots"])):
        raise ValueError("This original evaluator dispatches support-arm trajectories and stability checks after each action")
    usd = args.reference / "scene.usdc"
    with usd.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != reference["usd_sha256"]:
            raise ValueError("The RoboDojo USD scene differs from the sealed layout")
    world_anchors = []
    from mxf.benchmarks.robodojo.mdl import cache_root
    world, repaired_texture_vectors, gltf = import_layout(usd, world_anchors=world_anchors, mdl_root=cache_root(args.source))
    belt_binding = None
    if "conveyor_trace_sha256" in reference:
        from mxf.benchmarks.robodojo.conveyor import bind_surface
        belt_binding = bind_surface(world, args.reference, reference)
    hulls = None
    if reference.get("native_collision_hulls"):
        from mxf.benchmarks.robodojo.collisions import bind_hulls
        hulls = bind_hulls(world, args.reference, reference["native_collision_hulls"])
    hierarchy = world.hierarchy
    recooked_shapes, convex_support, table_sources = cook_contact_surfaces(hierarchy, reference, usd, args.sdf)
    bodies = hierarchy.bodies
    object_paths = {spec["prim_path"] for spec in reference["objects"].values()}
    for body in bodies:
        if body.link.name in object_paths and body.free is not None:
            joint = body.free
            joint.name = body.link.name
            body.free = joint
    hierarchy.bodies = bodies
    world.hierarchy = hierarchy
    from mxf.benchmarks.robodojo.conformance import bind_robot_drives, robot_joint_path
    effort_fingers = set()
    support_side = reference["support_queue"]["arm"] if reactive else None
    if reactive:
        spec = reference["robots"][support_side]
        effort_fingers = {robot_joint_path(spec, spec["joint_names"][i]) for i in spec["gripper_indices"]}
    authored_drives = bind_robot_drives(world, reference, effort_fingers=effort_fingers)
    surfaces = None
    if "object_contact_surfaces" in reference:
        from mxf.benchmarks.robodojo.surface_materials import bind, sources_for_layout
        source_surfaces = sources_for_layout(args.reference, reference)
        # The board reads cell occupancy from resting piece poses. Resolve
        # penetration there and on the driven tread without changing other layouts.
        surfaces = bind(world, source_surfaces, moving_surfaces=belt_binding["tread_colliders"] if belt_binding else (),
                        recover_penetration=reactive)
    from mxf.benchmarks.robodojo.contacts import add_contact_sensors, add_placement_sensors
    impact_sensors = add_contact_sensors(world, reference)
    placement_sensors = add_placement_sensors(world, reference.get("placement_monitor"))
    if args.policy_port is not None and not authored_drives:
        from mxf.benchmarks.robodojo.verified import FIRST_VERIFIED, SOURCE
        if reference.get("source_revision") in (FIRST_VERIFIED, SOURCE):
            raise ValueError("Re-export the Verified layout with the runtime PhysX motor settings before evaluation")
    cameras = None
    packaged_textures = []
    if args.preview or args.policy_port is not None:
        from mxf.benchmarks.robodojo.views import import_cameras, resolve_packaged_textures

        cameras = import_cameras(world, usd)
        packaged_textures = resolve_packaged_textures(world, args.output / "texture-packages")
    options = world.simulate_option
    options.timestep = reference["dt"]
    world.simulate_option = options
    model = msd.build(world)
    gripper = None
    if effort_fingers:
        from mxf.benchmarks.robodojo.gripper import SupportGripper
        gripper = SupportGripper(model, reference, support_side)
    if surfaces is not None:
        from mxf.benchmarks.robodojo.surface_materials import compiled, verify
        surfaces = compiled(model, surfaces)
        verify(source_surfaces, surfaces)
    belt = None
    if belt_binding:
        from mxf.benchmarks.robodojo.conveyor import MovingSurface
        belt = MovingSurface(model, belt_binding)
    data = mx.SceneData(model)
    position, velocity = data.dof_pos.copy(), data.dof_vel.copy()
    for spec in reference["robots"].values():
        for name, pos, vel in zip(spec["joint_names"], spec["joint_position"], spec["joint_velocity"], strict=True):
            joint = model.get_joint(robot_joint_path(spec, name))
            position[joint.dof_pos_index], velocity[joint.dof_vel_index] = pos, vel
    bases = {joint.name: joint for joint in model.floating_bases}
    for label, spec in reference["objects"].items():
        name = spec["prim_path"]
        for spec_joint in spec.get("articulation_joints", {}).values():
            joint = model.get_joint(spec_joint["path"])
            position[joint.dof_pos_index], velocity[joint.dof_vel_index] = spec_joint["position"], spec_joint["velocity"]
        if name not in bases and spec.get("category") in ("Geometry", "Articulation"):
            continue
        if name not in bases:
            raise ValueError(f"RoboDojo object {label} has no imported floating base: {name}")
        quaternion = np.asarray(spec["quaternion_wxyz"])
        position[bases[name].dof_pos_indices] = np.r_[spec["position"], quaternion[[1, 2, 3, 0]]]
    data.reset(model, position, velocity, forward_kinematic=True)
    if hulls is not None:
        from mxf.benchmarks.robodojo.collisions import solver_shapes
        hulls["solver_shapes"] = solver_shapes(model, data, args.reference, hulls)
    rigid_reset = {}
    for label, spec in reference["objects"].items():
        native = spec.get("rigid_state")
        if native is None:
            continue
        name = spec["prim_path"]
        base, link = bases[name], model.get_link(name)
        omega = np.asarray(native["angular_velocity"])
        com_offset = link.get_rotation_mat(data) @ np.reshape(native["com"], 3)
        base.set_global_angular_velocity(data, omega)
        base.set_global_linear_velocity(data, native["com_linear_velocity"] - np.cross(omega, com_offset))
    model.forward_kinematic(data)
    from mxf.benchmarks.robodojo.conformance import articulation_readback, drive_readback, welded_inertial
    welded = {}
    for label, spec in reference["objects"].items():
        if "rigid_state" in spec:
            name = spec["prim_path"]
            base, link = bases[name], model.get_link(name)
            omega = base.get_global_angular_velocity(data)
            welded[label] = welded_inertial(link, data)
            rigid_reset[label] = {"pose_xyzw": link.get_pose(data), "angular_velocity": omega,
                                  "com_linear_velocity": base.get_global_linear_velocity(data) +
                                      np.cross(omega, link.get_rotation_mat(data) @ np.reshape(spec["rigid_state"]["com"], 3)),
                                  "root_mass": link.mass, "root_com": link.center_of_mass,
                                  "root_inertia": link.get_inertia_override(data)}
    for spec in reference["robots"].values():
        for joint, value in zip(spec["joint_names"], spec.get("joint_target", spec["joint_position"]), strict=True):
            path = robot_joint_path(spec, joint)
            if path not in effort_fingers:
                model.get_actuator(path + "_actuator").set_ctrl(data, float(value))
    for key in ("dof_pos", "dof_vel"):
        if not np.isfinite(getattr(data, key)).all():
            raise FloatingPointError(f"Nonfinite imported RoboDojo {key}")
    fixed = fixed_object_frames(usd, model, data, reference["objects"])
    initial = data.dof_pos.copy()
    result = {
        "task": reference["task"], "seed": reference["seed"], "layout": reference["layout"],
        "backend": "motrixsim", "layout_sha256": reference["layout_sha256"], "dt": reference["dt"],
        "native_usd_sha256": reference["usd_sha256"],
        "native_state_sha256": hashlib.sha256((args.reference / "native.json").read_bytes()).hexdigest(),
        "motrixsim": importlib.metadata.version("motrixsim"),
        "usd2msd": importlib.metadata.version("usd2msd"),
        "uniform_texture_vectors_repaired": repaired_texture_vectors,
        "gltf_materials": gltf,
        **({"object_contact_surfaces": surfaces} if surfaces is not None else {}),
        **({"gpu_particle_probe": deformable} if deformable is not None else {}),
        "equivalent_world_anchors": world_anchors,
        **({"native_collision_hulls": hulls} if hulls is not None else {}),
        "joint_names": list(model.joint_names), "actuator_names": list(model.actuator_names),
        "floating_names": [joint.name for joint in model.floating_bases], "rigid_reset": rigid_reset,
        "articulated_objects": articulation_readback(model, data, reference),
        "welded_inertials": welded, "robot_drives": {side: drive_readback(model, data, spec, gripper if side == support_side else None)
            for side, spec in reference["robots"].items()},
        **({"support_gripper_min_substeps": gripper.minimum} if gripper is not None else {}),
        "robot_drive_binding": "physx_runtime.v1" if authored_drives else "usd_defaults",
        "authored_robot_drives": authored_drives,
        "fixed_object_frames": fixed,
        "sdf_collision_shapes": recooked_shapes, "convex_table_surfaces": convex_support,
        "table_decomposition_sources": table_sources,
    }
    if reference.get("particle_states"):
        from mxf.benchmarks.robodojo.particles import state_interfaces
        result["particle_state_interfaces"] = state_interfaces(world, model, data, mx.query)
        result["runtime_dof_counts"] = {"position": data.dof_pos.size, "velocity": data.dof_vel.size}
    if belt is not None:
        from mxf.benchmarks.robodojo.conveyor import readback, target_probe
        result["moving_surface"] = belt_binding
        result["conveyor_trace_sha256"] = target_probe(model, data, reference, args.output, belt)
        transport = readback(args.reference, args.output, reference, result)
        if args.policy_port is not None and not transport["paired_transport_matched"]:
            raise ValueError(f"Native and target free conveyor transport differ: {transport['objects']}")
    preview_actions = False
    if args.preview:
        from mxf.benchmarks.robodojo.views import preview
        result.update(mode="preview", steps=0, cameras=preview(model, data, cameras, args.output),
                      packaged_textures=packaged_textures)
        preview_actions = (not specialized
                           and (support_schedule_ready or (not reference.get("interactive_action_hooks")
                           and all(not s.startswith("support_arm") for s in reference["robots"]))))
        if not preview_actions:
            result["control_probe"] = {"status": "blocked", "reason": "requires_live_specialized_scene_or_support_arm"}
        if reference["task"] == "play_Xylophone" and impact_sensors:
            from mxf.benchmarks.robodojo.contacts import drop_on_first_key
            for name, height in (("impact_drop_low", .065), ("impact_drop", .22)):
                result[name] = drop_on_first_key(args, model, data, reference, fixed, impact_sensors,
                                                 height=height, stem=name.replace("_", "-"))
    if args.policy_port is not None or args.expert or preview_actions or args.replay is not None:
        from mxf.benchmarks.robodojo.stack import BowlStack

        with write_array(args.output / "steps.json") as append:
            controller = BowlStack(model, data, reference, fixed_objects={k: v["pose_wxyz"] for k, v in fixed.items()}, rim_depth=args.rim_depth,
                                   grasp_tilt=args.grasp_tilt, grasp=args.grasp, record_step=append, impact_sensors=impact_sensors,
                                   placement_sensors=placement_sensors, gripper_drive=gripper)
            controller.surface = belt
            if support_schedule_ready:
                controller.support = SupportTrajectory(controller, reference, args.reference)
                if controller.support.queried:
                    result["first_support_command_tick"] = 1
            if args.replay is not None:
                result.update(replay_target(controller, reference, args.reference, args.replay))
            elif args.policy_port is not None:
                from mxf.benchmarks.robodojo.policy import evaluate
                result.update(evaluate(args, controller, reference, cameras), packaged_textures=packaged_textures)
            elif preview_actions:
                from mxf.benchmarks.robodojo.policy import control_probe
                result.update(control_probe=control_probe(args, controller, reference), steps=controller.step_count)
            else:
                if reference["task"] != "stack_bowls":
                    raise ValueError("The contact-driven controller uses the stack_bowls asset")
                end = controller.run()
                write_json(args.output / "stages.json", controller.stages)
                result.update(mode="physical_feedback", steps=controller.step_count, end_reason=end,
                              bowl_metrics=controller.measures(), trajectory_complete=end == "trajectory_complete",
                              rim_depth_m=args.rim_depth, grasp_tilt_rad=args.grasp_tilt, grasp=args.grasp)
            if controller.native_speed_limits:
                result["joint_velocity_limits"] = controller.velocity_readback()
            if controller.impact:
                result["impact_monitor"] = {"ticks": controller.impact.ticks, "contact_ticks": controller.impact.contact_ticks,
                                            "peak_normal_force_n": controller.impact.max_force,
                                            "pairs": [list(p) for p in impact_sensors]}
    elif not args.preview:
        with write_array(args.output / "steps.json") as append:
            for step in range(args.steps + 1):
                poses = {}
                for label, obj in reference["objects"].items():
                    if obj.get("category") == "Geometry":
                        frame = fixed[label]["pose_wxyz"]
                        poses[label] = np.r_[frame[:3], frame[[4, 5, 6, 3]]]
                    else:
                        poses[label] = model.get_link(obj["prim_path"]).get_pose(data)
                append({"step": step, "dof_pos": data.dof_pos, "dof_vel": data.dof_vel, "objects": poses})
                if step < args.steps:
                    if belt is not None:
                        belt.before_step(data)
                    if gripper is None:
                        model.step(data)
                    else:
                        gripper.step(model, data)
        result.update(mode="rigid_layout_import_probe", steps=args.steps)
    result["max_joint_displacement"] = np.abs(data.dof_pos - initial).max()
    write_json(args.output / "result.json", result)
    if getattr(args, "board_reply", False):
        from mxf.benchmarks.robodojo.acceptance import board_reply_readback

        write_json(args.output / "board-reply.json", board_reply_readback(args.reference, args.output, reference))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("isaac", "motrix"))
    parser.add_argument("--task", default="stack_bowls")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layout", type=int, default=0)
    parser.add_argument("--layout-file", type=Path, help="Candidate path from the frozen numeric layout inventory")
    parser.add_argument("--steps", type=int, default=100)
    mode = parser.add_mutually_exclusive_group()
    parser.add_argument("--board-reply", action="store_true", help="Exercise the physical opponent reply in a board preview")
    mode.add_argument("--expert", action="store_true", help="Attempt a physical stack_bowls feedback trajectory")
    parser.add_argument("--verify-reward", action="store_true", help="Apply paired score fixtures in the native scene")
    mode.add_argument("--preview", action="store_true", help="Render the three cameras in the frozen reference")
    mode.add_argument("--policy-port", type=int, help="Connect to the local frozen RoboDojo Pi_05 policy server")
    parser.add_argument("--policy-sha256", help="Verified checkpoint receipt SHA-256")
    parser.add_argument("--policy-max-actions", type=int, help="Run a reduced engineering policy action budget")
    parser.add_argument("--rim-depth", type=float, default=0.009)
    parser.add_argument("--grasp-tilt", type=float, default=0.30)
    parser.add_argument("--grasp", choices=("top", "side", "tangent"), default="top")
    parser.add_argument("--sdf", action="store_true", help="Use the source bowl surface with MotrixSim SDF contacts")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--official-videos", action="store_true", help="Write a policy video for each Verified camera")
    mode.add_argument("--replay", type=Path, help="Replay recorded joint targets at their original physics cadence")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.board_reply and (args.backend != "motrix" or not args.preview or args.task != "play_tic_tac_toe"):
        parser.error("--board-reply requires the MotrixSim preview of play_tic_tac_toe")
    from mxf.runtime.memory import ensure_budget
    physics_only = args.backend == "motrix" and args.policy_port is None and not args.preview and not args.expert
    ensure_budget("scene" if physics_only else "episode")
    args.project_root = args.project_root.resolve()
    sys.path.insert(0, str(args.project_root))
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    args.source = (args.source or args.project_root / "upstream/robodojo").resolve(strict=True)
    if args.replay is not None:
        args.replay = args.replay.resolve(strict=True)
    if args.backend == "motrix":
        if args.reference is None:
            parser.error("motrix requires --reference")
        if args.policy_port is not None and (
            not 1 <= args.policy_port <= 65535 or re.fullmatch("[a-f0-9]{64}", args.policy_sha256 or "") is None
            or (args.policy_max_actions is not None and args.policy_max_actions <= 0)
        ):
            parser.error("The local policy probe requires a port, verified checkpoint hash and positive budget")
        motrix(args)
    else:
        if args.sdf or args.preview or args.expert or args.policy_port is not None:
            parser.error("Preview, SDF and physical feedback use the MotrixSim layout")
        native(args)

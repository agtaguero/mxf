"""Run RoboTwin's Aloha expert, policy or replay with live rigid-body physics."""

from mxf.paths import ROOT
from .scene import RigidScene, xyzw
from .episode import Episode, pose_array
from .recording import CAMERAS, FrameRecording

import argparse
from collections import deque
from contextlib import contextmanager, ExitStack, nullcontext
import hashlib
import inspect
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np

from mxf.records import file_sha256, write_array, write_json


CONTACT_POINT_ACTORS = {
    "click_alarmclock": "046_alarm-clock",
    "click_bell": "050_bell",
    "handover_mic": "018_microphone",
    "press_stapler": "048_stapler",
}


def candidate_error(error):
    """A missing asset, device or exhausted worker cannot evaluate another seed."""
    if isinstance(error, (ImportError, OSError, MemoryError)):
        return False
    message = str(error).lower()
    return not any(text in message for text in (
        "out of memory", "no cuda", "cuda driver", "device lost", "no such device", "vk_error", "cuda error",
    ))


def sampler_state(args):
    return {"sampler_python_rng": random.getstate()} if getattr(args, "native_session", False) else {}


def restore_python_rng(state):
    version, internal, gaussian = state
    random.setstate((version, tuple(internal), gaussian))


@contextmanager
def capture_task_bodies(env):
    """Identify the task's own collision bodies before upstream adds random clutter."""
    from sapien import physx
    from unittest.mock import patch

    bodies = {}
    original = env.load_actors

    def load(*args, **kwargs):
        before = {e.per_scene_id for e in env.scene.entities}
        value = original(*args, **kwargs)
        for entity in env.scene.entities:
            if entity.per_scene_id in before:
                continue
            body = entity.find_component_by_type(physx.PhysxRigidBaseComponent)
            if body is not None and body.collision_shapes:
                bodies[str(entity.per_scene_id)] = entity
        return value

    with patch.object(env, "load_actors", load):
        yield bodies


def get_camera_specs(env):
    import sapien

    native = env.cameras
    head = native.static_camera_list[native.static_camera_name.index("head_camera")]
    result = {}
    # Read the reset extrinsics without drawing the next policy frame's random lighting.
    native.update_wrist_camera(env.robot.left_camera.get_pose(), env.robot.right_camera.get_pose())
    env.scene.update_render()
    for name, camera in zip(CAMERAS, (head, native.left_camera, native.right_camera), strict=True):
        mount = None if name == "head_camera" else getattr(env.robot, name)
        frame = camera.get_model_matrix()
        world_pose = pose_array(sapien.Pose(frame))
        if mount is not None:
            frame = np.linalg.solve(mount.entity.pose.to_transformation_matrix(), frame)
        result[name] = {
            "mount": mount.name if mount is not None else None,
            "pose_wxyz": pose_array(sapien.Pose(frame)),
            "initial_world_pose_wxyz": world_pose,
            "size": [camera.width, camera.height],
            "fovy": np.rad2deg(camera.fovy).item(),
            "near": camera.near,
            "far": camera.far,
            "intrinsic_cv": camera.get_intrinsic_matrix(),
        }
    return result


def preview_controls(episode):
    """Apply short simultaneous commands after capturing the untouched reset views."""
    robot = episode.env.robot
    before = episode.robot.get_qpos().copy()
    targets = {}
    for side, joints, delta in (("left", robot.left_arm_joints, .04), ("right", robot.right_arm_joints, -.04)):
        angles = np.asarray([joint.drive_target.item() for joint in joints])
        angles[0] += delta
        robot.set_arm_joints(angles, np.zeros_like(angles), side)
        robot.set_gripper(.65, side)
        targets[side] = {j.name: float(q) for j, q in zip(joints, angles, strict=True)}
    pos, vel = episode.commands()
    measured = []
    for _ in range(16):
        if episode.engine is None:
            episode.native.step()
        else:
            episode.engine.step(pos, vel)
        measured.append(episode.robot.get_qpos().copy())
    if not np.isfinite(measured).all():
        raise FloatingPointError("Nonfinite dual-arm response")
    names = [j.name for j in episode.active]
    return {"ticks": len(measured), "targets": targets, "drive_position": pos, "drive_velocity": vel,
            "initial": before, "final": measured[-1], "joint_order": names,
            "first_joint_motion": {side: float(measured[-1][names.index(next(iter(command)))] -
                                                before[names.index(next(iter(command)))]) for side, command in targets.items()}}


def object_pose_setter(episode, actor):
    engine = episode.engine
    if engine is None:
        return actor.set_pose
    name, = [n for n, (entity, _) in engine.dynamic.items() if entity == actor]
    base, = [b for b in engine.model.floating_bases if b.name == name]

    def position(pose):
        qpos = engine.data.dof_pos.copy()
        qpos[base.dof_pos_indices] = np.r_[pose.p, xyzw(pose.q)]
        engine.data.reset(engine.model, qpos, engine.data.dof_vel.copy(), forward_kinematic=True)
        engine.sync_task_state()

    return position


def handover_rule_probe(episode):
    from sapien import Pose
    from mxf.records import file_sha256

    env = episode.env
    actor = env.box.actor
    initial, grip = actor.pose, env.robot.get_right_gripper_val()
    position = object_pose_setter(episode, actor)

    def point():
        return env.box.get_functional_point(0, "pose").p

    target = env.target_box.get_functional_point(1, "pose").p
    rows = []
    try:
        position(Pose([0, 0, 1], [1, 0, 0, 0]))
        offset = point() - [0, 0, 1]
        for case, delta, fraction in (("outside_xy", [.0302, 0, 0], 1.), ("inside_xy", [.0298, 0, 0], 1.),
                ("outside_z", [0, 0, .0102], 1.), ("inside_z", [0, 0, .0098], 1.),
                ("grip_threshold", [0, 0, 0], .8), ("released", [0, 0, 0], .801),
                ("removed_after_success", [0, -.08, 0], 1.)):
            position(Pose(target - offset + delta, [1, 0, 0, 0]))
            env.robot.set_gripper(fraction, "right")
            rows.append({"case": case, "delta": point() - target, "right_gripper": env.robot.get_right_gripper_val(),
                         "success": bool(env.check_success())})
    finally:
        position(initial)
        env.robot.set_gripper(grip, "right")
    return {"source_sha256": file_sha256(Path(inspect.getfile(type(env)))), "checks": rows}


def placement_rule_probe(episode, task):
    from sapien import Pose
    from transforms3d.euler import euler2quat, quat2euler
    from mxf.records import file_sha256

    env = episode.env
    if task == "stack_blocks_two":
        prop = env.block2
        anchor = env.block1.get_pose().p + [0., 0., .05]
        cases = [("outside_xy", [.0252, 0, 0]), ("inside_xy", [.0248, 0, 0]),
                 ("outside_z", [0, 0, .0122]), ("inside_z", [0, 0, .0118])]
        def pose(values):
            return Pose(anchor + values, [1., 0., 0., 0.])
        def measured():
            return prop.get_pose().p - anchor
        accepted = [0., 0., 0.]
    else:
        prop = env.can
        anchor = env.pot.get_pose().p
        sign = -1 if env.arm_tag == "left" else 1
        cases = [("wrong_side", [-.05, 0, 0, 90, 0]), ("outside_x", [.2002, 0, 0, 90, 0]),
                 ("outside_y", [.05, .0352, 0, 90, 0]), ("tilted", [.05, 0, 0, 74.9, 0]),
                 ("pitched", [.05, 0, 0, 90, 15.1]), ("raised", [.05, 0, .0012, 90, 0]),
                 ("inside", [.1998, .0348, .0008, 75.1, 14.9])]
        def pose(values):
            x, y, z, roll, pitch = values
            return Pose([anchor[0] + sign * x, anchor[1] + y, env.orig_z + z],
                        euler2quat(np.deg2rad(roll), np.deg2rad(pitch), 0.))
        def measured():
            p = prop.get_pose()
            return [sign * (p.p[0] - anchor[0]), p.p[1] - anchor[1], p.p[2] - env.orig_z,
                    *np.rad2deg(quat2euler(p.q))[:2]]
        accepted = [.05, 0, 0, 90, 0]
    original = prop.actor.pose
    reset_grips = [env.robot.get_left_gripper_val(), env.robot.get_right_gripper_val()]
    position = object_pose_setter(episode, prop.actor)
    rows = []
    commands = [(case, values, [1., 1.]) for case, values in cases]
    commands.extend((case, accepted, grips) for case, grips in (
        ("left_closed", [.8, 1.]), ("right_closed", [1., .8]), ("both_released", [.801, .801])))
    commands.append(("moved_after_success", cases[0][1], [1., 1.]))
    try:
        for case, values, grips in commands:
            position(pose(values))
            for side, opening in zip(("left", "right"), grips, strict=True):
                env.robot.set_gripper(opening, side)
            rows.append({"case": case, "measured": measured(),
                         "grippers": [env.robot.get_left_gripper_val(), env.robot.get_right_gripper_val()],
                         "success": bool(env.check_success())})
    finally:
        position(original)
        for side, opening in zip(("left", "right"), reset_grips, strict=True):
            env.robot.set_gripper(opening, side)
    return {"source_sha256": file_sha256(Path(inspect.getfile(type(env)))), "checks": rows}


def policy_rollout(episode, args):
    from mxf.benchmarks.robotwin import io
    from mxf.benchmarks.robotwin.policy import JsonPolicyProcess, binding_identity

    expert, rows = episode.paired_rows(args.policy_reference, args.task, args.seed, args.configuration)
    if (not all(expert[k] is True for k in ("success", "plan_success", "check_success"))
            or expert["mode"] != "upstream_expert" or expert["physics_backend"] != "sapien"
            or expert.get("ordinal") != args.ordered_slot):
        raise ValueError("A successful native expert case must supply the paired policy instruction")
    for _ in rows:
        pass  # Validate the complete reference stream before launching the policy.
    instruction = expert["instruction"]
    env = episode.env
    env.set_instruction(instruction=instruction)
    if episode.rgb_renderer == "motrixsim":
        env.get_obs = episode.motrix_observation
    binding = json.loads(args.binding.read_text())
    identity = binding_identity(binding)
    retry = getattr(args, "pre_action_retry", None)
    if retry is not None:
        marker, replay = retry
        if ((marker["task"], marker["configuration"], marker["ordinal"], marker["seed"], marker["policy_identity"])
                != (args.task, args.configuration, args.ordered_slot, args.seed, identity)
                or marker["upstream_stage"] != "before_first_action"):
            raise ValueError("Pre-action checkpoint differs from the native RoboTwin policy case")
        if replay:
            # Setup has run on the live task instance. No policy action completed
            # in this earlier attempt. Carry its recorded draws to the retry seed.
            restore_python_rng(marker["sampler_python_rng"])
            write_json(args.output / "candidate-rejected.json", marker)
            raise RuntimeError(marker["reason"])
    command = [
        str(ROOT / binding["python"]), "-B", "-m", "mxf.benchmarks.robotwin.policy",
        "worker", "--binding", str(args.binding),
    ]
    # A cold start reads and verifies the complete 12.4 GB checkpoint before
    # acknowledging hello. Keep the transport's shorter deadline for actions.
    with JsonPolicyProcess(command, identity, startup_timeout=900,
                           stderr_path=args.output / "policy.log", bind_parent=True) as policy:
        if args.prior_policy_state:
            policy.restore_state(json.loads(args.prior_policy_state.read_bytes()))
        before = policy.export_state() if args.ordered_slot is not None else None
        if retry is not None and before != marker["policy_stream"]["before"]:
            raise ValueError("RoboTwin retry did not restore the pre-failure policy RNG")
        policy.prepare_case(task_name=args.task, seed=args.seed, instruction=instruction, action_type="joint")
        policy.reset()
        initial_forwards = policy.forward_count
        if before is not None and policy.export_state() != before:
            raise ValueError("Upstream prepare/reset unexpectedly changed the policy RNG")
        actions = deque()
        completed = observations = 0
        failure = None
        with (args.output / "policy-steps.jsonl").open("x") as trace:
            while env.take_action_cnt < env.step_lim and not env.eval_success:
                forward = error = None
                try:
                    # The released Pi_05 update_obs replaces its one-frame window.
                    # get_obs also advances upstream randomized lighting on every action.
                    observation = io.observation(env.get_obs(), instruction)
                    observations += 1
                    if not actions:
                        actions.extend(policy.predict_chunk(observation))
                        forward = {"type": "forward", "action_counter": env.take_action_cnt,
                                   "observation": io.summary(observation), "forward": policy.last_forward}
                    target = io.action(actions.popleft())
                    env.take_action(target, action_type="qpos")
                except Exception as exc:
                    if before is None:
                        raise
                    error = exc
                if forward is not None:
                    trace.write(json.dumps(forward, allow_nan=False) + "\n")
                if error is not None:
                    failure = f"{type(error).__name__}: {error}"
                    trace.write(json.dumps({"type": "rollout_error", "completed_actions": completed, "error": failure}) + "\n")
                    if completed == 0:
                        if args.engine == "sapien":
                            write_json(args.output / "candidate-rejected.json", {
                                "task": args.task, "configuration": args.configuration, "seed": args.seed,
                                "ordinal": args.ordered_slot, "upstream_stage": "before_first_action",
                                "reason": failure, "policy_identity": identity,
                                **sampler_state(args),
                                **({"python_rng_at_reset": args.python_rng_at_reset}
                                   if getattr(args, "python_rng_at_reset", None) is not None else {}),
                                "policy_stream": {"before": before, "after": policy.export_state()},
                                "policy_forwards": policy.forward_count - initial_forwards,
                            })
                        raise error
                    break
                completed += 1
                trace.write(json.dumps({
                    "type": "action", "action_counter": env.take_action_cnt, "target": target.tolist(),
                    "physics_step": episode.step_index, "success": bool(env.eval_success),
                }, allow_nan=False) + "\n")
        return {
            "policy_identity": identity, "policy_forwards": policy.forward_count - initial_forwards,
            "policy_action_count": completed, "policy_observations": observations, "policy_horizon": env.step_lim,
            "instruction": instruction, "expert_sha256": file_sha256(args.policy_reference / "result.json"),
            "end_reason": "rollout_error" if failure else ("success" if env.eval_success else "horizon"),
            **({"rollout_error": failure} if failure else {}),
            **({"policy_stream": {"before": before, "after": policy.export_state()}} if before is not None else {}),
        }


def run(args, *, native_env=None):
    with ExitStack() as files:
        run_episode(args, files, native_env=native_env)


def run_episode(args, files, *, native_env=None):
    from . import native as robotwin

    registered = {task["native_id"]: task for task in robotwin.catalog("robotwin")["tasks"]}
    task = registered.get(args.task)
    if task is None or args.configuration not in task["task_configs"]:
        raise ValueError(f"No registered {args.configuration} configuration for {args.task}")
    identity = robotwin.source_identity(args.source)
    reason = robotwin.asset_reason(args.source, task, args.configuration)
    if reason:
        raise RuntimeError(reason)
    if native_env is None:
        robotwin._activate(args.source)
    robotwin.bind_planner_paths(files, args.source)
    # The expert's configured save_freq also schedules render updates and random light draws.
    config, _ = robotwin._configuration(args.source, {
        "task": args.task, "robotwin_task_config": args.configuration, "robot_id": "aloha-agilex",
    })
    args.native_session = native_env is not None
    if args.ordered_slot is None:
        random.seed(args.seed)
    env = native_env if native_env is not None else robotwin._native_class(args.source, args.task)()
    cwd = Path.cwd()
    engine = None
    episode = None
    os.chdir(args.source)
    try:
        from envs.utils.create_actor import UnStableError

        if args.setup_rng_from:
            source_reset = json.loads((args.setup_rng_from / "result.json").read_bytes())
            if ((source_reset["task"], source_reset["configuration"], source_reset["ordinal"], source_reset["seed"]) !=
                    (args.task, args.configuration, args.ordered_slot, args.seed) or source_reset["physics_backend"] != "sapien"):
                raise ValueError("RoboTwin reset RNG belongs to a different native policy case")
            restore_python_rng(source_reset["python_rng_at_reset"])
        retry = getattr(args, "pre_action_retry", None)
        if retry is not None and "python_rng_at_reset" in retry[0]:
            restore_python_rng(retry[0]["python_rng_at_reset"])
        reset_rng = random.getstate() if args.native_session and args.binding else None
        args.python_rng_at_reset = reset_rng
        try:
            expert = not args.preview and args.binding is None and args.replay is None
            with (capture_task_bodies(env) if expert else nullcontext(None)) as task_bodies:
                env.setup_demo(seed=args.seed, now_ep_num=args.ordered_slot or 0, is_test=True, **config)
        except Exception as error:
            if args.ordered_slot is not None:
                if args.engine == "sapien" and candidate_error(error):
                    write_json(args.output / "candidate-rejected.json", {"task": args.task, "seed": args.seed,
                               "configuration": args.configuration, "upstream_stage": "setup_demo", "ordinal": args.ordered_slot,
                               "source_revision": identity["revision"], "reason": f"{type(error).__name__}: {error}",
                               **sampler_state(args)})
                raise
            if not isinstance(error, UnStableError):
                raise
            if args.engine == "sapien" and args.binding is None and args.replay is None:
                write_json(args.output / "candidate-rejected.json", {
                    "task": args.task, "seed": args.seed, "configuration": args.configuration, "reason": str(error)})
            raise
        cameras = get_camera_specs(env)
        if args.engine == "motrixsim":
            cache = args.output / "meshes"
            cache.mkdir()
            engine = RigidScene(
                env, Path(config["left_robot_file"]), cache, cameras, contact_actor=CONTACT_POINT_ACTORS.get(args.task),
            )
            env.check_actors_contact = engine.actors_touching
            env.get_gripper_actor_contact_position = engine.finger_contact_positions
        capture_each = args.capture_every or (1 if args.preview else None)
        frames = None
        if capture_each:
            import h5py

            temp = Path(files.enter_context(tempfile.TemporaryDirectory(dir=args.output)))
            archive = files.enter_context(h5py.File(temp / "episode.h5", "x"))
            frames = FrameRecording(archive, env.robot, float(env.scene.get_timestep()), cameras)
        save_row = files.enter_context(write_array(args.output / "steps.json"))
        episode = Episode(env, engine, args.rgb_renderer, save_row, frames, task_bodies)
        episode.capture_each = capture_each
        if args.rgb_renderer == "motrixsim" and (episode.capture_each or args.binding) and not env.crazy_random_light:
            engine.start_renderer()
        env.scene = episode
        episode.record(*episode.commands())
        planning_error = None
        policy_result = {}
        if args.preview:
            info = env.info
        elif args.binding is not None:
            policy_result = policy_rollout(episode, args)
            info = env.info
        elif args.replay is not None:
            info = episode.replay(args.replay, args.task, args.seed, args.configuration)
        else:
            try:
                info = env.play_once()
            except Exception as error:
                if args.ordered_slot is not None and args.engine == "sapien":
                    if candidate_error(error):
                        write_json(args.output / "candidate-rejected.json", {"task": args.task, "seed": args.seed,
                                   "configuration": args.configuration, "upstream_stage": "play_once", "ordinal": args.ordered_slot,
                                   "source_revision": identity["revision"], "reason": f"{type(error).__name__}: {error}",
                                   **sampler_state(args)})
                    raise
                if not isinstance(error, AssertionError):
                    raise
                if str(error) != "target_pose cannot be None for move action.":
                    raise
                planning_error = str(error)
                info = env.info
        planned = bool(env.plan_success and planning_error is None)
        if args.binding is not None:
            score = policy_result["end_reason"] == "success"
        elif args.native_session and not planned:
            score = False  # The upstream expert gate short-circuits after a failed plan.
        else:
            score = bool(env.check_success())
        success = score if args.binding is not None else bool(planned and score)
        if frames and frames.last_step != episode.step_index:
            episode.capture()
        episode.flush_row()
        write_json(args.output / "cameras.json", cameras)
        write_json(args.output / "paths.json", {"left": env.left_joint_path, "right": env.right_joint_path})
        instruction = args.task
        instruction_source = "preview" if args.preview else "unqualified"
        if args.binding is not None:
            instruction = policy_result["instruction"]
            instruction_source = "paired_expert"
        elif args.replay is not None:
            reference = json.loads((args.replay / "result.json").read_text())
            instruction = reference["instruction"]
            instruction_source = "paired_expert"
        elif success and args.ordered_slot is not None and not args.preview:
            from scripts.eval_policy_xpolicylab import build_instruction

            split = config["eval_instruction"]
            instruction = build_instruction(config, info, split, 100, args.seed)
            instruction_source = f"upstream_{split}"
        elif not args.preview and (success or args.ordered_slot is None):
            from description.utils.generate_episode_instructions import generate_episode_descriptions

            split = config["eval_instruction"]
            descriptions = generate_episode_descriptions(args.task, [info.get("info", {})], 100, seed=args.seed)
            if not descriptions or not descriptions[0].get(split):
                raise ValueError(f"No upstream {split} instruction for {args.task} seed {args.seed}")
            instruction = random.Random(f"{args.seed}:select").choice(descriptions[0][split])
            instruction_source = f"upstream_{split}"
        mode = "upstream_expert"
        if args.preview:
            mode = "preview"
        elif args.binding is not None:
            mode = "independent_policy"
        elif args.replay is not None:
            mode = "fixed_joint_target_replay"
        if args.preview:
            from PIL import Image

            for name in cameras:
                Image.fromarray(frames.data[f"observation/{name}/rgb"][0]).save(args.output / f"{name}.png")
        elif frames:
            frames.publish(args.output, policy_result.get("instruction", instruction), mode, capture_each)
        record = {
            "task": args.task, "configuration": args.configuration, "seed": args.seed,
            **({"ordinal": args.ordered_slot} if args.ordered_slot is not None else {}),
            "mode": mode,
            "physics_backend": args.engine, "physics_version": importlib.metadata.version(args.engine),
            "rgb_renderer": args.rgb_renderer,
            "steps": episode.step_index, "physics_dt": float(episode.native.get_timestep()),
            "plan_success": planned, "check_success": score, "success": success,
            **({"check_success_evaluated": planned} if args.native_session and args.binding is None else {}),
            "planning_error": planning_error,
            "first_success_at": episode.first_success_at,
            "end_reason": "success" if success else ("planning_failed" if not planned else "check_failed"),
            "render_frames": frames.count if frames else 0, "source_revision": identity["revision"],
            "asset_receipt_sha256": hashlib.sha256((args.source / "assets/runtime-assets.json").read_bytes()).hexdigest(),
            "joint_order": [joint.name for joint in episode.active], "instruction": instruction,
            **({"expert_contact_bodies": episode.expert_contacts} if episode.expert_contacts is not None else {}),
            "instruction_source": instruction_source,
            "scene_randomization": {
                **env.info["texture_info"], "clutter": env.info["cluttered_table_info"],
                "table_height_bias_m": env.table_z_bias, "per_frame_lighting": bool(env.crazy_random_light),
            },
            **policy_result,
        }
        if args.preview:
            record.update(success=None, end_reason="preview")
            if engine is not None:
                from mxf.benchmarks.robotwin.conformance import scene_properties
                record["same_state_scene"] = scene_properties(engine)
                reset_cameras = {}
                for cam in engine.model.cameras:
                    if cam.name in cameras:
                        spec = cameras[cam.name]
                        pose = cam.get_pose(engine.data)
                        xyz = spec["initial_world_pose_wxyz"]
                        reset_cameras[cam.name] = {
                            "position_m": float(np.linalg.norm(pose[:3] - xyz[:3])),
                            "rotation_dot": abs(float(pose[3:] @ xyzw(xyz[3:]))),
                            "fovy_deg": abs(float(cam.fovy) - spec["fovy"]),
                        }
                record["reset_cameras"] = reset_cameras
            record["short_control_probe"] = preview_controls(episode)
            if args.task == "handover_block":
                record["same_state_rule"] = handover_rule_probe(episode)
            if args.task in ("stack_blocks_two", "move_can_pot"):
                record["same_state_rule"] = placement_rule_probe(episode, args.task)
            from mxf.benchmarks.robotwin.placement_fixtures import HEIGHT_TASKS, HINGES, PLACEMENTS, PRESSES, verify_height, verify_hinge, verify_placement, verify_press
            if args.task in HEIGHT_TASKS:
                record["same_state_rule"] = verify_height(episode, args.task)
            if args.task in PLACEMENTS:
                record["same_state_rule"] = verify_placement(episode, args.task)
            if args.task in PRESSES:
                record["same_state_rule"] = verify_press(episode, args.task)
            if args.task in HINGES:
                record["same_state_rule"] = verify_hinge(episode, args.task)
        if engine is not None:
            record["reset_free_bodies"] = engine.reset_free_bodies
            record["contact_materials"] = engine.surface_readback
            record["small_collision_hulls"] = engine.collision_covers
            texture_paths = sorted({path for path, _ in engine.texture_sources})
            record["render_asset_mapping"] = {
                "base_color_textures": {
                    str(path.relative_to(args.source) if path.is_relative_to(args.source) else path.name):
                        hashlib.sha256(path.read_bytes()).hexdigest() for path in texture_paths
                },
                "missing_uv": sorted(str(p.relative_to(args.source) if p.is_relative_to(args.source) else p.name)
                                     for p in engine.texture_without_uv),
                "light_count": len(engine.lights),
            }
            record["contact_position_sensors"] = len(engine.point_sensors)
        files.close()
        write_json(args.output / "result.json", {**record, **sampler_state(args),
                   **({"python_rng_at_reset": reset_rng} if reset_rng is not None else {})})
        if args.native_session:
            print(json.dumps({k: record[k] for k in ("task", "configuration", "seed", "mode", "success", "end_reason")}), flush=True)
        else:
            print((args.output / "result.json").read_text(), end="", flush=True)
    finally:
        try:
            if engine is not None:
                engine.close()
        finally:
            os.chdir(cwd)
            if native_env is not None and episode is not None:
                env.check_success = episode.original_success
                env.scene = episode.native
            if hasattr(env, "scene"):
                clear = True
                if native_env is not None:
                    marker = args.output / "candidate-rejected.json"
                    if marker.is_file():
                        clear = json.loads(marker.read_bytes())["upstream_stage"] == "before_first_action"
                    else:
                        clear = args.binding is not None and (args.ordered_slot + 2) % config["clear_cache_freq"] == 0
                env.close_env(clear_cache=clear)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("sapien", "motrixsim"))
    parser.add_argument("--task", required=True)
    parser.add_argument("--configuration", choices=("clean", "randomized"), default="clean")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--binding", type=Path)
    mode.add_argument("--preview", action="store_true")
    parser.add_argument("--policy-reference", type=Path)
    parser.add_argument("--ordered-slot", type=int, help="Original zero-based admitted episode index")
    parser.add_argument("--prior-policy-state", type=Path, help="Previous admitted slot's released policy RNG and forward counter")
    parser.add_argument("--setup-rng-from", type=Path, help="Reuse the native policy setup's Python RNG")
    parser.add_argument("--rgb-renderer", choices=("sapien", "motrixsim"),
                        help="Compare SAPIEN views from the live MotrixSim poses")
    parser.add_argument("--capture-every", type=int, default=0, help="Capture every N physics steps")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32 or args.capture_every < 0:
        parser.error("Expected a uint32 seed and nonnegative capture interval")
    if (args.ordered_slot is not None and args.ordered_slot < 0 or args.prior_policy_state and
            (args.ordered_slot is None or args.binding is None)):
        parser.error("Restoring policy state requires an ordered slot with a policy binding")
    args.rgb_renderer = args.rgb_renderer or args.engine
    if args.engine == "sapien" and args.rgb_renderer != "sapien":
        parser.error("SAPIEN physics uses its native camera runtime")
    args.source = (args.source or args.project_root / "upstream/robotwin").resolve(strict=True)
    for name in ("replay", "binding", "policy_reference", "prior_policy_state", "setup_rng_from"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.resolve(strict=True))
    if (args.binding is None) != (args.policy_reference is None):
        parser.error("--binding and --policy-reference must be supplied together")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return args


if __name__ == "__main__":
    from mxf.runtime.memory import ensure_budget
    ensure_budget("episode")
    run(parse_args())

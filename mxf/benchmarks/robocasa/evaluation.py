"""Run paired PandaOmron kitchen episodes using the frozen RoboCasa pi0.5."""

from mxf.paths import ROOT, relative_metadata

import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image


from mxf.records import write_json
from mxf.benchmarks.robocasa.reset import native_protocol, native_reset, reset_digest, verify_protocol
from mxf.benchmarks.robocasa.tasks import COFFEE_TASKS, DRAWER_TASKS, TASKS, export_task, native_metrics


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_inertials(folder, model):
    import mujoco

    compiled = getattr(model, "_model", model)
    bodies = []
    for index in range(1, compiled.nbody):
        name = mujoco.mj_id2name(compiled, mujoco.mjtObj.mjOBJ_BODY, index)
        bodies.append({"name": name, "parent": int(compiled.body_parentid[index]),
                       "values": {"pos": compiled.body_ipos[index], "quat": compiled.body_iquat[index],
                                  "diaginertia": compiled.body_inertia[index], "mass": [compiled.body_mass[index]]}})
    write_json(folder / "inertials.json", {"schema": "native_all_bodies.v2", "bodies": bodies})


def write_reset_dynamics(folder, model, config, reference):
    import mujoco

    compiled = getattr(model, "_model", model)
    scratch = mujoco.MjData(compiled)
    for name, state in config["joints"].items():
        scratch.joint(name).qpos = state["qpos"]
        scratch.joint(name).qvel = state["qvel"]
    mujoco.mj_forward(compiled, scratch)
    actuator_names = [n for part in ("base", "torso", "right") for n in config["actuators"][part]]
    ids = [int(compiled.actuator(name).trnid[0]) for name in actuator_names]
    columns = compiled.jnt_dofadr[ids]
    mass = np.empty((compiled.nv, compiled.nv))
    mujoco.mj_fullM(compiled, mass, scratch.qM)
    linear, angular = (np.zeros((3, compiled.nv)) for _ in range(2))
    mujoco.mj_jacSite(compiled, scratch, linear, angular, compiled.site(config["eef_site"]).id)
    np.savez(
        folder / "reset-dynamics.npz",
        native_reset=json.dumps(reference, allow_nan=False),
        joint_names=[compiled.joint(i).name for i in ids],
        mass=mass[np.ix_(columns, columns)],
        bias=scratch.qfrc_bias[columns],
        jacobian=np.vstack((angular[:, columns], linear[:, columns])),
    )


def export_scene(env, observation, folder, seed, split="pretrain", task="OpenDrawer"):
    model = env.sim.model
    robot = env.robots[0]
    controllers = robot.composite_controller.part_controllers
    arm, torso = (controllers[k] for k in ("right", "torso"))
    grip = robot.gripper["right"]
    from mxf.runtime.mjcf import bundle_xml
    xml = bundle_xml(model.get_xml(), folder)
    (folder / "scene.xml").write_text(xml)
    write_inertials(folder, model)
    parts = {}
    for part, indexes in robot._ref_actuators_indexes_dict.items():
        parts[part] = [model.actuator_id2name(int(i)) for i in indexes]
    reference = {**native_reset(env), **native_protocol(env, task, observation["annotation.human.task_description"]),
                 "xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
                 "initial_state_sha256": digest(np.asarray(env.sim.get_state().flatten(), dtype="<f8"))}
    config = {
        "task": task,
        "split": split,
        "seed": seed,
        "control_hz": env.control_freq,
        "physics_dt": model.opt.timestep,
        "camera_clip_m": [model.stat.extent * model.vis.map.znear, model.stat.extent * model.vis.map.zfar],
        **reference,
        "reset_state_sha256": reset_digest(reference),
        "negative_springs": {
            model.joint_id2name(i): {"stiffness": float(k), "reference": float(model.qpos_spring[model.jnt_qposadr[i]])}
            for i, k in enumerate(model.jnt_stiffness) if k < 0
        },
        "ep_meta": relative_metadata(env.get_ep_meta()),
        "actuators": parts,
        "arm_joints": robot.robot_model.arm_joints,
        "gripper_joints": grip.joints,
        "gripper_speed": grip.speed,
        "eef_site": model.site_id2name(robot.eef_site_id["right"]),
        "eef_body": robot.robot_model.eef_name["right"],
        "base_site": robot.robot_model.base.correct_naming("center"),
        "arm_base_site": f"{arm.naming_prefix}{arm.part_name}_center",
        "base_controller": robot.part_controller_config["base"]["type"],
        "arm_scale": [arm.output_min, arm.output_max],
        "arm_kp": arm.kp,
        "arm_kd": arm.kd,
        "torso_scale": [torso.output_min, torso.output_max],
        "torso_kp": torso.kp,
        "torso_kd": torso.kd,
        "torso_compensation": torso.use_torque_compensation,
        **(export_task(env, task) if task in TASKS else {}),
    }
    write_reset_dynamics(folder, model, config, reference)
    write_json(folder / "scene.json", config)
    return config


class NativeDrawer:
    def __init__(self, folder, seed, *, split="pretrain", task="OpenDrawer", capture_rng=False, global_state=None):
        from mxf.benchmarks.robocasa.sampling import make_kitchen, record_counter_regions

        with record_counter_regions(folder / "constructor-regions.json") if capture_rng else nullcontext():
            self.gym = make_kitchen(task, split, seed, global_state=global_state, native_sampling=capture_rng)
        try:
            self.reset(folder, seed, split, task, capture_rng=capture_rng)
        except BaseException:
            self.close()
            raise

    def reset(self, folder, seed, split, task, *, capture_rng=False):
        from .sampling import record_counter_regions, reset_rng
        if capture_rng:
            write_json(folder / "reset-rng.json", reset_rng(self.gym))
        with record_counter_regions(folder / "reset-regions.json") if capture_rng else nullcontext():
            self.initial, _ = self.gym.reset()
        self.env = self.gym.unwrapped.env
        self.config = export_scene(self.env, self.initial, folder, seed, split, task)
        self.reset_state_sha256 = self.config["reset_state_sha256"]

    def opening(self):
        return float(self.env.drawer.get_door_state(self.env)["door"])

    def measurements(self):
        return native_metrics(self.env, self.config) if self.config["task"] in TASKS else {}

    def joint_state(self):
        from mxf.benchmarks.libero.native import snapshot

        return snapshot(self.env)

    def score_saved_state(self, saved):
        import mujoco

        for field in ("seed", "task", "split", "xml_sha256", "initial_state_sha256"):
            if saved[field] != self.config[field]:
                raise ValueError(f"Saved state differs from the native case in {field}")
        if saved.get("reset_state_sha256", self.reset_state_sha256) != self.reset_state_sha256:
            raise ValueError("Saved state differs from the native kitchen reset")
        if "instruction" in saved or "horizon" in saved:
            verify_protocol(saved, self.config)
        sim = self.env.sim
        for name, joint in saved["joints"].items():
            data_joint = sim.data._data.joint(name)
            data_joint.qpos[:] = joint["qpos"]
            data_joint.qvel[:] = joint["qvel"]
        # Rebuild contact pairs and sites on the saved state without advancing time.
        mujoco.mj_forward(sim.model._model, sim.data._data)
        if saved["task"] in COFFEE_TASKS:
            self.env.coffee_machine._turned_on = saved["measurements"]["coffee_on"]
        return bool(self.env._check_success()), self.measurements()

    def step(self, action):
        from robocasa.utils.env_utils import convert_action

        obs, _, done, truncated, info = self.gym.step(convert_action(action))
        return obs, bool(info["success"]), bool(done or truncated)

    def close(self):
        self.gym.close()


def save_views(folder, tag, obs):
    from mxf.benchmarks.robocasa.io import CAMERAS

    frame = np.concatenate([obs[name] for name in CAMERAS], axis=1)
    Image.fromarray(frame).save(folder / f"{tag}.jpg", quality=92)
    return frame


def coffee_instruction(metrics, stage):
    distance = metrics["gripper_object_distance_m"]
    if metrics["mug_at_dispenser"] and distance > 0.15:
        stage = 2
    elif stage == 0 and -0.08 < metrics["mug_height_over_dispenser_m"] < 0.16 and distance > 0.15:
        stage = 1
    prompts = (
        "Pick the mug from the cabinet and place it on the counter.",
        "Pick up the mug and place it under the coffee machine dispenser.",
        "Press the start button of the coffee machine.",
    )
    return stage, prompts[stage]


def open_policy(binding_path, log):
    from mxf.benchmarks.robocasa.policy import binding_identity
    from mxf.benchmarks.robocasa.process import JsonPolicyProcess

    binding = json.loads(binding_path.read_text())
    worker = [
        str(ROOT / binding["python"]),
        "-B",
        "-m",
        "mxf.benchmarks.robocasa.policy",
        "worker",
        "--binding",
        str(binding_path.resolve()),
    ]
    return JsonPolicyProcess(worker, binding_identity(binding), timeout=360, startup_timeout=360,
                             stderr_path=log, bind_parent=True)


def rollout(env, args, output, *, shared_policy=None):
    from mxf.benchmarks.robocasa import io
    import imageio.v2 as imageio
    from mxf.benchmarks.robocasa.drawer_feedback import configure_handle_probe, geometry
    obs = env.initial
    initial = io.observation(obs)
    if initial["instruction"] != env.config["instruction"]:
        raise ValueError("Policy observation differs from the native kitchen instruction")
    write_json(output / "initial.json", io.summary(initial))
    if hasattr(env, "reset_checks"):
        write_json(output / "reset-checks.json", env.reset_checks)
    save_views(output, "initial", obs)
    started = time.monotonic()
    initial_measurements = env.measurements()
    is_drawer = env.config["task"] in DRAWER_TASKS
    initial_opening = initial_measurements.get("drawer_fraction")
    minimum = peak = initial_opening
    horizon = env.config["horizon"]
    if is_drawer:
        configure_handle_probe(env, args.engine, args.work)
    policy = shared_policy if shared_policy is not None else open_policy(args.binding, output / "policy.log")
    stage = 0
    instruction = initial["instruction"]
    stage_transitions = []
    measurements = initial_measurements
    try:
        if args.prior_policy_state:
            policy.restore_state(json.loads(args.prior_policy_state.read_bytes()))
        policy.reset()
        before_policy = policy.export_state() if args.score_fd is not None or shared_policy is not None else None
        initial_forwards = policy.forward_count
        with (
            (output / "steps.jsonl").open("x") as log,
            imageio.get_writer(
                output / "episode.mp4", fps=env.config["control_hz"], codec="libx264", macro_block_size=1
            ) as video,
        ):
            for step in range(horizon):
                if step % 5 == 0:
                    policy_observation = io.observation(obs)
                    if args.staged_prompts:
                        stage, instruction = coffee_instruction(measurements, stage)
                        policy_observation["instruction"] = instruction
                        if not stage_transitions or stage_transitions[-1]["stage"] != stage:
                            stage_transitions.append({"step": step + 1, "stage": stage, "instruction": instruction})
                    chunk = policy.predict_chunk(policy_observation)
                action = chunk[step % 5]
                before = io.observation(obs)
                obs, success, done = env.step(action)
                after = io.observation(obs)
                measurements = env.measurements()
                if is_drawer:
                    opening = measurements["drawer_fraction"]
                    peak = max(peak, opening)
                    minimum = min(minimum, opening)
                    handle, _, eef, _, _, _, contact = geometry(env, args.engine)
                    measurements.update(
                        finger_handle_contacts=contact,
                        eef_to_handle_m=float(np.linalg.norm(handle - eef)),
                    )
                video.append_data(np.concatenate([obs[name] for name in io.CAMERAS], axis=1))
                row = {
                    "step": step + 1,
                    "state_before": before["state"].tolist(),
                    "state_after": after["state"].tolist(),
                    "action": action.tolist(),
                    "success": success,
                    "done": done,
                    **measurements,
                }
                if step % 5 == 0:
                    row["forward"] = policy.last_forward
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                # The upstream eval_env sets done = info["success"] after gym.step.
                if success:
                    break
        save_views(output, "final", obs)
        result = {
            "backend": args.engine,
            "backend_version": importlib.metadata.version(args.engine),
            "rgb_renderer": "mujoco" if args.engine == "mujoco" else args.rgb_renderer,
            "task": env.config["task"],
            "split": env.config["split"],
            "seed": env.config["seed"],
            "initial_state_sha256": env.config["initial_state_sha256"],
            "reset_state_sha256": env.reset_state_sha256,
            "xml_sha256": env.config["xml_sha256"],
            "policy_identity": policy.identity_sha256,
            "steps": step + 1,
            "instruction": initial["instruction"],
            "horizon": horizon,
            "forwards": policy.forward_count - initial_forwards,
            "success": success,
            "first_success_at": step + 1 if success else None,
            "initial_measurements": initial_measurements,
            "final_measurements": measurements,
            "end_reason": "success" if success else "horizon",
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        if before_policy is not None:
            result["policy_stream"] = {"before": before_policy, "after": policy.export_state()}
        if is_drawer:
            result.update(
                initial_drawer_fraction=initial_opening, min_drawer_fraction=minimum,
                max_drawer_fraction=peak, final_drawer_fraction=opening,
            )
        if args.engine == "motrixsim":
            result["ambient_light_scale"] = env.ambient_scale
            result["material_readback"] = env.materials
            if env.source_score is not None:
                result["scorer"] = "RoboCasa.Kitchen._post_action+Gym._check_success"
                result["scored_actions"] = env.source_score.steps
            result["camera_clip_m"] = env.config.get("camera_clip_m")
            result["near_view_fade_disabled"] = args.rgb_renderer == "motrixsim" and result["camera_clip_m"] is None
        result["horizon_source"] = env.config.get("horizon_source", "official_dataset_registry")
        if args.staged_prompts:
            result.update(mode="policy_with_staged_prompts", stage_transitions=stage_transitions)
        write_json(output / "final-state.json", {
            **{field: result[field] for field in
               ("task", "split", "seed", "xml_sha256", "initial_state_sha256", "reset_state_sha256",
                "instruction", "horizon", "success")},
            "joints": env.joint_state(),
            "measurements": measurements,
        })
        write_json(output / "result.json", result)
        print(json.dumps(result), flush=True)
    finally:
        if shared_policy is None:
            policy.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("mujoco", "motrixsim"))
    parser.add_argument("--work", type=Path, required=True, help="Shared reference scene directory")
    parser.add_argument("--output", type=Path, required=True, help="New backend run directory")
    parser.add_argument("--binding", type=Path)
    parser.add_argument("--staged-prompts", action="store_true", help="Select PrepareCoffee prompts using measured checkpoints")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--score-fd", type=int, help="Inherited connection to the Gym instance owning this reset")
    parser.add_argument("--prior-policy-state", type=Path, help="Verified RNG state from the preceding stream slot")
    parser.add_argument("--task", default="OpenDrawer")
    parser.add_argument("--split", choices=("pretrain", "target"), default="pretrain")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="Save the seeded initial scene and RGB without policy")
    mode.add_argument("--score-state", type=Path, help="Evaluate the upstream predicate on a saved state")
    parser.add_argument(
        "--ambient-scale", type=float, default=1.0, help="MotrixSim ambient light multiplier"
    )
    parser.add_argument("--rgb-renderer", choices=("motrixsim", "mujoco"), default="motrixsim",
                        help="Use mujoco for a rendering-only comparison with live MotrixSim state")
    args = parser.parse_args()
    from mxf.runtime.memory import ensure_budget
    ensure_budget("episode")
    if args.prior_policy_state is not None and args.score_fd is None:
        parser.error("Restoring a policy state requires a sequential evaluation")
    if args.score_fd is not None and (args.engine != "motrixsim" or args.binding is None or args.preview or args.score_state):
        parser.error("A sequential evaluation requires a MotrixSim policy rollout")
    if not args.preview and args.score_state is None and args.binding is None:
        parser.error("A policy rollout requires --binding")
    if args.staged_prompts and (args.task != "PrepareCoffee" or args.preview or args.score_state):
        parser.error("Staged prompts apply to the PrepareCoffee policy experiment")
    if args.score_state is not None and args.engine != "mujoco":
        parser.error("Saved-state scorer verification runs in the native RoboCasa environment")
    if args.ambient_scale != 1.0 and (args.engine == "mujoco" or args.rgb_renderer == "mujoco"):
        parser.error("The ambient scale applies only to the MotrixSim renderer")
    if args.engine == "motrixsim" and args.rgb_renderer == "mujoco" and args.task in COFFEE_TASKS:
        parser.error("The rendering comparison does not carry animated coffee streams")
    sys.path.insert(0, str(ROOT))
    if args.task not in TASKS:
        from mxf.resources import catalog

        if not any(entry["native_id"] == args.task for entry in catalog("robocasa")["tasks"]):
            parser.error(f"Unregistered RoboCasa task {args.task}")
    # The policy worker and optional renderer have different Python ABIs.
    os.environ["PYTHONPATH"] = str(ROOT)
    if args.engine == "mujoco":
        args.work.mkdir(parents=True, exist_ok=True)
        if any(args.work.iterdir()):
            parser.error("Use a new or empty scene directory for the native reference")
    elif args.work.exists() and not (args.work / "scene.json").is_file() and any(args.work.iterdir()):
        parser.error("Cannot sample a scene into a nonempty directory without a scene manifest")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.engine == "mujoco":
        env = NativeDrawer(args.work, args.seed, split=args.split, task=args.task)
    else:
        from mxf.benchmarks.robocasa.motrix import MotrixDrawer

        python = args.project_root.resolve() / ".runtime/envs/robocasa/bin/python"
        if not (args.work / "scene.json").is_file():
            subprocess.run([str(python), "-B", "-m", "mxf.benchmarks.robocasa.scoring", str(args.work.resolve()),
                            "--sample", args.task, "--split", args.split, "--seed", str(args.seed)], check=True)
        env = MotrixDrawer(args.work, cameras=args.rgb_renderer == "motrixsim", ambient_scale=args.ambient_scale,
                           native_python=python)
    try:
        if (args.task, args.seed, args.split) != (env.config["task"], env.config["seed"], env.config["split"]):
            raise ValueError("Reference scene task, seed or split differs from the request")
        if args.engine == "motrixsim" and not args.preview:
            from mxf.benchmarks.robocasa.scoring import KitchenScore, StreamKitchenScore
            env.source_score = (KitchenScore(env, args.work, python, args.output / "original-task.log")
                                if args.score_fd is None else StreamKitchenScore(env, args.score_fd))
        if args.engine == "motrixsim" and args.rgb_renderer == "mujoco":
            from mxf.benchmarks.robocasa.native_camera import MujocoCameraProcess

            python = args.project_root.resolve() / ".runtime/envs/robocasa/bin/python"
            env.mujoco_cameras = MujocoCameraProcess(env, args.work, python, args.output / "renderer.log")
            env.initial = env.observe()
        if args.preview:
            from mxf.benchmarks.robocasa import io

            save_views(args.output, "initial", env.initial)
            write_json(args.output / "initial.json", io.summary(io.observation(env.initial)))
            if hasattr(env, "reset_checks"):
                write_json(args.output / "reset-checks.json", env.reset_checks)
            write_json(args.output / "preview.json", {
                "task": env.config["task"],
                "split": args.split,
                "seed": args.seed,
                "physics_backend": args.engine,
                "instruction": env.initial["annotation.human.task_description"],
                "horizon": env.config["horizon"],
                "backend_version": importlib.metadata.version(args.engine),
                "rgb_renderer": args.rgb_renderer if args.engine == "motrixsim" else "mujoco",
                "xml_sha256": env.config["xml_sha256"],
                "initial_state_sha256": env.config["initial_state_sha256"],
                "reset_state_sha256": env.reset_state_sha256,
                "initial_measurements": env.measurements(),
                "task_scoring_available": args.task in TASKS,
            })
        elif args.score_state is not None:
            saved = json.loads(args.score_state.read_text())
            checked, metrics = env.score_saved_state(saved)
            write_json(args.output / "score-comparison.json", {
                "task": args.task, "seed": args.seed, "split": args.split,
                "saved_success": saved["success"], "native_success": checked,
                "matches": checked == saved["success"], "native_measurements": metrics,
            })
        else:
            rollout(env, args, args.output)
    finally:
        env.close()


if __name__ == "__main__":
    main()

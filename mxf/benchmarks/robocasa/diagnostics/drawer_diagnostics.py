"""Compare RoboCasa renderers and π0.5 commands at the same recorded joint states."""

from mxf.paths import ROOT

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from mxf.benchmarks.robocasa.drawer_feedback import configure_handle_probe, geometry
from mxf.records import write_json
from mxf.benchmarks.robocasa.evaluation import NativeDrawer


def episode_rows(episode):
    return [json.loads(line) for line in (episode / "steps.jsonl").read_text().splitlines()]


def project(camera_pos, camera_rot, fovy, points):
    # Both model cameras use OpenGL coordinates and the policy RGB is upright.
    local = (np.array(points) - camera_pos) @ camera_rot
    focal = 128 / np.tan(np.deg2rad(fovy) / 2)
    return 127.5 + focal * local[:, :2] * [1, -1] / -local[:, 2, None]


def save_observation(output, step, obs):
    from mxf.benchmarks.robocasa import io

    value = io.observation(obs)
    np.savez_compressed(output / f"{step:03}.npz", state=value["state"], **value["images"])
    return io.summary(value)


def describe(env, engine):
    handle, normal, eef, _, _, _, contacts = geometry(env, engine)
    return {
        "handle": handle,
        "eef": eef,
        "handle_to_eef_m": np.linalg.norm(handle - eef),
        "opening": env.opening(),
        "contacts": contacts,
    }, [handle, handle + 0.025 * normal, eef]


def native(args):
    from mxf.benchmarks.robocasa.io import CAMERAS
    from mxf.benchmarks.libero.native import snapshot

    result = json.loads((args.episode / "result.json").read_text())
    args.scene.mkdir(exist_ok=False)
    env = NativeDrawer(args.scene, result["seed"], split=result.get("split", "pretrain"))
    try:
        for name in ("xml_sha256", "initial_state_sha256"):
            if env.config[name] != result[name]:
                raise ValueError(f"Reconstructed native reset differs in {name}")
        configure_handle_probe(env, "mujoco", args.scene)
        model, data = env.env.sim.model, env.env.sim.data
        actions = episode_rows(args.episode)
        rows = []
        obs = env.initial
        if max(args.steps) >= len(actions):
            raise ValueError("Requested snapshot has no recorded policy command")
        for step in range(max(args.steps) + 1):
            if step in args.steps:
                forward = actions[step].get("forward")
                if forward is None:
                    raise ValueError(f"Step {step} does not start a policy chunk")
                body, points = describe(env, "mujoco")
                projections = {}
                for name in CAMERAS:
                    index = model.camera_name2id(name.removeprefix("video."))
                    projections[name] = project(
                        data.cam_xpos[index], data.cam_xmat[index].reshape(3, 3), model.cam_fovy[index], points
                    )
                rows.append(
                    {
                        "step": step,
                        "joints": snapshot(env.env),
                        "initial_ctrl": dict(zip(model.actuator_names, data.ctrl, strict=True)),
                        "body": body,
                        "projections": projections,
                        "observation": save_observation(args.output, step, obs),
                        "recorded_forward": forward,
                        "recorded_first_action": actions[step]["action"],
                    }
                )
                np.testing.assert_array_equal(rows[-1]["observation"]["state"], actions[step]["state_before"])
            if step < max(args.steps):
                obs, _, _ = env.step(np.asarray(actions[step]["action"]))
        write_json(args.output / "snapshots.json", rows)
    finally:
        env.close()


def motrix(args):
    from mxf.benchmarks.robocasa.io import CAMERAS
    from mxf.benchmarks.robocasa.motrix import MotrixDrawer, restore, rotation

    reference = json.loads((args.reference / "snapshots.json").read_text())
    env = MotrixDrawer(
        args.scene, cameras=False, ambient_scale=args.ambient_scale, calibrated=not args.legacy_render
    )
    try:
        configure_handle_probe(env, "motrixsim", args.scene)
        env.start_cameras()
        cameras = {cam.name: cam for cam in env.model.cameras.tolist()}
        rows = []
        for row in reference:
            step = row["step"]
            env.data = restore(env.model, row)
            obs = env.observe()
            summary = save_observation(args.output, step, obs)
            body, points = describe(env, "motrixsim")
            differences = {}
            with np.load(args.reference / f"{step:03}.npz") as other:
                for name in CAMERAS:
                    camera = cameras[name.removeprefix("video.")]
                    pose = camera.get_pose(env.data)
                    pixels = project(pose[:3], rotation(pose[3:]), camera.fovy, points)
                    delta = np.linalg.norm(pixels - row["projections"][name], axis=1)
                    differences[name] = {
                        "rgb_mae": np.abs(obs[name].astype(float) - other[name]).mean(),
                        "projection_error_px": delta,
                    }
            # The SDK reports contacts on advancement. Sample one separate physics
            # tick after saving the fixed-state observation and projection.
            env.model.step(env.data)
            body["contacts_after_physics_tick"] = describe(env, "motrixsim")[0]["contacts"]
            del body["contacts"]
            rows.append(
                {
                    "step": step,
                    "body": body,
                    "camera_differences": differences,
                    "state_max_abs_difference": np.max(
                        np.abs(np.asarray(summary["state"]) - row["observation"]["state"])
                    ),
                    "observation": summary,
                }
            )
        write_json(args.output / "comparison.json", rows)
    finally:
        env.close()


def policy(args):
    from mxf.benchmarks.robocasa import io
    from mxf.benchmarks.robocasa.policy import Pi05Backend, encode_observation

    reference = json.loads((args.reference / "snapshots.json").read_text())
    worker = Pi05Backend(json.loads(args.binding.read_text()))
    initial_policy_state = worker.export_state()
    results = []
    for row in reference:
        step = row["step"]
        forward = row["recorded_forward"]
        if forward["identity_sha256"] != worker.identity_sha256:
            raise ValueError("The diagnostic requires the original policy binding")
        filename = f"{step:03}.npz"
        with np.load(args.reference / filename) as source, np.load(args.motrix / filename) as target:
            full = ("all", io.CAMERAS, True)
            variants = [
                ("native", (), False),
                *[(name, (name,), False) for name in io.CAMERAS],
                ("state", (), True),
                full,
            ]
            inference = {}
            for label, cameras, use_motrix_state in variants:
                value = {
                    "profile": io.PROFILE,
                    "images": {n: (target if n in cameras else source)[n] for n in io.CAMERAS},
                    "state": (target if use_motrix_state else source)["state"],
                    "instruction": row["observation"]["instruction"],
                }
                # Diagnostics reuse the exact recorded key for every substitution.
                worker.forward_count = 0
                worker.restore_state(
                    {**initial_policy_state, "rng": forward["rng_before"], "forward_count": forward["index"] - 1}
                )
                inference[label] = worker.predict(encode_observation(value))
        original = inference["native"]
        if original["forward"]["observation_sha256"] != forward["observation_sha256"]:
            raise ValueError(f"Recorded native observation could not be reproduced at step {step}")
        same_input_difference = original["actions"][0] - np.asarray(row["recorded_first_action"])
        results.append(
            {
                "step": step,
                "recorded_native_first_action_l2": np.linalg.norm(same_input_difference),
                "recorded_native_first_action_max_abs": np.abs(same_input_difference).max(),
                "variants": {
                    label: {
                        "first_five_actions": inf["actions"][:5],
                        "first_action_l2": np.linalg.norm(inf["actions"][0] - original["actions"][0]),
                        "evidence": inf["forward"],
                    }
                    for label, inf in inference.items()
                },
            }
        )
    write_json(args.output / "policy-comparison.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("native", "motrix", "policy"))
    for name in ("episode", "scene", "reference", "motrix", "binding"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 5, 10, 160, 170, 180, 195, 210])
    parser.add_argument("--legacy-render", action="store_true")
    parser.add_argument("--ambient-scale", type=float, default=1.0)
    args = parser.parse_args()
    modes = {"native": (native, ("episode", "scene")), "motrix": (motrix, ("scene", "reference")),
             "policy": (policy, ("reference", "motrix", "binding"))}
    run, required = modes[args.mode]
    if any(getattr(args, key) is None for key in required):
        parser.error(f"{args.mode} requires " + ", ".join(f"--{key}" for key in required))
    if any(i < 0 for i in args.steps):
        parser.error("Snapshot steps must be nonnegative")
    sys.path.insert(0, str(args.project_root.resolve()))
    args.output.mkdir(parents=True, exist_ok=False)
    run(args)


if __name__ == "__main__":
    main()

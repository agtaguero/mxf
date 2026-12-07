"""Evaluate the RoboCasa NavigateKitchen goal with feedback from actual base poses."""

from mxf.paths import ROOT

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from mxf.records import write_json
from mxf.benchmarks.robocasa.evaluation import NativeDrawer, save_views


def run(env, output, waypoints, video):
    from mxf.benchmarks.robocasa.io import CAMERAS
    import imageio.v2 as imageio

    goal = env.config["navigation_goal"]
    points = [*map(np.asarray, waypoints), np.asarray(goal["position"][:2])]
    horizon = env.config["horizon"]
    target = 0
    obs = env.initial
    rows = []
    initial = env.measurements()
    if video:
        save_views(output, "initial", obs)
        writer = imageio.get_writer(output / "episode.mp4", fps=env.config["control_hz"],
                                    codec="libx264", macro_block_size=1)
    else:
        writer = None
    try:
        for step in range(horizon):
            xy = obs["state.base_position"][:2]
            _, _, qz, qw = obs["state.base_rotation"]
            yaw = 2 * np.arctan2(qz, qw)
            if target < len(points) - 1 and np.linalg.norm(points[target] - xy) < 0.08:
                target += 1
            dx, dy = points[target] - xy
            local = np.array([np.cos(yaw) * dx + np.sin(yaw) * dy,
                              -np.sin(yaw) * dx + np.cos(yaw) * dy])
            error = (goal["yaw"] - yaw + np.pi) % (2 * np.pi) - np.pi
            action = np.zeros(12)
            action[6] = -1.0
            action[7:9] = np.clip(local * 4.0, -1, 1)
            action[9] = np.clip(error * 2.0, -1, 1)
            action[11] = 1.0
            obs, passed, done = env.step(action)
            metrics = env.measurements()
            rows.append({
                "step": step + 1, "waypoint": target, "action": action,
                "base_position": obs["state.base_position"], "base_rotation": obs["state.base_rotation"],
                "success": passed, **metrics,
            })
            if writer is not None:
                writer.append_data(np.concatenate([obs[name] for name in CAMERAS], axis=1))
            if passed or done:
                break
    finally:
        if writer is not None:
            writer.close()
    return rows, {
        "task": env.config["task"], "seed": env.config["seed"], "split": env.config["split"],
        "mode": "physical_feedback", "steps": len(rows), "success": passed,
        "first_success_at": len(rows) if passed else None,
        "end_reason": "success" if passed else "horizon",
        "initial_measurements": initial, "final_measurements": metrics,
        "waypoints": points, "xml_sha256": env.config["xml_sha256"],
        "initial_state_sha256": env.config["initial_state_sha256"],
    }


def environment(args, task):
    reference = None
    if args.scene is not None:
        reference = json.loads((args.scene / "scene.json").read_text())
        if reference["task"] != task:
            raise ValueError(f"Feedback requires a {task} scene")
    if args.engine == "motrixsim":
        from mxf.benchmarks.robocasa.motrix import MotrixDrawer

        return MotrixDrawer(args.scene, cameras=args.video, ambient_scale=4.0)
    native = args.output / "scene"
    native.mkdir()
    seed = reference["seed"] if reference is not None else args.seed
    split = reference["split"] if reference is not None else args.split
    env = NativeDrawer(native, seed, split=split, task=task)
    if reference is not None:
        for key in ("xml_sha256", "initial_state_sha256"):
            if env.config[key] != reference[key]:
                env.close()
                raise ValueError(f"Feedback reference differs in {key}")
    return env


def case_arguments(parser):
    parser.add_argument("engine", choices=("mujoco", "motrixsim"))
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument("--scene", type=Path)
    reference.add_argument("--seed", type=int, help="Export a fresh native reset for a paired MotrixSim run")
    parser.add_argument("--split", choices=("pretrain", "target"), default="pretrain")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--video", action="store_true")


def prepare(parser, args):
    if args.engine == "motrixsim" and args.scene is None:
        parser.error("MotrixSim feedback needs a native --scene export")
    sys.path.insert(0, str(args.project_root.resolve()))
    args.output.mkdir(parents=True, exist_ok=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    case_arguments(parser)
    parser.add_argument("--waypoint", type=float, nargs=2, action="append", default=[])
    args = parser.parse_args()
    prepare(parser, args)
    env = environment(args, "NavigateKitchen")
    try:
        rows, result = run(env, args.output, args.waypoint, args.video)
        result["backend"] = args.engine
        write_json(args.output / "steps.json", rows)
        write_json(args.output / "result.json", result)
    finally:
        env.close()

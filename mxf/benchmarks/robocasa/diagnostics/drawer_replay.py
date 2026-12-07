"""Replay recorded native policy commands on the matched MotrixSim reset."""

from mxf.paths import ROOT

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from mxf.benchmarks.robocasa.motrix import MotrixDrawer
from mxf.records import write_json


def run(scene, native, output):
    from mxf.benchmarks.robocasa.io import STATE_FIELDS

    result = json.loads((native / "result.json").read_text())
    env = MotrixDrawer(scene, cameras=False)
    if (
        result["xml_sha256"] != env.config["xml_sha256"]
        or result["initial_state_sha256"] != env.config["initial_state_sha256"]
    ):
        raise ValueError("Replay requires the same native scene and reset")

    def state(obs):
        return np.concatenate([np.asarray(obs[name]) for name, _ in STATE_FIELDS])

    steps = [json.loads(line) for line in (native / "steps.jsonl").read_text().splitlines()]
    if len(steps) != result["steps"]:
        raise ValueError("Native episode is incomplete")
    rows = []
    first_success = None
    try:
        for index, step in enumerate(steps, start=1):
            obs, success, _ = env.step(step["action"])
            actual = state(obs)
            diff = actual - step["state_after"]
            if success and first_success is None:
                first_success = index
            rows.append(
                {
                    "step": index,
                    "state": actual,
                    "native_opening": step["drawer_fraction"],
                    "opening": env.opening(),
                    "relative_eef_error_m": np.linalg.norm(diff[:3]),
                    "base_error_m": np.linalg.norm(diff[7:10]),
                    "gripper_error_m": np.abs(diff[-2:]).max(),
                }
            )
    finally:
        env.close()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "steps.json", rows)
    write_json(
        output / "result.json",
        {
            "mode": "native_action_replay",
            "task": env.config["task"],
            "split": env.config["split"],
            "backend": "motrixsim",
            "seed": result["seed"],
            "steps": len(steps),
            "native_success": result["success"],
            "success": first_success is not None,
            "first_success_at": first_success,
            "native_final_opening": result["final_drawer_fraction"],
            "final_opening": rows[-1]["opening"],
            "maximum_opening": max(r["opening"] for r in rows),
            "first_step_eef_error_m": rows[0]["relative_eef_error_m"],
            "max_eef_error_m": max(r["relative_eef_error_m"] for r in rows),
            "max_gripper_error_m": max(r["gripper_error_m"] for r in rows),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "native", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project_root.resolve()))
    run(args.scene, args.native, args.output)

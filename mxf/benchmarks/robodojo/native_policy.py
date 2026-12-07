"""Run one frozen candidate with RoboDojo's own Isaac evaluation loop and scorer."""

import argparse
import json
import os
import sys
from pathlib import Path

from mxf.paths import ROOT
from mxf.resources import file_digest
from .verified_binding import binding


def evaluate(args):
    from .rigid import launch_isaac
    from mxf.runtime.memory import ensure_budget

    ensure_budget("episode")
    source = ROOT / "upstream/robodojo"
    case = binding(source, args.task, args.seed, args.layout)["candidate"]
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    sys.path[:0] = [str(source), str(source / "XPolicyLab")]
    os.chdir(source)
    app = launch_isaac(
        headless=True,
        enable_cameras=True,
        device=os.environ.get("MXF_ISAAC_DEVICE", "cpu"),
    ).app
    env = None
    try:
        from .rigid import native_config
        from omegaconf import OmegaConf
        from src.eval_client.eval_env import create_eval_env

        config, _ = native_config(source, args.task, args.seed, args.layout)
        config.eval_cfg.update(
            policy_name="Pi_05", config_name="arx_x5", eval_batch=False, eval_num=1
        )
        config.deploy_cfg = OmegaConf.create(
            {
                "policy_name": "Pi_05",
                "host": "127.0.0.1",
                "port": args.port,
                "protocol": "ws",
            }
        )
        from .planner import planner_paths

        with planner_paths(source):
            env = create_eval_env(config, app)
        official = args.output / "official"
        official.mkdir(exist_ok=True)
        env.save_dir = os.path.relpath(official, source)
        # The native scorer asks separately for its resume manifest and video directory.
        env.resume_manifest_path = lambda: str(official / f"_resume_{env.run_id}.json")
        selected = Path(env.seed_manager.seed_info[args.layout]["scene_layout"])
        if file_digest(selected) != case["sha256"]:
            raise ValueError("Isaac selected a different official layout")
        env.env_seeds = [args.layout]
        env.reset(seed=env.env_seeds)
        instruction = str(env.obs_manager.instruction[0])
        env.run_eval()
        details = list(env.eval_result["details"].values())
        if len(details) != 1 or details[0]["layout_id"] != args.layout:
            raise ValueError("The original scorer did not admit this layout")
        row = details[0]
        report = {
            "task": args.task,
            "seed": args.seed,
            "layout": args.layout,
            "layout_sha256": case["sha256"],
            "native_horizon": int(env.step_lim),
            "instruction": instruction,
            "policy_identity": args.identity,
            "success": bool(row["success"]),
            "episode_score": float(row["score"]),
            "scorer": "RoboDojo.RewardManager",
        }
        (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--layout", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--output", type=Path, required=True)
    evaluate(parser.parse_args())

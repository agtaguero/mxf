"""Run one frozen candidate with RoboDojo's own Isaac evaluation loop and scorer."""

import argparse
import os
import sys
from pathlib import Path

from mxf.paths import ROOT
from mxf.records import write_json
from mxf.resources import file_digest
from .verified_binding import binding


def run_layout(env, monitor, output, rejected, *, verified):
    from src.eval_client.physx_warning_monitor import PhysXBrokenError, PhysXFatalError
    from src.vlm_rubric.result_store import ResultStoreError
    from utils.cluttered_generator import UnStableError

    instruction = None
    if monitor is not None:
        monitor.reset()
    try:
        env.reset(seed=env.env_seeds)
        instruction = str(env.obs_manager.instruction[0])
        env.run_eval()
    except UnStableError as error:
        write_json(output / "candidate-rejected.json", {**rejected, "reason": str(error)})
        raise
    except PhysXBrokenError as error:
        if 0 in error.broken_envs:
            write_json(output / "candidate-rejected.json", {**rejected, "reason": str(error)})
        raise
    except (PhysXFatalError, ResultStoreError):
        raise
    except Exception as error:
        if not verified or (monitor is not None and monitor.is_fatal()):
            raise
        if monitor is not None and 0 in env.current_env_seed_map and 0 in monitor.get_broken_envs():
            write_json(output / "candidate-rejected.json", {**rejected, "reason": str(error)})
            raise
        if isinstance(error, (OSError, ImportError)) or any(
                cls.__module__.startswith("websockets") and cls.__name__ == "WebSocketException"
                for cls in type(error).__mro__):
            raise
        env.record_batch_failure(error)
        if 0 not in env.current_env_seed_map:
            write_json(output / "candidate-rejected.json", {**rejected, "reason": str(error)})
            raise
    return instruction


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
    import yaml
    from task.RoboDojo import task_registry
    from src.eval_client.physx_warning_monitor import get_monitor

    task_config = task_registry.task_config_path(str(source / "task/RoboDojo/config"), args.task)
    # The released evaluator monitors articulated layouts from before Kit starts.
    monitor = get_monitor() if yaml.safe_load(Path(task_config).read_text()).get("Articulation") else None
    if monitor is not None:
        monitor.start(enabled=True)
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
        batch = False
        if args.verified_protocol:
            deploy = yaml.safe_load((source / "XPolicyLab/policy/Pi_05/deploy.yml").read_text())
            batch = deploy["eval_batch"]
        config.eval_cfg.update(
            policy_name="Pi_05", config_name="arx_x5", eval_batch=batch, eval_num=1,
            physx_monitor_enabled=monitor is not None,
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
        rejected = {"task": args.task, "seed": args.seed, "layout": args.layout, "layout_sha256": case["sha256"]}
        env.env_seeds = [args.layout]
        with planner_paths(source):
            instruction = run_layout(env, monitor, args.output, rejected, verified=args.verified_protocol)
        details = list(env.eval_result["details"].values())
        if not details and (args.layout in env.unstable_seeds or 0 in env.unstable_envs):
            write_json(args.output / "candidate-rejected.json", {**rejected, "reason": "native stability callback"})
        if len(details) != 1 or details[0]["layout_id"] != args.layout:
            raise ValueError("The original scorer did not admit this layout")
        row = details[0]
        report = {
            "task": args.task,
            "seed": args.seed,
            "layout": args.layout,
            "layout_sha256": case["sha256"],
            "native_horizon": int(env.step_lim),
            "policy_actions": int(env.take_action_cnt[0]),
            "instruction": instruction,
            "policy_identity": args.identity,
            "success": bool(row["success"]),
            "episode_score": float(row["score"]),
            **({"error": row["error"]} if "error" in row else {}),
            "scorer": "RoboDojo.RewardManager",
        }
        write_json(args.output / "result.json", report)
    finally:
        if env is not None:
            env.close()
        if monitor is not None:
            monitor.shutdown()
        app.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--layout", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verified-protocol", action="store_true", help="Use the released policy deployment profile")
    evaluate(parser.parse_args())

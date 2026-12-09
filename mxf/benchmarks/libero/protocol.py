"""One ordered OpenPI policy stream per LIBERO suite and engine."""

from argparse import Namespace
from . import run
from .comparison import summarize_task
from mxf.runtime.policy_protocol import is_sha256
from mxf.runtime.runner import read


def task_summaries(group, result):
    tasks, episodes = group["tasks"], group["episodes"]
    metadata = result["tasks"]
    if [row["task"] for row in metadata] != tasks:
        raise ValueError("LIBERO task list differs from the evaluation plan")
    summaries = []
    for i, task in enumerate(tasks):
        cases = []
        for engine in ("native", "motrixsim"):
            rows = result[engine][i * episodes:(i + 1) * episodes]
            for index, row in enumerate(rows):
                if (type(row["task"]) is not int or type(row["state"]) is not int
                        or (row["task"], row["state"]) != (task, index)):
                    raise ValueError(f"Unexpected LIBERO {engine} task or initial state at slot {index}")
                if not all(is_sha256(row.get(k)) for k in ("initial_state_sha256", "fixtures_sha256",
                           "reset_state_sha256", "scene_sha256", "scene_assets_sha256")):
                    raise ValueError(f"Missing LIBERO case identity for task {task} state {index}")
            cases.append(dict(enumerate(rows)))
        summary = summarize_task(task, *cases, episodes, group["horizon"], metadata[i]["prompt"],
                                 openpi_protocol=True)
        if summary["valid_pairs"] != episodes:
            raise ValueError(f"Incomplete LIBERO episode for task {task}")
        summaries.append(summary)
    return summaries


def evaluate_group(group, work, args):
    options = Namespace(suite=group["suite"], task=group["tasks"], episodes=group["episodes"],
                        gpu=args.gpu, mode="policy", max_steps=None, openpi_protocol=True)
    comparison = run.execute(options, work)
    result = {"tasks": comparison["tasks"]}
    for engine in ("native", "motrixsim"):
        manifest = read(work / engine, "run.json")
        for key in ("suite", "tasks", "episodes", "environment_seed", "policy_seed"):
            if manifest[key] != group[key]:
                raise ValueError(f"Unexpected LIBERO {key}")
        if (manifest["mode"] != "closed_loop" or manifest["max_steps"] != group["horizon"]
                or manifest.get("openpi_protocol") is not True):
            raise ValueError("Expected the full suite horizon for both LIBERO policies")
        result[engine] = [
            {"task": task, "state": state, **read(work / engine / f"task-{task:02}" / f"state-{state:02}")}
            for task in group["tasks"] for state in range(group["episodes"])
        ]
        counts = read(work / engine, "policy-summary.json")
        if (counts["algorithm_resets"] != len(result[engine]) or counts["policy_seed"] != group["policy_seed"]
                or counts["model_forwards"] != sum(r["policy_forwards"] for r in result[engine])):
            raise ValueError("LIBERO episode records differ from the suite policy stream")
    return result

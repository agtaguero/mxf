"""One ordered OpenPI policy stream per LIBERO suite and engine."""

from argparse import Namespace
from . import run
from mxf.runtime.runner import read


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

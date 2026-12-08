"""Validate raw state identities against the installed LIBERO task catalog."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np

from mxf.benchmarks.libero.comparison import read
from mxf.benchmarks.libero.evaluation import write_json
from mxf.benchmarks.libero.native import native_config
from mxf.paths import ROOT
from mxf.resources import read_lock, source_matches, source_revision


def verify(run, source, partial, *, project_root=ROOT):
    source = source.resolve()
    if (source / ".git").exists():
        if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"]):
            raise ValueError("LIBERO source differs from its Git commit")
        commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    else:
        commit = source_revision("libero", root=project_root)
        key = "upstream/libero"
        if not source_matches(source, read_lock("source-files.json.gz", project_root)[key],
                              read_lock("git-assets.json.gz", project_root)[key]):
            raise ValueError(f"LIBERO source or assets differ from the locked revision {commit}")
    sys.path.insert(0, str(source))
    from libero.libero import benchmark

    specification = read(run / "run.json")
    if specification["engine"] != "mujoco" or specification["suite"] != "libero_spatial":
        raise ValueError("Expected a LIBERO Spatial reference run")
    catalog = benchmark.get_benchmark_dict()["libero_spatial"]()
    policy_path = run / "policy.json"
    instructions = read(policy_path)["instructions"] if policy_path.is_file() else {}
    count = 0
    entries = []
    for task_id in specification["tasks"]:
        task = catalog.get_task(task_id)
        if instructions and instructions[str(task_id)] != task.language:
            raise ValueError(f"Reference prompt differs from LIBERO for task {task_id}")
        states = catalog.get_task_init_states(task_id)
        if len(states) < specification["episodes"]:
            raise ValueError(f"LIBERO has fewer requested initial states for task {task_id}")
        verified = 0
        for index in range(specification["episodes"]):
            record = run / f"task-{task_id:02}" / f"state-{index:02}" / "initial-state.json"
            if partial and not record.is_file():
                continue
            state = np.asarray(states[index], dtype="<f8")
            digest = hashlib.sha256(state.tobytes()).hexdigest()
            initial = read(record)
            if digest != initial["initial_state_sha256"]:
                raise ValueError(f"{record}: hash differs from LIBERO state {index}")
            verified += 1
        count += verified
        entries.append({"native_task": task_id, "prompt": task.language, "verified_states": verified})
    return {"libero_commit": commit, "checked_states": count, "tasks": entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    with native_config(source, args.output.parent):
        result = verify(args.run, source, args.partial, project_root=args.project_root.resolve())
    write_json(args.output, result)
    print(f"Verified {result['checked_states']} source LIBERO initial states")


if __name__ == "__main__":
    main()

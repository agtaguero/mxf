"""Bind a workstation case to the official RoboDojo Verified release."""

from mxf.paths import ROOT

import argparse
import hashlib
import json
from pathlib import Path

from mxf.benchmarks.robodojo.verified import ASSETS, INVENTORY, LAYOUT, SOURCE, XPL
from mxf.resources import read_lock, source_revision
from mxf.runtime.install import planner_files


def bound_inventory(source, revision=SOURCE):
    if source_revision("robodojo", source) != revision:
        raise ValueError("Selected layout release differs from the installed source")
    rows = [{"path": "Assets/" + name, "size_bytes": size, "lfs_sha256": sha}
            for name, size, sha in read_lock("robodojo/assets.json.gz")]
    templates = [row["path"] for row in rows if row["path"].startswith("Assets/Robots/") and row["path"].endswith("_tmp.yml")]
    return source, rows, planner_files(source, templates, initialize=False)


def layout_queue(root, rows, task, seed):
    rows = sorted((r for r in rows if (m := LAYOUT.fullmatch(r["path"])) and m[1] == str(seed) and m[2] == task),
                  key=lambda r: int(Path(r["path"]).stem.rsplit("_", 1)[1]))
    directory = root / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(seed)
    actual = {p.relative_to(root).as_posix() for p in directory.glob(f"{task}_*.json")
              if (m := LAYOUT.fullmatch(p.relative_to(root).as_posix())) and m[2] == task}
    if actual != {r["path"] for r in rows}:
        raise ValueError("Local and official configuration queues differ")
    for r in rows:
        blob = (root / r["path"]).read_bytes()
        if len(blob) != r["size_bytes"] or hashlib.sha256(blob).hexdigest() != r["lfs_sha256"] or not json.loads(blob):
            raise ValueError(f"Invalid official layout {r['path']}")
    return [{"layout_id": ordinal, "filename_suffix": int(Path(row["path"]).stem.rsplit("_", 1)[1]),
             "relative_path": row["path"], "sha256": row["lfs_sha256"], "size_bytes": row["size_bytes"]}
            for ordinal, row in enumerate(rows)]


def resolve_layout(root, rows, planners, task, seed, ordinal, *, revision=SOURCE):
    queue = layout_queue(root, rows, task, seed)
    if not 0 <= ordinal < len(queue):
        raise ValueError("Layout ordinal is outside the official candidate queue")
    return {"source_revision": revision, "asset_revision": ASSETS, "xpolicylab_revision": XPL,
            "inventory_sha256": INVENTORY, "planner_configurations": planners, "queue_size": len(queue),
            "candidate": queue[ordinal]}


def binding(source, task, seed, ordinal, *, revision=SOURCE):
    return resolve_layout(*bound_inventory(source, revision), task, seed, ordinal, revision=revision)


def serve_with_rng_trace(runtime, args):
    from unittest.mock import patch
    import os
    runtime.setup_paths(args.project_root, args.source)
    os.environ.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_PLATFORMS="cuda")
    from openpi.policies.policy import Policy
    import jax
    import numpy as np
    original = Policy.infer
    index = 0
    seed_key = jax.random.key_data(jax.random.key(args.policy_seed)).tolist()
    with args.rng_trace.open("x", buffering=1) as stream:
        def observed(policy, *positional, **kwargs):
            nonlocal index
            before = jax.random.key_data(policy._rng).tolist()
            if index == 0 and before != seed_key:
                raise ValueError("The running policy was initialized with a different evaluation seed")
            result = original(policy, *positional, **kwargs)
            after = jax.random.key_data(policy._rng).tolist()
            if before == after:
                raise ValueError("The checkpoint did not advance its inference RNG")
            index += 1
            actions = np.asarray(result["actions"])
            if actions.shape != (50, 14) or not np.isfinite(actions).all():
                raise ValueError("Released policy did not return a finite 50 by 14 action chunk")
            print(json.dumps({"index": index, "seed": args.policy_seed, "before": before, "after": after,
                              "actions": list(actions.shape), "actions_sha256": hashlib.sha256(
                                  np.ascontiguousarray(actions, dtype="<f4").tobytes()).hexdigest()}), file=stream, flush=True)
            return result
        with patch.object(Policy, "infer", observed):
            runtime.serve(args, args.project_root, args.source)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("bind", "serve"))
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    p.add_argument("--layout", type=int, default=0)
    p.add_argument("--project-root", type=Path, default=ROOT)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--policy-seed", type=int, choices=(0, 1, 2))
    p.add_argument("--port", type=int)
    p.add_argument("--ready-fd", type=int, help="Inherited descriptor for the bound WebSocket port")
    p.add_argument("--rng-trace", type=Path)
    args = p.parse_args()
    if args.operation == "bind":
        print(json.dumps(binding(args.source, args.task, args.seed, args.layout)))
        return
    source_revision("robodojo", args.source)
    from mxf.benchmarks.robodojo import server as runtime
    if args.rng_trace:
        if args.policy_seed is None:
            p.error("A policy RNG trace requires the original evaluation seed")
        serve_with_rng_trace(runtime, args)
    else:
        runtime.serve(args, args.project_root, args.source)


if __name__ == "__main__":
    main()

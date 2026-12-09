"""Evaluate the Verified numeric layout queues with independent policy servers."""

from argparse import Namespace
import os
import subprocess
import sys

from mxf.paths import ROOT
from mxf.protocol import available_engines, group_file, rates, selected_engines
from mxf.records import write_json
from mxf.resources import digest, weight_files
from mxf.runtime.runner import paired, read
from .rng import read_keys
from .run import export_scene, native_policy, policy, target_policy
from .verified import CAMERAS
from .verified_binding import bound_inventory, layout_queue


CASE_FIELDS = ("task", "seed", "layout", "layout_sha256", "instruction", "native_horizon", "policy_identity", "scorer")


def run_candidate(engine, options, case, identity, port, output):
    stage = output
    try:
        if engine == "native":
            native_policy(options, identity, port, output, verified_protocol=True)
        else:
            stage = output.parent / "scene"
            export_scene(options, stage, case)
            scene, stage = stage, output
            target_policy(options, identity, port, scene, output, official_videos=True)
        if not (stage / "candidate-rejected.json").exists():
            return read(output), None
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Kit may exit without propagating the exception after closing its app.
        if not (stage / "candidate-rejected.json").is_file():
            raise
    marker = read(stage, "candidate-rejected.json")
    if (marker["task"], marker["seed"], marker["layout"], marker["layout_sha256"]) != (
            options.task, options.seed, options.layout, case["sha256"]):
        raise ValueError("Stability receipt differs from the selected candidate")
    return None, marker


def evaluate_queue(group, work, engine, identity, queue):
    rows, rejected = [], []
    trace = work / f"{engine}-rng.jsonl"
    options = Namespace(task=group["task"], seed=group["seed"], layout=0)
    offset = draw_count = 0
    # The released factory starts inference at key(0), including for checkpoints 1 and 2.
    with policy(options, work / f"{engine}-policy.log", policy_seed=0, rng_trace=trace) as port:
        for layout, case in enumerate(queue):
            options.layout = layout
            output = work / f"layout-{layout:03}" / engine
            row, marker = run_candidate(engine, options, case, identity, port, output)
            with trace.open("rb") as stream:
                stream.seek(offset)
                forwards = sum(1 for _ in stream)
                offset = stream.tell()
            policy_trace = {"prior_forwards": draw_count, "forwards": forwards}
            draw_count += forwards
            if marker is not None:
                rejected.append({**marker, **policy_trace})
                continue
            if (row["task"], row["seed"], row["layout"], row["layout_sha256"], row["policy_identity"], row["scorer"]) != (
                    options.task, options.seed, layout, case["sha256"], identity, "RoboDojo.RewardManager"):
                raise ValueError("Wrong layout, policy or scoring rule in RoboDojo result")
            actions = row["policy_actions" if engine == "native" else "policy_action_count"]
            failed = engine == "native" and "error" in row
            if failed and (not isinstance(row["error"], str) or not row["error"]
                           or row["success"] is not False or row["episode_score"] != 0):
                raise ValueError("Invalid upstream RoboDojo batch failure")
            minimum_actions = 0 if failed else 1
            if (type(actions) is not int or not minimum_actions <= actions <= row["native_horizon"]
                    or not (actions + 49) // 50 <= forwards <= (actions + 49 + int(failed)) // 50):
                raise ValueError("Incomplete RoboDojo rollout or wrong number of checkpoint forwards")
            if engine == "motrixsim" and (row["end_reason"] not in ("success", "task_failure", "horizon")
                    or (row["end_reason"] == "success") != row["success"]
                    or row["end_reason"] == "horizon" and actions != row["native_horizon"]
                    or row["rgb_renderer"] != "motrixsim" or row["mode"] != "independent_policy"):
                raise ValueError("Invalid MotrixSim termination or observations")
            rows.append({**{k: row[k] for k in CASE_FIELDS}, "actions": actions, **policy_trace,
                         "success": row["success"], "score": row["episode_score"],
                         **({"error": row["error"]} if failed else {})})
            if len(rows) == group["episodes"]:
                break
    if len(rows) != group["episodes"]:
        raise ValueError(f"{engine} admitted {len(rows)}/{group['episodes']} episodes before the layout queue ended")
    draws = read_keys(trace, 0)
    if len(draws) != draw_count:
        raise ValueError(f"Missing checkpoint forwards for {engine}")
    return rows, rejected


def evaluate_group(group, work, args):
    engines = available_engines(group, selected_engines(args))
    if not engines:
        return {}
    identity = digest(weight_files("robodojo", training_seed=group["seed"]))
    source, inventory, _ = bound_inventory(ROOT / "upstream/robodojo")
    queue = layout_queue(source, inventory, group["task"], group["seed"])
    if len(queue) != group["candidates"]:
        raise ValueError("Installed layout queue length differs from the registered task")
    result = {"rejected": {}}
    videos = work / "videos"
    for engine in engines:
        result[engine], result["rejected"][engine] = evaluate_queue(group, work, engine, identity, queue)
        write_json(work / f"{engine}.json", {"episodes": result[engine], "rejected": result["rejected"][engine]})
        collect_videos(work, videos / engine, engine, result[engine])
    if len(engines) == 2:
        target = {r["layout"]: r for r in result["motrixsim"]}
        result["paired_layouts"] = []
        for row in result["native"]:
            if row["layout"] in target:
                fields = CASE_FIELDS
                if "error" in row and row["instruction"] is None:
                    # A reset failure counts before the native policy receives a prompt.
                    fields = tuple(k for k in fields if k != "instruction")
                result["paired_layouts"].append(paired(row, target[row["layout"]], fields, scored=True))
    result["videos"] = f"videos-{work.name}"
    videos.rename(work.parent / result["videos"])
    return result


def collect_videos(work, dest, engine, episodes):
    dest.mkdir(parents=True)
    for slot, row in enumerate(episodes):
        output = work / f"layout-{row['layout']:03}" / engine
        tag = "success" if row["success"] else "fail"
        for camera in CAMERAS:
            source = (output / "official" / f"episode_0000000_{camera}_{tag}.mp4" if engine == "native"
                      else output / f"{camera}.mp4")
            if engine == "native" and "error" in row and not source.exists():
                continue  # Upstream record_batch_failure commits the score without videos.
            if source.stat().st_size == 0:
                raise ValueError(f"Empty RoboDojo camera video: {source}")
            os.link(source, dest / f"episode_{slot:07}_{camera}_{tag}.mp4")


def summarize(manifest, folder):
    # Use the pinned leaderboard implementation for its 25+25 merge, per-seed and dimension means.
    root = folder / "leaderboard"
    for group in manifest["groups"]:
        engines = manifest["engines"]
        result = read(folder / group["key"], group_file(group, engines))
        for engine in available_engines(group, engines):
            name = manifest["native_engine"] if engine == "native" else engine
            dest = root / group["task"] / f"pi05-{name}" / "arx_x5" / f"{group['seed']}_pi05" / "run"
            dest.mkdir(parents=True, exist_ok=True)
            videos = folder / group["key"] / result["videos"] / engine
            for i, row in enumerate(result[engine]):
                tag = "success" if row["success"] else "fail"
                for camera in CAMERAS:
                    video = videos / f"episode_{i:07}_{camera}_{tag}.mp4"
                    target = dest / video.name
                    if engine == "native" and "error" in row and not video.exists():
                        continue
                    if not target.exists():
                        os.link(video, target)
                    elif not video.samefile(target):
                        raise ValueError(f"Leaderboard video differs from the accepted episode: {target}")
            metrics = rates(result[engine])
            write_json(dest / "_result.json", {
                "eval_time": metrics["episodes"], "success_rate": metrics["success_rate"],
                "score": 100 * metrics["mean_score"],
                "details": {str(i): {"layout_id": r["layout"], "success": r["success"], "score": r["score"],
                                     **({"error": r["error"]} if "error" in r else {})}
                            for i, r in enumerate(result[engine])},
            })
    script = ROOT / "upstream/robodojo/scripts/internal/summarize_result.py"
    python = ROOT / ".runtime/envs/robodojo/bin/python"
    subprocess.run([str(python), "-B", str(script)], env={**os.environ, "ROBODOJO_EVAL_ROOT": str(root)},
                   stdout=sys.stderr, check=True)
    return {"leaderboard": "leaderboard/_summary.md"}

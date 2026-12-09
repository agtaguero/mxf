"""Plan and execute ordered, closed-loop benchmark evaluations."""

from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from importlib import import_module
import json
from pathlib import Path
import shutil
import tempfile

from .benchmarks.libero.policy import SUITE_LIMITS
from .benchmarks.robodojo.verified import missing_particle_feedback
from .paths import ROOT
from .records import write_json
from .resources import BENCHMARKS, catalog, digest, read_lock, source_revision
from .runtime.policy_protocol import is_sha256, validate_rng
from .runtime.runner import read


ENGINES = {"libero": "mujoco", "robocasa": "mujoco", "robotwin": "sapien", "robodojo": "isaac"}
EVALUATORS = {
    "libero": ("openpi", "examples/libero/main.py"),
    "robocasa": ("openpi-robocasa", "examples/robocasa/main.py"),
    "robotwin": ("robotwin", "scripts/eval_policy_xpolicylab.py"),
    "robodojo": ("robodojo", "src/eval_client/main.py"),
}


def selected_engines(args):
    engine = getattr(args, "engine", "both")
    return ["native", "motrixsim"] if engine == "both" else [engine]


def available_engines(group, engines):
    return [engine for engine in engines if engine != "motrixsim" or not group.get("missing_motrixsim_particle_feedback")]


def group_file(group, engines):
    return "group.json" if len(available_engines(group, engines)) == len(engines) else "partial.json"


def configure(parser):
    variants = parser.add_subparsers(dest="benchmark", required=True)
    for name in BENCHMARKS:
        sub = variants.add_parser(name)
        sub.add_argument("--plan", action="store_true", help="Print the selected protocol as JSON without starting engines")
        sub.add_argument("--output", type=Path, help="Campaign directory (new unless --resume)")
        sub.add_argument("--resume", action="store_true", help="Reuse completed groups of the identical plan")
        if name != "robocasa":
            sub.add_argument("--keep-going", action="store_true", help="Continue independent groups after a runtime error")
        sub.add_argument("--keep-details", action="store_true", help="Retain successful groups' scenes, logs and raw traces")
        sub.add_argument("--episodes", type=int, help="Run only the first N admitted episodes per task and configuration")
        sub.add_argument("--task", nargs="+", type=int if name == "libero" else str)
        if name == "libero":
            sub.add_argument("--suite", nargs="+", choices=SUITE_LIMITS)
            sub.add_argument("--gpu", type=int, help="Physical GPU for the LIBERO policy")
        elif name == "robocasa":
            sub.add_argument("--task-set", nargs="+", choices=("atomic_seen", "composite_seen", "composite_unseen", "all"))
            sub.add_argument("--split", choices=("pretrain", "target"), default="pretrain")
        elif name == "robotwin":
            sub.add_argument("--configuration", nargs="+", choices=("clean", "randomized"))
            sub.add_argument("--seed", type=int, default=0, help="Official evaluator seed (first candidate = 100000 * (1 + seed))")
        else:
            sub.add_argument("--seed", type=int, nargs="+", choices=range(3), help="Training/layout seeds, default 0 1 2")
            sub.add_argument("--engine", choices=("both", "native", "motrixsim"), default="both",
                             help="Run both independent layout queues, or select one engine")


def selection(requested, available):
    """Keep official registry order, even when selectors are supplied out of order."""
    available = list(available)
    if requested is None:
        return available
    unknown = set(requested).difference(available)
    if unknown or len(set(requested)) != len(requested):
        raise ValueError(f"Unknown or duplicate selection: {requested}")
    return [item for item in available if item in requested]


def plan(args):
    name = args.benchmark
    groups = []

    def add(key, quota, **fields):
        episodes = quota if args.episodes is None else args.episodes
        if not 1 <= episodes <= quota:
            raise ValueError(f"{key} requires between 1 and {quota} episodes per task")
        groups.append(dict(key=key, quota=quota, episodes=episodes, **fields))

    if name == "libero":
        tasks = selection(args.task, range(10))
        for suite in selection(args.suite, SUITE_LIMITS):
            add(suite, 50, suite=suite, tasks=tasks, horizon=SUITE_LIMITS[suite],
                environment_seed=7, policy_seed=0)
        full = len(groups) == 4 and len(tasks) == 10
    elif name == "robocasa":
        task_sets = read_lock("robocasa/eval-task-sets.json")
        registry = {t["native_id"]: t for t in catalog(name)["tasks"] if t["protocol_available"]}
        if args.task_set and "all" in args.task_set and len(args.task_set) != 1:
            raise ValueError("--task-set all already includes every task with a registered horizon")
        standard = [t for tasks in task_sets.values() for t in tasks]
        if args.task_set == ["all"]:
            available = list(registry)
        elif args.task and not args.task_set:
            available = dict.fromkeys([*standard, *registry])
        else:
            available = [t for s in selection(args.task_set, task_sets) for t in task_sets[s]]
        selected = selection(args.task, available)
        for task in selected:
            task_set = next((s for s, tasks in task_sets.items() if task in tasks), None)
            add(f"{args.split}/{task}", 50, task=task, split=args.split, seed=7, task_set=task_set,
                horizon=registry[task]["max_episode_steps"])
        full = set(selected) == set(standard) and args.split == "pretrain"
    elif name == "robotwin":
        first = 100000 * (1 + args.seed)
        if args.seed < 0 or first >= 2**32:
            raise ValueError("RoboTwin evaluation seed yields an invalid first candidate")
        registry = {t["native_id"]: t for t in catalog(name)["tasks"]}
        for task in selection(args.task, registry):
            for config in selection(args.configuration, registry[task]["task_configs"]):
                add(f"{config}/{task}", 100, task=task, configuration=config, first_seed=first,
                    horizon=registry[task]["max_episode_steps"])
        full = len(groups) == sum(len(t["task_configs"]) for t in registry.values()) and args.seed == 0
    else:
        registry = {t["native_id"]: t for t in catalog(name)["tasks"]}
        for task in selection(args.task, registry):
            missing = missing_particle_feedback(registry[task].get("particle_categories", []))
            for seed in selection(args.seed, range(3)):
                quota = registry[task]["eval_episodes"]
                add(f"{task}/seed-{seed}", quota, task=task, seed=seed,
                    candidates=registry[task]["layouts_by_seed"][str(seed)],
                    **({"missing_motrixsim_particle_feedback": missing} if missing else {}))
        full = len(groups) == 3 * len(registry)

    evaluator, script = EVALUATORS[name]
    return {"version": {"libero": 2, "robocasa": 3, "robotwin": 3, "robodojo": 1}[name],
            "benchmark": name, "native_engine": ENGINES[name], "target_engine": "motrixsim",
            "engines": selected_engines(args),
            "source_revision": source_revision(name), "evaluator": f"upstream/{evaluator}/{script}",
            "evaluator_revision": source_revision(evaluator),
            "policy_binding_sha256": digest(read_lock(f"{name}/policy.json")),
            "full_protocol": full and all(g["episodes"] == g["quota"] for g in groups),
            "episodes_per_engine": sum(g["episodes"] * len(g.get("tasks", [None])) for g in groups),
            "groups": groups}


def rates(rows):
    if not rows or any(type(r.get("success")) is not bool for r in rows):
        raise ValueError("Expected completed policy episodes")
    successes = sum(r["success"] for r in rows)
    result = {"episodes": len(rows), "successes": successes, "success_rate": successes / len(rows)}
    if any("score" in r for r in rows):
        scores = [r["score"] for r in rows]
        if not all(type(s) in (int, float) and 0 <= s <= 1 for s in scores):
            raise ValueError("Expected a finite official episode score in [0, 1]")
        result["mean_score"] = sum(scores) / len(scores)
    return result


def check_rng_transition(row, previous, forwards):
    before, after = (row["policy_stream"][k] for k in ("before", "after"))
    for state in (before, after):
        validate_rng(state["rng"])
        if type(state["forward_count"]) is not int or state["forward_count"] < 0:
            raise ValueError("Invalid checkpoint forward counter")
    if (type(forwards) is not int or forwards < 0 or after["forward_count"] - before["forward_count"] != forwards
            or (after["rng"] != before["rng"]) != bool(forwards)
            or not is_sha256(row["policy_identity"])
            or any(s["identity_sha256"] != row["policy_identity"] for s in (before, after))):
        raise ValueError("Incomplete episode or inconsistent policy inference counters")
    if previous is None:
        if before["forward_count"] != 0 or before["rng"]["key_data"] != [0, 0]:
            raise ValueError("Policy stream did not start at the checkpoint's initial RNG")
    elif before != previous:
        raise ValueError("Policy RNG discontinuity between admitted episodes")
    return after


def check_policy_stream(row, previous, actions, horizon, forwards, *, counted_error=False):
    """Validate terminal episodes and the policy RNG carried into the next slot."""
    success = row["success"]
    if (type(actions) is not int or not 1 <= actions <= horizon or type(success) is not bool
            or type(forwards) is not int or not 1 <= forwards <= actions + int(counted_error)):
        raise ValueError("Incomplete episode or inconsistent policy inference counters")
    if counted_error:
        if success or row["end_reason"] != "rollout_error" or not row.get("rollout_error"):
            raise ValueError("Expected an upstream rollout failure after a completed action")
    elif row["end_reason"] != ("success" if success else "horizon") or not success and actions != horizon:
        raise ValueError("Incomplete episode or inconsistent policy termination")
    return check_rng_transition(row, previous, forwards)


@contextmanager
def campaign(folder, manifest, resume):
    if not resume:
        folder.mkdir(parents=True)
    with (folder / ".campaign.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"Another evaluation is writing {folder}") from e
        if resume:
            if read(folder, "plan.json") != manifest:
                raise ValueError("--resume requires the same benchmark, protocol and selection")
        else:
            write_json(folder / "plan.json", manifest)
        yield


def group_summary(group, result, engines):
    expected = group["episodes"] * len(group.get("tasks", [None]))
    available = available_engines(group, engines)
    if (result["group"] != group or any(len(result[k]) != expected for k in available)
            or any(k in result for k in engines if k not in available)):
        raise ValueError(f"Incomplete or mismatched result for {group['key']}")
    summary = {"group": group["key"], **{k: rates(result[k]) for k in available}}
    if "first_seed" in group:
        from .benchmarks.robotwin.protocol import validate_admissions
        validate_admissions(group, result)
        summary.update(accepted_seeds=result["accepted_seeds"], rejected_candidates=len(result["rejected"]))
    if len(available) != len(engines):
        kinds = ", ".join(group["missing_motrixsim_particle_feedback"])
        summary["unavailable"] = {"motrixsim": f"Missing live {kinds} contact, camera and reward feedback"}
    if "suite" in group:
        from .benchmarks.libero.protocol import task_summaries
        summary["tasks"] = task_summaries(group, result)
    return summary


def run_group(driver, group, dest, args, carry, engines):
    dest.mkdir(parents=True, exist_ok=True)
    predecessor = digest(carry) if carry is not None else None
    path = dest / group_file(group, engines)
    if args.resume and path.is_file():
        result = read(dest, path.name)
        if result.get("predecessor_sha256") != predecessor:
            raise ValueError(f"Different preceding policy stream for {group['key']}")
        summary = group_summary(group, result, engines)
        if "tasks" in summary and summary["tasks"] != result["tasks"]:
            result["tasks"] = summary["tasks"]
            write_json(path, result)
        return result, summary
    if args.benchmark == "robotwin":
        # Its native expert is the authority for both engines, including across restarts.
        work = dest / "candidates"
        work.mkdir(exist_ok=True)
    else:
        native_kitchens = list(dest.glob("attempt-*/sampling-after.json")) if args.benchmark == "robocasa" and args.resume else []
        if len(native_kitchens) > 1:
            raise ValueError("Multiple completed native RoboCasa sequences in the interrupted group")
        work = native_kitchens[0].parent if native_kitchens else Path(tempfile.mkdtemp(prefix="attempt-", dir=dest))
    print(f"{group['key']} -> {work}", flush=True)
    params = {"carry": carry} if args.benchmark == "robocasa" else {}
    result = {"group": group, "predecessor_sha256": predecessor, **driver.evaluate_group(group, work, args, **params)}
    summary = group_summary(group, result, engines)
    if "tasks" in summary:
        result["tasks"] = summary["tasks"]
    write_json(path, result)
    if not args.keep_details:
        shutil.rmtree(work)
    return result, summary


def main(args, parser):
    try:
        manifest = plan(args)
    except ValueError as error:
        parser.error(str(error))
    if args.plan:
        print(json.dumps(manifest, indent=2))
        return 0
    if args.resume and not args.output:
        parser.error("--resume requires --output")
    from .runtime.memory import ensure_budget
    ensure_budget("episode")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = (args.output or ROOT / "runs" / f"{args.benchmark}-protocol-{stamp}").resolve()
    driver = import_module(f"mxf.benchmarks.{args.benchmark}.protocol")
    with campaign(folder, manifest, args.resume):
        counts = defaultdict(list)
        summaries, failures = [], []
        carry = None
        if args.resume:
            (folder / "summary.json").unlink(missing_ok=True)
        progress = {"complete": False, "completed_groups": 0, "total_groups": len(manifest["groups"]), "errors": failures}
        write_json(folder / "progress.json", progress)
        for group in manifest["groups"]:
            try:
                result, summary = run_group(driver, group, folder / group["key"], args, carry, manifest["engines"])
            except Exception as error:
                failures.append({"group": group["key"], "error": f"{type(error).__name__}: {error}"})
                write_json(folder / "progress.json", progress)
                if getattr(args, "keep_going", False):
                    continue
                raise
            carry = result.get("carry")
            for engine in available_engines(group, manifest["engines"]):
                counts[engine].extend(result[engine])
            summaries.append(summary)
            if "unavailable" in summary:
                for engine, reason in summary["unavailable"].items():
                    failures.append({"group": group["key"], "engine": engine, "error": reason})
            else:
                progress["completed_groups"] += 1
            write_json(folder / "progress.json", progress)
        if failures:
            progress["groups"] = summaries
            progress["episode_totals"] = {k: rates(v) for k, v in counts.items()}
            if args.benchmark == "robodojo" and counts:
                completed = {s["group"] for s in summaries}
                groups = [g for g in manifest["groups"] if g["key"] in completed]
                progress.update(driver.summarize({**manifest, "groups": groups}, folder))
            write_json(folder / "progress.json", progress)
            print(folder / "progress.json")
            return 1
        report = {k: v for k, v in manifest.items() if k != "groups"}
        report.update(complete=True, groups=summaries, episode_totals={k: rates(v) for k, v in counts.items()})
        if hasattr(driver, "summarize"):
            report.update(driver.summarize(manifest, folder))
        write_json(folder / "summary.json", report)
        write_json(folder / "progress.json", {**progress, "complete": True})
    print(folder / "summary.json")
    return 0

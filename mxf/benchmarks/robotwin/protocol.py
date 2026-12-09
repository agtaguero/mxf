"""Admit sequential native expert seeds, then run both independent policy streams."""

from argparse import Namespace
from collections import defaultdict
from pathlib import Path
import random
import tempfile

from mxf.protocol import check_policy_stream, check_rng_transition, rates
from mxf.records import write_json
from mxf.runtime.policy_protocol import is_sha256
from mxf.runtime.runner import read, run
from .run import ADMISSION_FIELDS, CASE_FIELDS, POLICY_FIELDS, SLOT_FIELDS, ExpertRejected, NativeCandidateRejected, execute


def checked_rollout(row, previous, horizon):
    actions, observations = row["policy_action_count"], row["policy_observations"]
    failed = row["end_reason"] == "rollout_error"
    if (type(actions) is not int or type(observations) is not int or not actions <= observations <= actions + int(failed)
            or not (actions + 49) // 50 <= row["policy_forwards"] <= (observations + 49) // 50):
        raise ValueError("RoboTwin policy observation or inference cadence differs")
    return check_policy_stream(row, previous, actions, horizon, row["policy_forwards"], counted_error=failed)


def rejected_policy_state(marker, previous):
    if type(marker["policy_forwards"]) is not int or marker["policy_forwards"] not in (0, 1):
        raise ValueError("Unexpected policy draws before the first RoboTwin action")
    return check_rng_transition(marker, previous, marker["policy_forwards"])


def validate_admissions(group, result, *, native_only=False):
    """Check the complete native decision sequence, including when reusing a group."""
    admitted = result["accepted_seeds"]
    engines = ("native",) if native_only else ("native", "motrixsim")
    if len(admitted) != group["episodes"] or any([r["seed"] for r in result[e]] != admitted for e in engines):
        raise ValueError("RoboTwin engines do not share the admitted seeds in order")
    if len({r["expert_sha256"] for r in result["native"]}) != len(admitted):
        raise ValueError("RoboTwin slots reused the same expert record")
    rejected = iter(result["rejected"])
    reject = next(rejected, None)
    candidate = group["first_seed"]
    states = dict.fromkeys(engines)
    allowed = {"expert": ("expert_check", "setup_demo", "play_once"), "native": ("setup_demo", "before_first_action")}
    for slot, (seed, left) in enumerate(zip(admitted, result["native"], strict=True)):
        consecutive_errors = 0
        while reject is not None and reject["ordinal"] == slot:
            if (type(reject["seed"]) is not int or type(reject["ordinal"]) is not int or reject["seed"] != candidate
                    or reject.get("upstream_stage") not in allowed.get(reject.get("stage"), ())
                    or any(k in reject and reject[k] != group[k] for k in ("task", "configuration"))
                    or not reject.get("reason")):
                raise ValueError("Invalid or missing native RoboTwin rejection")
            if reject["upstream_stage"] == "before_first_action":
                states["native"] = rejected_policy_state(reject, states["native"])
                consecutive_errors += 1
                if consecutive_errors >= 5:
                    raise ValueError("RoboTwin results continue beyond five pre-action failures")
            candidate += 1
            reject = next(rejected, None)
        if (type(seed) is not int or seed != candidate or not 0 <= seed < 2**32
                or (left["task"], left["configuration"], left["ordinal"], left["policy_horizon"]) !=
                   (group["task"], group["configuration"], slot, group["horizon"])
                or not is_sha256(left["expert_sha256"]) or not left["instruction"]):
            raise ValueError("RoboTwin shared admission, case identity or expert differs")
        for engine in engines:
            row = result[engine][slot]
            if type(row["ordinal"]) is not int or any(left[k] != row[k] for k in CASE_FIELDS + POLICY_FIELDS + SLOT_FIELDS):
                raise ValueError("RoboTwin paired policies used different cases or experts")
            states[engine] = checked_rollout(row, states[engine], group["horizon"])
        candidate += 1
    if reject is not None:
        raise ValueError("RoboTwin rejection falls outside the admitted slots")


def policy_result(episode, engine, case, previous, horizon):
    row = read(episode / engine)
    backend = "sapien" if engine == "native" else engine
    if (any(row[k] != v for k, v in case.items()) or row["mode"] != "independent_policy" or row["rgb_renderer"] != backend
            or row["physics_backend"] != backend or row["instruction_source"] != "paired_expert"):
        raise ValueError("Expected an independent RoboTwin policy rollout of the admitted case")
    after = checked_rollout(row, previous, horizon)
    compact = {**case, **{k: row[k] for k in ("success", "end_reason", "policy_action_count", "policy_observations",
                                               "policy_forwards", "policy_stream")}}
    if row["end_reason"] == "rollout_error":
        compact["rollout_error"] = row["rollout_error"]
    return compact, after


def retry_file(work, failures):
    return work / f"pre-action-retry-{failures[-1]['seed']}.json"


def pre_action_retries(group, work):
    # Older attempts (and interruptions just after the fifth marker) only have
    # per-candidate decisions. Recover the cutoff before moving their folders.
    by_slot = defaultdict(list)
    for path in work.glob("seed-*/native/candidate-rejected.json"):
        marker = read(path.parent, path.name)
        if marker.get("upstream_stage") == "before_first_action":
            by_slot[marker["ordinal"]].append({**marker, "stage": "native"})
    for failures in by_slot.values():
        if len(failures) == 5:
            failures.sort(key=lambda r: r["seed"])
            path = retry_file(work, failures)
            if not path.exists():
                for marker in failures:
                    # Legacy policy markers lack the reset RNG. The preceding
                    # expert recorded it immediately before handing off to policy.
                    expert = work / f"seed-{marker['seed']}" / "expert/result.json"
                    if "python_rng_at_reset" not in marker and expert.is_file():
                        previous = read(expert.parent)
                        if "sampler_python_rng" in previous:
                            marker["python_rng_at_reset"] = previous["sampler_python_rng"]
                write_json(path, {"group": group, "failures": failures})

    decisions = {}
    for path in work.glob("pre-action-retry-*.json"):
        checkpoint = read(work, path.name)
        failures = checkpoint["failures"]
        if (checkpoint["group"] != group or len(failures) != 5
                or any(r["upstream_stage"] != "before_first_action" or r["ordinal"] != failures[0]["ordinal"]
                       or (r["task"], r["configuration"]) != (group["task"], group["configuration"]) for r in failures)
                or [r["seed"] for r in failures] != sorted({r["seed"] for r in failures})
                or path != retry_file(work, failures)):
            raise ValueError("Invalid RoboTwin pre-action retry checkpoint")
        for i, marker in enumerate(failures):
            decisions[marker["seed"]] = (marker, i < len(failures) - 1)
    return decisions


def start_native_sampling(group, work):
    start = work / "sampler-start.json"
    if start.is_file():
        saved = read(work, start.name)
        if saved["group"] != group:
            raise ValueError("RoboTwin sampler checkpoint belongs to a different group")
        version, internal, gaussian = saved["python_rng"]
        random.setstate((version, tuple(internal), gaussian))
    else:
        write_json(start, {"group": group, "python_rng": random.getstate()})
    # The task instance carries cuRobo state across candidates. Replay the whole
    # unfinished sequence in one instance, including policy draws and rejected seeds.
    partial = list(work.glob("seed-*"))
    path = work / "native-policy-state.json"
    if path.exists():
        partial.append(path)
    if partial:
        archive = Path(tempfile.mkdtemp(prefix="interrupted-native-", dir=work))
        for item in partial:
            item.rename(archive / item.name)


def admit_native(group, work, native_worker):
    if (work / "native-sequence.json").is_file():
        raise ValueError("The RoboTwin native sequence is already frozen")
    decisions = pre_action_retries(group, work)
    start_native_sampling(group, work)
    path = work / "native-policy-state.json"
    result = {"native": [], "rejected": [], "accepted_seeds": []}
    state = None
    seed = group["first_seed"]
    failures = []
    while len(result["native"]) < group["episodes"]:
        if seed >= 2**32:
            raise ValueError("RoboTwin exhausted its uint32 seed space")
        slot = len(result["native"])
        episode = work / f"seed-{seed}"
        episode.mkdir(exist_ok=True)
        options = Namespace(mode="policy", task=group["task"], configuration=group["configuration"], seed=seed)
        retry = decisions.get(seed)
        if retry is not None and retry[0]["ordinal"] == slot:
            before = retry[0]["policy_stream"]["before"]
            if before == state or (state is None and before["forward_count"] == 0):
                options.pre_action_retry = retry
        seed += 1
        try:
            pair = execute(options, episode, ordered_slot=slot, native_worker=native_worker,
                           prior_states={"native": path} if state is not None else {})
        except ExpertRejected:
            expert = read(episode / "expert")
            if ((expert["task"], expert["configuration"], expert["seed"], expert["ordinal"]) !=
                    (options.task, options.configuration, options.seed, slot)
                    or expert["success"] is not False or expert["mode"] != "upstream_expert"
                    or expert["physics_backend"] != "sapien" or expert["end_reason"] not in ("planning_failed", "check_failed")):
                raise ValueError("Negative expert decision differs from the selected RoboTwin candidate")
            result["rejected"].append({"seed": options.seed, "ordinal": slot, "reason": expert["end_reason"],
                                       "stage": "expert", "upstream_stage": "expert_check"})
            continue
        except NativeCandidateRejected as error:
            marker = error.decision
            result["rejected"].append({k: v for k, v in marker.items()
                                       if k not in ("sampler_python_rng", "python_rng_at_reset")})
            if marker["upstream_stage"] == "before_first_action":
                after = rejected_policy_state(marker, state)
                failures.append(marker)
                if len(failures) == 5:
                    write_json(retry_file(work, failures), {"group": group, "failures": failures})
                    raise RuntimeError("5 consecutive native RoboTwin rollout errors before the first action")
                state = after
                write_json(path, state)
            continue
        case = pair["case"]
        if (case["task"], case["configuration"], case["seed"], case["ordinal"], case["policy_horizon"]) != (
                options.task, options.configuration, options.seed, slot, group["horizon"]):
            raise ValueError("RoboTwin episode differs from the admitted case")
        row, state = policy_result(episode, "native", case, state, group["horizon"])
        write_json(path, state)
        result["native"].append(row)
        failures.clear()
        result["accepted_seeds"].append(options.seed)
    return result


def evaluate_group(group, work, args):
    if not (work / "native-sequence.json").is_file():
        write_json(work / "sampling-plan.json", group)
        run("robotwin", "mxf.benchmarks.robotwin.sequence", work)
    frozen = read(work, "native-sequence.json")
    if frozen["group"] != group:
        raise ValueError("RoboTwin native sequence belongs to a different group")
    result = frozen["result"]
    validate_admissions(group, result, native_only=True)
    result["motrixsim"] = []
    state = None
    path = work / "motrixsim-policy-state.json"
    for slot, seed in enumerate(result["accepted_seeds"]):
        episode = work / f"seed-{seed}"
        if not (episode / "admission.json").is_file():
            raise ValueError("Missing frozen RoboTwin admission")
        source = result["native"][slot]
        if read(episode, "admission.json") != {k: source[k] for k in ADMISSION_FIELDS}:
            raise ValueError("RoboTwin admission differs from the frozen native sequence")
        options = Namespace(mode="policy", task=group["task"], configuration=group["configuration"], seed=seed)
        pair = execute(options, episode, ordered_slot=slot, prior_states={"motrixsim": path} if state is not None else {})
        case = pair["case"]
        raw_native, _ = policy_result(episode, "native", case, source["policy_stream"]["before"], group["horizon"])
        if raw_native != source:
            raise ValueError("RoboTwin policy case differs from the frozen native sequence")
        row, state = policy_result(episode, "motrixsim", case, state, group["horizon"])
        write_json(path, state)
        result["motrixsim"].append(row)
    return result


def summarize(manifest, folder):
    configs = defaultdict(lambda: {"native": [], "motrixsim": []})
    for group in manifest["groups"]:
        result = read(folder / group["key"], "group.json")
        for engine in ("native", "motrixsim"):
            configs[group["configuration"]][engine].extend(result[engine])
    return {"configurations": {name: {k: rates(v) for k, v in rows.items()} for name, rows in configs.items()}}

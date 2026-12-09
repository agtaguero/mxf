"""Admit sequential native expert seeds, then run both independent policy streams."""

from argparse import Namespace
from collections import defaultdict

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


def admit_native(group, work, native_worker):
    result = {"native": [], "rejected": [], "accepted_seeds": []}
    state = None
    path = work / "native-policy-state.json"
    seed = group["first_seed"]
    consecutive_errors = 0
    while len(result["native"]) < group["episodes"]:
        if seed >= 2**32:
            raise ValueError("RoboTwin exhausted its uint32 seed space")
        slot = len(result["native"])
        episode = work / f"seed-{seed}"
        episode.mkdir(exist_ok=True)
        options = Namespace(mode="policy", task=group["task"], configuration=group["configuration"], seed=seed)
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
            result["rejected"].append({k: v for k, v in marker.items() if k != "sampler_python_rng"})
            if marker["upstream_stage"] == "before_first_action":
                state = rejected_policy_state(marker, state)
                write_json(path, state)
                consecutive_errors += 1
                if consecutive_errors >= 5:
                    raise RuntimeError("5 consecutive native RoboTwin rollout errors before the first action")
            continue
        case = pair["case"]
        if (case["task"], case["configuration"], case["seed"], case["ordinal"], case["policy_horizon"]) != (
                options.task, options.configuration, options.seed, slot, group["horizon"]):
            raise ValueError("RoboTwin episode differs from the admitted case")
        row, state = policy_result(episode, "native", case, state, group["horizon"])
        write_json(path, state)
        result["native"].append(row)
        consecutive_errors = 0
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

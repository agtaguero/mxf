"""Execute the native sampler and pair its accepted case with MotrixSim."""

import random
import tempfile
from pathlib import Path

from mxf.paths import ROOT
from mxf.records import file_sha256, read_array, write_json
from mxf.runtime.runner import paired, read, run
from .reset import check_reset


ADMISSION_FIELDS = ("task", "configuration", "ordinal", "seed", "instruction", "expert_sha256")
CASE_FIELDS = ("task", "configuration", "seed", "source_revision", "asset_receipt_sha256", "joint_order", "instruction")
POLICY_FIELDS = ("policy_identity", "expert_sha256")
SLOT_FIELDS = ("ordinal", "policy_horizon")


class ExpertRejected(ValueError):
    """The original expert completed its check and rejected this candidate."""


class NativeCandidateRejected(ValueError):
    """Only a rejection issued by the native sampler can advance the candidate seed."""

    def __init__(self, decision):
        super().__init__(decision["reason"])
        self.decision = decision


def configure(parser):
    parser.add_argument("--task", default="handover_block")
    parser.add_argument(
        "--configuration", choices=("clean", "randomized"), default="clean"
    )
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument(
        "--mode", choices=("policy", "replay", "preview"), default="policy"
    )


def check_native_rejection(path, args, slot):
    allowed = {"expert": ("setup_demo", "play_once"), "native": ("setup_demo", "before_first_action")}
    if path.name not in allowed or not (path / "candidate-rejected.json").is_file():
        return
    if (path.parent / "admission.json").exists() or (path / "result.json").exists():
        raise ValueError("Conflicting native RoboTwin admission and rejection")
    marker = read(path, "candidate-rejected.json")
    if ((marker["task"], marker["configuration"], marker["seed"], marker["ordinal"]) !=
            (args.task, args.configuration, args.seed, slot) or marker["upstream_stage"] not in allowed[path.name]):
        raise ValueError("Native rejection belongs to a different RoboTwin candidate or stage")
    raise NativeCandidateRejected({**marker, "stage": path.name})


def execute(args, folder, *, ordered_slot=None, prior_states=None, native_worker=None):
    module = "mxf.benchmarks.robotwin.task"
    options = [
        "--task",
        args.task,
        "--configuration",
        args.configuration,
        "--seed",
        args.seed,
    ]
    native, target, expert = (folder / p for p in ("native", "motrixsim", "expert"))
    keys = list(CASE_FIELDS)
    if args.mode == "policy":
        keys.extend(POLICY_FIELDS)
    receipt = folder / "admission.json"
    if ordered_slot is not None:
        keys.extend(SLOT_FIELDS)
        options += ["--ordered-slot", ordered_slot]
        if receipt.exists() and not all((p / "result.json").is_file() for p in (expert, native)):
            raise ValueError("Missing native evidence for a previously admitted RoboTwin seed")

    def stage(path, backend, extra=()):
        if ordered_slot is not None:
            if native_worker is not None:
                for filename in ("result.json", "candidate-rejected.json"):
                    if (path / filename).is_file():
                        version, internal, gaussian = read(path, filename)["sampler_python_rng"]
                        random.setstate((version, tuple(internal), gaussian))
                        break
            check_native_rejection(path, args, ordered_slot)
            if (path / "result.json").is_file():
                return
            if path.exists():
                # Keep interrupted traces and retry the same stage of the same seed.
                failed = Path(tempfile.mkdtemp(prefix="interrupted-", dir=folder))
                path.rename(failed / path.name)
        try:
            argv = [backend, "--rgb-renderer", backend, "--output", path, *extra, *options]
            if native_worker is None:
                run("robotwin", module, *argv, **({"overlay": "motrix-robotwin"} if backend == "motrixsim" else {}))
            else:
                native_worker(argv)
        except Exception:
            if ordered_slot is not None:
                check_native_rejection(path, args, ordered_slot)
            raise

    if args.mode == "policy":
        stage(expert, "sapien")
        expert_row = read(expert)
        if ((expert_row["task"], expert_row["configuration"], expert_row["seed"], expert_row.get("ordinal")) !=
                (args.task, args.configuration, args.seed, ordered_slot) or expert_row["mode"] != "upstream_expert"
                or expert_row["physics_backend"] != "sapien"):
            raise ValueError("RoboTwin expert result belongs to a different case")
        admitted = expert_row["success"]
        planned, checked = expert_row["plan_success"], expert_row["check_success"]
        expected_reason = "success" if admitted else ("check_failed" if planned else "planning_failed")
        if (not all(type(flag) is bool for flag in (planned, checked, admitted))
                or admitted != (planned and checked) or expert_row["end_reason"] != expected_reason):
            raise ValueError("Inconsistent native RoboTwin expert decision")
        if admitted is False:
            if receipt.exists() or (native / "result.json").exists():
                raise ValueError("Expert rejection conflicts with a previously admitted RoboTwin seed")
            raise ExpertRejected("The original expert rejected this seed")
        options += [
            "--binding",
            ROOT / "locks/robotwin/policy.json",
            "--policy-reference",
            expert,
        ]
    if args.mode == "preview":
        options += ["--preview"]
    prior_states = prior_states or {}
    stage(native, "sapien", ["--prior-policy-state", prior_states["native"]] if "native" in prior_states else [])
    if args.mode == "policy":
        left = read(native)
        for k in ("task", "configuration", "seed", "instruction", "source_revision",
                  "asset_receipt_sha256", "joint_order", "scene_randomization"):
            if left[k] != expert_row[k]:
                raise ValueError(f"Native RoboTwin policy differs from its expert in {k}")
        if left["expert_sha256"] != file_sha256(expert / "result.json"):
            raise ValueError("Native RoboTwin policy used a different expert")
        if ordered_slot is not None:
            if (left["ordinal"] != ordered_slot or left["mode"] != "independent_policy" or left["physics_backend"] != "sapien"
                    or left["instruction_source"] != "paired_expert" or type(left["success"]) is not bool
                    or left["policy_action_count"] < 1):
                raise ValueError("Native policy has not completed the admitted RoboTwin slot")
            admission = {k: left[k] for k in ADMISSION_FIELDS}
            if receipt.exists():
                if read(folder, receipt.name) != admission:
                    raise ValueError("Previously admitted RoboTwin seed or expert changed")
            else:
                write_json(receipt, admission)
        if native_worker is not None:
            return {"case": {k: left[k] for k in keys}, "native_success": left["success"]}
    if args.mode == "replay":
        options += ["--replay", native]
    if ordered_slot is not None and args.mode == "policy":
        options += ["--setup-rng-from", native]
    stage(target, "motrixsim", ["--prior-policy-state", prior_states["motrixsim"]] if "motrixsim" in prior_states else [])
    left, right = read(native), read(target)
    if args.mode == "policy":
        if right["scene_randomization"] != left["scene_randomization"]:
            raise ValueError("RoboTwin randomized scenes differ between paired policies")
    result = paired(left, right, keys, scored=args.mode != "preview")
    a, b = (next(read_array(path / "steps.json")) for path in (native, target))
    check_reset(a, b)
    result["initial_actors"] = len(a["actors"])
    return result

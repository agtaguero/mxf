"""Execute the native sampler and pair its accepted case with MotrixSim."""

from mxf.paths import ROOT
from mxf.records import read_array
from mxf.runtime.runner import paired, read, run
from .reset import check_reset


def configure(parser):
    parser.add_argument("--task", default="handover_block")
    parser.add_argument(
        "--configuration", choices=("clean", "randomized"), default="clean"
    )
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument(
        "--mode", choices=("policy", "replay", "preview"), default="policy"
    )


def execute(args, folder):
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
    if args.mode == "policy":
        run(
            "robotwin",
            module,
            "sapien",
            "--rgb-renderer",
            "sapien",
            "--output",
            expert,
            *options,
        )
        if not read(expert)["success"]:
            raise ValueError("The original expert rejected this seed")
        options += [
            "--binding",
            ROOT / "locks/robotwin/policy.json",
            "--policy-reference",
            expert,
        ]
    if args.mode == "preview":
        options += ["--preview"]
    run(
        "robotwin",
        module,
        "sapien",
        "--rgb-renderer",
        "sapien",
        "--output",
        native,
        *options,
    )
    if args.mode == "replay":
        options += ["--replay", native]
    run(
        "robotwin",
        module,
        "motrixsim",
        "--rgb-renderer",
        "motrixsim",
        "--output",
        target,
        *options,
        overlay="motrix-robotwin",
    )
    left, right = read(native), read(target)
    keys = [
        "task",
        "configuration",
        "seed",
        "source_revision",
        "asset_receipt_sha256",
        "joint_order",
        "instruction",
    ]
    if args.mode == "policy":
        keys.append("policy_identity")
    result = paired(left, right, keys, scored=args.mode != "preview")
    a, b = (next(read_array(path / "steps.json")) for path in (native, target))
    check_reset(a, b)
    result["initial_actors"] = len(a["actors"])
    return result

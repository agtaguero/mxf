"""Execute the native sampler and pair its accepted case with MotrixSim."""

from math import isclose

from mxf.paths import ROOT
from mxf.records import read_array
from mxf.runtime.runner import paired, read, run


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
    initial = [next(read_array(path / "steps.json")) for path in (native, target)]
    a, b = initial
    if a["step"] != 0 or b["step"] != 0 or a["actors"].keys() != b["actors"].keys():
        raise ValueError("RoboTwin reset records different scene actors")
    vectors = [
        (a["joint_position"], b["joint_position"]),
        *[(pose, b["actors"][key]) for key, pose in a["actors"].items()],
    ]
    for x, y in vectors:
        if len(x) != len(y) or not all(
            isclose(v, w, abs_tol=1e-5, rel_tol=1e-5) for v, w in zip(x, y)
        ):
            raise ValueError("RoboTwin reset differs in joint positions or actor poses")
    result["initial_actors"] = len(a["actors"])
    return result

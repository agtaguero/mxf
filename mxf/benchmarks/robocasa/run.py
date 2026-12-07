"""Compare one seeded upstream kitchen reset and its MotrixSim import."""

from mxf.paths import ROOT
from mxf.runtime.runner import paired, read, run


def configure(parser):
    parser.add_argument("--task", default="OpenDrawer")
    parser.add_argument("--split", choices=("pretrain", "target"), default="pretrain")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--mode", choices=("policy", "preview"), default="policy")


def execute(args, folder):
    scene = folder / "scene"
    options = [
        "--work",
        scene,
        "--seed",
        args.seed,
        "--task",
        args.task,
        "--split",
        args.split,
    ]
    options += (
        ["--preview"]
        if args.mode == "preview"
        else ["--binding", ROOT / "locks/robocasa/policy.json"]
    )
    for runtime, engine, directory in (
        ("robocasa", "mujoco", "native"),
        ("motrix", "motrixsim", "motrixsim"),
    ):
        run(
            runtime,
            "mxf.benchmarks.robocasa.evaluation",
            engine,
            "--output",
            folder / directory,
            *options,
        )
    scored = args.mode == "policy"
    keys = ["task", "seed", "split", "xml_sha256", "initial_state_sha256"]
    if scored:
        keys.append("policy_identity")
    return paired(
        *(
            read(folder / d, "result.json" if scored else "preview.json")
            for d in ("native", "motrixsim")
        ),
        keys,
        scored=scored,
    )

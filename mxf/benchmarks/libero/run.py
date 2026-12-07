"""Pair MuJoCo and MotrixSim on the same official LIBERO initial states."""

from .comparison import compare
from mxf.runtime.runner import paired, read, run


def configure(parser):
    parser.add_argument("--task", type=int, nargs="+", default=[0], choices=range(10))
    parser.add_argument(
        "--suite",
        choices=("libero_spatial", "libero_object", "libero_goal", "libero_10"),
        default="libero_spatial",
    )
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Short engineering comparison in place of the suite horizon",
    )
    parser.add_argument("--mode", choices=("policy", "replay"), default="policy")
    parser.add_argument(
        "--gpu", type=int, help="Select a physical GPU for the policy worker"
    )


def execute(args, folder):
    module = "mxf.benchmarks.libero.evaluation"
    native, target = folder / "native", folder / "motrixsim"
    options = [
        "--suite",
        args.suite,
        "--episodes",
        args.episodes,
        "--tasks",
        *args.task,
        "--no-video",
    ]
    if args.gpu is not None:
        options += ["--gpu", args.gpu]
    if args.max_steps is not None:
        options += ["--max-steps", args.max_steps]
    if args.mode == "policy":
        options.append("--compact")
    run("libero", module, "--engine", "mujoco", "--output", native, *options)
    run(
        "motrix",
        module,
        "--engine",
        "motrixsim",
        "--output",
        target,
        "--scenes",
        native,
        *(["--replay"] if args.mode == "replay" else []),
        *options,
    )
    if args.mode == "policy":
        report = compare(native, target)
        if not report["complete"]:
            raise ValueError("A LIBERO episode did not complete the requested horizon")
        return report
    pairs = []
    for task in args.task:
        for state in range(args.episodes):
            case = f"task-{task:02}/state-{state:02}"
            left, right = (read(p / case) for p in (native, target))
            row = paired(
                left, right, ("initial_state_sha256", "fixtures_sha256"), scored=True
            )
            pairs.append({"task": task, "state": state, **row})
    return {"suite": args.suite, "pairs": pairs}

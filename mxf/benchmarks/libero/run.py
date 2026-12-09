"""Pair MuJoCo and MotrixSim on the same official LIBERO initial states."""

from .comparison import compare, complete_episode
from .policy import SUITE_LIMITS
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
    if getattr(args, "openpi_protocol", False):
        options.append("--openpi-protocol")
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
        report = compare(native, target, relative_to=folder)
        if not report["complete"]:
            raise ValueError("LIBERO pairing requires verified reset states and completed episodes")
        return report
    pairs = []
    for task in args.task:
        for state in range(args.episodes):
            case = f"task-{task:02}/state-{state:02}"
            left, right = (read(p / case) for p in (native, target))
            if (not complete_episode(left, args.max_steps or SUITE_LIMITS[args.suite])
                    or right.get("termination") != "replay_complete" or type(right.get("steps")) is not int
                    or not left.get("action_sha256") or not all(r.get("scene_assets_sha256") for r in (left, right))):
                raise ValueError(f"Incomplete LIBERO reference or replay for {case}")
            row = paired(
                left, right, ("scene_sha256", "scene_assets_sha256", "initial_state_sha256", "fixtures_sha256",
                              "reset_state_sha256", "steps", "action_sha256"), scored=True
            )
            pairs.append({"task": task, "state": state, **row})
    return {"suite": args.suite, "pairs": pairs}

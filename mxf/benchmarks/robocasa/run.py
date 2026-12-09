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
    return compare_case(folder, scored=args.mode == "policy")


def compare_case(folder, *, scored):
    keys = ["task", "seed", "split", "xml_sha256", "initial_state_sha256", "reset_state_sha256", "instruction", "horizon"]
    if scored:
        keys.extend(("policy_identity", "prompt_mode"))
    rows = []
    for directory in (folder / "native", folder / "motrixsim"):
        row = read(directory, "result.json" if scored else "preview.json")
        prompt = read(directory, "initial.json")["instruction"]
        if (not isinstance(prompt, str) or not prompt.strip() or row.get("instruction", prompt) != prompt
                or type(row.get("horizon")) is not int or row["horizon"] <= 0):
            raise ValueError("Missing or conflicting kitchen instruction or horizon")
        rows.append({**row, "instruction": prompt, "prompt_mode": row.get("mode", "policy")})
    return paired(*rows, keys, scored=scored)

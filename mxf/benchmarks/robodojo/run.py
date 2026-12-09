"""Pair the official Isaac scene, task and checkpoint with their MotrixSim adapter."""

from contextlib import contextmanager
import os
import select
import subprocess

from mxf.paths import ROOT
from mxf.resources import digest, weight_files
from mxf.runtime.runner import command, paired, read, run
from .verified_binding import binding


def configure(parser):
    parser.add_argument("--task", default="stack_bowls")
    parser.add_argument("--seed", type=int, choices=range(3), default=0)
    parser.add_argument(
        "--layout",
        type=int,
        default=0,
        help="Zero-based ordinal in the official numeric layout queue",
    )
    parser.add_argument("--mode", choices=("policy", "preview", "board-reply"), default="policy")


@contextmanager
def policy(args, log_path, *, policy_seed=None, rng_trace=None):
    read_fd, write_fd = os.pipe()
    with (
        os.fdopen(read_fd, "rb") as ready,
        os.fdopen(write_fd, "wb") as notice,
        log_path.open("x") as log,
    ):
        argv, env = command(
            "policy-robodojo", "mxf.benchmarks.robodojo.verified_binding", "serve",
            "--source", ROOT / "upstream/robodojo", "--project-root", ROOT,
            "--task", args.task, "--seed", args.seed, "--policy-seed", args.seed if policy_seed is None else policy_seed,
            "--port", 0, "--ready-fd", notice.fileno(),
            *(["--rng-trace", rng_trace] if rng_trace is not None else []),
        )
        with subprocess.Popen(
            argv, env=env, stdout=log, stderr=subprocess.STDOUT,
            cwd=ROOT, pass_fds=(notice.fileno(),),
        ) as child:
            notice.close()
            try:
                if not select.select([ready], [], [], 1200)[0]:
                    raise TimeoutError(f"RoboDojo policy server startup timed out. See {log_path.name}")
                raw = ready.read(2)
                port = int.from_bytes(raw, "big")
                if len(raw) != 2 or not port:
                    raise RuntimeError(f"RoboDojo policy server exited before listening. See {log_path.name}")
                yield port
            finally:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def export_scene(args, scene, case):
    source = ROOT / "upstream/robodojo"
    run(
        "robodojo",
        "mxf.benchmarks.robodojo.rigid",
        "isaac",
        "--layout-file",
        source / case["relative_path"],
        "--output",
        scene,
        "--task", args.task, "--seed", args.seed, "--layout", args.layout,
    )
    reference = read(scene, "native.json")
    if reference["layout_sha256"] != case["sha256"]:
        raise ValueError("Exported Isaac scene differs from its frozen layout")
    return reference


def native_policy(args, identity, port, native, *, verified_protocol=False):
    run("robodojo", "mxf.benchmarks.robodojo.native_policy", "--task", args.task,
        "--seed", args.seed, "--layout", args.layout, "--port", port, "--identity", identity, "--output", native,
        *(["--verified-protocol"] if verified_protocol else []))


def target_policy(args, identity, port, scene, target, *, official_videos=False):
    run("motrix", "mxf.benchmarks.robodojo.rigid", "motrix", "--task", args.task,
        "--seed", args.seed, "--layout", args.layout, "--policy-port", port, "--policy-sha256", identity,
        "--reference", scene, "--output", target, *(["--official-videos"] if official_videos else []), overlay="motrix-usd")


def execute(args, folder):
    if args.mode == "board-reply" and args.task != "play_tic_tac_toe":
        raise ValueError("The physical board reply requires play_tic_tac_toe")
    scene, native, target = (folder / key for key in ("scene", "native", "motrixsim"))
    case = binding(ROOT / "upstream/robodojo", args.task, args.seed, args.layout)["candidate"]
    reference = export_scene(args, scene, case)
    if args.mode in ("preview", "board-reply"):
        extra = ["--board-reply"] if args.mode == "board-reply" else []
        run("motrix", "mxf.benchmarks.robodojo.rigid", "motrix", "--preview", *extra, "--task", args.task,
            "--seed", args.seed, "--layout", args.layout, "--reference", scene, "--output", target, overlay="motrix-usd")
        result = read(target)
        report = paired(reference, result, ("task", "seed", "layout", "layout_sha256"), scored=False)
        if extra:
            report.update(read(target, "board-reply.json"))
        return report
    identity = digest(weight_files("robodojo", training_seed=args.seed))
    with policy(args, folder / "native-policy.log") as port:
        native_policy(args, identity, port, native)
    with policy(args, folder / "motrix-policy.log") as port:
        target_policy(args, identity, port, scene, target)
    left, right = read(native), read(target)
    result = paired(
        left,
        right,
        (
            "task",
            "seed",
            "layout",
            "layout_sha256",
            "instruction",
            "native_horizon",
            "policy_identity",
            "scorer",
        ),
        scored=True,
    )
    return {
        **result,
        "native_score": left["episode_score"],
        "motrixsim_score": right["episode_score"],
    }

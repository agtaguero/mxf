"""Pair the official Isaac scene, task and checkpoint with their MotrixSim adapter."""

from contextlib import contextmanager
import socket
import subprocess
import time

from mxf.paths import ROOT
from mxf.resources import digest, read_lock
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
    parser.add_argument("--mode", choices=("policy", "preview"), default="policy")


@contextmanager
def policy(args, folder):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    argv, env = command(
        "policy-robodojo",
        "mxf.benchmarks.robodojo.verified_binding",
        "serve",
        "--source",
        ROOT / "upstream/robodojo",
        "--project-root",
        ROOT,
        "--task",
        args.task,
        "--seed",
        args.seed,
        "--policy-seed",
        args.seed,
        "--checkpoint",
        ROOT / f"weights/robodojo-seed{args.seed}",
        "--port",
        port,
    )
    with (
        folder.open("x") as log,
        subprocess.Popen(
            argv, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT
        ) as child,
    ):
        try:
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline and child.poll() is None:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError(
                    f"RoboDojo policy server failed to start. See {folder.name}"
                )
            yield port
        finally:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def execute(args, folder):
    module = "mxf.benchmarks.robodojo.rigid"
    options = ["--task", args.task, "--seed", args.seed, "--layout", args.layout]
    source = ROOT / "upstream/robodojo"
    case = binding(source, args.task, args.seed, args.layout)["candidate"]
    scene, native, target = (folder / key for key in ("scene", "native", "motrixsim"))
    run(
        "robodojo",
        module,
        "isaac",
        "--layout-file",
        source / case["relative_path"],
        "--output",
        scene,
        *options,
    )
    reference = read(scene, "native.json")
    if reference["layout_sha256"] != case["sha256"]:
        raise ValueError("Exported Isaac scene differs from its frozen layout")
    options += ["--reference", scene, "--output", target]
    if args.mode == "preview":
        run("motrix", module, "motrix", "--preview", *options, overlay="motrix-usd")
        return paired(
            reference,
            read(target),
            ("task", "seed", "layout", "layout_sha256"),
            scored=False,
        )
    identity = digest(
        [
            item
            for item in read_lock("robodojo/weights.json")
            if item["path"].startswith(f"weights/robodojo-seed{args.seed}/")
        ]
    )
    with policy(args, folder / "native-policy.log") as port:
        run(
            "robodojo",
            "mxf.benchmarks.robodojo.native_policy",
            "--task",
            args.task,
            "--seed",
            args.seed,
            "--layout",
            args.layout,
            "--port",
            port,
            "--identity",
            identity,
            "--output",
            native,
        )
    with policy(args, folder / "motrix-policy.log") as port:
        run(
            "motrix",
            module,
            "motrix",
            "--policy-port",
            port,
            "--policy-sha256",
            identity,
            *options,
            overlay="motrix-usd",
        )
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

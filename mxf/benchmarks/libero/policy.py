"""Run a frozen π0.5 checkpoint in its independent project environment."""

from mxf.paths import ROOT, project_file
from mxf.resources import digest, read_lock
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

DEFAULT_ROOT = ROOT
DEFAULT_MANIFEST = "locks/libero/policy.json"
SUITE_LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def registered_manifest(root, relative):
    model = read_lock("libero/policy.json", root)
    if json.loads(project_file(relative, root).read_text()) != model:
        raise ValueError("Unregistered LIBERO policy manifest")
    return model


def original_forward_offsets(source, tasks, episodes, model, *, suite="libero_spatial"):
    """Recover the original OpenPI draw index at the start of each episode."""
    run = json.loads((source / "run.json").read_text())
    if (suite not in SUITE_LIMITS or run["engine"] != "motrixsim" or run["suite"] != suite
            or run["mode"] != "closed_loop" or "policy_rng_source" in run
            or run["weights_sha256"] != model["weights_sha256"]
            or run["model_manifest_sha256"] != model["model_manifest_sha256"]
            or run["policy_seed"] != model["seed"]
            or not 1 <= run["max_steps"] <= SUITE_LIMITS[suite]
            or not set(tasks) <= set(run["tasks"]) or not 1 <= episodes <= run["episodes"] <= 50):
        raise ValueError("RNG source must be an original closed-loop run of the same policy")
    offsets, forwards = {}, 0
    for task in run["tasks"]:
        if task > max(tasks):
            break
        for case in range(run["episodes"]):
            folder = source / f"task-{task:02}" / f"state-{case:02}"
            result = json.loads((folder / "result.json").read_text())
            steps = result["steps"]
            if run.get("openpi_protocol"):
                from .comparison import complete_episode
                draws = result["policy_forwards"]
                if (not complete_episode(result, run["max_steps"], openpi_protocol=True) or type(draws) is not int
                        or not (steps + 4) // 5 <= draws <= (steps + 4 + int(result["termination"] == "rollout_error")) // 5):
                    raise ValueError(f"Invalid original OpenPI policy evidence in {folder}")
            else:
                if (result["termination"] not in ("success", "horizon")
                        or type(steps) is not int or not 1 <= steps <= run["max_steps"]):
                    raise ValueError(f"Invalid original policy episode {folder}")
                draws = (steps + 4) // 5
            if task in tasks and case < episodes:
                offsets[f"{task}:{case}"] = forwards
            forwards += draws
    return offsets


@contextmanager
def policy_worker(root, manifest, instructions, seed, output, gpu, *, rng_source=None,
                  episodes=None, suite="libero_spatial"):
    from mxf.runtime.policy_rpc import Client
    relative = manifest.relative_to(root).as_posix()
    model = registered_manifest(root, relative)
    config = {
        "schema": "libero-suite-policy.v1",
        "boundary": "libero-raw256-suite.v1",
        "vla_key": "pi05-libero",
        "manifest_path": relative,
        "model_manifest_sha256": digest(model),
        "instructions": instructions,
        "seed": seed,
    }
    module = "mxf.benchmarks.libero.policy_worker"
    python_path = str(root)
    identity_metadata = {"model_manifest_sha256": config["model_manifest_sha256"],
                         "weights_sha256": model["weights_sha256"]}
    if rng_source is not None:
        config["rng_suite"] = suite
        config["forward_offsets"] = original_forward_offsets(
            rng_source, [int(task) for task in instructions], episodes,
            {**identity_metadata, "seed": seed}, suite=suite,
        )
        module = "mxf.benchmarks.libero.policy_replay_worker"
        identity_metadata["policy_rng_source"] = os.path.relpath(rng_source, output)
    encoded = json.dumps(config).encode()
    identity = hashlib.sha256(encoded).hexdigest()
    (output / "policy.json").write_bytes(encoded)
    with tempfile.TemporaryDirectory(prefix="mxf-policy-") as temporary:
        socket = Path(temporary) / "policy.sock"
        ready = Path(temporary) / "ready.json"
        env = {
            **os.environ,
            "PYTHONPATH": python_path,
            "PYTHONDONTWRITEBYTECODE": "1",
            **({"CUDA_VISIBLE_DEVICES": str(gpu)} if gpu is not None else {}),
        }
        argv = [
            str(root / ".runtime/envs/policy-libero/bin/python"),
            "-m", module,
            "--config", str(output / "policy.json"), "--identity", identity,
            "--socket", str(socket), "--ready", str(ready),
        ]
        with (output / "policy.log").open("w") as log, subprocess.Popen(
            argv, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=root
        ) as process:
            client = None
            try:
                deadline = time.monotonic() + float(os.environ.get("MXF_POLICY_STARTUP_SECONDS", "1200"))
                while not ready.exists():
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(f"π0.5 worker did not start. See {log.name}")
                    time.sleep(0.1)
                client = Client(socket, identity)
                yield client, identity_metadata
            finally:
                if client is not None:
                    client.close()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()

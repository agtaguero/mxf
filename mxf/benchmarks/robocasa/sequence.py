"""Run the pinned RoboCasa evaluator's consecutive Gym resets for one task."""

import argparse
from contextlib import closing, ExitStack
import json
from pathlib import Path
import socket
import subprocess
import tempfile

import numpy as np

from mxf.paths import ROOT
from mxf.records import write_json
from mxf.runtime.runner import command, read
from .evaluation import NativeDrawer, open_policy, rollout
from .reset import native_protocol, verify_native_case, verify_protocol
from .sampling import global_rng, make_kitchen, ordered_counter_regions, restore_reset_rng
from .scoring import send, source_rules


def native_sequence(args):
    first = args.folder / "episode-000/scene"
    first.mkdir(parents=True)
    if args.previous:
        start = read(args.folder, "stream-in.json")["environment"]
    else:
        np.random.seed(args.seed)
        start = global_rng()
    write_json(args.folder / "sampling-start.json", start)
    with closing(NativeDrawer(first, args.seed, task=args.task, split=args.split,
                              capture_rng=True, global_state=start)) as env:
        with open_policy(args.binding, args.folder / "native-policy.log") as policy:
            if args.previous:
                policy.restore_state(read(args.folder, "stream-in.json")["native"])
            for slot in range(args.episodes):
                episode = args.folder / f"episode-{slot:03}"
                args.work = episode / "scene"
                if slot:
                    args.work.mkdir(parents=True)
                    env.reset(args.work, args.seed, args.split, args.task, capture_rng=True)
                output = episode / "native"
                output.mkdir()
                rollout(env, args, output, shared_policy=policy)
    write_json(args.folder / "sampling-after.json", global_rng())


def target_episode(args, gym, episode, prior):
    scene = read(episode / "scene", "scene.json")
    restore_reset_rng(gym, read(episode / "scene", "reset-rng.json"))
    with ordered_counter_regions(replay=read(episode / "scene", "reset-regions.json")):
        obs, _ = gym.reset()
    wrapper = gym.unwrapped
    verify_protocol(scene, native_protocol(wrapper.env, args.task, obs["annotation.human.task_description"]))
    output = episode / "motrixsim"
    state = output / "policy-state.json"
    if (output / "result.json").is_file():
        verify_native_case(wrapper.env, scene)
        write_json(state, read(output)["policy_stream"]["after"])
        return state
    if output.exists():
        interrupted = Path(tempfile.mkdtemp(prefix="interrupted-", dir=episode))
        output.rename(interrupted / output.name)
    host, child = socket.socketpair()
    with host, child, source_rules(wrapper, scene) as score:
        argv, env = command("motrix", "mxf.benchmarks.robocasa.evaluation", "motrixsim",
                            "--task", args.task, "--seed", args.seed, "--split", args.split,
                            "--work", episode / "scene", "--output", output, "--binding", args.binding,
                            "--score-fd", child.fileno(), *(["--prior-policy-state", prior] if prior else []))
        with subprocess.Popen(argv, env=env, cwd=ROOT, pass_fds=(child.fileno(),)) as proc:
            child.close()
            try:
                with host.makefile("rwb") as stream:
                    send(stream, {k: scene[k] for k in ("xml_sha256", "initial_state_sha256")})
                    for line in stream:
                        send(stream, score(json.loads(line)))
                if proc.wait():
                    raise subprocess.CalledProcessError(proc.returncode, argv)
            finally:
                if proc.poll() is None:
                    proc.kill()
    write_json(state, read(output)["policy_stream"]["after"])
    return state


def target_sequence(args):
    start = read(args.folder, "sampling-start.json")
    with ExitStack() as files:
        draws = read(args.folder / "episode-000/scene", "constructor-regions.json")
        with ordered_counter_regions(replay=draws):
            gym = files.enter_context(make_kitchen(args.task, args.split, args.seed, global_state=start, native_sampling=True))
        prior = None
        if args.previous:
            prior = args.folder / "motrix-policy-in.json"
            write_json(prior, read(args.folder, "stream-in.json")["motrixsim"])
        for slot in range(args.episodes):
            prior = target_episode(args, gym, args.folder / f"episode-{slot:03}", prior)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=("mujoco", "motrixsim"))
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--previous", action="store_true")
    p.set_defaults(binding=ROOT / "locks/robocasa/policy.json", prior_policy_state=None, score_fd=None,
                   staged_prompts=False, rgb_renderer="mujoco")
    args = p.parse_args()
    (native_sequence if args.engine == "mujoco" else target_sequence)(args)

"""Run the registered kitchen task's post-action hooks on state supplied by MotrixSim."""

import argparse
from contextlib import contextmanager
from mxf.runtime.mjcf import bundle_xml
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np


class MeasuredContacts:
    def __init__(self, native):
        self.native = native
        self.contact = []

    @property
    def ncon(self):
        return len(self.contact)

    def __getattr__(self, name):
        return getattr(self.native, name)


def send(stream, value):
    stream.write(json.dumps(value, allow_nan=False, separators=(",", ":")).encode() + b"\n")
    stream.flush()


def receive(stream):
    line = stream.readline()
    if not line:
        raise EOFError("Kitchen scoring channel closed")
    return json.loads(line)


def original_action(wrapper, action):
    from robocasa.utils.env_utils import convert_action
    commands = wrapper.key_converter.unmap_action(convert_action(np.asarray(action)))
    robot = wrapper.env.robots[0]
    cc = robot.composite_controller
    result = np.zeros(cc.action_limits[0].shape)
    for part, (left, right) in cc._action_split_indexes.items():
        result[left:right] = commands.pop(robot.robot_model.naming_prefix + part)
    if commands:
        result[-1] = np.asarray(commands.pop(robot.robot_model.naming_prefix + "base_mode")).item()
    if commands:
        raise ValueError("Unmapped original kitchen action")
    return result


@contextmanager
def source_rules(wrapper, scene):
    import mujoco
    from mxf.benchmarks.robocasa.evaluation import digest

    env = wrapper.env
    sim = env.sim
    if (hashlib.sha256(bundle_xml(sim.model.get_xml()).encode()).hexdigest() != scene["xml_sha256"] or
            digest(np.asarray(sim.get_state().flatten(), dtype="<f8")) != scene["initial_state_sha256"]):
        raise ValueError("Original task reconstruction differs from the sampled MotrixSim case")
    model, data = sim.model._model, sim.data._data
    measured = MeasuredContacts(sim.data)

    def forward():
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)

    geom_ids = {sim.model.geom_id2name(i): i for i in range(model.ngeom)}
    geom_ids.pop(None, None)
    # A native differential packet can include an unnamed geometry. Its
    # integer ID belongs to the original model bound above by its XML digest.
    geom_ids.update({i: i for i in range(model.ngeom) if sim.model.geom_id2name(i) is None})
    names = list(scene["joints"])
    pos_ids, vel_ids = [], []
    for name in names:
        joint = model.joint(name)
        start, vel = int(joint.qposadr[0]), int(joint.dofadr[0])
        pos_ids.extend(range(start, start + len(scene["joints"][name]["qpos"])))
        vel_ids.extend(range(vel, vel + len(scene["joints"][name]["qvel"])))
    if sorted(pos_ids) != list(range(model.nq)) or sorted(vel_ids) != list(range(model.nv)):
        raise ValueError("Incomplete kitchen state mapping")

    def score(packet):
        data.qpos[pos_ids] = packet["position"]
        data.qvel[vel_ids] = packet["velocity"]
        measured.contact = [SimpleNamespace(geom1=geom_ids[a], geom2=geom_ids[b]) for a, b in packet["contacts"]]
        forward()
        # Gym calls Kitchen._post_action and subsequently obtains success again.
        # Stateful tasks and appliances depend on both calls and their order.
        env.timestep += 1
        env.cur_time += env.control_timestep
        data.time += env.control_timestep
        action = original_action(wrapper, packet["action"])
        before = data.qpos.copy()
        _, done, _ = env._post_action(action)
        success = bool(env._check_success())
        changed = {}
        if not np.array_equal(before, data.qpos):
            for name in names:
                value = data.joint(name).qpos
                start = model.joint(name).qposadr[0]
                if not np.array_equal(value, before[start:start + len(value)]):
                    changed[name] = value.tolist()
        return {"success": success, "done": bool(done), "fixture_joints": changed}

    original_data, original_forward = sim.data, sim.forward
    sim.data, sim.forward = measured, forward
    try:
        yield score
    finally:
        sim.data, sim.forward = original_data, original_forward


def serve(args, stream):
    import gymnasium as gym
    import robocasa  # noqa: F401

    scene = json.loads((args.work / "scene.json").read_text())
    np.random.seed(scene["seed"])
    gym_env = gym.make(f"robocasa/{scene['task']}", split=scene["split"], seed=scene["seed"])
    try:
        gym_env.reset()
        with source_rules(gym_env.unwrapped, scene) as score:
            send(stream, {"ready": True})
            for line in stream:
                send(stream, score(json.loads(line)))
    finally:
        gym_env.close()


class MeasuredKitchenScore:
    def __init__(self, env, score):
        self.score = score
        self.env = env
        self.names = tuple(env.config["joints"])
        self.geoms = tuple(env.model.geom_names)
        env.model.reports.contacting_geoms = True
        self.last = {}
        self.last_contact_pairs = None
        self.steps = 0
        self.fixture_writes = 0

    def step(self, action):
        env = self.env
        state = env.joint_state()
        contacts = env.model.get_contact_query(env.data)
        pairs = []
        for i, first in enumerate(self.geoms):
            for j in contacts.contacting_geoms(i):
                if j > i:
                    if not first or not self.geoms[j]:
                        raise ValueError("Unmapped unnamed kitchen contact")
                    pairs.append((first, self.geoms[j]))
        self.last_contact_pairs = pairs
        result = self.score({
            "position": np.concatenate([state[k]["qpos"] for k in self.names]).tolist(),
            "velocity": np.concatenate([state[k]["qvel"] for k in self.names]).tolist(),
            "contacts": pairs, "action": np.asarray(action).tolist(),
        })
        for name, values in result["fixture_joints"].items():
            joint = env.model.get_joint(name)
            joint.set_dof_pos(env.data, np.asarray(values))
        if result["fixture_joints"]:
            env.model.forward_kinematic(env.data)
        self.steps += 1
        self.fixture_writes += len(result["fixture_joints"])
        self.last = {"original_success": result["success"], "contact_pairs": len(pairs),
                     "source_post_actions": self.steps, "fixture_joint_writes": self.fixture_writes}
        return result["success"], result["done"]


class StreamKitchenScore(MeasuredKitchenScore):
    """Score in the original Gym instance that produced this sequential reset."""

    def __init__(self, env, fd):
        with socket.socket(fileno=fd) as channel:
            self.stream = channel.makefile("rwb")
        try:
            if receive(self.stream) != {k: env.config[k] for k in ("xml_sha256", "initial_state_sha256")}:
                raise ValueError("Sequential kitchen scorer belongs to a different initial state")
            super().__init__(env, self.request)
        except BaseException:
            self.close()
            raise

    def request(self, packet):
        send(self.stream, packet)
        return receive(self.stream)

    def close(self):
        self.stream.close()


class KitchenScore(MeasuredKitchenScore):
    def __init__(self, env, folder, python, log):
        super().__init__(env, self.request)
        host, child = socket.socketpair()
        try:
            with log.open("x") as stderr:
                self.process = subprocess.Popen(
                    [str(python), "-B", "-m", "mxf.benchmarks.robocasa.scoring", str(folder.resolve()), str(child.fileno())],
                    pass_fds=(child.fileno(),), stdout=stderr, stderr=subprocess.STDOUT,
                )
            host.settimeout(240)
            self.stream = host.makefile("rwb")
        finally:
            host.close()
            child.close()
        try:
            if receive(self.stream) != {"ready": True}:
                raise ValueError("Unexpected kitchen scorer handshake")
        except BaseException:
            self.close()
            raise RuntimeError(f"Original kitchen task failed to initialize. See {log}")

    def request(self, packet):
        send(self.stream, packet)
        return receive(self.stream)

    def close(self):
        try:
            self.stream.close()
        finally:
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("fd", nargs="?", type=int)
    parser.add_argument("--sample")
    parser.add_argument("--split", choices=("pretrain", "target"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.sample:
        from mxf.benchmarks.robocasa.evaluation import NativeDrawer

        args.work.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.work.parent) as tmp:
            case = Path(tmp) / "scene"
            case.mkdir()
            env = NativeDrawer(case, args.seed, task=args.sample, split=args.split)
            env.close()
            case.rename(args.work)
    else:
        with socket.socket(fileno=args.fd) as channel, channel.makefile("rwb") as stream:
            serve(args, stream)

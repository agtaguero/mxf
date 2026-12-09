"""Run the registered kitchen task's post-action hooks on state supplied by MotrixSim."""

import argparse
from contextlib import contextmanager
from mxf.benchmarks.robocasa.reset import native_protocol, native_reset, reset_digest, verify_native_case, verify_protocol
from mxf.benchmarks.robocasa.water import water_site_names
from mxf.records import write_json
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

    env = wrapper.env
    sim = env.sim
    verify_native_case(env, scene)
    expected = scene.get("reset_state_sha256")
    if "initial_ctrl" in scene:
        named = reset_digest(scene)
        if expected is not None and named != expected:
            raise ValueError("Named kitchen reset differs from the recorded controller state")
        expected = named
    if expected is not None and reset_digest(native_reset(env)) != expected:
        raise ValueError("Original kitchen joint or controller reset differs")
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
    water_ids = {name: sim.model.site_name2id(name)
                 for name in water_site_names(names).intersection(sim.model.site_names)}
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
        water = {name: {"alpha": float(model.site_rgba[i, 3]), "radius": float(model.site_size[i, 0])}
                 for name, i in water_ids.items()}
        return {"success": success, "done": bool(done), "fixture_joints": changed, "sink_water": water}

    original_data, original_forward = sim.data, sim.forward
    sim.data, sim.forward = measured, forward
    try:
        yield score
    finally:
        sim.data, sim.forward = original_data, original_forward


def serve(args, stream):
    from mxf.benchmarks.robocasa.sampling import make_kitchen

    scene = json.loads((args.work / "scene.json").read_text())
    gym_env = make_kitchen(scene["task"], scene["split"], scene["seed"])
    try:
        observation, _ = gym_env.reset()
        verify_protocol(scene, native_protocol(gym_env.unwrapped.env, scene["task"],
                                               observation["annotation.human.task_description"]))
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
        self.geoms = env.contact_names
        env.model.reports.contacting_geoms = True
        self.last = {}
        self.last_contact_pairs = None
        self.steps = 0
        self.fixture_writes = 0

    def step(self, action):
        env = self.env
        state = env.joint_state()
        contacts = env.model.get_contact_query(env.data)
        pairs = set()
        for i, first in enumerate(self.geoms):
            for j in contacts.contacting_geoms(i):
                if j > i:
                    if first in (None, "") or self.geoms[j] in (None, ""):
                        raise ValueError("Unmapped unnamed kitchen contact")
                    pairs.add(tuple(sorted((first, self.geoms[j]), key=str)))
        pairs = sorted(pairs, key=lambda pair: tuple(map(str, pair)))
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
        if result["sink_water"].keys() != env.water.state.keys():
            raise ValueError("Native and MotrixSim sink water sites differ")
        env.water.state.update(result["sink_water"])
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
    parser.add_argument("--reset-output", type=Path)
    parser.add_argument("--split", choices=("pretrain", "target"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.reset_output:
        from mxf.benchmarks.robocasa.diagnostics.preflight import headless_env

        scene = json.loads((args.work / "scene.json").read_bytes())
        with headless_env(scene["task"], scene["split"], scene["seed"]) as wrapped:
            observation, _ = wrapped.reset()
            env = wrapped.unwrapped.env
            verify_native_case(env, scene)
            protocol = native_protocol(env, scene["task"], observation["annotation.human.task_description"])
            write_json(args.reset_output, {**native_reset(env), **protocol, "xml_sha256": scene["xml_sha256"],
                                          "initial_state_sha256": scene["initial_state_sha256"]})
    elif args.sample:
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

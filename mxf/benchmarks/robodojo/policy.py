"""Drive live X5 physics from the frozen RoboDojo XPolicyLab policy service."""

from contextlib import contextmanager, ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

import numpy as np

from mxf.benchmarks.robodojo.reward import live_reward
from mxf.benchmarks.robodojo.views import CAMERAS, camera_receipt, live_views


ARMS = ("left_arm", "right_arm")
KEYS = tuple(key for arm in ("left", "right") for key in (arm + "_arm_joint_state", arm + "_ee_joint_state"))


def client_worker(source, port, instruction, task):
    """Use the pinned WebSocket modules in their own Python installation."""
    sys.path[:0] = [str(source), str(Path(source) / "XPolicyLab")]
    from client_server.ws.model_client import WsModelClient

    response = sys.stdout
    sys.stdout = sys.stderr
    with WsModelClient(url=f"ws://127.0.0.1:{int(port)}", evaluation_id="mxf-motrixsim",
                       trial_id=task, max_connect_seconds=300) as client:
        client.call(func_name="reset")
        print(json.dumps({"ready": True}), file=response, flush=True)
        while header := sys.stdin.buffer.read(4):
            size, = struct.unpack(">I", header)
            if not 0 < size <= 4 * 1024 * 1024:
                raise ValueError("RoboDojo observation frame is larger than the three RGB inputs")
            payload = sys.stdin.buffer.read(size)
            if len(payload) != size:
                raise EOFError("Partial RoboDojo observation")
            with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                obs = {
                    "data_format_version": "v1.0", "env_idx": 0, "instruction": instruction,
                    "state": dict(zip(KEYS, np.split(data["state"], (6, 7, 13)), strict=True)),
                    "vision": {name: {"color": data[name]} for name in CAMERAS},
                }
            client.call(func_name="update_obs", obs=obs)
            actions = client.call(func_name="get_action")
            chunk = [np.concatenate([action[key] for key in KEYS]).tolist() for action in actions]
            print(json.dumps({"actions": chunk}, allow_nan=False), file=response, flush=True)


@contextmanager
def policy_client(args, instruction, task):
    from mxf.paths import runtime_python

    runtime = runtime_python(args.project_root, "policy-robodojo")
    source = args.source
    command = [str(runtime), "-B", "-m", "mxf.benchmarks.robodojo.policy", str(source), str(args.policy_port), instruction, task]
    with (args.output / "policy-client.log").open("x") as log:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                              env={**os.environ, "PYTHONPATH": str(args.project_root)}) as child:
            try:
                ready = child.stdout.readline()
                if not ready or not json.loads(ready).get("ready"):
                    raise RuntimeError("RoboDojo XPolicyLab client failed to connect")

                def predict(state, frames):
                    packet = io.BytesIO()
                    np.savez(packet, state=state, **frames)
                    payload = packet.getbuffer()
                    child.stdin.write(struct.pack(">I", len(payload)))
                    child.stdin.write(payload)
                    child.stdin.flush()
                    line = child.stdout.readline()
                    if not line:
                        raise RuntimeError("RoboDojo policy client disconnected")
                    actions = np.asarray(json.loads(line)["actions"], dtype=np.float32)
                    if actions.shape != (50, 14) or not np.isfinite(actions).all():
                        raise ValueError("Expected a finite RoboDojo 50 by 14 action chunk")
                    return actions

                yield predict
            finally:
                child.stdin.close()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


class JointActions:
    """The two X5 commands use the source robot's joint indices and control cadence."""

    def __init__(self, controller, reference, source):
        import yaml

        self.controller = controller
        self.robots = reference["robots"]
        config = yaml.safe_load((source / "Assets/Robots/x5/robot_config.yml").read_text())
        self.low, self.high = config["gripper_scale"]
        self.sign = config["gripper_move"]["sign"]
        _, self.multiplier, self.bias = config["gripper_move"]["mimic"]
        self.committed = dict(reference.get("last_commanded_gripper", {}))
        rate = reference["dt"] * reference["control_hz"]
        self.substeps = round(1 / rate)
        if self.substeps <= 0 or not np.isclose(self.substeps * rate, 1):
            raise ValueError("RoboDojo control interval must span complete physics ticks")

    def state(self):
        state = []
        for side in ARMS:
            spec = self.robots[side]
            joints = self.controller.read_joints(side)
            primary = self.committed.get(side)
            if primary is None:
                primary = self.controller.targets[side][spec["gripper_indices"][0]]
            opening = (primary - self.low) / (self.high - self.low) if self.sign == 1 else (self.high - primary) / (self.high - self.low)
            state.extend([*joints[spec["arm_indices"]], float(opening)])
        return state

    def apply(self, action):
        if getattr(self.controller, "placement", None) is not None:
            self.controller.placement.begin_action()
        goals = dict(zip(ARMS, np.asarray(action).reshape(2, 7), strict=True))
        measured = {side: self.controller.read_joints(side) for side in ARMS}
        starts = {side: self.committed.get(side) for side in ARMS}
        interpolation = int(np.floor(self.substeps * .8))
        for i in range(self.substeps):
            blend = (i + 1) / (interpolation + 1) if i < interpolation else 1.
            for side in ARMS:
                indices = self.robots[side]["arm_indices"]
                finger, mimic = self.robots[side]["gripper_indices"]
                start = measured[side][finger] if starts[side] is None else starts[side]
                opening = np.clip(goals[side][6], 0, 1)
                goal = self.low + (opening if self.sign == 1 else 1 - opening) * (self.high - self.low)
                position = np.clip(start + blend * (goal - start), self.low, self.high)
                actual = self.controller.read_joints(side)[finger]
                maximum = .2 * (self.high - self.low)
                position = actual + np.clip(position - actual, -maximum, maximum)
                target = self.controller.targets[side]
                target[indices] = measured[side][indices] + blend * (goals[side][:6] - measured[side][indices])
                target[finger], target[mimic] = position, position * self.multiplier + self.bias
                if side in self.committed:
                    self.committed[side] = float(position)
            self.controller.tick()


def release_board_player(args, controller, reference):
    """Release only the player's piece. The original opponent chooses and executes the reply."""
    proof = json.loads((args.reference / "support-board-differential.json").read_text())
    placed = next(row for row in proof["cases"] if row["case"] == "player_placed")
    pose = np.array(placed["poses_wxyz"]["player_piece0"])
    pose[2] = controller.fixed_objects["checkerboard"][2] + .055
    path = reference["objects"]["player_piece0"]["prim_path"]
    joint = next(j for j in controller.model.floating_bases if j.name == path)
    data = controller.data
    pos, vel = data.dof_pos.copy(), data.dof_vel.copy()
    pos[joint.dof_pos_indices], vel[joint.dof_vel_indices] = pose[[0, 1, 2, 4, 5, 6, 3]], 0.
    data.reset(controller.model, pos, vel, forward_kinematic=True, reset_overrides=False)
    return {"player_release_wxyz": pose, "expected_move": placed["native"]["support_move"]}


def control_probe(args, controller, reference):
    policy = JointActions(controller, reference, args.source)
    initial = np.asarray(policy.state())
    steps = []
    support = getattr(controller, "support", None)
    limit = 2 if support is None or support.bank is not None else (support.total + policy.substeps - 1) // policy.substeps
    board = None
    try:
        with live_reward(args, controller, [policy.low, policy.high]) as score:
            if getattr(args, "board_reply", False):
                if support is None or support.bank is None:
                    raise ValueError("The board reply requires an original reactive trajectory bank")
                board = release_board_player(args, controller, reference)
                # Allow a second for the released player piece to settle and trigger the original query.
                limit = int(np.ceil(max(support.bank.sizes.values()) / policy.substeps) + np.ceil(reference["control_hz"]))
            for index in range(limit):
                action = initial.copy()
                if board:
                    action[[6, 13]] = 1.
                elif index < 2 and support is None:
                    direction = 1. if index == 0 else -1.
                    action[[0, 7]] += [.04 * direction, -.04 * direction]
                    action[[6, 13]] = [.65, .8] if index == 0 else [.9, .55]
                policy.apply(action)
                result = score(False)
                if support is not None:
                    support.accept_decision(result)
                steps.append({"action": action, "state": policy.state(), "physics_step": controller.step_count, **result,
                              **({"placement": controller.placement.frame()} if controller.placement else {})})
                if result["success"] or result["task_failed"] or result.get("support_stability", {}).get("checked"):
                    break
            if board:
                if (support.move != board["expected_move"] or support.cursor != support.total or
                        steps[-1]["support_stability"] != {"checked": True, "candidate_unstable": False}):
                    raise ValueError("The original stability check did not accept the physical board reply")
                board["opponent_pose_xyzw"] = controller.bowls["opponent_piece0"].get_pose(controller.data)
    except (KeyError, OSError, ValueError, RuntimeError, FloatingPointError) as error:
        reason = f"{type(error).__name__}: {error}"
        log = args.output / "reward.log"
        if log.is_file():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 16384))
                lines = stream.read().decode(errors="replace").splitlines()
            reason = next((s for s in reversed(lines) if re.match(r"^[\w.]+(?:Error|Exception):", s)), reason)
        return {"status": "failed", "initial": initial, "steps": steps, "error": reason[:450]}
    return {"status": "executed", "initial": initial, "steps": steps, "physics_ticks_per_action": policy.substeps,
            **({"board_reply": board} if board else {})}


def evaluate(args, controller, reference, camera_specs):
    import imageio.v2 as imageio

    protocol = JointActions(controller, reference, args.source)
    native_horizon = reference["native_horizon"]
    horizon = native_horizon
    if args.policy_max_actions is not None:
        horizon = min(horizon, args.policy_max_actions)
    hz = reference["control_hz"]
    instruction = reference.get("instruction") or (
        "Stack the three bowls together." if reference["task"] == "stack_bowls" else None
    )
    if not instruction:
        raise ValueError("This layout needs an instruction resolved by the native description manager")
    count = forwards = 0
    end_reason = None
    with (live_views(controller.model, controller.data, args.output) as (capture, cameras),
          live_reward(args, controller, [protocol.low, protocol.high]) as score,
          policy_client(args, instruction, reference["task"]) as predict,
          (args.output / "policy-steps.jsonl").open("x") as trace, ExitStack() as videos):
        names = CAMERAS if getattr(args, "official_videos", False) else ("episode",)
        writers = {name: videos.enter_context(imageio.get_writer(
            args.output / f"{name}.mp4", fps=hz, codec="libx264", macro_block_size=1,
            output_params=["-threads", "1"])) for name in names}
        while end_reason is None:
            frames = capture()
            state = protocol.state()
            vector = np.asarray(state, dtype=np.float32)
            if forwards == 0:
                first_cameras = camera_receipt(frames, cameras, controller.data, camera_specs, args.output)
                if "episode" not in writers:
                    for name in CAMERAS:
                        writers[name].append_data(frames[name])
            action_chunk = predict(vector, frames)
            forwards += 1
            trace.write(json.dumps({
                "type": "forward", "forward": forwards, "control_step": count, "state": state,
                "images": {name: hashlib.sha256(rgb.tobytes()).hexdigest() for name, rgb in frames.items()},
                "action_chunk_sha256": hashlib.sha256(action_chunk.astype("<f4").tobytes()).hexdigest(),
            }) + "\n")
            for action in action_chunk:
                protocol.apply(action)
                count += 1
                reward = score(count == native_horizon)
                if controller.support is not None:
                    controller.support.accept_decision(reward)
                if reward.get("support_stability", {}).get("candidate_unstable"):
                    from mxf.records import write_json
                    write_json(args.output / "candidate-rejected.json", {
                        "benchmark": "robodojo", "task": reference["task"], "seed": reference["seed"], "layout": reference["layout"],
                        "layout_sha256": reference["layout_sha256"], "physics_ticks": controller.step_count,
                        "control_step": count, "support": controller.support.frame(),
                        "hook_source_sha256": reference["support_queue"]["original_hook_source_sha256"],
                        "reason": "original_support_arm_stability_callback_rejected_layout"})
                    raise ValueError("Original support-arm stability check excluded this evaluation candidate")
                if reward["success"]:
                    end_reason = "success"
                elif reward["task_failed"]:
                    end_reason = "task_failure"
                elif count == horizon:
                    end_reason = "horizon" if count == native_horizon else "engineering_budget"
                trace.write(json.dumps({"type": "action", "control_step": count, "action": action.tolist(),
                                        **({"placement": controller.placement.frame()} if controller.placement else {}),
                                        **reward, "physics_step": controller.step_count}) + "\n")
                views = capture()
                if "episode" in writers:
                    writers["episode"].append_data(np.concatenate([views[name] for name in CAMERAS], axis=1))
                else:
                    for name in CAMERAS:
                        writers[name].append_data(views[name])
                if end_reason is not None:
                    break
            trace.flush()
    return {
        "mode": "independent_policy", "policy_identity": args.policy_sha256,
        "joint_observation": "measured_arm_and_committed_gripper", "initial_cameras": first_cameras,
        "policy_forwards": forwards, "policy_action_count": count, "horizon": horizon,
        "steps": controller.step_count, "first_success_at": count if reward["success"] else None,
        "end_reason": end_reason, **reward, "native_horizon": native_horizon,
        "scorer": "RoboDojo.RewardManager", "instruction": instruction, "rgb_renderer": "motrixsim",
        "source_revision": reference.get("source_revision"), "contact_pairs_seen": sorted(controller.contacted_pairs),
        "gripper_interpolation_origin": "last_committed" if protocol.committed else "measured",
        **({"bowl_metrics": controller.measures()} if reference["task"] == "stack_bowls" else {}),
    }


if __name__ == "__main__":
    client_worker(*sys.argv[1:])

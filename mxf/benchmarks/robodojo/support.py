"""Dispatch a Verified support trajectory on the same physics/action boundaries as EvalEnv."""

import inspect
from pathlib import Path

import numpy as np

from mxf.records import file_sha256


def validate_candidate_rejection(rejected, native, config, variant, candidate, source):
    queue_info = native["support_queue"]
    frames = rejected["support"]
    total = (native["support_move_bank"]["physics_ticks"].get(frames.get("move"))
             if "support_move_bank" in native else queue_info["ticks"])
    if (rejected.get("reason") != "original_support_arm_stability_callback_rejected_layout" or
            (rejected["task"], rejected["seed"], rejected["layout"]) != (config, variant, candidate) or
            rejected["layout_sha256"] != native["layout_sha256"] or
            rejected["hook_source_sha256"] != file_sha256(source / f"task/RoboDojo/tasks/{config}.py") or
            not total or not frames["queried"] or (frames["consumed"], frames["remaining"]) != (total, 0)):
        raise ValueError("The support-arm exclusion does not belong to this released candidate")


SINGLE_TRAJECTORY = {"imitate_sorting_sequence": "ImitateSortingSequenceCommon", "make_kong": "MakeKongCommon"}


def supports_fixed_schedule(reference):
    record = reference.get("support_queue", {})
    return (reference["task"] in SINGLE_TRAJECTORY and record.get("original_hook_source_sha256") is not None and
            "initial_commands" in record and
            set(reference.get("interactive_action_hooks", ())) == {"query_support_arm_traj", "check_support_arm_stable"})


def supports_reactive_schedule(reference):
    return (reference["task"] == "play_tic_tac_toe" and "support_move_bank" in reference and
            "initial_commands" in reference.get("support_queue", {}) and
            set(reference.get("interactive_action_hooks", ())) == {"query_support_arm_traj", "check_support_arm_stable"})


class MoveBank:
    def __init__(self, directory, reference):
        receipt = reference["support_move_bank"]
        self.path = directory / "support-reactive-bank.npz"
        self.sizes = receipt["physics_ticks"]
        self.widths = reference["support_queue"]["widths"]
        if (file_sha256(self.path) != receipt["sha256"] or set(self.sizes) != {f"p{i}_c{j}" for i in range(4) for j in range(9)}
                or receipt["original_env_seed"] != reference["layout"]):
            raise ValueError("The original board move bank belongs to a different case")

    def read(self, key, role):
        with np.load(self.path, allow_pickle=False) as packet:
            arrays = tuple(packet[f"{key}_{role}_{field}"] for field in ("position", "velocity"))
        if any(a.shape != (self.sizes[key], self.widths[role]) or not np.isfinite(a).all() for a in arrays):
            raise ValueError(f"Invalid original move {key}/{role}")
        return arrays


class SupportTrajectory:
    def __init__(self, controller, reference, directory):
        from mxf.benchmarks.robodojo.acceptance import support_readback
        support_readback(directory, reference)
        record = reference["support_queue"]
        self.side, self.total = record["arm"], record["ticks"]
        self.bank = MoveBank(directory, reference) if supports_reactive_schedule(reference) else None
        self.move = None
        if self.bank is None and (not self.total or (record["queries_before"], record["queries_after"]) != (0, 1)):
            raise ValueError("The single support trajectory was not queued at its original boundary")
        if self.bank is not None and (self.total, record["queries_before"], record["queries_after"]) != (0, 0, 0):
            raise ValueError("Unexpected opponent move before the first policy action")
        with np.load(directory / "support-initial-queue.npz", allow_pickle=False) as packet:
            self.positions = packet["arm_position"]
            self.velocities = packet["arm_velocity"]
            self.grippers = packet["gripper_position"]
            self.gripper_velocities = packet["gripper_velocity"]
        self.controller = controller
        spec = reference["robots"][self.side]
        self.arm, self.fingers = spec["arm_indices"], spec["gripper_indices"]
        self.scale, self.mimic = spec["gripper_scale"], spec["gripper_mimic"]
        drives = spec["drive_properties"]
        kp = np.asarray(drives["kp"])[self.arm]
        if not np.all(kp > 0):
            raise ValueError("Support arm requires a position drive with positive stiffness")
        self.kd_over_kp = np.asarray(drives["kd"])[self.arm] / kp
        previous = record["initial_commands"]
        self.initial_velocities = np.asarray(previous["arm"]["velocity"])
        # EvalEnv.run_eval queries once before the policy's first take_action.
        self.queried = self.bank is None
        self.cursor = 0
        self.effective = controller.targets[self.side].copy()
        self.controller.targets[self.side][self.arm] = previous["arm"]["position"]
        self.gripper_target = np.array(previous["gripper"]["position"], dtype=float)
        self.gripper_velocity = np.asarray(previous["gripper"]["velocity"], dtype=float)
        # MetaControl identifies normalized target grippers by this exact
        # suffix. The original support_ee0_joint_state carries both raw fingers.
        self.limit_gripper = record["control_keys"]["gripper"].endswith("ee_joint_state")
        self.measured_finger = None

    def tick(self):
        targets = self.controller.targets[self.side]
        velocity = self.initial_velocities
        if self.queried:
            if self.cursor < self.total:
                i = self.cursor
                targets[self.arm] = self.positions[i]
                self.gripper_target[:] = self.grippers[i]
                self.cursor += 1
            velocity = self.velocities[self.cursor - 1]
            self.gripper_velocity = self.gripper_velocities[self.cursor - 1]
        primary, mimic = self.fingers
        self.measured_finger = self.controller.read_joints(self.side)[primary]
        if self.limit_gripper:
            delta = .2 * (self.scale[1] - self.scale[0])
            value = self.measured_finger + np.clip(self.gripper_target[0] - self.measured_finger, -delta, delta)
            self.gripper_target[:] = value, value * self.mimic[0] + self.mimic[1]
        targets[[primary, mimic]] = self.gripper_target
        # A single force-limited PD drive applies kp*(q*-q) + kd*(v*-v).
        # Use its effective position reference so both terms share its force cap.
        self.effective[:] = targets
        self.effective[self.arm] += self.kd_over_kp * velocity

    def frame(self):
        return {"queried": self.queried, "consumed": self.cursor, "remaining": self.total - self.cursor if self.queried else 0,
                **({"move": self.move} if self.bank is not None else {})}

    def accept_decision(self, result):
        selected = result.get("support_move")
        if selected is None:
            return
        if self.bank is None or self.cursor != self.total or selected == self.move:
            raise ValueError("A support move replaced an unfinished or repeated trajectory")
        self.positions, self.velocities = self.bank.read(selected, "arm")
        self.grippers, self.gripper_velocities = self.bank.read(selected, "gripper")
        self.move, self.total, self.cursor, self.queried = selected, self.bank.sizes[selected], 0, True

    def trace(self):
        trace = {**self.frame(), "measured_primary_before": self.measured_finger,
                 "drive_commands": [float(a.get_ctrl(self.controller.data).item()) for a in self.controller.actuators[self.side]]}
        gripper = getattr(self.controller, "gripper_drive", None)
        if gripper is not None:
            for index, target in zip(self.fingers, gripper.target, strict=True):
                trace["drive_commands"][index] = float(target)
            trace["finger_drive"] = gripper.trace(self.controller.data)
        if hasattr(self.controller, "eef_links"):
            xyzw = self.controller.eef_links[self.side].get_pose(self.controller.data)
            trace["eef_wxyz"] = np.asarray(xyzw)[[0, 1, 2, 6, 3, 4, 5]]
        return trace


class OriginalSupportStability:
    """Run the upstream task's sample-exclusion callback on the live scored state."""

    def __init__(self, reference, state, source_mixin):
        record = reference["support_queue"]
        method = source_mixin.check_support_arm_stable
        if file_sha256(Path(inspect.getfile(method))) != record["original_hook_source_sha256"]:
            raise ValueError("The original support stability callback source differs")
        self.owner = object.__new__(source_mixin)
        self.owner.reward_manager = state.reward_manager
        self.owner.support_checked = [False]
        self.owner.mark_env_unstable = self.exclude
        if reference["task"] == "make_kong":
            self.owner.push = [record["stability_label"]]
        self.unstable = False
        self.total = record["ticks"]

    def exclude(self, env_idx):
        if env_idx != 0:
            raise ValueError("Unexpected support trajectory environment")
        self.unstable = True

    def check(self, frame):
        queried, consumed, remaining = frame["queried"], frame["consumed"], frame["remaining"]
        if (type(queried) is not bool or min(consumed, remaining) < 0 or
                consumed + remaining != (self.total if queried else 0)):
            raise ValueError("Invalid support trajectory cursor")
        self.owner.query_support_times = [int(queried)]
        self.owner.support_arm_action = [range(remaining)]
        self.owner.check_support_arm_stable(0)
        return {"checked": self.owner.support_checked[0], "candidate_unstable": self.unstable}


class OriginalBoardHooks:
    """Use the released move selector, random seed and placement check for each policy action."""
    def __init__(self, directory, reference, state, mixin):
        from types import SimpleNamespace
        from env.seeding import seed_everywhere
        record = reference["support_queue"]
        if file_sha256(Path(inspect.getfile(mixin.query_support_arm_traj))) != record["original_hook_source_sha256"]:
            raise ValueError("The opponent's original query or stability callback changed")
        self.bank = MoveBank(directory, reference)
        self.owner = object.__new__(mixin)
        self.owner.reward_manager = state.reward_manager
        self.owner.traj = [[{role: f"p{i}_c{j}" for role in ("arm", "eef")} for j in range(9)] for i in range(4)]
        self.owner._set_env_seed = lambda idx: seed_everywhere(record["original_env_seed"])
        self.owner.query_support_times, self.owner.pending_support_check = [0], [None]
        self.unstable = False
        self.owner.mark_env_unstable = self.exclude
        self.move = None

        def controls(role, *, env_idx, arm_tag, result, need_plan):
            if env_idx != 0 or arm_tag != record["arm"] or need_plan:
                raise ValueError("Unexpected original support planning request")
            q, v = self.bank.read(result, role)
            key = record["control_keys"][role]
            return ({key: {"position": p, "velocity": speed}} for p, speed in zip(q, v, strict=True))

        from functools import partial
        self.owner.robot_manager = SimpleNamespace(plan_ee=partial(controls, "arm"),
                                                  plan_endeffector_joint=partial(controls, "gripper"))

    def exclude(self, env_idx):
        if env_idx != 0:
            raise ValueError("Unexpected board environment")
        self.unstable = True

    def step(self, frame):
        total = self.bank.sizes[self.move] if self.move is not None else 0
        if (frame["move"] != self.move or frame["queried"] != (self.move is not None) or
                min(frame["consumed"], frame["remaining"]) < 0 or frame["consumed"] + frame["remaining"] != total):
            raise ValueError("The opponent and physics process disagree about the active move")
        before = self.owner.query_support_times[0]
        self.owner.support_arm_action = [range(frame["remaining"]) if frame["remaining"] else []]
        self.owner.query_support_arm_traj(0)
        selected = None
        if self.owner.query_support_times[0] != before:
            piece, cell = self.owner.pending_support_check[0]
            selected = f"p{piece}_c{cell}"
            if piece != before or len(self.owner.support_arm_action[0]) != self.bank.sizes[selected]:
                raise ValueError("The original opponent selected an incomplete or out-of-sequence move")
            self.move = selected
        pending = self.owner.pending_support_check[0]
        self.owner.check_support_arm_stable(0)
        checked = pending is not None and self.owner.pending_support_check[0] is None
        return {"support_move": selected, "support_stability": {"checked": checked, "candidate_unstable": self.unstable}}

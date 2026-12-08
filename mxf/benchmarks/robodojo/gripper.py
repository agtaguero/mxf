"""Resolve the reactive support gripper's force-limited PD drives at the contact timestep."""

import math

import numpy as np

from mxf.benchmarks.robodojo.conformance import robot_joint_path


class SupportGripper:
    def __init__(self, model, reference, side):
        self.side = side
        spec = reference["robots"][side]
        self.indices = spec["gripper_indices"]
        self.names = [spec["joint_names"][i] for i in self.indices]
        self.joints = [model.get_joint(robot_joint_path(spec, name)) for name in self.names]
        self.motors = [model.get_actuator(j.name + "_actuator") for j in self.joints]
        props = spec["drive_properties"]
        self.kp, self.kd, self.force_limits, self.speed_limits = (
            np.asarray(props[key], dtype=float)[self.indices] for key in ("kp", "kd", "max_force", "max_velocity"))
        root = spec["prim_path"].replace("env_.*", "env_0")
        masses = np.array([model.get_link(root + "/" + name).mass for name in spec["gripper_finger_links"]])
        if (len(masses) != len(self.joints) or not np.all(np.isfinite([masses, self.kp, self.kd, self.force_limits, self.speed_limits]))
                or np.any(masses <= 0) or np.any(self.kp <= 0) or np.any(self.kd < 0)
                or np.any(self.force_limits <= 0) or np.any(self.speed_limits <= 0) or any(m.typ != "motor" for m in self.motors)):
            raise ValueError("Invalid mass, gains or effort channels for the support fingers")
        # Semi-implicit Euler with explicit PD is stable for k*h² + 2*d*h < 4*m.
        h_limit = 4 * masses / (self.kd + np.sqrt(self.kd**2 + 4 * self.kp * masses))
        self.dt = reference["dt"]
        self.minimum = 2 ** max(0, math.floor(math.log2(self.dt / min(h_limit))) + 1)
        self.substeps = self.minimum
        self.momentum_limits = masses * self.speed_limits
        model.options.timestep = self.dt / self.minimum
        self.target = np.asarray(spec.get("joint_target", spec["joint_position"]), dtype=float)[self.indices].copy()
        self.target_velocity = np.array(reference["support_queue"]["initial_commands"]["gripper"]["velocity"], dtype=float)
        self.positions = np.asarray(spec["joint_position"], dtype=float)[self.indices].copy()
        self.velocities = np.asarray(spec["joint_velocity"], dtype=float)[self.indices].copy()

    def forces(self, data):
        for i, joint in enumerate(self.joints):
            self.positions[i] = joint.get_dof_pos(data).item()
            self.velocities[i] = joint.get_dof_vel(data).item()
        requested = self.kp * (self.target - self.positions) + self.kd * (self.target_velocity - self.velocities)
        return np.clip(requested, -self.force_limits, self.force_limits)

    def step(self, model, data):
        force = self.forces(data)
        # Resolve the force impulse before a velocity stop can cancel the
        # preload on a blocked finger. The native queue advances once per dt.
        needed = max(1., float(np.max(np.abs(force) * self.dt / self.momentum_limits)))
        self.substeps = max(self.minimum, 2 ** math.ceil(math.log2(needed)))
        model.options.timestep = self.dt / self.substeps
        for i in range(self.substeps):
            if i:
                force = self.forces(data)
            for motor, value in zip(self.motors, force, strict=True):
                motor.set_ctrl(data, float(value))
            model.step(data)
            # Contact impulses are applied after the actuator velocity stops.
            for joint, cap in zip(self.joints, self.speed_limits, strict=True):
                v = joint.get_dof_vel(data).item()
                if abs(v) > cap:
                    joint.set_dof_vel(data, math.copysign(cap, v))

    def trace(self, data):
        return {"substeps": self.substeps, "position": self.positions.copy(), "velocity": self.velocities.copy(),
                "target_velocity": self.target_velocity.copy(),
                "force_n": [m.get_ctrl(data).item() for m in self.motors]}

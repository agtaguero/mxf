"""A contact-driven positive control for the frozen RoboDojo stack_bowls layout."""

import numpy as np

from mxf.geometry import rotation
from mxf.geometry import from_rotvec, multiply


class BowlStack:
    def __init__(self, model, data, reference, *, fixed_objects, rim_depth, grasp_tilt, grasp, record_step,
                 impact_sensors=None, placement_sensors=None, gripper_drive=None):
        from motrixsim import ik
        from mxf.benchmarks.robodojo.conformance import robot_joint_path

        self.model, self.data = model, data
        self.gripper_drive = gripper_drive
        self.robots = reference["robots"]
        self.bowls = {label: model.get_link(record["prim_path"]) for label, record in reference["objects"].items()
                      if record.get("category", "Rigid") == "Rigid"}
        self.objects = reference["objects"]
        self.fixed_objects = {label: np.asarray(pose).tolist() for label, pose in fixed_objects.items()}
        self.object_joints = {label: {n: model.get_joint(j["path"]) for n, j in obj["articulation_joints"].items()}
                              for label, obj in reference["objects"].items() if obj.get("articulation_joints")}
        self.object_links = {label: {n: model.get_link(path) for n, path in obj["links"].items()}
                             for label, obj in reference["objects"].items() if obj.get("links")}
        self.paths = {side: spec["prim_path"].replace("env_.*", "env_0") for side, spec in self.robots.items()}
        self.joints = {
            side: [model.get_joint(robot_joint_path(spec, name)) for name in spec["joint_names"]]
            for side, spec in self.robots.items()
        }
        self.actuators = {
            side: [model.get_actuator(joint.name + "_actuator") for joint in joints]
            for side, joints in self.joints.items()
        }
        self.position_drives = {side: [(i, a) for i, a in enumerate(drives)
                                if gripper_drive is None or side != gripper_drive.side or i not in gripper_drive.indices]
                                for side, drives in self.actuators.items()}
        self.chains = {
            side: ik.IkChain(model, self.paths[side] + "/" + spec["eef_link"],
                             end_effector_offset=[0.153, 0, 0, 0, 0, 0, 1])
            for side, spec in self.robots.items()
        }
        self.solver = ik.DlsSolver(max_iter=240, tolerance=0.0004)
        self.home = {side: self.read_joints(side) for side in self.robots}
        self.eef_links = {side: model.get_link(self.paths[side] + "/" + spec["eef_link"])
                          for side, spec in self.robots.items()}
        self.home_pose = {side: link.get_pose(data) for side, link in self.eef_links.items()}
        self.targets = {side: np.array(spec.get("joint_target", self.home[side]), dtype=float)
                        for side, spec in self.robots.items()}
        self.support = None
        self.surface = None
        self.rim_depth = rim_depth
        self.grasp_tilt = grasp_tilt
        self.grasp = grasp
        self.dt = reference["dt"]
        self.step_count = 0
        from mxf.benchmarks.robodojo.contacts import ImpactMonitor, PlacementMonitor
        self.impact = ImpactMonitor(model, data, reference, impact_sensors) if impact_sensors else None
        self.placement = PlacementMonitor(model, data, reference, placement_sensors) if placement_sensors else None
        self.native_speed_limits = {side: np.asarray(spec["drive_properties"]["max_velocity"], dtype=float)
                                    for side, spec in self.robots.items() if "max_velocity" in spec.get("drive_properties", {})}
        self.velocity_indices = {side: [j.dof_vel_index for j in self.joints[side]] for side in self.native_speed_limits}
        self.peak_speeds = {side: np.zeros(len(limits)) for side, limits in self.native_speed_limits.items()}
        self.record_step = record_step
        self.stages = []
        self.model.reports.contacting_geoms = True
        self.geom_names = model.geom_names
        roots = tuple(spec["prim_path"].rstrip("/") + "/" for spec in self.objects.values())
        self.object_geom_ids = {i for i, name in enumerate(self.geom_names) if name and name.startswith(roots)}
        self.monitored_pairs = {tuple(sorted(p)) for p in reference.get("contact_pairs", [])}
        self.contacted_pairs = {tuple(sorted(p)) for p in reference.get("initial_contacts", [])}
        labels = {label for pair in self.monitored_pairs for label in pair}
        self.contact_geoms = {
            label: {i for i, name in enumerate(self.geom_names)
                    if name and name.startswith(self.objects[label]["prim_path"].rstrip("/") + "/")}
            for label in labels
        }
        if any(not ids for ids in self.contact_geoms.values()):
            raise ValueError("A monitored object has no MotrixSim geometry")
        self.fingers = {
            side: [idx for idx, name in enumerate(self.geom_names)
                   if name and name.startswith(path + "/") and
                   any("/" + finger + "/" in name for finger in self.robots[side].get("gripper_finger_links", ("link7", "link8")))]
            for side, path in self.paths.items()
        }

    def read_joints(self, side):
        return np.array([joint.get_dof_pos(self.data).item() for joint in self.joints[side]])

    def velocity_readback(self):
        return {side: {"limits": self.native_speed_limits[side], "peak_abs": peaks,
                       "max_excess": float(np.max(np.maximum(peaks - self.native_speed_limits[side], 0.)))}
                for side, peaks in self.peak_speeds.items()}

    def bowl_pos(self, name):
        return self.bowls[name].get_position(self.data)

    def tick(self):
        if self.support is not None:
            self.support.tick()
        for side, targets in self.targets.items():
            if self.support is not None and side == self.support.side:
                targets = self.support.effective
            for i, actuator in self.position_drives[side]:
                actuator.set_ctrl(self.data, float(targets[i]))
        before = self.impact.before_step() if self.impact else None
        if self.surface is not None:
            self.surface.before_step(self.data)
        if self.gripper_drive is None:
            self.model.step(self.data)
        else:
            self.gripper_drive.target[:] = self.support.gripper_target
            self.gripper_drive.target_velocity[:] = self.support.gripper_velocity
            self.gripper_drive.step(self.model, self.data)
        impacts = self.impact.after_step(before) if self.impact else []
        placements = self.placement.after_step() if self.placement else []
        if not np.isfinite(self.data.dof_pos).all() or not np.isfinite(self.data.dof_vel).all():
            raise FloatingPointError("RoboDojo rigid-body state became nonfinite")
        for side, indices in self.velocity_indices.items():
            np.maximum(self.peak_speeds[side], np.abs(self.data.dof_vel[indices]), out=self.peak_speeds[side])
        contacts = self.model.get_contact_query(self.data)
        for a, b in self.monitored_pairs - self.contacted_pairs:
            if any(self.contact_geoms[b].intersection(contacts.contacting_geoms(i)) for i in self.contact_geoms[a]):
                self.contacted_pairs.add((a, b))
        names = self.geom_names
        self.step_count += 1
        self.record_step({
            "step": self.step_count,
            "joint_targets": {side: value.copy() for side, value in self.targets.items()},
            **({"support": self.support.trace()} if self.support is not None else {}),
            **({"point_contacts": impacts} if self.impact else {}),
            **({"placement_contacts": placements} if self.placement else {}),
            "joint_position": {side: self.read_joints(side) for side in self.targets},
            **({"joint_velocity": {side: self.data.dof_vel[ids] for side, ids in self.velocity_indices.items()}}
               if self.velocity_indices else {}),
            "tcp": {side: chain.get_end_effector_pose(self.data) for side, chain in self.chains.items()},
            "bowls": {label: body.get_pose(self.data) for label, body in self.bowls.items()},
            "finger_contacts": {
                side: sorted({(names[i], names[j]) for i in geoms for j in contacts.contacting_geoms(i)
                              if j in self.object_geom_ids})
                for side, geoms in self.fingers.items()
            },
        })

    def move_joints(self, side, target, settling=65):
        start = self.targets[side].copy()
        target = np.asarray(target)
        duration = max(55, round(np.max(np.abs(target[:6] - start[:6])) / (1.1 * self.dt)))
        for i in range(1, duration + 1):
            phase = i / duration
            weight = phase**2 * (3 - 2 * phase)
            self.targets[side] = start + weight * (target - start)
            self.tick()
        for _ in range(settling):
            self.tick()

    def move(self, side, position, quat, stage):
        import motrixsim as mx

        scratch = mx.SceneData(self.model)
        scratch.reset(self.model, self.data.dof_pos, self.data.dof_vel, forward_kinematic=True)
        chain = self.chains[side]
        pose = np.asarray([*position, *quat], dtype=np.float32)
        solution = self.solver.solve(chain, scratch, pose)
        self.stages.append({
            "stage": stage, "start_step": self.step_count, "side": side, "tcp_target": pose,
            "ik_residual": float(solution[1]),
        })
        if not np.isfinite(solution).all() or solution[1] > 0.008:
            return False
        target = self.targets[side].copy()
        target[:6] = solution[2:]
        self.move_joints(side, target)
        actual = chain.get_end_effector_pose(self.data)
        self.stages[-1]["tcp_position_error_m"] = float(np.linalg.norm(actual[:3] - pose[:3]))
        self.stages[-1]["end_step"] = self.step_count
        return True

    def grip(self, side, value, stage):
        self.stages.append({"stage": stage, "start_step": self.step_count, "side": side})
        target = self.targets[side].copy()
        target[-2:] = value
        self.move_joints(side, target)
        self.stages[-1]["end_step"] = self.step_count

    def run(self):
        for _ in range(100):
            self.tick()
        for label, side, support in (("bowl1", "left_arm", "bowl0"), ("bowl2", "right_arm", "bowl1")):
            pose = self.bowls[label].get_pose(self.data)
            bowl = pose[:3].copy()
            yaw = 0 if side == "left_arm" else np.pi
            tool = multiply(from_rotvec(np.array([0.0, 0.0, yaw])),
                            from_rotvec(np.array([0.0, np.pi / 2, 0.0])))
            tool = multiply(from_rotvec(np.array([self.grasp_tilt, 0.0, 0.0])), tool)
            if self.grasp == "tangent":
                tool = from_rotvec(np.array([0.0, 0.0, np.pi / 2]))
                lateral = -0.055 if side == "left_arm" else 0.055
                rim = bowl + rotation(pose[3:]) @ [lateral, -0.012, 0.018 - self.rim_depth]
                entry = rim + [0, -0.085, 0.04]
                self.grip(side, 0.022, "match_rim_width")
            elif self.grasp == "side":
                tool = multiply(from_rotvec(np.array([0.0, 0.0, np.pi / 2])),
                                from_rotvec(np.array([np.pi / 2, 0.0, 0.0])))
                rim = bowl + rotation(pose[3:]) @ [0, -0.055, 0.015 - self.rim_depth]
                entry = rim + [0, -0.07, 0.02]
                self.grip(side, 0.019, "match_rim_width")
            else:
                rim = bowl + rotation(pose[3:]) @ [0, -0.056, 0.025 - self.rim_depth]
                entry = rim + [0, 0, 0.11]
            if not self.move(side, entry, tool, "approach") or not self.move(side, rim, tool, "rim"):
                return "ik_failed"
            self.grip(side, -0.01, "close")
            if not self.move(side, rim + [0, 0, 0.025], tool, "break_contact_with_table"):
                return "ik_failed"
            if not self.move(side, rim + [0, 0, 0.11], tool, "lift"):
                return "ik_failed"
            moved_bowl = self.bowl_pos(label)
            if moved_bowl[2] - bowl[2] < 0.03:
                return "grasp_lost"
            offset = self.chains[side].get_end_effector_pose(self.data)[:3] - moved_bowl
            release = self.bowl_pos(support) + offset + [0, 0, 0.04]
            transport = release + [0, 0, 0.11]
            if not self.move(side, transport, tool, "transport") or not self.move(side, release, tool, "lower"):
                return "ik_failed"
            self.grip(side, 0.044, "release")
            if not self.move(side, transport, tool, "withdraw"):
                return "ik_failed"
            self.move_joints(side, self.home[side])
        return "trajectory_complete"

    def measures(self):
        poses = {label: body.get_pose(self.data) for label, body in self.bowls.items()}
        ordered = sorted(poses, key=lambda label: poses[label][2])
        positions = np.array([poses[label][:3] for label in ordered])
        deltas = np.diff(positions, axis=0)
        upward = [float(rotation(poses[label][3:])[2, 2]) for label in ordered]
        eef_poses = {side: link.get_pose(self.data) for side, link in self.eef_links.items()}
        return {
            "z_order": ordered, "positions": positions,
            "xy_separations_m": np.linalg.norm(deltas[:, :2], axis=1),
            "height_differences_m": deltas[:, 2],
            "bowl_up_cosines": upward,
            "eef_translation_from_home_m": {
                side: np.abs(actual[:3] - self.home_pose[side][:3]) for side, actual in eef_poses.items()
            },
            "eef_rotation_from_home_deg": {
                side: float(np.rad2deg(2 * np.arccos(np.clip(abs(actual[3:] @ self.home_pose[side][3:]), 0, 1))))
                for side, actual in eef_poses.items()
            },
        }

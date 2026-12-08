"""Drive the two RoboTwin Aloha-AgileX arms on one fixed-root MotrixSim articulation."""

import argparse
import hashlib
from pathlib import Path
from mxf.paths import ROOT
import re
import xml.etree.ElementTree as ET

import motrixsim as mx
from motrixsim import ik, msd
import numpy as np
from PIL import Image
import yaml

from mxf.records import write_json


def prepare_urdf(source, output):
    tree = ET.parse(source)
    converted, repairs = {}, {}
    for mesh in tree.iter("mesh"):
        path = (source.parent / mesh.get("filename")).resolve(strict=True)
        if path not in converted:
            result = path
            if path.suffix.lower() == ".dae":
                content = path.read_bytes()

                def repair(match):
                    tag = match.group()
                    if b"texcoord=" in tag:
                        return tag
                    if b'input_semantic="TEXCOORD"' in content:
                        bindings = set(
                            re.findall(
                                rb'<bind_vertex_input semantic="([^"]+)" input_semantic="TEXCOORD"', content
                            )
                        )
                        if len(bindings) != 1:
                            raise ValueError(f"Ambiguous UV binding in {path}")
                        return tag[:-2] + b' texcoord="' + bindings.pop() + b'"/>'
                    sampler = re.search(rb'texture="([^"]+)-sampler"', tag).group(1).decode()
                    with Image.open(path.with_name(sampler + ".png")) as image:
                        rgba = image.convert("RGBA")
                        if any(lo != hi for lo, hi in rgba.getextrema()):
                            raise ValueError(f"Nonuniform texture without UV in {path}")
                        color = " ".join(f"{x / 255:.8g}" for x in rgba.getpixel((0, 0)))
                    return f"<color>{color}</color>".encode()

                corrected = re.sub(rb"<texture\b[^<>]*/>", repair, content)
                if corrected != content:
                    result = output / path.name
                    result.write_bytes(corrected)
                    for name in set(re.findall(rb"<init_from>([^<>/]+\.png)</init_from>", content)):
                        texture = path.with_name(name.decode())
                        ref = output / texture.name
                        if not ref.exists():
                            ref.symlink_to(texture)
                    repairs[path.name] = (
                        "bind_existing_uv"
                        if b'input_semantic="TEXCOORD"' in content
                        else "constant_texture_color"
                    )
            converted[path] = result
        mesh.set("filename", str(converted[path]))
    return ET.tostring(tree.getroot(), encoding="unicode"), repairs


class Aloha:
    def __init__(self, embodiment, output, *, configure_world=None):
        self.cfg = c = yaml.safe_load((embodiment / "config.yml").read_text())
        source = (embodiment / c["urdf_path"]).resolve()
        self.urdf, self.repairs = prepare_urdf(source, output)
        self.digest = hashlib.sha256(source.read_bytes()).hexdigest()
        tree = ET.fromstring(self.urdf)
        self.visuals = len(tree.findall(".//visual/geometry/mesh"))
        self.collisions = len(tree.findall(".//collision/geometry/mesh"))
        self.world = world = msd.from_str(self.urdf, format="urdf", file_path=str(source))
        srdf = ET.parse(embodiment / c["srdf_path"])
        links = {link.get("name") for link in tree.findall("link")}
        ignores = world.collision_ignores
        self.ignored_pairs = [
            [p.get("link1"), p.get("link2")]
            for p in srdf.findall("disable_collisions")
            if p.get("link1") in links and p.get("link2") in links
        ]
        ignores.link_pairs = self.ignored_pairs
        world.collision_ignores = ignores
        hier = world.hierarchy
        roots = hier.bodies
        if len(roots) != 1:
            raise ValueError("Aloha requires one shared robot root")
        root, pose = roots[0], np.asarray(c["robot_pose"][0])
        root.free = None
        link = root.link
        link.local_translation = pose[:3]
        link.local_rotation = pose[[4, 5, 6, 3]] / np.linalg.norm(pose[3:])
        root.link = link
        hier.bodies = [root]
        world.hierarchy = hier
        options = world.simulate_option
        options.timestep = 1 / 250
        world.simulate_option = options
        fingers = [[entry["base"], *(m[0] for m in entry["mimic"])] for entry in c["gripper_name"]]
        self.fingers = fingers
        acts = world.actuators
        self.bindings = {}
        for actuator in acts:
            joint = actuator.target.value
            kind = "gripper" if any(joint in side for side in fingers) else "joint"
            drive = msd.PositionParam()
            drive.kp, drive.damping_value = c[kind + "_stiffness"], c[kind + "_damping"]
            drive.damping_type = msd.DampingType.Kv
            drive.implicit_stiffness = True
            actuator.actuator_type = msd.ActuatorType.position(drive)
            # The URDF loader gives motors an effort-valued command limit.
            # Position drive inputs are joint angles or finger displacements.
            actuator.ctrlrange = None
            self.bindings[joint] = actuator.name
        world.actuators = acts
        if configure_world is not None:
            configure_world(world)
        self.model = msd.build(world)
        self.model.reports.contacting_geoms = True
        self.data = mx.SceneData(self.model)
        self.model.forward_kinematic(self.data)
        if configure_world is None and self.model.floating_bases:
            raise ValueError("RoboTwin fixes the shared chassis")
        self.chains = [ik.IkChain(self.model, link) for link in c["move_group"]]
        if any(chain.num_dof_vel != 6 for chain in self.chains):
            raise ValueError("Unexpected arm chain order")
        low, high = c["gripper_scale"]
        self.previous_grip = [float(np.clip(-low / (high - low), 0, 1))] * 2
        if configure_world is None:
            self.model.step(self.data)

    def get(self, names):
        return np.array([self.model.get_joint(n).get_dof_pos(self.data).item() for n in names])

    def drive(self, positions, velocities, gripper):
        positions, velocities, gripper = (
            np.asarray(v, dtype=float) for v in (positions, velocities, gripper)
        )
        if positions.shape != (2, 6) or velocities.shape != (2, 6) or gripper.shape != (2,):
            raise ValueError("Aloha requires six joint targets and one gripper command per arm")
        if not all(np.isfinite(v).all() for v in (positions, velocities, gripper)):
            raise ValueError("Aloha commands must be finite")
        c = self.cfg
        commands = {}
        for i, arm in enumerate(c["arm_joints_name"]):
            kp, kd = c["joint_stiffness"], c["joint_damping"]
            bias = self.chains[i].get_bias_force(self.data)
            # k_p (u-q) - k_d v reproduces a nonzero velocity target and arm bias.
            target = positions[i] + (kd * velocities[i] + bias) / kp
            commands.update(zip(arm, target, strict=True))
            previous = self.previous_grip[i]
            low, high = c["gripper_scale"]
            value = np.clip(gripper[i], previous - 0.1, previous + 0.1)
            value = np.clip(value, 0.0, 1.0)
            self.previous_grip[i] = value
            pos = low + value * (high - low)
            speed = 0.05 * (value - previous) * (high - low)
            eff = pos + speed * c["gripper_damping"] / c["gripper_stiffness"]
            entry = c["gripper_name"][i]
            commands[entry["base"]] = eff
            for name, scale, offset in entry["mimic"]:
                commands[name] = eff * scale + offset
        for name, value in commands.items():
            self.model.get_actuator(self.bindings[name]).set_ctrl(self.data, float(value))
        self.model.step(self.data)
        if not np.isfinite(self.data.dof_pos).all():
            raise FloatingPointError("Aloha state is nonfinite")

    def probe(self, output):
        c = self.cfg
        home = np.array(c["homestate"], dtype=float)
        left = np.array([0.20, -0.16, 0.18, 0.10, -0.12, 0.15])
        right = np.array([-0.22, 0.15, 0.22, -0.10, 0.10, -0.15])
        both = np.array([[-0.16, 0.12, 0.27, -0.08, 0.10, -0.10], [0.18, -0.12, 0.10, 0.08, -0.08, 0.12]])
        phases = [
            ("home", home, (0, 0)),
            ("left_only", [left, home[1]], (1, 0)),
            ("right_only", [left, right], (1, 1)),
            ("together", both, (0, 0)),
        ]
        previous = home
        history, report = [], []
        end_positions = np.array([self.model.get_link(n).get_position(self.data) for n in c["move_group"]])
        for name, end, grip in phases:
            end = np.asarray(end)
            for tick in range(500):
                u = min((tick + 1) / 200, 1.0)
                blend = u * u * (3 - 2 * u)
                velocity = (end - previous) * 6 * u * (1 - u) / (0.004 * 200)
                self.drive(previous + (end - previous) * blend, velocity, grip)
                if tick % 25 == 0 or tick == 499:
                    measured = np.array([self.get(n) for n in c["arm_joints_name"]])
                    fingers = np.array([self.get(n) for n in self.fingers])
                    history.append(
                        {
                            "phase": name,
                            "tick": tick + 1,
                            "arm_positions": measured,
                            "finger_positions": fingers,
                            "eef_positions": [
                                self.model.get_link(n).get_position(self.data) for n in c["move_group"]
                            ],
                        }
                    )
            grip_targets = np.maximum(0, np.array(c["gripper_scale"])[list(grip)])
            next_positions = np.array(history[-1]["eef_positions"])
            displacement = np.linalg.norm(next_positions - end_positions, axis=1)
            end_positions = next_positions
            report.append(
                {
                    "phase": name,
                    "eef_displacement_m": displacement,
                    "arm_targets": end,
                    "measured_arm_rad": measured,
                    "max_joint_error_rad": np.abs(end - measured).max(axis=1),
                    "gripper_command": grip,
                    "finger_positions_m": fingers,
                    "max_finger_error_m": np.abs(fingers - grip_targets[:, None]).max(axis=1),
                }
            )
            previous = end
        # Probe a target inside the URDF's numerical limits that brings the arm
        # into collision. Keep it visible alongside the reachable tracking tests.
        stress = previous.copy()
        stress[1, 2] = -0.18
        stress_pairs = set()
        geom_links = {g.index: link.name for link in self.model.links for g in link.geoms}
        for tick in range(500):
            u = min((tick + 1) / 200, 1.0)
            self.drive(
                previous + (stress - previous) * u * u * (3 - 2 * u),
                (stress - previous) * 6 * u * (1 - u) / 0.8,
                (0, 0),
            )
            if tick >= 475:
                query = self.model.get_contact_query(self.data)
                for i, left_link in geom_links.items():
                    if left_link.startswith("fr_"):
                        stress_pairs.update(
                            tuple(sorted((left_link, geom_links[j])))
                            for j in query.contacting_geoms(i)
                            if j in geom_links
                        )
        stress_actual = self.get(c["arm_joints_name"][1])
        stress_result = {
            "phase": "negative_right_elbow",
            "target_rad": stress[1, 2],
            "measured_rad": stress_actual[2],
            "contact_link_pairs": sorted(stress_pairs),
        }
        write_json(output / "trace.json", history)
        arm_error = max(max(p["max_joint_error_rad"]) for p in report)
        finger_error = max(max(p["max_finger_error_m"]) for p in report)
        result = {
            "embodiment": "aloha-agilex",
            "urdf_sha256": self.digest,
            "joints": len(self.model.joint_names),
            "actuators": len(self.bindings),
            "fixed_chassis": True,
            "visual_mesh_refs": self.visuals,
            "collision_mesh_refs": self.collisions,
            "srdf_excluded_link_pairs": len(self.ignored_pairs),
            "collada_material_repairs": self.repairs,
            "physics_dt_s": 0.004,
            "tracking_steps": 2000,
            "collision_probe_steps": 500,
            "phases": report,
            "collision_probe": stress_result,
            "max_joint_error_rad": arm_error,
            "max_finger_error_m": finger_error,
            "joint_tolerance_rad": 0.02,
            "finger_tolerance_m": 0.003,
            "passed": bool(
                arm_error < 0.02
                and finger_error < 0.003
                and report[1]["eef_displacement_m"][1] < 0.001
                and report[2]["eef_displacement_m"][0] < 0.001
                and np.all(report[3]["eef_displacement_m"] > 0.01)
            ),
        }
        write_json(output / "result.json", result)
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--embodiment",
        type=Path,
        default=ROOT / "assets/robotwin/embodiments/aloha-agilex",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output = args.output.resolve()
    meshes = output / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    result = Aloha(args.embodiment, meshes).probe(output)
    print("Maximum joint and finger error", result["max_joint_error_rad"], result["max_finger_error_m"])
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

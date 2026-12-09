"""PandaOmron's 12-dimensional controller and Gym observations on MotrixSim."""

import json
import hashlib
import tempfile
import os
import time
import xml.etree.ElementTree as ET

import motrixsim as mx
from motrixsim import ik, msd, render
from mxf.geometry import rotation
from mxf.paths import ROOT, runtime_python
from mxf.runtime.mjcf import verify_bundle_assets
import numpy as np

from mxf.benchmarks.libero.motrix import from_rotvec, multiply, stable_camera
from mxf.benchmarks.robocasa import materials as robocasa_materials
from mxf.benchmarks.robocasa.collision_surfaces import preserve_convex_surfaces
from mxf.benchmarks.robocasa.reset import check_restored, original_reset, reset_digest
from mxf.benchmarks.robocasa.tasks import DRAWER_TASKS, TASKS, MotrixTask
from mxf.benchmarks.robocasa.visual_meshes import bind_visual_shapes, preserve_wrist_visibility
from mxf.benchmarks.robocasa.water import SinkWater


def calibrate_cameras(world, clip):
    def configure_link(link):
        cameras = link.cameras
        for camera in cameras:
            if clip is not None:
                camera.znear, camera.zfar = clip
            if hasattr(msd, "RenderTarget") and camera.name in (
                "robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"
            ):
                camera.render_target = msd.RenderTarget.Image
                camera.resolution = [256, 256]
        link.cameras = cameras
        children = link.children
        for child in children:
            configure_link(child)
        link.children = children

    hierarchy = world.hierarchy
    bodies = hierarchy.bodies
    for body in bodies:
        link = body.link
        configure_link(link)
        body.link = link
    hierarchy.bodies = bodies
    world.hierarchy = hierarchy


def coffee_liquid_group(tree):
    """Reserve one visibility group for the coffee stream sites."""
    used = {int(element.get("group", "0")) for tag in ("geom", "site") for element in tree.iter(tag)}
    return next(group for group in range(7, 1, -1) if group not in used)


def base_velocity_command(action, theta, controller, forward_is_y):
    x, y, yaw = action
    if controller == "JOINT_VELOCITY_LEGACY":
        if forward_is_y:
            x, y = y, x
        else:
            theta = -theta
    elif controller != "JOINT_VELOCITY":
        raise ValueError(f"Unsupported RoboCasa base controller {controller}")
    cs, sn = np.cos(theta), np.sin(theta)
    return [x * cs + y * sn, -x * sn + y * cs, yaw]


def repair_collision_face_order(tree, folder):
    # MotrixSim 0.10.1 qchull makes runaway allocations on these two
    # colliders. Changing only the traversal order keeps all oriented triangles,
    # vertex indices, mesh transforms and contact properties identical.
    colliders = {
        55880: "d7ed079bea377148dcec0ca2403c7920f2bf05358d1ab09312edbf180f9ce012",  # squash_0
        256925: "84519ed425348bf47603e24096e9a2661c5a49d0a452c7ca6b595ce2b727c12d",  # apple_17
    }
    compiler = tree.find("compiler")
    meshdir = compiler.get("meshdir", compiler.get("assetdir", "")) if compiler is not None else ""
    for mesh in tree.findall("asset/mesh"):
        filename = mesh.get("file")
        if not filename or not filename.lower().endswith(".obj"):
            continue
        source = folder / meshdir / filename
        if not source.is_file():
            continue
        digest = colliders.get(source.stat().st_size)
        if digest is None:
            continue
        blob = source.read_bytes()
        if hashlib.sha256(blob).hexdigest() != digest:
            continue
        lines = blob.splitlines()
        faces = [line for line in lines if line.startswith(b"f ")]
        rest = [line for line in lines if not line.startswith(b"f ")]
        target = folder / ("motrix-collision-" + digest[:16] + ".obj")
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temp:
            temp.write(b"\n".join([*rest, *reversed(faces), b""]))
        os.replace(temp.name, target)
        mesh.set("file", os.path.relpath(target, folder / meshdir))


def apply_native_inertials(tree, source):
    bodies = list(tree.findall("./worldbody//body"))
    if source.get("schema") == "native_all_bodies.v2":
        parent = {child: index for index, node in enumerate([tree.find("worldbody"), *bodies])
                  for child in node.findall("body")}
        values = []
        for body, record in zip(bodies, source["bodies"], strict=True):
            if (body.get("name"), parent[body]) != (record["name"], record["parent"]):
                raise ValueError("Exported inertia does not match the native body hierarchy")
            values.append(record["values"])
    else:
        # Earlier exports contained every positive-mass named body. A named
        # body omitted there is massless. Unnamed legacy bodies retain their
        # XML definitions until re-exported from the original environment.
        zero = {"mass": [0], "diaginertia": [0, 0, 0], "pos": [0, 0, 0]}
        values = [source.get(body.get("name"), zero if body.get("name") else None) for body in bodies]
    for body, value in zip(bodies, values, strict=True):
        if value is None:
            continue
        original = body.find("inertial")
        if original is not None:
            body.remove(original)
        body.insert(0, ET.Element("inertial", {k: " ".join(f"{x:.16g}" for x in v) for k, v in value.items()}))


def import_drawer_scene(folder, ambient_scale=1.0, *, clip=None, calibrated=True, coffee_sites=(), materials=None,
                        collision_parts=None, water=None):
    tree = ET.parse(folder / "scene.xml")
    verify_bundle_assets(tree, folder)
    bind_visual_shapes(tree, folder)
    repair_collision_face_order(tree, folder)
    parts = preserve_convex_surfaces(tree, folder)
    if collision_parts is not None:
        collision_parts.update(parts)
    config = json.loads((folder / "scene.json").read_text())
    springs = config.get("negative_springs", {})
    if springs:
        actuators = tree.find("actuator")
        if actuators is None:
            actuators = ET.SubElement(tree.getroot(), "actuator")
        joints = {joint.get("name"): joint for joint in tree.findall(".//worldbody//joint")}
        for name in springs:
            joint = joints[name]
            if joint.get("type", "hinge") not in ("hinge", "slide"):
                raise ValueError(f"Unsupported signed spring on {name}")
            joint.set("stiffness", "0")
            ET.SubElement(actuators, "motor", name="mxf_signed_spring_" + name, joint=name, gear="1",
                          ctrllimited="false", forcelimited="false")
    apply_native_inertials(tree, json.loads((folder / "inertials.json").read_text()))
    liquid_group = coffee_liquid_group(tree) if coffee_sites else None
    if water is not None:
        water.bind(tree, config["joints"], liquid_group)
    for site in tree.iter("site"):
        rgba = site.get("rgba", "").split()
        if site.get("name") in coffee_sites:
            site.set("group", str(liquid_group))
            site.set("rgba", " ".join([*rgba[:3], "1"]))
            continue
        if rgba and float(rgba[3]) < 0:
            # robosuite uses negative alpha to hide its controller sites.
            site.set("rgba", " ".join([*rgba[:3], "0"]))
    for actuator in tree.findall("actuator/general"):
        gain = float(actuator.attrib.pop("gainprm", "1"))
        bias_type = actuator.attrib.pop("biastype", "none")
        bias = list(map(float, actuator.attrib.pop("biasprm", "").split()))
        if gain == 1 and bias_type == "none" and not bias:
            actuator.tag = "motor"
        elif bias_type == "affine" and bias == [0, -gain]:
            actuator.tag = "position"
            actuator.set("kp", str(gain))
        elif bias_type == "affine" and bias == [0, 0, -gain]:
            actuator.tag = "velocity"
            actuator.set("kv", str(gain))
        else:
            raise ValueError(f"Unrecognized compiled actuator {actuator.get('name')}")
    bindings = robocasa_materials.prepare(tree, folder)
    if calibrated and clip is not None:
        preserve_wrist_visibility(tree, folder, clip[0])
    adapted = folder / "motrix.xml"
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temporary:
        tree.write(temporary, encoding="utf-8")
    os.replace(temporary.name, adapted)
    if materials is None and ambient_scale == 1.0 and not calibrated and not hasattr(msd, "RenderTarget"):
        return mx.load_model(adapted)
    if not np.isfinite(ambient_scale) or ambient_scale <= 0:
        raise ValueError("Ambient light scale must be positive and finite")
    world = msd.from_file(adapted)
    calibrate_cameras(world, clip if calibrated else None)
    visual = world.visual
    if calibrated:
        # The SDK override also forces a 1 mm projection. Use it only for
        # legacy exports that lack the native metric clipping distances.
        visual.disable_near_clip = clip is None
    light = visual.ambient_light
    light.brightness *= ambient_scale
    visual.ambient_light = light
    world.visual = visual
    model = msd.build(world)
    if materials is not None:
        materials.update(robocasa_materials.readback(world, model, bindings))
    return model


def restore(model, scene):
    data = mx.SceneData(model)
    pos, vel = data.dof_pos.copy(), data.dof_vel.copy()
    joints = scene["joints"]
    bases = {b.name: b for b in model.floating_bases}
    if set(joints) != set(model.joint_names) | set(bases):
        raise ValueError("Native / MotrixSim joint name sets differ")
    for name, saved in joints.items():
        q, v = np.array(saved["qpos"]), np.array(saved["qvel"])
        if name in bases:
            base = bases[name]
            pos[base.dof_pos_indices] = q[[0, 1, 2, 4, 5, 6, 3]]
            vel[base.dof_vel_indices] = v
        else:
            joint = model.get_joint(name)
            pos[joint.dof_pos_index : joint.dof_pos_index + joint.num_dof_pos] = q
            vel[joint.dof_vel_index : joint.dof_vel_index + joint.num_dof_vel] = v
    data.reset(model, pos, vel, forward_kinematic=True)
    for name, base in bases.items():
        v = joints[name]["qvel"]
        base.set_global_linear_velocity(data, v[:3])
        base.set_local_angular_velocity(data, v[3:])
    for name, command in scene["initial_ctrl"].items():
        model.get_actuator(name).set_ctrl(data, command)
    model.forward_kinematic(data)
    return data


def reset_checks(env, folder, reference):
    model, data = env.model, env.data
    controls = {name: model.get_actuator(name).get_ctrl(data) for name in reference["initial_ctrl"]}
    errors = check_restored(reference, env.joint_state(), controls)
    base_ori = reference["base_initial_ori"]
    for field, actual in (("arm_rest", env.rest), ("arm_goal_pos", env.goal_pos),
                          ("arm_goal_ori", env.goal_ori), ("gripper_memory", env.grip)):
        if not np.array_equal(actual, reference[field]):
            raise ValueError(f"Restored kitchen controller differs in {field}")
    if env.init_yaw != np.arctan2(base_ori[1][0], base_ori[0][0]):
        raise ValueError("Restored kitchen base heading differs")
    with np.load(folder / "reset-dynamics.npz") as ref:
        order = [model.get_joint(n).dof_vel_index for n in ref["joint_names"].tolist()]
        site_order = list(env.site.dof_vel_indices)
        dyn_cols = [sorted(site_order).index(i) for i in order]
        jac_cols = [site_order.index(i) for i in order]
        mass = env.chain.get_inertia_matrix(env.prime)[np.ix_(dyn_cols, dyn_cols)]
        bias = env.chain.get_bias_force(env.prime)[dyn_cols]
        jac = env.site.get_jacobian(data)[:, jac_cols]
        return {
            "native_joints": len(reference["joints"]),
            "floating_bases": len(model.floating_bases),
            **errors,
            "max_abs_inertia_entry_error": float(np.max(np.abs(mass - ref["mass"]))),
            "max_abs_bias_entry_error": float(np.max(np.abs(bias - ref["bias"]))),
            "max_abs_jacobian_entry_error": float(np.max(np.abs(jac - ref["jacobian"]))),
        }


class MotrixDrawer:
    def __init__(self, folder, *, cameras=True, ambient_scale=1.0, calibrated=True, native_python=None):
        c = self.config = json.loads((folder / "scene.json").read_text())
        self.ambient_scale = ambient_scale
        if hashlib.sha256((folder / "scene.xml").read_bytes()).hexdigest() != c["xml_sha256"]:
            raise ValueError("The native MJCF differs from the recorded OpenDrawer reset")
        reference = original_reset(folder, c, native_python or runtime_python(ROOT, "robocasa"))
        self.materials, self.collision_parts = {}, {}
        self.water = SinkWater()
        self.model = model = import_drawer_scene(
            folder, ambient_scale, clip=c.get("camera_clip_m"), calibrated=calibrated,
            coffee_sites=c.get("coffee", {}).get("liquid_sites", ()), materials=self.materials,
            collision_parts=self.collision_parts, water=self.water,
        )
        owners = {part: name for name, parts in self.collision_parts.items() for part in parts}
        self.contact_names = tuple(owners.get(name, name) for name in model.geom_names)
        self.data = restore(model, c)
        self.site = model.get_site(c["eef_site"])
        self.hand = model.get_link(c["eef_body"])
        self.base = model.get_site(c["base_site"])
        self.origin = model.get_site(c["arm_base_site"])
        self.chain = ik.IkChain(
            model,
            self.site.parent_link.name,
            end_effector_offset=np.r_[self.site.local_pos, self.site.local_quat],
        )
        self.arm = [model.get_joint(n) for n in c["arm_joints"]]
        self.fingers = [model.get_joint(n) for n in c["gripper_joints"]]
        self.torso = model.get_joint("mobilebase0_joint_torso_height")
        self.act = {part: [model.get_actuator(n) for n in names] for part, names in c["actuators"].items()}
        if c["task"] in DRAWER_TASKS:
            self.drawer = model.get_joint(c["drawer_joint"])
        chain_indices = list(self.site.dof_vel_indices)
        if len(chain_indices) != self.chain.num_dof_vel:
            raise ValueError("The operational-space chain differs from the gripper Jacobian")
        # Site Jacobian columns are tip-to-root, while IkChain dynamics are root-to-tip.
        chain_order = sorted(chain_indices)
        self.jac_columns = [chain_indices.index(j.dof_vel_index) for j in self.arm]
        self.arm_columns = [chain_order.index(j.dof_vel_index) for j in self.arm]
        self.torso_column = chain_order.index(self.torso.dof_vel_index)
        measured = self.data.dof_pos[[j.dof_pos_index for j in self.arm]]
        if not np.allclose(measured, self.chain.get_dof_pos(self.data)[self.arm_columns]):
            raise ValueError("IkChain dynamics order does not match the exported arm")
        self.rest = np.array(c["arm_rest"])
        self.kp, self.kd = np.array(c["arm_kp"]), np.array(c["arm_kd"])
        self.goal_pos, self.goal_ori = np.array(c["arm_goal_pos"]), np.array(c["arm_goal_ori"])
        self.grip = np.array(c["gripper_memory"])
        self.init_yaw = np.arctan2(c["base_initial_ori"][1][0], c["base_initial_ori"][0][0])
        # The upstream kitchen selects the legacy controller for the PandaOmron,
        # including the archived resets that predate the controller-type field.
        self.base_controller = c.get("base_controller", "JOINT_VELOCITY_LEGACY")
        self.forward_is_y = np.array_equal(model.get_joint("mobilebase0_joint_mobile_forward").axis, [0, 1, 0])
        self.substeps = round(1 / (c["physics_dt"] * c["control_hz"]))
        self.springs = [(model.get_joint(name), model.get_actuator("mxf_signed_spring_" + name),
                         values["stiffness"], values["reference"])
                        for name, values in c.get("negative_springs", {}).items()]
        # step computes the mass/bias cache. The real episode still starts at t=0.
        self.prime = restore(model, c)
        self.physics_step(self.prime)
        self.reset_checks = reset_checks(self, folder, reference)
        self.reset_state_sha256 = reset_digest(reference)
        self.renderer = None
        self.mujoco_cameras = None
        self.source_score = None
        self.liquid_group = (
            coffee_liquid_group(ET.parse(folder / "scene.xml")) if c.get("coffee", {}).get("liquid_sites") else None
        )
        self.task = MotrixTask(self) if c["task"] in TASKS else None
        self.initial = self.observe()
        if cameras:
            self.start_cameras()

    def contact_indices(self, names):
        return {self.model.get_geom(part).index for name in names
                for part in self.collision_parts.get(name, (name,))}

    def start_cameras(self):
        from mxf.benchmarks.robocasa.io import CAMERAS

        cameras = {cam.name: cam for cam in self.model.cameras.tolist()}
        for name in CAMERAS:
            camera = cameras[name.removeprefix("video.")]
            if hasattr(camera, "set_render_target"):
                camera.set_render_target("image", 256, 256)
        self.renderer = render.RenderApp(headless=True)
        try:
            self.renderer.launch(
                self.model,
                render_settings=render.RenderSettings(
                    simplify_render_mesh=False,
                    enable_shadow=False,
                    enable_ssao=False,
                    enable_oit=False,
                    share_lights_between_envs=False,
                ),
            )
            self.renderer.opt.set_group_vis(0, False)
            self.water.visible.clear()
            self.cameras = {
                n: self.renderer.get_camera(cameras[n.removeprefix("video.")].index) for n in CAMERAS
            }
            start = stable_since = time.monotonic()
            previous = self.observe()
            while time.monotonic() - start < 60:
                time.sleep(0.1)
                current = self.observe()
                now = time.monotonic()
                if not all(stable_camera(previous[n], current[n]) for n in CAMERAS):
                    stable_since = now
                if now - start >= 2 and now - stable_since >= 0.4:
                    self.initial = current
                    return
                previous = current
            raise RuntimeError(f"Camera assets did not settle for {self.config['task']}")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.source_score is not None:
            self.source_score.close()
            self.source_score = None
        if self.mujoco_cameras is not None:
            self.mujoco_cameras.close()
            self.mujoco_cameras = None
        if self.renderer is not None:
            if hasattr(self, "cameras"):
                self.cameras.clear()
            self.renderer.close()
            self.renderer = None

    def opening(self):
        return -self.drawer.get_dof_pos(self.data).item() / self.config["drawer_travel"]

    def physics_step(self, data):
        for joint, actuator, stiffness, reference in self.springs:
            actuator.set_ctrl(data, -stiffness * (joint.get_dof_pos(data).item() - reference))
        self.model.step(data)

    def measurements(self):
        metrics = self.task.score()[1] if self.task is not None else {}
        return {**metrics, **self.source_score.last} if self.source_score is not None else metrics

    def joint_state(self):
        state = {}
        data = self.data
        for name in self.model.joint_names:
            joint = self.model.get_joint(name)
            state[name] = {"qpos": joint.get_dof_pos(data), "qvel": joint.get_dof_vel(data)}
        for base in self.model.floating_bases:
            state[base.name] = {
                "qpos": data.dof_pos[base.dof_pos_indices][[0, 1, 2, 6, 3, 4, 5]],
                "qvel": np.r_[base.get_global_linear_velocity(data), base.get_local_angular_velocity(data)],
            }
        return state

    def observe(self):
        base = self.base.get_pose(self.data).astype(float)
        relative = multiply(base[3:] * [-1, -1, -1, 1], self.hand.get_pose(self.data)[3:])
        obs = {
            "state.end_effector_position_relative": rotation(base[3:]).T
            @ (self.site.get_position(self.data) - base[:3]),
            "state.end_effector_rotation_relative": relative if relative[3] >= 0 else -relative,
            "state.base_position": base[:3],
            "state.base_rotation": base[3:] if base[6] >= 0 else -base[3:],
            "state.gripper_qpos": [j.get_dof_pos(self.data).item() for j in self.fingers],
            "annotation.human.task_description": self.config["instruction"],
        }
        if self.mujoco_cameras is not None:
            obs.update(self.mujoco_cameras.capture())
        elif self.renderer is not None:
            self.water.show(self.renderer)
            if self.liquid_group is not None:
                self.renderer.opt.set_group_vis(self.liquid_group, self.task.turned_on)
            self.renderer.sync(self.data, wait=True)
            captures = {n: cam.capture() for n, cam in self.cameras.items()}
            self.renderer.sync(self.data, wait=True)
            for name, capture in captures.items():
                frame = capture.take_image()
                if frame is None:
                    raise RuntimeError(f"Missing RGB frame {name}")
                obs[name] = np.ascontiguousarray(frame.pixels[:, :, :3])
        return obs

    def set_control(self, part, values, *, normalized=False):
        for actuator, value in zip(self.act[part], values, strict=True):
            low, high = actuator.ctrl_range
            if normalized:
                value = low + (value + 1) * (high - low) / 2
            actuator.set_ctrl(self.data, float(np.clip(value, low, high)))

    def servo(self, torso_goal):
        data = self.data
        cache = data if self.prime is None else self.prime
        self.prime = None
        mass = self.chain.get_inertia_matrix(cache).astype(float)
        bias = self.chain.get_bias_force(cache)
        cols = self.arm_columns
        m = mass[np.ix_(cols, cols)]
        site_rot = self.site.get_rotation_mat(data)
        origin_rot = self.origin.get_rotation_mat(data)
        delta_pos = (
            self.origin.get_position(data) + origin_rot @ self.goal_pos - self.site.get_position(data)
        )
        delta_ori = 0.5 * np.cross(site_rot.T, (origin_rot @ self.goal_ori).T).sum(axis=0)
        js = self.site.get_jacobian(data).astype(float)
        jo = self.origin.get_jacobian(data)
        spatial_vel = (
            js @ data.dof_vel[self.site.dof_vel_indices] - jo @ data.dof_vel[self.origin.dof_vel_indices]
        )
        jac = np.vstack((js[3:, self.jac_columns], js[:3, self.jac_columns]))
        desired = self.kp * np.r_[delta_pos, delta_ori] - self.kd * np.r_[spatial_vel[3:], spatial_vel[:3]]
        mjt = np.linalg.solve(m, jac.T)
        inverse_lambda = jac @ mjt
        wrench = np.r_[
            np.linalg.pinv(inverse_lambda[:3, :3]) @ desired[:3],
            np.linalg.pinv(inverse_lambda[3:, 3:]) @ desired[3:],
        ]
        null = np.eye(7) - mjt @ np.linalg.pinv(inverse_lambda) @ jac
        q = self.chain.get_dof_pos(data)[cols]
        v = self.chain.get_dof_vel(data)[cols]
        self.set_control(
            "right", jac.T @ wrench + bias[cols] + null.T @ m @ (10 * (self.rest - q) - 2 * np.sqrt(10) * v)
        )
        torso_pd = (
            self.config["torso_kp"][0] * (torso_goal - self.torso.get_dof_pos(data).item())
            - self.config["torso_kd"][0] * self.torso.get_dof_vel(data).item()
        )
        idx = self.torso_column
        self.set_control(
            "torso",
            [mass[idx, idx] * torso_pd + bias[idx] if self.config["torso_compensation"] else torso_pd],
        )

    def set_goals(self, action):
        c = self.config
        low, high = np.asarray(c["arm_scale"])
        delta = low + (np.clip(action[:6], -1, 1) + 1) * (high - low) / 2
        if action[11] < 0.5:
            origin_rot = self.origin.get_rotation_mat(self.data)
            self.goal_pos = origin_rot.T @ (
                self.site.get_position(self.data) - self.origin.get_position(self.data)
            )
            self.goal_ori = origin_rot.T @ self.site.get_rotation_mat(self.data)
        self.goal_pos += delta[:3]
        self.goal_ori = rotation(from_rotvec(delta[3:])) @ self.goal_ori
        sign = 1 if action[6] >= 0.5 else -1
        self.grip = np.clip(self.grip + sign * c["gripper_speed"] * np.array([-1, 1]), -1, 1)
        self.set_control("right_gripper", self.grip, normalized=True)
        base_rot = self.base.get_rotation_mat(self.data)
        theta = np.arctan2(base_rot[1, 0], base_rot[0, 0]) - self.init_yaw
        self.set_control("base", base_velocity_command(action[7:10], theta, self.base_controller, self.forward_is_y),
                         normalized=True)
        low, high = (v[0] for v in c["torso_scale"])
        return (
            self.torso.get_dof_pos(self.data).item()
            + low
            + (np.clip(action[10], -1, 1) + 1) * (high - low) / 2
        )

    def step(self, action):
        if self.task is None and self.source_score is None:
            raise ValueError(f"RoboCasa task {self.config['task']} lacks a MotrixSim success predicate")
        from mxf.benchmarks.robocasa.io import action as check_action

        action = check_action(action)
        torso_goal = self.set_goals(action)
        for _ in range(self.substeps):
            self.servo(torso_goal)
            self.physics_step(self.data)
        if not np.isfinite(self.data.dof_pos).all() or not np.isfinite(self.data.dof_vel).all():
            raise FloatingPointError("Nonfinite MotrixSim dynamics")
        if self.task is not None:
            self.task.update()
        if self.source_score is not None:
            success, done = self.source_score.step(action)
        else:
            success, _ = self.task.score()
            done = success
        return self.observe(), success, success or done

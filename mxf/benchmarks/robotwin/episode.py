"""Track task state and match native action streams at the physics cadence."""
import json
import numpy as np
from mxf.records import read_array
from .recording import CAMERAS
from .reset import check_reset


def pose_array(pose):
    return np.r_[pose.p, pose.q]


class Episode:
    def __init__(self, env, engine, rgb_renderer, save_row, frames, task_bodies=None):
        self.native = env.scene
        self.env = env
        self.engine = engine
        self.rgb_renderer = rgb_renderer
        self.robot = env.robot.left_entity
        self.active = self.robot.get_active_joints()
        self.finger_links = {joint.child_link.entity.name for joint, _, _ in
                             env.robot.left_gripper + env.robot.right_gripper}
        self.expert_contacts = None
        if task_bodies is not None:
            actors = {key: {"name": e.name, "pose_wxyz": pose_array(e.pose).tolist(),
                            "shapes": [] if engine is not None else [e.name]} for key, e in task_bodies.items()}
            if engine is not None:
                for shape, key in engine.collision_owners.items():
                    if key in actors:
                        actors[key]["shapes"].append(shape)
            self.expert_contacts = {"actors": actors, "fingers": sorted(
                self.finger_links if engine is None else engine.finger_geoms)}
        self.first_row = self.row = None
        self.step_index = -1
        self.first_success_at = None
        self.save_row = save_row
        self.frames = frames
        self.capture_each = None
        self.original_success = env.check_success
        env.check_success = self.check_success

    def check_success(self, *args, **kwargs):
        result = bool(self.original_success(*args, **kwargs))
        # The microwave and laptop experts also query a stricter angle while planning.
        if self.row is not None and not args and not kwargs:
            self.row["success"] = result
        return result

    def flush_row(self):
        if self.row is not None:
            if self.first_success_at is None and self.row["success"]:
                self.first_success_at = self.step_index
            self.save_row(self.row)
            self.row = None

    def __getattr__(self, name):
        return getattr(self.native, name)

    def get_contacts(self):
        if self.engine is not None:
            raise RuntimeError("SAPIEN contact queries cannot score a MotrixSim episode")
        return self.native.get_contacts()

    def commands(self):
        return ([joint.drive_target.item() for joint in self.active],
                [joint.drive_velocity_target.item() for joint in self.active])

    def record(self, target, speed):
        from sapien import physx

        env = self.env
        r = env.robot
        props = {}
        velocities = {}
        articulations = {}
        initial = self.step_index == -1
        if initial and self.engine is not None:
            self.engine.sync_task_state()
        for i, entity in enumerate(self.native.get_all_actors()):
            body = entity.find_component_by_type(physx.PhysxRigidDynamicComponent)
            if body is not None:
                name = f"{i}_{entity.name}"
                props[name] = pose_array(entity.pose)
                if initial:
                    velocities[name] = (self.engine.actor_velocity(body) if self.engine is not None
                                        else np.r_[body.linear_velocity, body.angular_velocity])
        for i, actor in enumerate(self.native.get_all_articulations()):
            if actor.get_root().entity != self.robot.get_root().entity:
                name = f"art_{i}_{actor.name}"
                props[name] = pose_array(actor.get_root_pose())
                if initial:
                    root = actor.get_root()
                    velocities[name] = (self.engine.actor_velocity(root) if self.engine is not None
                                        else np.r_[root.linear_velocity, root.angular_velocity])
                    articulations[name] = {"joint_order": [joint.name for joint in actor.get_active_joints()],
                                           "qpos": actor.get_qpos(), "qvel": actor.get_qvel()}
        touched = set()
        task_bodies = self.expert_contacts["actors"] if self.expert_contacts is not None else {}
        if self.engine is not None:
            contacts = self.engine.contacts()
            if task_bodies:
                for finger, shape in contacts:
                    owner = self.engine.collision_owners.get(shape)
                    if owner in task_bodies:
                        touched.add((finger, shape, owner))
        else:
            contacts = []
            for contact in self.native.get_contacts():
                a, b = (body.entity for body in contact.bodies)
                if a.name not in self.finger_links and b.name not in self.finger_links:
                    continue
                contacts.append([a.name, b.name])
                if task_bodies:
                    for finger, other in ((a, b), (b, a)):
                        owner = str(other.per_scene_id)
                        if finger.name in self.finger_links and owner in task_bodies:
                            touched.add((finger.name, other.name, owner))
        self.flush_row()
        self.step_index += 1
        self.row = {
            "step": self.step_index,
            "position_targets": target,
            "velocity_targets": speed,
            "gripper_commands": [r.left_gripper_val, r.right_gripper_val],
            "joint_position": self.robot.get_qpos(),
            "joint_velocity": self.robot.get_qvel(),
            "tcp": [r.get_left_tcp_pose(), r.get_right_tcp_pose()],
            "actors": props,
            "gripper_contacts": contacts,
            **({"gripper_task_contacts": sorted(touched)} if self.expert_contacts is not None else {}),
            "success": None,
        }
        if initial:
            self.row["actor_velocities"] = velocities
            self.row["articulations"] = articulations
            self.first_row = self.row
        if self.capture_each and self.step_index % self.capture_each == 0:
            self.capture()

    def step(self):
        target, speed = self.commands()
        if self.engine is None:
            self.native.step()
        else:
            self.engine.step(target, speed)
        self.record(target, speed)

    def paired_rows(self, folder, task, seed, configuration):
        source = json.loads((folder / "result.json").read_text())
        if (source["task"], source["seed"], source["configuration"]) != (task, seed, configuration):
            raise ValueError("RoboTwin pairing requires the same task, configuration and seed")
        if source["joint_order"] != [joint.name for joint in self.active]:
            raise ValueError("RoboTwin control order differs from the recording")
        rows = read_array(folder / "steps.json")
        first = next(rows, None)
        if not first or first.get("step") != 0:
            raise ValueError("RoboTwin recording has no initial state")
        check_reset(self.first_row, first)

        def commands():
            count = 0
            for count, row in enumerate(rows, 1):
                if row["step"] != count or count > source["steps"]:
                    raise ValueError("RoboTwin recording contains out-of-order steps")
                yield row
            if count != source["steps"]:
                raise ValueError("RoboTwin recording is incomplete")

        return source, commands()

    def replay(self, folder, task, seed, configuration):
        _, rows = self.paired_rows(folder, task, seed, configuration)
        for row in rows:
            left, right = row["gripper_commands"]
            self.env.robot.left_gripper_val, self.env.robot.right_gripper_val = left, right
            for joint, p, v in zip(self.active, row["position_targets"], row["velocity_targets"], strict=True):
                joint.set_drive_target(p)
                joint.set_drive_velocity_target(v)
            self.step()
        return {"info": {}}

    def motrix_frames(self):
        if self.env.crazy_random_light:
            # Match the single upstream render update performed by get_obs().
            self.env._update_render()
            return self.engine.relight_frames()
        return self.engine.frames()

    def motrix_observation(self):
        frames = self.motrix_frames()
        robot = self.env.robot
        left = robot.get_left_arm_jointState()
        right = robot.get_right_arm_jointState()
        return {
            "joint_action": {
                "left_arm": left[:-1], "left_gripper": left[-1],
                "right_arm": right[:-1], "right_gripper": right[-1],
                "vector": np.asarray(left + right),
            },
            "observation": {name: {"rgb": pixels} for name, pixels in frames.items()},
        }

    def capture(self):
        if self.rgb_renderer == "sapien":
            obs = self.env.get_obs()["observation"]
            images = {name: np.array(obs[name]["rgb"], copy=True) for name in CAMERAS}
            native = self.env.cameras
            head = native.static_camera_list[native.static_camera_name.index("head_camera")]
            camera_models = dict(zip(CAMERAS, (head, native.left_camera, native.right_camera), strict=True))
            extrinsics = {name: model.get_extrinsic_matrix()[:3].copy()
                          for name, model in camera_models.items()}
        else:
            from sapien import Pose

            images = self.motrix_frames()
            extrinsics = {}
            for name, model in self.engine.camera_models.items():
                pose = model.get_pose(self.engine.data)
                gl = Pose(pose[:3], pose[[6, 3, 4, 5]]).to_transformation_matrix()
                extrinsics[name] = (np.diag([1, -1, -1, 1]) @ np.linalg.inv(gl))[:3]
        self.frames.append(self.row, images, extrinsics)

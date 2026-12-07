"""Record synchronized camera, observation and controller streams."""
import hashlib
from pathlib import Path
import numpy as np


CAMERAS = ("head_camera", "left_camera", "right_camera")


class FrameRecording:
    """Append sampled observations directly to the episode HDF5 file."""

    def __init__(self, data, robot, dt, cameras):
        self.data, self.dt, self.cameras = data, dt, cameras
        active = [joint.name for joint in robot.left_entity.get_active_joints()]
        self.controlled = [active.index(j.name) for j in robot.left_arm_joints + robot.right_arm_joints]
        self.count = 0
        self.last_step = None
        self.first_hashes = {}
        self.last_extrinsics = {}

    def series(self, key, value, *, image=False):
        if key not in self.data:
            shape = value.shape
            self.data.create_dataset(key, shape=(0, *shape), maxshape=(None, *shape), dtype=value.dtype,
                                     chunks=(1, *shape) if image else True, compression="lzf" if image else None)
        return self.data[key]

    def put(self, key, value, index, *, image=False):
        value = np.asarray(value)
        dataset = self.series(key, value, image=image)
        dataset.resize(index + 1, axis=0)
        dataset[index] = value

    def append(self, row, images, extrinsics):
        step = row["step"]
        arms = np.asarray(row["position_targets"])[self.controlled]
        left, right = row["gripper_commands"]
        state = np.r_[arms[:6], left, arms[6:], right]
        if self.count == 0:
            self.series("actions", state)
            self.series("action_observation_step", np.asarray(step))
            self.first_hashes = {name: hashlib.sha256(img.tobytes()).digest() for name, img in images.items()}
            for name, camera in self.cameras.items():
                self.data.create_dataset(f"observation/{name}/intrinsic_cv", data=camera["intrinsic_cv"])
        else:
            self.put("actions", state, self.count - 1)
            self.put("action_observation_step", self.last_step, self.count - 1)
        self.put("step", step, self.count)
        self.put("time_s", step * self.dt, self.count)
        self.put("joint_action/vector", state, self.count)
        for name in self.cameras:
            self.put(f"observation/{name}/rgb", images[name], self.count, image=True)
            self.put(f"observation/{name}/extrinsic_cv", extrinsics[name], self.count)
        self.last_extrinsics = {name: value.copy() for name, value in extrinsics.items()}
        self.last_step = step
        self.count += 1

    def publish(self, output, instruction, mode, capture_each):
        import imageio.v2 as imageio

        data = self.data
        data.attrs["schema"] = {
            "upstream_expert": "mxf.robotwin.expert.v1",
            "independent_policy": "mxf.robotwin.policy.v1",
            "fixed_joint_target_replay": "mxf.robotwin.replay.v1",
        }[mode]
        data.attrs["instruction"] = instruction
        for start in range(0, self.count - 1, 256):
            end = min(start + 256, self.count - 1)
            np.testing.assert_array_equal(data["actions"][start:end], data["joint_action/vector"][start+1:end+1])
            np.testing.assert_array_equal(data["action_observation_step"][start:end], data["step"][start:end])
        cameras = {name: data[f"observation/{name}/rgb"] for name in self.cameras}
        for name, rgb in cameras.items():
            if hashlib.sha256(rgb[0].tobytes()).digest() != self.first_hashes[name]:
                raise ValueError(f"RoboTwin first recorded frame changed for {name}")
            np.testing.assert_array_equal(data[f"observation/{name}/extrinsic_cv"][-1], self.last_extrinsics[name])
        scratch = Path(data.filename)
        movie = scratch.with_suffix(".mp4")
        with imageio.get_writer(movie, fps=1 / (self.dt * capture_each), codec="libx264", macro_block_size=1) as writer:
            for index in range(self.count):
                writer.append_data(np.concatenate([cameras[name][index] for name in CAMERAS], axis=1))
        data.close()
        scratch.replace(output / "episode.h5")
        movie.replace(output / "episode.mp4")

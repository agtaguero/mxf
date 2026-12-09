"""Render MotrixSim's live joint positions with the native RoboCasa camera model."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


class MujocoCameraProcess:
    def __init__(self, env, folder, python, log):
        from mxf.benchmarks.robocasa.io import CAMERAS

        self.names = CAMERAS
        self.env = env
        free = {base.name: base.dof_pos_indices for base in env.model.floating_bases}
        indices = []
        for name, saved in env.config["joints"].items():
            if name in free:
                indices.extend(np.asarray(free[name])[[0, 1, 2, 6, 3, 4, 5]])
            else:
                idx = env.model.get_joint(name).dof_pos_index
                indices.extend(range(idx, idx + len(saved["qpos"])))
        self.indices = np.asarray(indices)
        self.water_sites = sorted(env.water.state)
        with log.open("x") as stderr:
            self.process = subprocess.Popen(
                [str(python), "-B", "-m", __name__, str(folder.resolve())],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr,
            )

    def capture(self):
        process = self.process
        try:
            process.stdin.write(self.env.data.dof_pos[self.indices].astype("<f8").tobytes())
            water = self.env.water.state
            process.stdin.write(np.asarray([(water[n]["alpha"], water[n]["radius"]) for n in self.water_sites],
                                           dtype="<f8").tobytes())
            process.stdin.flush()
        except BrokenPipeError as error:
            raise RuntimeError("The MuJoCo rendering process exited") from error
        expected = len(self.names) * 256 * 256 * 3
        frames = process.stdout.read(expected)
        if len(frames) != expected:
            raise RuntimeError("The MuJoCo rendering process returned an incomplete frame")
        images = np.frombuffer(frames, dtype=np.uint8).reshape(len(self.names), 256, 256, 3)
        return dict(zip(self.names, images, strict=True))

    def close(self):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()


def serve(folder):
    import mujoco
    from mxf.benchmarks.robocasa.io import CAMERAS
    from mxf.benchmarks.robocasa.water import water_site_names

    scene = json.loads((folder / "scene.json").read_text())
    model = mujoco.MjModel.from_xml_path(str((folder / "scene.xml").resolve()))
    data = mujoco.MjData(model)
    indices = []
    for name, saved in scene["joints"].items():
        start = int(model.joint(name).qposadr.item())
        indices.extend(range(start, start + len(saved["qpos"])))
    if sorted(indices) != list(range(model.nq)):
        raise ValueError("Rendering requires all the source model's joint positions")

    option = mujoco.MjvOption()
    option.geomgroup[0] = 0
    names = water_site_names(scene["joints"])
    water_ids = [model.site(n).id for n in sorted(names.intersection(model.site(i).name for i in range(model.nsite)))]
    with mujoco.Renderer(model, height=256, width=256) as renderer:
        while payload := sys.stdin.buffer.read(8 * (model.nq + 2 * len(water_ids))):
            values = np.frombuffer(payload, dtype="<f8")
            data.qpos[indices] = values[:model.nq]
            for idx, (alpha, radius) in zip(water_ids, values[model.nq:].reshape(-1, 2), strict=True):
                model.site_rgba[idx, 3] = alpha
                model.site_size[idx, 0] = radius
            mujoco.mj_kinematics(model, data)
            mujoco.mj_camlight(model, data)
            for name in CAMERAS:
                renderer.update_scene(data, camera=name.removeprefix("video."), scene_option=option)
                sys.stdout.buffer.write(renderer.render().tobytes())
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    serve(parser.parse_args().scene)

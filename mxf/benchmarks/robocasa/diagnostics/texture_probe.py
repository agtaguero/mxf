"""Compare a cube texture on six views in native MuJoCo and MotrixSim."""

from mxf.paths import ROOT

import argparse
import importlib.metadata
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from mxf.records import file_sha256, write_json
from mxf.benchmarks.robocasa import materials as robocasa_materials


FACES = ("px", "nx", "py", "ny", "pz", "nz")
PIXELS = (30, 38, 58, 66)
COLORS = np.array([[255, 8, 8], [8, 255, 8], [8, 8, 255], [255, 255, 8]])
DEFAULT = ROOT / "runs/robocasa-cube-materials.json"


def marker(folder, kind):
    rgb = COLORS[[[0, 1], [2, 3]]].repeat(32, axis=0).repeat(32, axis=1)
    image = folder / "marker.png"
    Image.fromarray(rgb.astype("uint8")).save(image)
    root = ET.fromstring('<mujoco><visual><global offwidth="96" offheight="96"/>'
                         '<headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/></visual>'
                         '<asset/><worldbody/></mujoco>')
    ET.SubElement(root.find("asset"), "texture", type="cube", name="marker", file=str(image.resolve()))
    ET.SubElement(root.find("asset"), "material", texture="marker", name="surface", specular="0", shininess="0")
    body = root.find("worldbody")
    ET.SubElement(body, "geom", name="subject", type=kind, size=".7 .7 .7" if kind == "box" else ".7 .7",
                  material="surface", group="1")
    for face, name in enumerate(FACES):
        pos = np.array(robocasa_materials.face_point(face, 0, 0))
        up = [0, 0, 1] if face < 4 else [0, 1, 0]
        x = np.cross(up, pos)
        y = np.cross(pos, x)
        ET.SubElement(body, "camera", name=name, pos=" ".join(map(str, 2.7 * pos)),
                      xyaxes=" ".join(map(str, np.r_[x, y])), fovy="50")
    return ET.ElementTree(root)


def capture(engine, kind, folder):
    folder.mkdir(parents=True, exist_ok=True)
    tree = marker(folder, kind)
    path = folder / "scene.xml"
    frames = {}
    bindings = None
    if engine == "mujoco":
        import mujoco
        tree.write(path)
        model = mujoco.MjModel.from_xml_path(str(path))
        state = mujoco.MjData(model)
        mujoco.mj_forward(model, state)
        with mujoco.Renderer(model, height=96, width=96) as renderer:
            for name in FACES:
                renderer.update_scene(state, camera=name)
                frames[name] = renderer.render().copy()
    else:
        import motrixsim as mx
        from motrixsim import msd, render
        mapping = robocasa_materials.prepare(tree, folder)
        tree.write(path)
        world = msd.from_file(path)
        model = msd.build(world)
        bindings = robocasa_materials.readback(world, model, mapping)
        state = mx.SceneData(model)
        model.forward_kinematic(state)
        for cam in model.cameras:
            cam.set_render_target("image", 96, 96)
        app = render.RenderApp(headless=True)
        try:
            app.launch(model, render_settings=render.RenderSettings(
                simplify_render_mesh=False, enable_shadow=False, enable_ssao=False, enable_oit=False,
                share_lights_between_envs=False))
            app.opt.set_group_vis(0, False)
            cameras = {cam.name: app.get_camera(cam.index) for cam in model.cameras}
            deadline = time.monotonic() + 25
            while True:
                app.sync(state, wait=True)
                tickets = {name: cam.capture() for name, cam in cameras.items()}
                app.sync(state, wait=True)
                for name, ticket in tickets.items():
                    frame = ticket.take_image()
                    if frame is not None:
                        frames[name] = np.array(frame.pixels[..., :3])
                if len(frames) == 6 and all(len(set(labels(samples(v)))) >= 3 for v in frames.values()):
                    break
                if time.monotonic() > deadline:
                    break
                time.sleep(.1)
        finally:
            app.close()
    result = {}
    for name, frame in frames.items():
        target = folder / (name + ".png")
        Image.fromarray(frame).save(target)
        result[name] = {"pixels": samples(frame), "image_sha256": file_sha256(target)}
    write_json(folder / "faces.json", {"backend_version": importlib.metadata.version(engine), "shape": kind,
               "views": result, "material_readback": bindings})


def samples(image):
    return [np.median(image[y-1:y+2, x-1:x+2], axis=(0, 1)).astype(int).tolist() for y in PIXELS for x in PIXELS]


def labels(pixels):
    rgb = np.asarray(pixels, dtype=float)
    if rgb.shape != (len(PIXELS)**2, 3) or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 255:
        raise ValueError("Invalid marker RGB samples")
    low, high = rgb.min(axis=1), rgb.max(axis=1)
    norm = (rgb - low[:, None]) / np.maximum(1., high - low)[:, None]
    distances = np.linalg.norm(norm[:, None, :] - (COLORS - 8.) / 247., axis=2)
    return np.where((high-low >= 12) & (distances.min(axis=1) < .6), distances.argmin(axis=1), -1).tolist()


def check_shape(raw, shape):
    native, target = (raw["captures"][shape][engine] for engine in ("mujoco", "motrixsim"))
    report = target["material_readback"]
    if (report["mapping_sha256"] != raw["mapping_sha256"] or report["differences"] or report["cube_shapes"] != [shape]
            or report["material_bindings"] != report["required_materials"] or report["cube_surfaces"] != 1):
        return False
    for name in FACES:
        left, right = (labels(record["views"][name]["pixels"]) for record in (native, target))
        if set(left) != {0, 1, 2, 3} or left != right:
            return False
    return True


def admitted(readback, backend_version, calibration=None):
    if (not readback or readback.get("schema") != "mxf.robocasa.materials.v1" or readback.get("differences") != [] or
            readback["material_bindings"] != readback["required_materials"]):
        return False
    if not readback["cube_textures"]:
        return readback["cube_surfaces"] == 0
    if (not calibration or readback["mapping_sha256"] != calibration["mapping_sha256"] or not readback["cube_shapes"] or
            readback["cube_surfaces"] < len(readback["cube_shapes"]) or not readback["required_materials"]):
        return False
    return all(s in calibration["captures"] and calibration["captures"][s]["motrixsim"]["backend_version"] == backend_version
               and check_shape(calibration, s) for s in readback["cube_shapes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("mujoco", "motrixsim", "compare"))
    parser.add_argument("--shape", choices=("box", "cylinder"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.engine != "compare":
        if args.shape is None:
            parser.error("--shape is required for a render")
        capture(args.engine, args.shape, args.runs / args.shape / args.engine)
        return
    raw = {"schema": "mxf.robocasa.cube-projection.v1", "mapping_sha256": file_sha256(Path(robocasa_materials.__file__)),
           "captures": {}}
    for shape in ("box", "cylinder"):
        raw["captures"][shape] = {}
        for engine in ("mujoco", "motrixsim"):
            folder = args.runs / shape / engine
            record = json.loads((folder / "faces.json").read_bytes())
            for name in FACES:
                target = folder / (name + ".png")
                sample = record["views"][name]
                if file_sha256(target) != sample["image_sha256"] or samples(np.asarray(Image.open(target))) != sample["pixels"]:
                    raise ValueError("Changed marker capture")
            raw["captures"][shape][engine] = record
    raw["matched"] = {shape: check_shape(raw, shape) for shape in raw["captures"]}
    write_json(args.output, raw)
    print(json.dumps(raw["matched"]))
    if not all(raw["matched"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

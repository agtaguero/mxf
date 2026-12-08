"""Render RoboDojo's three USD cameras from the live MotrixSim model."""

from contextlib import contextmanager
from collections import deque
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def save_frame(frame, output, name):
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Invalid RGB camera buffer for {name}")
    Image.fromarray(frame).save(output / f"{name}.png")
    return {"path": f"{name}.png", "size": [frame.shape[1], frame.shape[0]],
            "pixel_sha256": hashlib.sha256(frame.tobytes()).hexdigest()}


def native_observation(env, output):
    import omni.replicator.core as rep

    manager = env.obs_manager
    annotated = []
    try:
        for i, name in enumerate(manager.camera_manager.camera_names[0]):
            if name in CAMERAS:
                product = manager.capture_manager.tiled_render_products[i].path
                camera_params = rep.AnnotatorRegistry.get_annotator("camera_params")
                camera_params.attach([product])
                annotated.append((name, product, camera_params))
        manager.render_for_capture()
        obs = manager.get_obs()[0]
        projections = {name: np.asarray(handle.get_data()["cameraProjection"]).reshape(4, 4).copy()
                       for name, _, handle in annotated}
    finally:
        for _, product, handle in annotated:
            handle.detach([product])
    cameras = {}
    for i, name in enumerate(manager.camera_manager.camera_names[0]):
        if name in CAMERAS:
            rgb = np.asarray(obs["vision"][name]["color"])
            sensor = manager.camera_manager.cameras[0][i]
            pos, quat = sensor.get_world_pose(camera_axes="usd")
            pos, quat = (np.asarray(v.cpu() if hasattr(v, "cpu") else v) for v in (pos, quat))
            intrinsics = sensor.get_intrinsics_matrix(device="cpu")
            cameras[name] = {**save_frame(rgb, output, name),
                             "intrinsic_cv": manager.camera_manager.get_camera_intrinsics(i, 0),
                             "sensor_intrinsic_cv": np.asarray(intrinsics), "world_pose_wxyz": np.r_[pos, quat],
                             "render_projection": projections[name]}
    return {"state": {k: np.asarray(v).tolist() for k, v in obs["state"].items() if k.endswith("_joint_state")},
            "instruction": obs["instruction"], "cameras": cameras}


def resolve_packaged_textures(world, destination):
    from motrixsim import msd

    assets = world.assets
    textures = assets.textures
    extracted = {}
    for texture in textures.values():
        if texture.source.variant != "file":
            continue
        source = str(texture.source.value)
        package, separator, entry = source.partition("[")
        if not separator or not entry.endswith("]") or not package.lower().endswith(".usdz"):
            continue
        member = entry[:-1]
        if source not in extracted:
            destination.mkdir(exist_ok=True)
            digest = hashlib.sha256()
            with NamedTemporaryFile(dir=destination, delete=False) as sink:
                partial = Path(sink.name)
            try:
                with ZipFile(package) as archive, archive.open(member) as stream, partial.open("wb") as sink:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                        sink.write(chunk)
                sha256 = digest.hexdigest()
                name = sha256 + Path(member).suffix
                os.replace(partial, destination / name)
            finally:
                partial.unlink(missing_ok=True)
            extracted[source] = {"package": Path(package).name, "member": member, "file": name, "sha256": sha256}
        texture.source = msd.TextureSource.file(destination / extracted[source]["file"])
    assets.textures = textures
    world.assets = assets
    return list(extracted.values())


def import_cameras(world, path):
    from motrixsim import msd
    from pxr import Usd, UsdGeom, UsdRender

    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    geometry = world.hierarchy
    cameras, mounts, specifications = [], {}, {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdRender.Product):
            continue
        product = UsdRender.Product(prim)
        for path in product.GetCameraRel().GetTargets():
            name = path.name
            if name not in CAMERAS:
                continue
            if name in specifications:
                raise ValueError(f"RoboDojo stage has several render products for {name}")
            sensor = UsdGeom.Camera(stage.GetPrimAtPath(path))
            world_pose = cache.GetLocalToWorldTransform(sensor.GetPrim())
            camera_parent = None
            pose = world_pose
            if name != "cam_head":
                link = sensor.GetPrim().GetParent().GetParent()
                camera_parent = str(link.GetPath())
                pose = world_pose * cache.GetLocalToWorldTransform(link).GetInverse()
            w, h = product.GetResolutionAttr().Get()
            fx = w * sensor.GetFocalLengthAttr().Get() / sensor.GetHorizontalApertureAttr().Get()
            near, far = sensor.GetClippingRangeAttr().Get()
            quat = pose.ExtractRotationQuat()
            camera = msd.Camera(
                name=name, position=list(pose.ExtractTranslation()),
                orientation=[*quat.GetImaginary(), quat.GetReal()],
                fovy=float(np.rad2deg(2 * np.arctan(h / (2 * fx)))), znear=near, zfar=far,
                resolution=[w, h], render_target=msd.RenderTarget.Image,
            )
            if camera_parent is None:
                cameras.append(camera)
            else:
                camera.position_track = msd.PositionTrack.FixedLocal
                camera.rotation_track = msd.RotationTrack.FixedLocal
                mounts[camera_parent] = camera
            specifications[name] = {
                "usd_prim": str(path), "mount": camera_parent, "size": [w, h],
                "intrinsic_cv": [[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]],
                "world_from_camera_gl": np.asarray(world_pose).T,
            }
    if set(specifications) != set(CAMERAS):
        raise ValueError("RoboDojo stage lacks a calibrated head or wrist camera")

    def attach(link):
        if link.name in mounts:
            link.cameras = [*link.cameras, mounts.pop(link.name)]
        link.children = [attach(child) for child in link.children]
        return link

    bodies = geometry.bodies
    for body in bodies:
        body.link = attach(body.link)
    if mounts:
        raise ValueError(f"RoboDojo wrist camera mounts were not imported: {tuple(mounts)}")
    geometry.bodies = bodies
    geometry.cameras = [*geometry.cameras, *cameras]
    world.hierarchy = geometry
    return specifications


@contextmanager
def live_views(model, data, diagnostics=None):
    from motrixsim import render
    from mxf.benchmarks.libero.motrix import camera_tile_changes, camera_tiles, stable_tiles

    renderer = render.RenderApp(headless=True)
    try:
        renderer.launch(model, render_settings=render.RenderSettings(
            simplify_render_mesh=False, enable_shadow=False, enable_ssao=False, enable_oit=False,
            share_lights_between_envs=False,
        ))
        renderer.opt.set_group_vis(3, False)
        cameras = {cam.name: cam for cam in model.cameras.tolist()}
        handles = {name: renderer.get_camera(cameras[name].index) for name in CAMERAS}

        def capture():
            renderer.sync(data, wait=True)
            tasks = {name: handle.capture() for name, handle in handles.items()}
            renderer.sync(data, wait=True)
            frames = {}
            for name, task in tasks.items():
                image = task.take_image()
                if image is None:
                    raise RuntimeError(f"Missing live RoboDojo camera {name}")
                frames[name] = np.array(image.pixels[:, :, :3], copy=True)
            return frames

        previous = capture()
        # Compare disjoint short exposure windows to distinguish late geometry
        # uploads from antialiasing variation at sub-pixel edges. Only reduced
        # tiles are buffered. Policy observations always use live RGB captures.
        history = {name: deque([camera_tiles(frame)], maxlen=8) for name, frame in previous.items()}
        start = time.monotonic()
        stable_since = None
        attempts = 0
        unstable = list(CAMERAS)
        unstable_count = dict.fromkeys(CAMERAS, 0)
        while time.monotonic() - start < 90:
            frames = capture()
            attempts += 1
            now = time.monotonic()
            unstable = []
            for name, frame in frames.items():
                samples = history[name]
                samples.append(camera_tiles(frame))
                if len(samples) < 8 or not np.any(frame != frame[0, 0]):
                    unstable.append(name)
                    continue
                blocks = np.stack(samples).reshape(2, 4, *samples[0].shape).mean(axis=1)
                delta = np.abs(blocks[1] - blocks[0]).max(axis=-1)
                raw_delta = np.abs(samples[-1] - samples[-2]).max(axis=-1)
                if not stable_tiles(delta) or raw_delta.mean() > 2.:
                    unstable.append(name)
            if unstable:
                stable_since = None
                for name in unstable:
                    unstable_count[name] += 1
            elif stable_since is None:
                stable_since = now
            if now - start > 2 and stable_since is not None and now - stable_since >= .4:
                break
            prior, previous = previous, frames
            time.sleep(0.1)
        else:
            if diagnostics is not None:
                from mxf.records import write_json
                views = {}
                for name in CAMERAS:
                    delta = camera_tile_changes(prior[name], frames[name])
                    views[name] = {"unstable_captures": unstable_count[name], "tile_mean_change": float(delta.mean()),
                        "tiles_changed_over_8": int((delta > 8.).sum()), "tiles": delta.size,
                        "spatial_std": frames[name].std(axis=(0, 1)).tolist(),
                        "previous": save_frame(prior[name], diagnostics, f"{name}-warmup-previous"),
                        "latest": save_frame(frames[name], diagnostics, f"{name}-warmup-latest")}
                write_json(diagnostics / "camera-warmup.json", {"captures": attempts, "views": views})
            raise RuntimeError(f"RoboDojo camera uploads did not stabilize in {attempts} captures; last unstable views: {unstable}")
        yield capture, cameras
    finally:
        renderer.close()


def camera_receipt(frames, cameras, data, specs, output):
    result = {}
    for name, frame in frames.items():
        if [frame.shape[1], frame.shape[0]] != specs[name]["size"]:
            raise ValueError(f"Unexpected RoboDojo camera size for {name}")
        result[name] = {**specs[name], **save_frame(frame, output, name),
                        "motrixsim_fovy_deg": float(cameras[name].fovy),
                        "motrixsim_world_pose_xyzw": cameras[name].get_pose(data)}
    return result


def preview(model, data, specs, output):
    with live_views(model, data, output) as (capture, cameras):
        return camera_receipt(capture(), cameras, data, specs, output)

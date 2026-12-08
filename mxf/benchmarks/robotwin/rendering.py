"""MotrixSim RGB capture for fixed and randomly relit RoboTwin scenes."""

from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

from mxf.records import write_json


class SceneCameras:
    def __init__(self, model, data, cameras):
        self.model, self.data, self.cameras = model, data, cameras
        self.renderer = None

    def start(self):
        from motrixsim import render

        self.close()
        model = self.model
        cameras = {cam.name: cam for cam in model.cameras.tolist()}
        for name, spec in self.cameras.items():
            cameras[name].set_render_target("image", *spec["size"])
        self.camera_handles = {}
        self.renderer = render.RenderApp(headless=True)
        self.renderer.launch(
            model,
            render_settings=render.RenderSettings(
                simplify_render_mesh=False, enable_shadow=False, enable_ssao=False,
                enable_oit=False, share_lights_between_envs=False,
            ),
        )
        self.renderer.opt.set_group_vis(0, False)
        self.camera_handles = {
            name: self.renderer.get_camera(cameras[name].index) for name in self.cameras
        }
        return self.settled_frames()

    def settled_frames(self):
        from mxf.benchmarks.libero.motrix import stable_camera

        start = time.monotonic()
        previous = self.frames()
        while time.monotonic() - start < 20:
            time.sleep(0.1)
            current = self.frames()
            if time.monotonic() - start > 2 and all(stable_camera(previous[n], current[n]) for n in self.cameras):
                return current
            previous = current
        raise RuntimeError("RoboTwin MotrixSim camera assets did not load")

    def frames(self):
        self.renderer.sync(self.data, wait=True)
        captures = {name: cam.capture() for name, cam in self.camera_handles.items()}
        self.renderer.sync(self.data, wait=True)
        images = {}
        for name, capture in captures.items():
            image = capture.take_image()
            if image is None:
                raise RuntimeError(f"Missing RoboTwin view {name}")
            images[name] = np.array(image.pixels[:, :, :3], copy=True)
        return images

    def close(self):
        if self.renderer is not None:
            self.camera_handles.clear()
            self.renderer.close()
            self.renderer = None


def links(root):
    yield root
    for child in root.children:
        yield from links(child)


class RelitScene:
    """Keep the live solver in the episode and bound each GPU rebuild to one process."""

    def __init__(self, engine):
        import h5py

        self.temp = tempfile.TemporaryDirectory(dir=engine.output)
        self.folder = Path(self.temp.name).resolve()
        try:
            (self.folder / "robot.urdf").write_text(engine.aloha.urdf)
            # The first body is the robot from this URDF. The other bodies
            # use the sampled SAPIEN visual meshes, including articulated links.
            robot, *objects = engine.aloha.world.hierarchy.bodies
            if robot.link.name != engine.robot.get_root().name:
                raise ValueError("Unexpected robot root in RoboTwin render scene")
            with h5py.File(self.folder / "surfaces.h5", "x") as archive:
                for body in objects:
                    for link in links(body.link):
                        for geom in link.geoms:
                            if geom.visual.group != 1:
                                continue
                            group = archive.create_group(f"{len(archive):08d}")
                            group.attrs["name"] = geom.name
                            group.attrs["link"] = link.name
                            group.attrs["pose"] = np.r_[geom.position, geom.orientation]
                            mesh = engine.meshes[geom.mesh].source.value["data"]
                            for key in ("vertices", "triangles", "normal", "texcoord"):
                                values = getattr(mesh, key)
                                if values is not None:
                                    group.create_dataset(key, data=values)
                            mat = engine.materials[geom.visual.material]
                            group.attrs["color"] = mat.color
                            group.attrs["roughness"] = mat.roughness
                            group.attrs["metallic"] = mat.metallic
                            if mat.texture_name:
                                from motrixsim import msd
                                tex = engine.textures[mat.texture_name]
                                group.attrs["texture"] = str(tex.source.value)
                                group.attrs["srgb"] = tex.color_space == msd.ColorSpace.Srgb
        except BaseException:
            self.close()
            raise

    def close(self):
        self.temp.cleanup()

    def capture(self, engine):
        lights = []
        for light in engine.convert_lights():
            source = light.type_
            power = source.value.illuminance if source.variant == "directional" else source.value.intensity
            lights.append(dict(kind=source.variant, power=power, color=light.color, position=light.position,
                               direction=light.direction, shadow=light.cast_shadows))
        cameras = {n: {**engine.cameras[n], "pose": cam.get_pose(engine.data)} for n, cam in engine.camera_models.items()}
        world = engine.aloha.world
        state = {"links": dict(zip(engine.model.link_names, engine.model.get_link_poses(engine.data), strict=True)),
                 "cameras": cameras, "lights": lights, "ambient": list(engine.scene.ambient_light),
                 "brightness": world.visual.ambient_light.brightness}
        with tempfile.TemporaryDirectory(dir=self.folder) as request:
            request = Path(request)
            write_json(request / "state.json", state)
            # The SDK fixes lights at launch and retains allocations on each
            # new launch. Process exit releases both the device and host pools.
            subprocess.run([sys.executable, "-B", "-m", __name__, str(request), str(os.getpid())],
                           check=True, timeout=90)
            with np.load(request / "rgb.npz", allow_pickle=False) as frames:
                return {name: frames[name] for name in cameras}


def render_snapshot(request):
    import h5py
    import motrixsim as mx
    from motrixsim import msd
    from mxf.benchmarks.robotwin.surfaces import mesh_asset

    folder = request.parent
    state = json.loads((request / "state.json").read_bytes())
    world = msd.from_file(folder / "robot.urdf")
    assets, hierarchy = world.assets, world.hierarchy
    robot, = hierarchy.bodies
    surfaces = {}
    for link in links(robot.link):
        surfaces[link.name] = [g for g in link.geoms if not (g.collision_mask.collide_group or g.collision_mask.collide_with)]
    meshes, mats, textures = assets.meshes, assets.materials, assets.textures
    sampled_textures = {}
    with h5py.File(folder / "surfaces.h5", "r") as archive:
        for group in archive.values():
            meta = group.attrs
            name = meta["name"]
            g = msd.Geometry()
            g.name = g.mesh = name
            g.shape = msd.ShapeType.Mesh
            g.position, g.orientation = meta["pose"][:3], meta["pose"][3:]
            mask = g.collision_mask
            mask.collide_group, mask.collide_with = 0, 0
            g.collision_mask = mask
            meshes[name] = mesh_asset(name, group["vertices"], group["triangles"], group.get("normal"), group.get("texcoord"))
            mat = msd.Material()
            mat.name, mat.color, mat.roughness, mat.metallic = name, list(meta["color"]), meta["roughness"], meta["metallic"]
            if "texture" in meta:
                key = (meta["texture"], bool(meta["srgb"]))
                if key not in sampled_textures:
                    tex = msd.Texture()
                    tex.name = f"sampled_texture_{len(sampled_textures)}"
                    tex.type_, tex.source = msd.TextureType.D2, msd.TextureSource.file(key[0])
                    tex.color_space = msd.ColorSpace.Srgb if key[1] else msd.ColorSpace.Linear
                    textures[tex.name] = tex
                    sampled_textures[key] = tex.name
                mat.texture_name, mat.tex_origin = sampled_textures[key], msd.TexcoordOrigin.TopLeft
            mats[name] = mat
            vis = g.visual
            vis.group, vis.material = 1, name
            g.visual = vis
            surfaces.setdefault(meta["link"], []).append(g)
    assets.meshes, assets.materials, assets.textures = meshes, mats, textures
    world.assets = assets
    bodies = []
    for name, geoms in surfaces.items():
        if geoms:
            pose = state["links"][name]
            body, link = msd.Body(), msd.Link()
            link.name, link.local_translation, link.local_rotation = name, pose[:3], pose[3:]
            link.geoms = geoms
            body.link = link
            bodies.append(body)
    hierarchy.bodies = bodies
    hierarchy.cameras = [msd.Camera(name=n, position=c["pose"][:3], orientation=c["pose"][3:], fovy=c["fovy"],
                                    znear=c["near"], zfar=c["far"], resolution_x=c["size"][0], resolution_y=c["size"][1])
                         for n, c in state["cameras"].items()]
    lights = []
    for spec in state["lights"]:
        light = msd.Light()
        light.name, light.color = f"sapien_light_{len(lights)}", spec["color"]
        light.position, light.direction, light.cast_shadows = spec["position"], spec["direction"], spec["shadow"]
        if spec["kind"] == "directional":
            desc = msd.DirectionalLightDesc()
            desc.illuminance = spec["power"]
            light.type_ = msd.LightType.directional(desc)
        else:
            desc = msd.PointLightDesc()
            desc.intensity = spec["power"]
            light.type_ = msd.LightType.point(desc)
        lights.append(light)
    hierarchy.lights = lights
    world.hierarchy, world.actuators = hierarchy, []
    vis = world.visual
    ambient = vis.ambient_light
    ambient.color, ambient.brightness = state["ambient"], state["brightness"]
    vis.ambient_light, vis.disable_near_clip = ambient, True
    world.visual = vis
    model = world.build()
    data = mx.SceneData(model)
    model.forward_kinematic(data)
    view = SceneCameras(model, data, state["cameras"])
    try:
        np.savez(request / "rgb.npz", **view.start())
    finally:
        view.close()


if __name__ == "__main__":
    from mxf.runtime.memory import bind_to_parent, ensure_budget
    bind_to_parent(int(sys.argv[2]))
    ensure_budget("episode")
    render_snapshot(Path(sys.argv[1]))

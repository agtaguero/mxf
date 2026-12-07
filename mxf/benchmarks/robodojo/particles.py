"""RoboDojo particle capability probe, using the native task layouts and object classes."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from mxf.paths import ROOT
import sys
import subprocess

import numpy as np

from mxf.records import write_json


def score_predicates(rules):
    """Distinct deformable queries registered by the released task, including trigger branches."""
    result = {}
    def visit(value):
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            pair = value.get("tuple")
            if (isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
                    and (pair[0].startswith("is_garment_") or pair[0] in ("is_A_fluid_in_B", "is_A_fluid_not_in_B"))):
                result[json.dumps(pair, sort_keys=True)] = pair
            else:
                for item in value.values():
                    visit(item)
    visit(rules)
    return list(result.values())


def source_assets(root):
    results = {}
    for kind, task in (("Garment", "fold_clothes"), ("Fluid", "pour_liquid_into_cup")):
        layout = root / "Assets" / "Eval_Layout/RoboDojo/arx_x5/0" / f"{task}_0.json"
        config = next(iter(json.loads(layout.read_text())[kind].values()))[0]
        source = (
            root
            / "Assets/Object/RoboDojo"
            / kind
            / config["category"]
            / f"{config['category_idx']:05d}"
            / "object.usdz"
        )
        results[kind] = (source, config, hashlib.sha256(layout.read_bytes()).hexdigest())
    return results


def isaac(args):
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "active_gpu": args.gpu, "physics_gpu": args.gpu,
                             "multi_gpu": False, "width": 128, "height": 128})
    try:
        import carb
        import torch
        from omegaconf import OmegaConf
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCuboid
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import UsdGeom

        sys.path.insert(0, str(args.source))
        from env.scene_manager.objects.garment import GarmentObject
        from env.scene_manager.objects.fluid import FluidObject

        world = World(
            stage_units_in_meters=1.0, physics_dt=0.004, rendering_dt=0.004, backend="torch", device="cpu"
        )
        ctx = world.get_physics_context()
        ctx.enable_gpu_dynamics(True)
        ctx.set_broadphase_type("GPU")
        ctx.enable_fabric(False)
        settings = carb.settings.get_settings()
        for flag in ("updateToUsd", "updateParticlesToUsd"):
            settings.set_bool("/physics/" + flag, True)
        cube = world.scene.add(
            DynamicCuboid(
                "/World/probe_cube", "probe_cube", position=np.array([1.0, 0.0, 1.0]), size=0.04, mass=0.1
            )
        )
        stage = get_current_stage()
        from mxf.resources import source_revision
        revision = source_revision("robodojo", args.source)
        objects, manifest = {}, {}
        for kind, (path, config, layout_sha) in source_assets(args.source).items():
            config = json.loads(json.dumps(config).replace("$Robodojo_ASSETS", str(args.source / "Assets")))
            base = f"/World/envs/env_0/{kind}/{config['category']}/instance_0"
            cls = GarmentObject if kind == "Garment" else FluidObject
            objects[kind] = cls(
                prim_path=base,
                usd_path=str(path),
                inst_config=OmegaConf.create(config),
                env_origin=torch.zeros((1, 3)),
                default_pos=torch.tensor(config["default_pos"]),
                default_ori=torch.tensor(config["default_ori"]),
                scale=torch.tensor(config["scale"]),
            )
            obj = objects[kind]
            prim = obj.mesh_prim_path if kind == "Garment" else str(obj.particle_point_instancer_path)
            manifest[kind] = {
                "asset": str(path),
                "source_revision": revision,
                "layout_sha256": layout_sha,
                "prim": prim,
                "particle_system": obj.particle_system_path,
            }
            if hasattr(obj, "particle_mass"):
                manifest[kind].update(particle_mass_kg=float(obj.particle_mass),
                                      particle_density_kg_m3=float(obj.particle_density))
        world.reset()
        mesh = UsdGeom.Mesh.Get(stage, manifest["Garment"]["prim"])

        def get_arrays():
            return {
                "Garment": np.asarray(mesh.GetPointsAttr().Get(), dtype=float).copy(),
                "Fluid": np.asarray(objects["Fluid"].get_particle_positions()[0], dtype=float).copy(),
            }

        before = get_arrays()
        # Flatten retains runtime-authored particle APIs and resolves the referenced garment.
        from .usd import export_stage
        export_stage(stage, args.output / "particles.usdc")
        write_json(args.output / "source.json", manifest)
        initial_cube = np.array(cube.get_world_pose()[0])
        for _ in range(100):
            world.step(render=False)
        after = get_arrays()
        np.savez_compressed(
            args.output / "native_positions.npz",
            **{f"{k}_{i}": v for i, obs in (("initial", before), ("final", after)) for k, v in obs.items()},
        )
        result = {}
        for kind in before:
            shift = after[kind] - before[kind]
            result[kind] = {
                "points": len(shift),
                "rms_displacement_m": float(np.sqrt(np.mean(np.sum(shift**2, axis=1)))),
                "max_shape_change_m": float(np.linalg.norm(shift - shift.mean(axis=0), axis=1).max()),
            }
        write_json(
            args.output / "isaac.json",
            {
                "reference": result,
                "physics_steps": 100,
                "timestep_s": 0.004,
                "cube_drop_m": float(initial_cube[2] - cube.get_world_pose()[0][2]),
            },
        )
    finally:
        app.close()


def state_interfaces(world, model, data, query):
    return {name: sorted(n for n in dir(obj) if any(t in n.lower() for t in ("cloth", "fluid", "particle", "deform")))
            for name, obj in (("SceneData", data), ("SceneModel", model), ("World", world), ("query", query))}


def layout_points(stage, layout_manager, layout):
    from pxr import UsdGeom

    result = {}
    for kind in ("Garment", "Fluid"):
        records = layout_manager.get_layout_records(0, kind)
        if len(records) != sum(len(group) for group in layout.get(kind, {}).values()):
            raise ValueError(f"Native {kind} inventory differs from the selected layout")
        for item in records:
            name = item["inst_name"]
            label = item.get("label") or name
            obj = layout_manager.get_scene_object(0, name)
            if kind == "Garment":
                prim = str(obj.mesh_prim_path)
                points = UsdGeom.Mesh.Get(stage, prim).GetPointsAttr().Get()
            else:
                prim = str(obj.particle_point_instancer_path)
                points = obj.get_particle_positions()[0]
            values = np.asarray(points, dtype="<f4").copy()
            if values.ndim != 2 or values.shape[1] != 3 or not len(values) or not np.isfinite(values).all():
                raise ValueError(f"Missing native {kind} state for {label}")
            result[label] = (kind, prim, values)
    return result


def motrix(args):
    import motrixsim as mx
    from motrixsim import msd
    from pxr import Usd, UsdGeom

    reference = args.reference or args.output
    source = reference / "particles.usdc"
    manifest = json.loads((reference / "source.json").read_text())
    stage = Usd.Stage.Open(str(source))
    schema = {}
    for kind, spec in manifest.items():
        prim = stage.GetPrimAtPath(spec["prim"])
        attr = (
            UsdGeom.Mesh(prim).GetPointsAttr()
            if kind == "Garment"
            else UsdGeom.PointInstancer(prim).GetPositionsAttr()
        )
        schema[kind] = {
            "prim_type": prim.GetTypeName(),
            "api_schemas": list(prim.GetMetadata("apiSchemas").GetAppliedItems()),
            "authored_points": len(attr.Get()),
            "system_prim_type": stage.GetPrimAtPath(spec["particle_system"]).GetTypeName(),
        }
    world = msd.from_file(source)
    sim = world.simulate_option
    sim.timestep = 0.004
    world.simulate_option = sim
    model = msd.build(world)
    data = mx.SceneData(model)
    model.forward_kinematic(data)
    bodies = [b.link.name for b in world.hierarchy.bodies if b.free is not None]
    cube = model.get_link(next(name for name in bodies if "probe_cube" in name))

    def cube_z():
        return float(cube.get_position(data)[2])

    z = cube_z()
    for _ in range(100):
        model.step(data)
    surfaces = state_interfaces(world, model, data, mx.query)
    result = {
        "motrixsim": importlib.metadata.version("motrixsim"),
        "usd2msd": importlib.metadata.version("usd2msd"),
        "source": schema,
        "floating_bases": bodies,
        "joints": list(model.joint_names),
        "dof_pos": len(data.dof_pos),
        "dof_vel": len(data.dof_vel),
        "cube_drop_m": z - cube_z(),
        "steps": 100,
        "timestep_s": 0.004,
        "particle_state_interfaces": surfaces,
    }
    if bodies == [cube.name] and not model.joint_names and not any(surfaces.values()):
        result["status"] = {
            "Garment": "missing_dynamic_vertex_state",
            "Fluid": "missing_dynamic_particle_state",
        }
    else:
        result["status"] = {"Garment": "requires_state_api_review", "Fluid": "requires_state_api_review"}
    write_json(args.output / f"motrix-{result['motrixsim']}.json", result)


def sdk(args):
    """Check model compilation and the separate deformable rendering interface."""
    import motrixsim as mx
    from motrixsim import msd, render

    xml = """
    <mujoco>
      <option timestep="0.004"/>
      <worldbody>
        <camera name="probe_view" pos="0 0 2"/>
        <body name="probe_ball" pos="-0.5 0 0.5">
          <freejoint name="probe_free"/>
          <geom type="sphere" size="0.06" mass="0.1"/>
        </body>
        <flexcomp name="probe_cloth" type="grid" dim="2" count="3 3 1"
                  spacing="0.1 0.1 0.1" mass="0.1" radius="0.003"/>
      </worldbody>
    </mujoco>
    """
    (args.output / "minimal-flex.xml").write_text(xml)
    flex_error = None
    try:
        world = msd.from_str(xml, format="mjcf")
    except RuntimeError as error:
        if "unknown variant `flexcomp`" not in str(error):
            raise
        flex_error = str(error)
        rigid_xml = xml[: xml.index("        <flexcomp")] + "</worldbody></mujoco>"
        world = msd.from_str(rigid_xml, format="mjcf")
    hierarchy = world.hierarchy
    cameras = hierarchy.cameras
    camera, = cameras
    if hasattr(msd, "RenderTarget"):
        camera.render_target = msd.RenderTarget.Image
        camera.resolution = [128, 128]
    hierarchy.cameras = cameras
    world.hierarchy = hierarchy
    model = msd.build(world)
    data = mx.SceneData(model)
    model.forward_kinematic(data)
    probe = model.get_link("probe_ball")
    start_z = probe.get_position(data)[2]
    for _ in range(100):
        model.step(data)
    version = importlib.metadata.version("motrixsim")
    result = {
        "motrixsim": version,
        "dof_pos": len(data.dof_pos),
        "dof_vel": len(data.dof_vel),
        "flexcomp_import_error": flex_error,
        "floating_joints": [joint.name for joint in model.floating_bases],
        "rigid_control_drop_m": start_z - probe.get_position(data)[2],
        "render_mesh_api": hasattr(render, "DeformableGeometryFrame"),
        "render_verification": None,
        "special_configurations": {
            "fold_clothes": "missing_dynamic_vertex_state",
            "fold_clothes_random": "missing_dynamic_vertex_state",
            "pour_liquid_into_cup": "missing_dynamic_particle_state",
            "pour_liquid_into_cup_random": "missing_dynamic_particle_state",
            "pour_by_language": "missing_dynamic_particle_state",
        },
    }
    if args.render and result["render_mesh_api"]:
        result["render_verification"] = render_probe(model, data, args.output)
    write_json(args.output / f"sdk-{version}.json", result)


def render_probe(model, data, output):
    from PIL import Image
    from motrixsim import render

    vertices = np.array([[0.05, -0.3, 0], [0.5, -0.3, 0], [0.5, 0.3, 0], [0.05, 0.3, 0]], dtype=np.float32)
    normals = np.tile(np.array([0, 0, 1], dtype=np.float32), (4, 1))
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    draw = render.DeformableGeometryDraw(0, 6)
    app = render.RenderApp(headless=True)
    try:
        app._configure_deformable_geometry(render.DeformableGeometryLayout(4, 6, 1))
        app.launch(model)
        camera = app.get_camera(model.cameras.tolist()[0].index)
        before = data.dof_pos.copy()
        frames = {}
        for name, shift in (("initial", 0.0), ("displaced", 0.27)):
            updated = vertices + np.array([0, shift, 0], dtype=np.float32)
            app._queue_deformable_geometry(
                render.DeformableGeometryFrame(updated.ravel(), normals.ravel(), indices, [draw])
            )
            app.sync(data, wait=True)
            capture = camera.capture()
            app.sync(data, wait=True)
            image = capture.take_image()
            if image is None:
                raise RuntimeError("No RGB from the deformable rendering probe")
            frames[name] = np.asarray(image.pixels)[:, :, :3].copy()
            Image.fromarray(frames[name]).save(output / f"deformable-{name}.png")
        return {
            "changed_pixels": np.count_nonzero(np.any(frames["initial"] != frames["displaced"], axis=2)),
            "dof_pos_unchanged": np.array_equal(before, data.dof_pos),
        }
    finally:
        app.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["isaac", "motrix", "sdk"])
    p.add_argument("--source", type=Path, default=ROOT / "upstream/robodojo")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", type=Path, help="Directory containing the original Isaac particle scene")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--render", action="store_true", help="Exercise the v1 deformable draw API")
    args = p.parse_args()
    from mxf.runtime.memory import ensure_budget
    ensure_budget("episode")
    args.source, args.output = args.source.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    {"isaac": isaac, "motrix": motrix, "sdk": sdk}[args.backend](args)


if __name__ == "__main__":
    main()

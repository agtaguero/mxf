"""Exercise the MotrixSim GPU deformable solvers with a released RoboDojo particle layout."""

from mxf.paths import ROOT

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from mxf.records import file_sha256, write_json
from mxf.benchmarks.robodojo.cloth_springs import ClothSprings, ClothStep, bind_springs


def world_positions(prim, local):
    from pxr import UsdGeom
    transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    return (np.asarray(local) @ transform[:3, :3] + transform[3, :3]).astype(np.float32)


def cloth_topology(prim, sample, springs=None):
    count = len(sample["points"])
    select = np.arange(count, dtype=np.int32)
    expand = select.copy()
    triangles = sample["triangles"]
    remap = prim.GetAttribute("physxParticle:weldedVerticesRemapToOrig")
    if remap and remap.HasAuthoredValueOpinion():
        select = np.asarray(remap.Get(), dtype=np.int32)
        expand = np.asarray(prim.GetAttribute("physxParticle:weldedVerticesRemapToWeld").Get(), dtype=np.int32)
        welded = np.asarray(prim.GetAttribute("physxParticle:weldedTriangleIndices").Get(), dtype=np.int32).reshape(-1, 3)
        if (expand.shape != (count,) or select.ndim != 1 or not len(select) or np.any(select < 0)
                or np.any(select >= count) or np.any(expand < 0) or np.any(expand >= len(select))
                or not np.array_equal(expand[select], np.arange(len(select))) or
                not np.array_equal(welded, expand[triangles])):
            raise ValueError("Released cloth weld mapping does not reproduce the original triangle topology")
        for key in ("rest", "points", "velocity"):
            if key in sample:
                np.testing.assert_allclose(sample[key][select][expand], sample[key], rtol=0, atol=1e-6)
        triangles = welded
    springs = ClothSprings.read(prim) if springs is None else springs
    receipt = {"render_points": count, "simulation_points": len(select), "springs": len(springs.lengths),
               "original_to_solver_sha256": hashlib.sha256(expand.astype("<i4").tobytes()).hexdigest(),
               "spring_arrays_sha256": springs.fingerprint(len(select)),
               "native_spring_network_bound": False}
    return select, expand, triangles, receipt


def read_layout(scene):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    native = json.loads((scene / "native.json").read_bytes())
    particles = native["particle_states"]
    if (file_sha256(scene / "scene.usdc") != native["usd_sha256"] or
            file_sha256(scene / "particle-states.npz") != particles["sha256"]):
        raise ValueError("Particle probe inputs differ from the native reset")
    mask = Usd.StagePopulationMask()
    for row in particles["samples"].values():
        mask.Add(row["prim"])
    stage = Usd.Stage.OpenMasked(str(scene / "scene.usdc"), mask)
    for root in stage.GetRootLayer().rootPrims:
        if root.typeName == "PhysicsScene":
            mask.Add(root.path)
    for row in particles["samples"].values():
        prim = stage.GetPrimAtPath(row["prim"])
        for target in prim.GetRelationship("physxParticle:particleSystem").GetTargets():
            mask.Add(target)
    stage.SetPopulationMask(mask)
    for row in particles["samples"].values():
        prim = stage.GetPrimAtPath(row["prim"])
        system_path, = prim.GetRelationship("physxParticle:particleSystem").GetTargets()
        system = stage.GetPrimAtPath(system_path)
        for relation in system.GetRelationships():
            if relation.GetName().startswith("material:binding"):
                for material_path in relation.GetTargets():
                    mask.Add(material_path)
    stage.SetPopulationMask(mask)
    samples = {}
    with np.load(scene / "particle-states.npz", allow_pickle=False) as packet:
        for label, row in particles["samples"].items():
            prim = stage.GetPrimAtPath(row["prim"])
            category = row["category"]
            attr = (UsdGeom.Mesh(prim).GetPointsAttr() if category == "Garment"
                    else UsdGeom.PointInstancer(prim).GetPositionsAttr())
            local = np.asarray(attr.Get(), dtype=np.float32)
            np.testing.assert_allclose(local, packet[f"after_{row['array_index']}"], atol=1e-5, rtol=0)
            if local.shape != (row["after_points"], 3) or not np.isfinite(local).all():
                raise ValueError(f"Invalid native points for {label}")
            item = {"category": category, "points": world_positions(prim, local),
                    "mass": float(prim.GetAttribute("physics:mass").Get())}
            velocities = prim.GetAttribute("velocities").Get()
            if velocities is not None:
                transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
                item["velocity"] = (np.asarray(velocities) @ transform[:3, :3]).astype(np.float32)
                if item["velocity"].shape != local.shape or not np.isfinite(item["velocity"]).all():
                    raise ValueError(f"Invalid native point velocities for {label}")
            system_path, = prim.GetRelationship("physxParticle:particleSystem").GetTargets()
            system = stage.GetPrimAtPath(system_path)
            for name in ("contactOffset", "restOffset", "solverPositionIterationCount"):
                item[name] = system.GetAttribute(name).Get()
            if category == "Garment":
                mesh = UsdGeom.Mesh(prim)
                speed = system.GetAttribute("maxVelocity")
                if speed and speed.HasAuthoredValueOpinion():
                    item["max_velocity_m_s"] = float(speed.Get())
                if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
                    raise ValueError("Cloth surface needs indexed triangle faces")
                item["triangles"] = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), np.int32).reshape(-1, 3)
                item["rest"] = world_positions(prim, prim.GetAttribute("physxParticle:restPoints").Get())
                springs = ClothSprings.read(prim)
                item["springs"] = springs
                item["topology"] = cloth_topology(prim, item, springs)
                material, _ = UsdShade.MaterialBindingAPI(system).ComputeBoundMaterial("physics")
                scale = material.GetPrim().GetAttribute("physxPBDMaterial:gravityScale") if material else None
                physics, = [UsdPhysics.Scene(p) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
                gravity = np.asarray(physics.GetGravityDirectionAttr().Get()) * physics.GetGravityMagnitudeAttr().Get()
                item["gravity"] = gravity * (float(scale.Get()) if scale and scale.HasAuthoredValueOpinion() else 1.)
                for key in ("Stretch", "Shear", "Bend"):
                    item[key] = float(prim.GetAttribute("physxAutoParticleCloth:spring" + key + "Stiffness").Get())
            else:
                if category != "Fluid" or prim.GetAttribute("physxParticle:fluid").Get() is not True:
                    raise ValueError(f"Unknown native deformable material for {label}")
                spacing = 2 * float(system.GetAttribute("fluidRestOffset").Get())
                mass = item["mass"] / len(local)
                density = mass / spacing**3
                if "particle_mass_kg" in row and not np.allclose(
                        [mass, density], [row["particle_mass_kg"], row["particle_density_kg_m3"]], rtol=1e-5):
                    raise ValueError("Fluid point mass or density differs from the original runtime values")
                material, _ = UsdShade.MaterialBindingAPI(system).ComputeBoundMaterial("physics")
                parameters = {}
                if material:
                    for attr in material.GetPrim().GetAttributes():
                        group, _, key = attr.GetName().partition(":")
                        if group == "physxPBDMaterial" and attr.HasAuthoredValueOpinion():
                            parameters[key] = float(attr.Get())
                item.update(density=density, spacing=spacing, native_pbd_material=parameters)
            samples[label] = item
    return native, samples


def check_cloth_travel(samples, positions, tick, dt):
    offset = 0
    for label, sample in samples.items():
        initial = sample["points"]
        section = positions[offset:offset + len(initial)]
        offset += len(initial)
        speed = sample.get("max_velocity_m_s")
        if speed is None or not np.isfinite(speed) or speed <= 0:
            continue
        # Allow one native contact envelope in addition to the travel possible
        # since reset. A diverging f32 trajectory can still contain finite values.
        limit = speed * tick * dt + sample["contactOffset"]
        distance = np.linalg.norm(section.astype(np.float64) - initial, axis=1).max()
        if distance > limit:
            raise ValueError(f"Cloth {label} travelled {distance:.4g} m by physics step {tick}, "
                             f"exceeding {limit:.4g} m at the native speed limit {speed:g} m/s")


def solver_options(samples, dt, *, substeps=1):
    from motrixsim.gpu.build import GpuSceneBuildOptions, DeformableBuildInputs, VbdBuildOptions
    from motrixsim.gpu.cloth import ClothParameterAuthoring, MeshClothAuthoring
    from motrixsim.gpu.vbd.authoring import ClothVbdAuthoring, VbdSolverConfigAuthoring
    from motrixsim.gpu import mpm
    from motrixsim.gpu.unified_collision.config import CollisionConfig

    materials, cloths, vbd, points = ClothParameterAuthoring(), [], [], []
    configs = {}
    damping_numerator = damping_denominator = 0.
    bounds = np.concatenate([r["points"] for r in samples.values()])
    for label, row in samples.items():
        if row["category"] == "Garment":
            obj = MeshClothAuthoring(vertices=row["rest"], triangles=row["triangles"], total_mass=row["mass"],
                                     constitutive_model="stretch_area")
            count = len(row["triangles"])
            graph = row.get("springs")
            iterations = int(row["solverPositionIterationCount"])
            if graph is None:
                materials.assign_stretch_area(obj, 0, count, materials.add_stretch_area(row["Stretch"], row["Shear"]))
                materials.assign_bending(obj, 0, count, materials.add_bending(row["Bend"]))
            else:
                graph.assign_materials(materials, obj, count)
                stiffness = graph.stiffness.astype(float)
                # The VBD release has one Rayleigh coefficient. Fit beta*k to the source axial damping.
                damping_numerator += stiffness @ graph.damping
                damping_denominator += stiffness @ stiffness
                iterations = max(1, (iterations + substeps - 1) // substeps)
            cloths.append(obj)
            vbd.append(ClothVbdAuthoring(obj, VbdSolverConfigAuthoring(iterations)))
            configs[label] = {"law": "VBD native distance springs" if graph is not None else "VBD stretch, area and bending",
                              "mass_kg": row["mass"], "iterations_per_substep": iterations,
                              "triangles": count, "source_stretch_shear_bend": [row[k] for k in ("Stretch", "Shear", "Bend")]}
        else:
            # The public GPU release provides corotated elastic materials. This
            # separate transport probe never grants a liquid-policy or scoring gate.
            density = row["density"]
            volume = row["mass"] / (len(row["points"]) * density)
            points.append(mpm.MpmMaterialPointAuthoring(row["points"], density, mpm.MpmUniformRestVolume(volume),
                          mpm.FixedCorotatedParameters(100., .3)))
            configs[label] = {"law": "fixed_corotated_elastic_control", "mass_kg": row["mass"], "density_kg_m3": density,
                              "native_pbd_material": row.get("native_pbd_material", {}),
                              "youngs_modulus_pa": 100., "poisson_ratio": .3, "rest_volume_m3": volume}
    opts = None
    if points:
        lo, hi = bounds.min(axis=0) - .1, bounds.max(axis=0) + .1
        lo[2] -= .1
        opts = mpm.MpmBuildOptions(mpm.MpmSimulationDomain(tuple(map(float, lo)), tuple(map(float, hi))), .01, dt / 4)
    beta = damping_numerator / damping_denominator if damping_denominator else 0.
    inputs = DeformableBuildInputs(cloths=cloths, cloth_parameters=materials, cloth_vbd=vbd, vbd=VbdBuildOptions(stiffness_damping=beta),
                                   mpm_material_points=points, mpm=opts)
    distances = {(r["restOffset"], r["contactOffset"]) for r in samples.values()}
    if len(distances) != 1:
        raise ValueError("The native particle systems use different rigid contact offsets")
    rest, detect = distances.pop()
    collision = CollisionConfig(contact_distance=float(rest), detection_margin=float(detect))
    return GpuSceneBuildOptions(deformable=inputs, collision=collision), configs


def plane_reference(batch=32):
    """Exercise the release's static-plane VBD profile on a regular two-triangle patch."""
    from motrixsim import msd
    from motrixsim.gpu import SceneData, SceneModel
    from motrixsim.gpu.particle.data import ParticleData
    from motrixsim.gpu.vbd.data import VbdSolverData
    surface = np.array([[-.02, -.02, .04], [.02, -.02, .04], [.02, .02, .04], [-.02, .02, .04]], np.float32)
    native = {"category": "Garment", "rest": surface, "points": surface, "triangles": np.array([[0, 1, 2], [0, 2, 3]]),
              "mass": .04, "Stretch": 1000., "Shear": 100., "Bend": 5., "solverPositionIterationCount": 8,
              "restOffset": .002, "contactOffset": .01}
    options, _ = solver_options({"patch": native}, .001)
    world = msd.from_str('<mujoco><option timestep=".001"/><worldbody><geom type="plane" size="2 2 .1"/></worldbody></mujoco>')
    model = SceneModel.from_world(world, max_contact_constraints=64, build_options=options)
    data = SceneData(model, batch)
    try:
        domains = data.low.view_domains()
        positions = domains.require("particle", ParticleData).view().position
        solver = domains.require("vbd", VbdSolverData)
        observations = []
        for tick in range(401):
            if not tick % 20:
                z = positions.numpy()[:, :, 2]
                observations.append({"tick": tick, "min_z": float(z.min()), "max_z": float(z.max()),
                    "contacts": int(solver.contact_workset.counts.numpy().max()),
                    "contact_status": int(solver.contact_workset.status.numpy().max()),
                    "invalid_solver_state": int(solver.invalid_state.numpy().max())})
            if tick < 400:
                model.step_no_capture(data)
    finally:
        data.close()
    return {"batch": batch, "dt": .001, "release_profile": "vbd:rigid_contact", "measurements": observations}


def run(scene, output):
    native, samples = read_layout(scene)
    import warp as wp
    from motrixsim import msd
    from motrixsim.gpu import SceneData, SceneModel
    from motrixsim.gpu import mpm
    from motrixsim.gpu.particle.data import ParticleData
    device = wp.get_device()
    if not device.is_cuda:
        raise RuntimeError("MotrixSim GPU requires a CUDA device for the release kernels")
    physical, indices, offset = {}, [], 0
    for label, item in samples.items():
        if "topology" in item:
            select, expand, triangles, _ = item["topology"]
            physical[label] = {**item, **{k: item[k][select] for k in ("rest", "points", "velocity") if k in item},
                               "triangles": triangles}
        else:
            physical[label] = item.copy()
            expand = np.arange(len(item["points"]), dtype=np.int32)
        indices.append(offset + expand)
        offset += len(physical[label]["points"])
    render_indices = np.concatenate(indices)
    cloths = [s for s in physical.values() if "springs" in s]
    microsteps = max([4] + [max(s["solverPositionIterationCount"], s["springs"].substeps(s["points"], s["mass"], native["dt"]))
                           for s in cloths])
    step_dt = native["dt"] / microsteps
    world_start = np.concatenate([obj["points"] for obj in physical.values()])
    # The separate plane fixture lets the actual surface strike after a short
    # free fall. It deliberately has its own identity, distinct from the task.
    floor = float(world_start[:, 2].min()) - .04
    origin = np.zeros(3, np.float32)
    gravity = np.array([0., 0., -9.81])
    if cloths:
        # Keep small gravitational displacements resolvable in f32. Export the
        # trace back in the original task's world frame.
        origin[:] = [*world_start[:, :2].mean(axis=0), floor]
        floor = float(origin[2])
        for item in physical.values():
            for key in ("points", "rest"):
                if key in item:
                    item[key] = item[key] - origin
        gravity = cloths[0]["gravity"]
    start = world_start - origin
    target, materials = solver_options(physical, step_dt, substeps=microsteps)
    plane_z = floor - float(origin[2])
    control = '' if cloths else (f'<body name="control" pos="2 0 {plane_z+.25}">'
                                '<freejoint/><geom type="box" size=".01 .01 .01" mass=".01"/></body>')
    xml = (f'<mujoco><option timestep="{step_dt}" gravity="{" ".join(map(str, gravity))}"/><worldbody>'
           f'<geom name="floor" type="plane" pos="0 0 {plane_z}" size="1 1 .01"/>{control}</worldbody></mujoco>')
    core = msd.build(msd.from_str(xml))
    model = SceneModel.from_cmodel(core, build_options=target)
    if cloths:
        bind_springs(model.low, core, target.collision, [item["springs"] for item in cloths])
    collision = {"contact_distance_m": target.collision.contact_distance, "detection_margin_m": target.collision.detection_margin,
                 "passes": [{"name": task.name, "pair_capacity": task.broadphase_pair_capacity,
                             "contact_capacity": task.contact_capacity} for task in model.low.collision.detection_tasks]}
    if model.low.vbd_contact_response_plan:
        collision["vbd_response_routes"] = [{"name": e.pass_name, "plane_point": e.plane_point, "plane_normal": e.plane_normal}
                                            for e in model.low.vbd_contact_response_plan.entries]
    authored = np.concatenate([s.get("rest", s["points"]) for s in physical.values()])
    velocity = np.concatenate([s.get("velocity", np.zeros_like(s["points"])) for s in physical.values()])
    np.testing.assert_allclose(model.low.particle.initial_position.numpy(), authored, atol=1e-6, rtol=0)
    # Rest triangles are already compiled. Initialize data, collision and VBD history
    # from the actual settled USD state rather than teleporting a rest-state scene.
    model.low.particle.initial_position.assign(start)
    model.low.particle.initial_velocity.assign(velocity)
    data = SceneData(model)
    try:
        particle = data.low.view_domains().require("particle", ParticleData).view()
        location = particle.position
        vbd_data = None
        contact_trace = []
        if cloths:
            from motrixsim.gpu.vbd.data import VbdSolverData
            vbd_data = data.low.view_domains().require("vbd", VbdSolverData)
            ids = model.low.vbd.global_particle_ids.numpy()
            local_start = np.ascontiguousarray(start[ids][None, :, :])
            for buffer in (vbd_data.previous_position, vbd_data.inertial_target, vbd_data.working_position):
                buffer.assign(local_start)
            collision["vbd_workset_capacity"] = model.low.vbd_contact_workset_layout.total_capacity
            cloth_step = ClothStep(model, data, particle, vbd_data, cloths, step_dt)
        if location.shape != (1, len(start)):
            raise ValueError(f"Unexpected particle ordering or capacity {location.shape} for {len(start)} points")
        np.testing.assert_allclose(particle.velocity.numpy()[0], velocity, atol=1e-6, rtol=0)
        trace = [location.numpy()[0][render_indices] + origin]
        np.testing.assert_allclose(trace[0], np.concatenate([s["points"] for s in samples.values()]), atol=1e-6, rtol=0)
        startup = []
        def startup_sample(step):
            startup.append({"microstep": step, "min_height_above_plane_m": float(location.numpy()[0, :, 2].min() - plane_z),
                            "contacts": int(vbd_data.contact_workset.counts.numpy().max()),
                            "contact_status": int(vbd_data.contact_workset.status.numpy().max()),
                            "invalid_solver_state": int(vbd_data.invalid_state.numpy().max())})
        if cloths:
            startup_sample(0)
        for tick in range(1, 101):
            for step in range(microsteps):
                if cloths:
                    cloth_step.step()
                    if tick == 1 and (step < 4 or step + 1 == microsteps):
                        startup_sample(step + 1)
                else:
                    model.step_no_capture(data)
            if tick % 10 == 0:
                frame = location.numpy()[0]
                if not np.isfinite(frame).all():
                    raise ValueError(f"Nonfinite target particles at physics step {tick}")
                if cloths:
                    check_cloth_travel(physical, frame, tick, native["dt"])
                trace.append(frame[render_indices] + origin)
                if vbd_data is not None:
                    contacts = vbd_data.contact_workset
                    contact_trace.append({"tick": tick, "contacts": int(contacts.counts.numpy().max()),
                        "contact_status": int(contacts.status.numpy().max()),
                        "max_correction_m": float(contacts.correction_depth.numpy().max()),
                        "invalid_solver_state": int(vbd_data.invalid_state.numpy().max()),
                        "failed_solver_blocks": int(vbd_data.failed_block_count.numpy().max())})
    finally:
        data.close()
    trace = np.stack(trace)
    if cloths and (not any(s["contacts"] for s in contact_trace) or trace[:, :, 2].min() < floor - target.collision.contact_distance):
        raise ValueError("Cloth did not make valid contact with the MotrixSim fixture plane")
    file = output / "gpu-positions.npz"
    np.savez_compressed(file, positions=trace, physics_ticks=np.arange(0, 101, 10), original_to_solver=render_indices)
    labels, offset = {}, 0
    for label, spec in samples.items():
        count = len(spec["points"])
        displacement = trace[:, offset:offset+count] - trace[0:1, offset:offset+count]
        relative = displacement - displacement.mean(axis=1, keepdims=True)
        labels[label] = {"points": count, "first_index": offset, "material": materials[label],
                         **({"native_cloth_topology": {**spec["topology"][3], "native_spring_network_bound": True}}
                            if "topology" in spec else {}),
                         "native_velocity_readback": "velocity" in spec,
                         "max_motion_m": float(np.linalg.norm(displacement, axis=-1).max()),
                         "max_shape_change_m": float(np.linalg.norm(relative, axis=-1).max()),
                         "min_height_above_probe_plane_m": float(trace[:, offset:offset+count, 2].min() - floor)}
        offset += count
    return {"schema": "mxf.robodojo.gpu-particle-probe.v1", "task": native["task"], "seed": native["seed"],
            "layout": native["layout"], "layout_sha256": native["layout_sha256"], "native_scene_sha256": native["usd_sha256"],
            "native_particles_sha256": native["particle_states"]["sha256"], "gpu_positions_sha256": file_sha256(file),
            "scene": "isolated_plane_fixture", "plane_height_m": floor, "physics_ticks": 100, "dt": native["dt"],
            "gpu_substeps_per_tick": microsteps, "collision": collision,
            **({"vbd_contact_samples": contact_trace} if contact_trace else {}),
            **({"vbd_startup": startup, "reference_plane_drop": plane_reference(),
                "single_environment_plane_drop": plane_reference(1), "solver_origin_world_m": origin,
                "gravity_m_s2": gravity, "peak_cloth_speed_m_s": cloth_step.peak_speed,
                "vbd_stiffness_damping_s": model.low.vbd.stiffness_damping} if cloths else {}),
            "gpu": device.name, "architecture": device.arch, "labels": labels,
            "mpm_materials": [name for name, _ in mpm.mpm_constitutive_models.snapshot()],
            "versions": {k: importlib.metadata.version(k) for k in ("motrixsim-core", "motrixsim-gpu", "warp-lang")}}


def score_trace(scene, directory, source):
    from mxf.benchmarks.robodojo.particles import score_predicates
    from mxf.benchmarks.robodojo.reward import RewardEpisode, decode_rule
    sys.path.insert(0, str(source.resolve(strict=True)))
    native = json.loads((scene / "native.json").read_bytes())
    path = scene / "native-control-differential.json"
    if file_sha256(path) != native["control_rule_trace_sha256"]:
        raise ValueError("The live native scoring fixture changed")
    original = json.loads(path.read_bytes())
    receipt = json.loads((directory / "gpu-particle-probe.json").read_bytes())
    if (receipt["native_scene_sha256"] != native["usd_sha256"] or
            receipt["gpu_positions_sha256"] != file_sha256(directory / "gpu-positions.npz")):
        raise ValueError("The GPU trace does not belong to the original scene")
    frame = original["particle_reset_frame"]
    rules = score_predicates(native["reward_rules"])
    measurements = []
    with np.load(directory / "gpu-positions.npz", allow_pickle=False) as trace:
        episode = None
        for tick, points in zip(trace["physics_ticks"], trace["positions"], strict=True):
            for label, layout in receipt["labels"].items():
                begin = layout["first_index"]
                frame["particles"][label]["positions_world"] = points[begin:begin+layout["points"]]
            frame["physics_step"] = int(tick)
            if episode is None:
                scale = next(iter(native["robots"].values()))["gripper_scale"]
                episode = RewardEpisode(native, scale, frame, scene)
                parser = type(episode.manager.func_parser)(1)
                parser.initialize(episode.state)
                parser.init_state()
            values = [float(getattr(parser, name)({**decode_rule(kwargs, parser), "env_idx": 0})) for name, kwargs in rules]
            if tick == 0 and values != original["native_particle_predicates_at_reset"]:
                raise ValueError("The GPU reset gave a different original garment or fluid predicate")
            measurements.append({"tick": int(tick), "predicates": values})
    return {"schema": "mxf.robodojo.gpu-particle-rules.v1", "fixture": "fixed_native_robots_and_containers",
            "native_controls_sha256": file_sha256(path), "positions_sha256": receipt["gpu_positions_sha256"],
            "task_source_sha256": file_sha256(source / f"task/RoboDojo/tasks/{native['task']}.py"),
            "parser_sha256": file_sha256(source / "env/reward_manager/func_parser.py"),
            "rules": rules, "native_reset": original["native_particle_predicates_at_reset"], "measurements": measurements}


def installed_probe(args):
    """Run inside a dedicated GPU worker, before the RGB scene is allocated."""
    runtime = Path(os.environ.get("MXF_MOTRIX_GPU_OVERLAY", ROOT / ".runtime/overlays/motrix-gpu"))
    python = Path(os.environ.get("MXF_MOTRIX_GPU_PYTHON", args.project_root / ".runtime/envs/motrix/bin/python"))
    if not (runtime / "motrixsim/gpu").is_dir() or not python.is_file():
        return {"status": "not_installed"}
    directory = args.output / "deformable"
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / "probe.log"
    pythonpath = [str(ROOT), str(runtime.resolve()), os.environ.get("PYTHONPATH", "")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(pythonpath), "WARP_CACHE_PATH": str(directory.resolve() / "warp")}
    try:
        with log.open("wb") as stream:
            proc = subprocess.run([str(python), "-B", "-m", "mxf.benchmarks.robodojo.deformable", "--scene", str(args.reference),
                                   "--output", str(directory), "--parent-pid", str(os.getpid())],
                                  stdout=stream, stderr=subprocess.STDOUT, timeout=300, env=env)
    except subprocess.TimeoutExpired:
        return {"status": "failed", "reason": "GPU particle probe exceeded 300 seconds", "log_sha256": file_sha256(log)}
    if proc.returncode:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 8192))
            tail = stream.read().decode(errors="replace").splitlines()
        error = next((s for s in reversed(tail) if "Error:" in s), f"GPU worker exited {proc.returncode}")
        return {"status": "failed", "reason": error[:500], "log_sha256": file_sha256(log)}
    result = {"status": "executed", "receipt_sha256": file_sha256(directory / "gpu-particle-probe.json"),
              "log_sha256": file_sha256(log)}
    controls = args.reference / "native-control-differential.json"
    if controls.is_file() and "particle_reset_frame" in json.loads(controls.read_bytes()):
        from mxf.paths import runtime_python
        log = directory / "score.log"
        env = {**os.environ, "PYTHONPATH": os.pathsep.join((pythonpath[0], str(args.project_root))), "OPENBLAS_NUM_THREADS": "1"}
        cmd = [str(runtime_python(args.project_root, "robodojo")), "-B", "-m", "mxf.benchmarks.robodojo.deformable",
               "--scene", str(args.reference), "--output", str(directory), "--score-source", str(args.source),
               "--parent-pid", str(os.getpid())]
        try:
            with log.open("wb") as stream:
                scored = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env, timeout=300)
            result["rule_status"] = "executed" if scored.returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            result["rule_status"] = "timeout"
        result["rule_log_sha256"] = file_sha256(log)
        if result["rule_status"] == "executed":
            result["rule_sha256"] = file_sha256(directory / "gpu-particle-rules.json")
    return result


def readback(directory, native, entry):
    if entry["status"] == "not_installed":
        return entry
    if file_sha256(directory / "probe.log") != entry["log_sha256"]:
        raise ValueError("Changed GPU particle probe log")
    if entry["status"] == "failed":
        return entry
    path = directory / "gpu-particle-probe.json"
    record = json.loads(path.read_bytes())
    points = directory / "gpu-positions.npz"
    if (entry["status"] != "executed" or file_sha256(path) != entry["receipt_sha256"]
            or file_sha256(points) != record["gpu_positions_sha256"] or record["scene"] != "isolated_plane_fixture"
            or (record["task"], record["seed"], record["layout_sha256"], record["native_scene_sha256"], record["native_particles_sha256"]) !=
               (native["task"], native["seed"], native["layout_sha256"], native["usd_sha256"], native["particle_states"]["sha256"])
            or set(record["labels"]) != set(native["particle_states"]["samples"])):
        raise ValueError("GPU probe differs from the sampled native particle layout")
    with np.load(points, allow_pickle=False) as packet:
        trace = packet["positions"]
        if (not np.array_equal(packet["physics_ticks"], np.arange(0, 101, 10)) or
                trace.shape != (11, sum(r["after_points"] for r in native["particle_states"]["samples"].values()), 3)
                or not np.isfinite(trace).all()):
            raise ValueError("Invalid GPU particle trace")
        offset, simulation_offset = 0, 0
        expansion = packet["original_to_solver"] if "original_to_solver" in packet else None
        if expansion is not None and (expansion.shape != (trace.shape[1],) or expansion.dtype.kind not in "iu"):
            raise ValueError("Invalid particle index expansion")
        for label, m in record["labels"].items():
            count = native["particle_states"]["samples"][label]["after_points"]
            if m["first_index"] != offset or m["points"] != count:
                raise ValueError("GPU particle index or count differs")
            topology = m.get("native_cloth_topology", {})
            nsolver = topology.get("simulation_points", count)
            if topology and expansion is None:
                raise ValueError("Missing original cloth vertex order")
            if expansion is not None:
                mapping = expansion[offset:offset + count] - simulation_offset
                unique, first = np.unique(mapping, return_index=True)
                section = trace[:, offset:offset + count]
                if (not np.array_equal(unique, np.arange(nsolver)) or
                        not np.array_equal(section[:, first][:, mapping], section) or
                        topology and (count != topology["render_points"] or
                            hashlib.sha256(mapping.astype("<i4").tobytes()).hexdigest() != topology["original_to_solver_sha256"])):
                    raise ValueError("Welded GPU particles do not reconstruct the released scoring vertices")
                simulation_offset += nsolver
            delta = trace[:, offset:offset+count] - trace[0:1, offset:offset+count]
            shape = delta - delta.mean(axis=1, keepdims=True)
            if not np.allclose([m["max_motion_m"], m["max_shape_change_m"]],
                               [np.linalg.norm(delta, axis=-1).max(), np.linalg.norm(shape, axis=-1).max()]):
                raise ValueError("Reported GPU particle displacement differs from the measured points")
            height = trace[:, offset:offset+count, 2].min() - record["plane_height_m"]
            if not np.isclose(m["min_height_above_probe_plane_m"], height, atol=1e-6):
                raise ValueError("Reported support height differs from the measured GPU particles")
            offset += count
    if "rule_status" in entry:
        if file_sha256(directory / "score.log") != entry["rule_log_sha256"]:
            raise ValueError("Changed GPU particle predicate log")
        if entry["rule_status"] == "executed":
            from mxf.benchmarks.robodojo.particles import score_predicates
            rules = directory / "gpu-particle-rules.json"
            measured = json.loads(rules.read_bytes())
            rows = measured["measurements"]
            original = directory.parent.parent / "scene/native-control-differential.json"
            if (file_sha256(rules) != entry["rule_sha256"] or measured["positions_sha256"] != record["gpu_positions_sha256"]
                    or measured["native_controls_sha256"] != native["control_rule_trace_sha256"]
                    or file_sha256(original) != measured["native_controls_sha256"]
                    or measured["native_reset"] != json.loads(original.read_bytes())["native_particle_predicates_at_reset"]
                    or measured["rules"] != score_predicates(native["reward_rules"]) or not measured["rules"]
                    or [r["tick"] for r in rows] != list(range(0, 101, 10))
                    or rows[0]["predicates"] != measured["native_reset"] or any(
                        len(r["predicates"]) != len(measured["rules"]) or set(r["predicates"]) - {0., 1.} for r in rows)):
                raise ValueError("Different GPU particle predicate evidence")
            record["original_particle_predicates"] = len(measured["rules"])
            record["task_source_sha256"] = measured["task_source_sha256"]
            record["parser_sha256"] = measured["parser_sha256"]
    return {**entry, **record}


if __name__ == "__main__":
    from mxf.runtime.memory import bind_to_parent, ensure_budget
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-source", type=Path)
    parser.add_argument("--parent-pid", type=int)
    args = parser.parse_args()
    ensure_budget("episode")
    if args.parent_pid:
        bind_to_parent(args.parent_pid)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.score_source:
        write_json(args.output / "gpu-particle-rules.json", score_trace(args.scene, args.output, args.score_source))
    else:
        write_json(args.output / "gpu-particle-probe.json", run(args.scene, args.output))

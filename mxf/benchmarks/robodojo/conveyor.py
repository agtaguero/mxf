"""Compare free-object transport on the original active belt and the imported scene."""

import numpy as np

from mxf.records import file_sha256, write_json

TICKS = 200
STRIDE = 10
# The belt travels 80 mm during the reference probe. Check the entire contact
# trajectory, including lateral drift and motion of objects at the belt edge.
POSITION_TOLERANCE_M = .005


def native_probe(env, stage, reference, output):
    from pxr import Gf, Usd, UsdGeom
    surfaces = []
    for item in reference["layout_object_inventory"]["Dynamic"]["instances"]:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(item["prim"]), Usd.TraverseInstanceProxies()):
            enabled = prim.GetAttribute("physxSurfaceVelocity:surfaceVelocityEnabled")
            if not enabled or not enabled.Get():
                continue
            v = np.asarray(prim.GetAttribute("physxSurfaceVelocity:surfaceVelocity").Get(), dtype=float)
            local = prim.GetAttribute("physxSurfaceVelocity:surfaceVelocityLocalSpace").Get()
            transform = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
            direction = np.asarray(transform.ExtractRotation().TransformDir(Gf.Vec3d(*v))) if local else v
            surfaces.append({"prim": str(prim.GetPath()), "authored_m_s": v, "local_space": bool(local), "world_m_s": direction})
    if len(surfaces) != 1 or np.linalg.norm(surfaces[0]["world_m_s"]) <= 0:
        raise ValueError("Expected one active original straight conveyor")
    layout = env.scene_manager.layout_manager
    names = {k: v["instance_name"] for k, v in reference["objects"].items() if v["category"] == "Rigid"}
    def positions():
        out = {}
        for k, v in names.items():
            position, _ = layout.get_instance_pose(0, inst_name=v, relative=False)
            out[k] = np.asarray(position.cpu() if hasattr(position, "cpu") else position).tolist()
        return out
    trace = [{"tick": 0, "objects": positions()}]
    for tick in range(1, TICKS + 1):
        env.sim_step(render=False)
        if tick % STRIDE == 0:
            trace.append({"tick": tick, "objects": positions()})
    path = output / "native-belt-transport.json"
    write_json(path, {"task": reference["task"], "layout_sha256": reference["layout_sha256"], "surfaces": surfaces, "frames": trace})
    return file_sha256(path)


def bind_surface(world, scene, reference):
    import json
    from motrixsim import msd
    from mxf.geometry import rotation

    path = scene / "native-belt-transport.json"
    if file_sha256(path) != reference["conveyor_trace_sha256"]:
        raise ValueError("Different original conveyor measurement")
    trace = json.loads(path.read_bytes())
    if (trace["task"], trace["layout_sha256"]) != (reference["task"], reference["layout_sha256"]):
        raise ValueError("Different original conveyor layout")
    surface, = trace["surfaces"]
    direction = np.asarray(surface["world_m_s"], dtype=float)
    speed = np.linalg.norm(direction)
    if direction.shape != (3,) or not np.isfinite(speed) or speed <= 0:
        raise ValueError("Expected one finite straight-belt velocity")
    hierarchy = world.hierarchy
    bodies = hierarchy.bodies
    body, = [b for b in bodies if b.link.name == surface["prim"]]
    link = body.link
    if body.free is not None or link.joints or not any(g.collision_mask.collide_group for g in link.geoms):
        raise ValueError("Expected the authored fixed belt surface and its contact geometry")
    # PhysX's kinematic tread receives no reaction from the fixed chassis,
    # floor or table. Preserve that filter when giving it a driven slide DOF.
    static_geoms = list(hierarchy.geoms)
    pending = [b.link for b in bodies if b.free is None and b.link.name != link.name]
    while pending:
        fixed = pending.pop()
        if not fixed.joints:
            static_geoms.extend(fixed.geoms)
            pending.extend(fixed.children)
    def colliders(geoms):
        return sorted({g.name for g in geoms if g.name and (g.collision_mask.collide_group or g.collision_mask.collide_with)})
    tread = colliders(link.geoms)
    chassis = colliders(static_geoms)
    ignores = world.collision_ignores
    ignores.pairs = [*ignores.pairs, *([msd.Endpoint.geom(a), msd.Endpoint.geom(b)] for a in tread for b in chassis)]
    world.collision_ignores = ignores
    joint = msd.Joint()
    joint.name, joint.type_ = link.name + "/surface_motion", msd.JointType.Slide
    joint.axis = rotation(link.local_rotation).T @ (direction / speed)
    # The source is prescribed and cannot recoil. Bound the finite-inertia
    # approximation relative to the measured payload mass at float32 precision.
    payload = sum(float(obj["rigid_state"]["mass"]) for obj in reference.get("objects", {}).values()
                  if obj.get("rigid_state"))
    if payload:
        joint.armature = payload / np.sqrt(np.finfo(np.float32).eps)
    link.joints = [joint]
    body.link = link
    hierarchy.bodies = bodies
    world.hierarchy = hierarchy
    return {"joint": joint.name, "surface": link.name, "local_axis": joint.axis.tolist(), "speed_m_s": float(speed),
            "tread_colliders": tread, "fixed_colliders_excluded": len(chassis),
            "payload_mass_kg": payload, "prescribed_slide_armature_kg": joint.armature}


class MovingSurface:
    def __init__(self, model, binding):
        self.joint = model.get_joint(binding["joint"])
        self.speed = binding["speed_m_s"]

    def before_step(self, data):
        # At every contact solve the stationary track has a translating tread.
        # Only the tread coordinate is prescribed. All loads and manipulation
        # objects acquire velocity through MotrixSim's own contact solver.
        self.joint.set_dof_pos(data, [0.])
        self.joint.set_dof_vel(data, [self.speed])


def target_probe(model, initial, reference, output, surface):
    from motrixsim import SceneData
    data = SceneData(model)
    data.reset(model, initial.dof_pos, initial.dof_vel, forward_kinematic=True)
    for name in model.actuator_names:
        actuator = model.get_actuator(name)
        actuator.set_ctrl(data, actuator.get_ctrl(initial))
    links = {k: model.get_link(v["prim_path"]) for k, v in reference["objects"].items() if v["category"] == "Rigid"}
    frames = []
    for tick in range(TICKS + 1):
        if tick % STRIDE == 0:
            frames.append({"tick": tick, "objects": {k: link.get_position(data).tolist() for k, link in links.items()},
                           "solved_surface_m_s": float(surface.joint.get_dof_vel(data).item())})
        if tick < TICKS:
            surface.before_step(data)
            model.step(data)
    path = output / "target-belt-transport.json"
    write_json(path, {"task": reference["task"], "layout_sha256": reference["layout_sha256"], "frames": frames})
    return file_sha256(path)


def readback(scene, target, native, result):
    import json
    from mxf.evidence import finite_vector, require
    traces = []
    for folder, name, identity in ((scene, "native", native["conveyor_trace_sha256"]), (target, "target", result["conveyor_trace_sha256"])):
        path = folder / f"{name}-belt-transport.json"
        require(file_sha256(path) == identity, "Conveyor trace differs")
        trace = json.loads(path.read_bytes())
        require((trace["task"], trace["layout_sha256"]) == (native["task"], native["layout_sha256"])
                and [r["tick"] for r in trace["frames"]] == list(range(0, TICKS+1, STRIDE)), "Different conveyor task or cadence")
        traces.append(trace)
    speed = finite_vector(traces[0]["surfaces"][0]["world_m_s"], 3)
    direction = speed / np.linalg.norm(speed)
    objects = {}
    keys = {k for k, v in native["objects"].items() if v["category"] == "Rigid"}
    for trace in traces:
        require(all(set(frame["objects"]) == keys for frame in trace["frames"]), "Incomplete set of conveyor objects")
    for key in sorted(keys):
        arrays = [np.stack([finite_vector(row["objects"][key], 3) for row in t["frames"]]) for t in traces]
        require(all(np.allclose(p[0], native["objects"][key]["position"], rtol=0, atol=1e-4) for p in arrays), "Conveyor start pose differs")
        a, b = [(p[-1]-p[0]) @ direction for p in arrays]
        objects[key] = {"native_longitudinal_m": float(a), "target_longitudinal_m": float(b),
                        "max_position_distance_m": float(np.linalg.norm(arrays[0]-arrays[1], axis=1).max())}
    active = any(v["native_longitudinal_m"] > POSITION_TOLERANCE_M for v in objects.values())
    solved = [row["solved_surface_m_s"] for row in traces[1]["frames"][1:] if "solved_surface_m_s" in row]
    if solved:
        require(len(solved) == TICKS // STRIDE and np.isfinite(solved).all(), "Incomplete solved surface velocities")
    return {"physics_ticks": TICKS, "elapsed_s": TICKS*native["dt"], "world_surface_m_s": speed.tolist(), "objects": objects,
            **({"solved_surface_speed_range_m_s": [min(solved), max(solved)]} if solved else {}),
            "position_tolerance_m": POSITION_TOLERANCE_M, "native_transport_observed": active,
            "paired_transport_matched": active and all(v["max_position_distance_m"] <= POSITION_TOLERANCE_M for v in objects.values())}

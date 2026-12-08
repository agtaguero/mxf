"""Read back the native and imported mechanical state of a RoboDojo layout."""

import numpy as np

from mxf.geometry import rigid_group_properties


def articulation_root(asset, prims, links):
    """Resolve the physical root, including a fixed joint attached to the world at either endpoint."""
    from pxr import Sdf, UsdPhysics

    bodies = {Sdf.Path(p): name for name, p in links.items()}
    def owner(target):
        return next((bodies[p] for p in reversed(target.GetPrefixes()) if p in bodies), None)

    anchors, children = set(), set()
    for prim in prims:
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        if not joint.GetJointEnabledAttr().Get() or joint.GetExcludeFromArticulationAttr().Get():
            continue
        left, right = joint.GetBody0Rel().GetForwardedTargets(), joint.GetBody1Rel().GetForwardedTargets()
        if left and right:
            if owner(left[0]) is not None:
                children.add(owner(right[0]))
        elif (left or right) and prim.IsA(UsdPhysics.FixedJoint):
            base = owner((left or right)[0])
            if base is not None:
                anchors.add(base)
    candidates = anchors or {bodies[p.GetPath()] for p in prims if p.GetPath() in bodies and p.HasAPI(UsdPhysics.ArticulationRootAPI)}
    candidates = candidates or set(links) - children
    if len(candidates) != 1 and not anchors:
        parsed = UsdPhysics.LoadUsdPhysicsFromRange(asset.GetStage(), [asset.GetPath()])
        _, descriptions = parsed.get(UsdPhysics.ObjectType.Articulation, ((), ()))
        candidates = {bodies[p] for desc in descriptions for p in desc.rootPrims if p in bodies}
    if len(candidates) != 1:
        raise ValueError(f"Ambiguous articulation base beneath {asset.GetPath()}: {sorted(candidates)}")
    return candidates.pop()


def unique_world_anchors(prims, receipt):
    """Keep one copy of an identical, unbreakable USD fixed constraint to the world."""
    from pxr import UsdPhysics
    seen = {}
    for prim in prims:
        if not prim.IsA(UsdPhysics.FixedJoint) or prim.GetAppliedSchemas():
            yield prim
            continue
        joint = UsdPhysics.FixedJoint(prim)
        ends = tuple(tuple(str(p) for p in rel.GetForwardedTargets()) for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()))
        if (sorted(map(len, ends)) != [0, 1] or not joint.GetJointEnabledAttr().Get() or joint.GetExcludeFromArticulationAttr().Get()
                or any(a.GetNumTimeSamples() or a.HasAuthoredConnections() for a in prim.GetAttributes())
                or min(joint.GetBreakForceAttr().Get(), joint.GetBreakTorqueAttr().Get()) < np.finfo(np.float32).max):
            yield prim
            continue
        attrs = tuple(sorted((a.GetName(), str(a.Get())) for a in prim.GetAttributes()
                             if a.GetName() not in ("physics:breakForce", "physics:breakTorque")))
        key = ends, attrs
        path = str(prim.GetPath())
        if key in seen:
            receipt.append({"retained": seen[key], "duplicate": path, "body": (ends[0] or ends[1])[0]})
        else:
            seen[key] = path
            yield prim


def articulation_readback(model, data, reference):
    measured = {}
    for name, obj in reference["objects"].items():
        if "native_link_poses_wxyz" not in obj:
            continue
        joints, links = {}, {}
        for key, spec in obj["articulation_joints"].items():
            joint = model.get_joint(spec["path"])
            lower, upper = np.asarray(joint.range).ravel()
            joints[key] = {"position": joint.get_dof_pos(data).item(), "velocity": joint.get_dof_vel(data).item(),
                           "limits": [None if np.isneginf(lower) else float(lower), None if np.isposinf(upper) else float(upper)]}
        for key, path in obj["links"].items():
            link = model.get_link(path)
            links[key] = link.get_pose(data)[[0, 1, 2, 6, 3, 4, 5]].tolist() if link is not None else None
        measured[name] = {"joints": joints, "links_wxyz": links}
    return measured


def compare_articulations(native, target):
    expected = {k: s for k, s in native["objects"].items() if s["category"] == "Articulation"}
    actual = target["articulated_objects"]
    if set(actual) != set(expected):
        raise ValueError("Incomplete articulated object inventory")
    issues, joints, links, max_distance, min_dot = [], 0, 0, 0., 1.
    for name, obj in expected.items():
        record = actual[name]
        if set(record["joints"]) != set(obj["articulation_joints"]) or set(record["links_wxyz"]) != set(obj["native_link_poses_wxyz"]):
            raise ValueError(f"Incomplete joint or link inventory on {name}")
        for key, spec in obj["articulation_joints"].items():
            val = record["joints"][key]
            for prop in ("position", "velocity"):
                if not np.isclose(val[prop], spec[prop], rtol=1e-5, atol=1e-5):
                    issues.append(f"articulation_{prop}/{name}/{key}")
            for i, bound in enumerate(("lower", "upper")):
                limit = val["limits"][i]
                # PhysX exposes unlimited angular joints as a sentinel near FLT_MAX.
                native_limit = spec[bound]
                if limit is None:
                    matches = native_limit is None or (-1 if i == 0 else 1) * native_limit >= 1e19
                else:
                    matches = native_limit is not None and np.isclose(limit, native_limit, rtol=1e-5, atol=1e-5)
                if not matches:
                    issues.append(f"articulation_{bound}/{name}/{key}")
            joints += 1
        for key, ref in obj["native_link_poses_wxyz"].items():
            p = record["links_wxyz"][key]
            if p is None:
                issues.append(f"articulation_missing_link/{name}/{key}")
                continue
            a, b = np.asarray(ref), np.asarray(p)
            if a.shape != (7,) or b.shape != (7,) or not np.isfinite([a, b]).all():
                raise ValueError(f"Invalid link pose on {name}/{key}")
            distance = float(np.linalg.norm(a[:3] - b[:3]))
            dot = float(abs(a[3:] @ b[3:]))
            max_distance, min_dot = max(distance, max_distance), min(dot, min_dot)
            if distance > 1e-4 or abs(1. - dot) > 1e-5:
                issues.append(f"articulation_link_frame/{name}/{key}")
            links += 1
    return {"objects": len(expected), "joints": joints, "links": links, "max_position_m": max_distance,
            "min_quaternion_dot": min_dot, "differences": sorted(issues)}


def welded_inertial(link, data):
    """Express the complete movable rigid body in the object's local frame."""
    origin = link.get_position(data).astype(float)
    inverse = link.get_rotation_mat(data).astype(float).T
    todo, parts = [link], []
    while todo:
        child = todo.pop()
        todo.extend(v for v in child.children if v.num_joints == 0)
        frame = inverse @ child.get_rotation_mat(data)
        center = inverse @ (child.get_position(data).astype(float) - origin) + frame @ child.center_of_mass
        xx, yy, zz, xy, xz, yz = child.get_inertia_override(data)
        tensor = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        parts.append((child.mass, center, frame @ tensor @ frame.T))
    mass, center, tensor = rigid_group_properties(parts)
    return {"fixed_group_links": len(parts), "mass": mass, "com": center, "inertia": tensor}


def limit_pair(values):
    # The SDKs encode an unbounded joint using either infinity or FLT_MAX.
    pair = np.asarray(values, dtype=float).reshape(2)
    if np.isnan(pair).any():
        raise ValueError("Invalid joint limits")
    return [None if abs(v) >= np.finfo(np.float32).max / 2 else float(v) for v in pair]


def robot_joint_path(robot, name):
    if "joint_paths" in robot:
        return robot["joint_paths"][name]
    return robot["prim_path"].replace("env_.*", "env_0") + "/joints/" + name


def native_joint_paths(stage, root, names):
    from pxr import Usd, UsdPhysics
    paths = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        name = prim.GetName()
        if prim.IsA(UsdPhysics.Joint) and name in names:
            if name in paths:
                raise ValueError(f"Ambiguous native robot joint {root}/{name}")
            paths[name] = str(prim.GetPath())
    if set(names) != set(paths):
        raise ValueError(f"Unresolved native robot joints under {root}: {sorted(set(names) - set(paths))}")
    return paths


VELOCITY_STOP_DAMPING = 1e7


def velocity_stops(name, limit):
    """One-sided implicit velocity drives reproduce a joint-space speed stop."""
    from motrixsim import msd
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError(f"Invalid native joint velocity limit at {name}")
    maximum = float(np.finfo(np.float32).max)
    for suffix, speed, force in (("lower", -limit, (0., maximum)), ("upper", limit, (-maximum, 0.))):
        stop = msd.Actuator()
        stop.name, stop.target = name + "_velocity_stop_" + suffix, msd.ActuatorTarget.joint(name)
        stop.actuator_type = msd.ActuatorType.velocity(VELOCITY_STOP_DAMPING)
        stop.ctrlrange, stop.forcerange = msd.Range(speed, speed), msd.Range(*force)
        yield stop


def bind_robot_drives(world, reference, *, effort_fingers=()):
    """The upstream ImplicitActuatorCfg overrides the drives authored in the X5 USD."""
    from motrixsim import msd

    properties = {}
    for robot in reference["robots"].values():
        ref = robot.get("drive_properties")
        if ref is None:
            return {}
        for i, name in enumerate(robot["joint_names"]):
            path = robot_joint_path(robot, name)
            properties[path] = {key: values[i] for key, values in ref.items()}
    authored = {}
    actuators = world.actuators
    for drive in actuators:
        name = (drive.name or "").removesuffix("_actuator")
        if name not in properties:
            continue
        if drive.actuator_type.variant != "position":
            raise ValueError(f"Expected an X5 joint position drive at {name}")
        ref, param = properties[name], drive.actuator_type.value
        authored[name] = {"kp": param.kp, "kd": param.damping_value}
        param.kp, param.damping_value, param.damping_type = ref["kp"], ref["kd"], msd.DampingType.Kv
        drive.actuator_type = msd.ActuatorType.motor() if name in effort_fingers else msd.ActuatorType.position(param)
        if name in effort_fingers:
            # Native support drives accept raw setpoints. The Panda can
            # command a negative opening to preload fingers against an object.
            # The physical joint stops and motor force limits still apply.
            drive.ctrlrange = None
        force = limit_pair([-ref["max_force"], ref["max_force"]])
        drive.forcerange = None if force == [None, None] else msd.Range(*force)
    if set(authored) != set(properties):
        raise ValueError(f"Missing imported position drives: {sorted(set(properties) - set(authored))}")
    for name, ref in properties.items():
        if "max_velocity" in ref:
            actuators.extend(velocity_stops(name, ref["max_velocity"]))
    world.actuators = actuators

    def visit(link):
        joints = link.joints
        for joint in joints:
            if joint.name in properties:
                ref = properties[joint.name]
                bounds = limit_pair(ref["limits"])
                joint.pos_limit = None if bounds == [None, None] else msd.Range(*bounds)
                if "armature" in ref:
                    authored[joint.name]["armature"] = joint.armature
                    joint.armature = ref["armature"]
        link.joints = joints
        link.children = [visit(child) for child in link.children]
        return link

    hierarchy = world.hierarchy
    bodies = hierarchy.bodies
    for body in bodies:
        body.link = visit(body.link)
    hierarchy.bodies = bodies
    world.hierarchy = hierarchy
    return authored


def drive_readback(model, data, spec, gripper=None):
    result = {}
    for i, name in enumerate(spec["joint_names"]):
        joint = model.get_joint(robot_joint_path(spec, name))
        drive = model.get_actuator(joint.name + "_actuator")
        result[name] = {
            "target": drive.target_name, "type": drive.typ, "limits": limit_pair(joint.range),
            "position": float(joint.get_dof_pos(data).item()), "velocity": float(joint.get_dof_vel(data).item()),
            "armature": float(joint.get_armature_override(data).item()),
            "command": float(drive.get_ctrl(data).item()), "force_range": limit_pair(drive.force_range)
            if drive.force_range is not None else [None, None],
        }
        if drive.typ == "position":
            result[name].update(kp=float(drive.get_kp_override(data)), kd=float(drive.get_kd_override(data)))
        elif drive.typ == "general":
            result[name].update(kp=float(drive.get_stiffness_override(data)), kd=float(drive.get_damping_override(data)),
                                gain=float(drive.get_gain_override(data)))
        elif gripper is not None and name in gripper.names and drive.typ == "motor":
            finger = gripper.names.index(name)
            result[name].update(kp=gripper.kp[finger], kd=gripper.kd[finger], command=gripper.target[finger],
                                motor_force_n=drive.get_ctrl(data).item(), substeps=gripper.substeps)
        native = spec.get("drive_properties", {})
        if "max_velocity" in native:
            limit = native["max_velocity"][i]
            rows = []
            for suffix, cap, force in (("lower", -limit, [0., None]), ("upper", limit, [None, 0.])):
                stop = model.get_actuator(joint.name + "_velocity_stop_" + suffix)
                if (stop is None or stop.typ != "velocity" or stop.target_name != joint.name or
                        limit_pair(stop.force_range) != force or list(np.ravel(stop.ctrl_range)) != [cap, cap] or
                        float(stop.get_kv_override(data)) != VELOCITY_STOP_DAMPING):
                    raise ValueError(f"Speed stop differs from the original physical limit on {joint.name}")
                rows.append({"type": stop.typ, "velocity": cap, "damping": float(stop.get_kv_override(data)),
                             "force_range": force})
            result[name]["velocity_stops"] = rows
    return result


def compare_mechanics(native, target):
    """Keep numeric residuals and the exact object or joint that differs."""
    measures, issues = {}, []

    def compare(key, label, actual, expected, *, atol=1e-5, rtol=0.):
        a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"Invalid mechanical measurement {key}/{label}")
        error = float(np.max(np.abs(a - b)))
        entry = measures.setdefault(key, {"count": 0, "max": 0., "worst": label})
        entry["count"] += 1
        if error > entry["max"]:
            entry.update(max=error, worst=label)
        if not np.allclose(a, b, rtol=rtol, atol=atol):
            issues.append(f"{key}/{label}")

    rigid = {k: s["rigid_state"] for k, s in native["objects"].items() if s["category"] == "Rigid"}
    if set(rigid) != set(target["welded_inertials"]) or set(native["robots"]) != set(target["robot_drives"]):
        raise ValueError("Native and imported mechanical inventories differ")
    for label, ref in rigid.items():
        imported = target["welded_inertials"][label]
        if imported["fixed_group_links"] < 1:
            raise ValueError(f"Empty rigid group for {label}")
        compare("mass_kg", label, imported["mass"], ref["mass"], atol=1e-5, rtol=1e-5)
        compare("com_m", label, imported["com"], ref["com"], atol=1e-4)
        compare("inertia_kg_m2", label, imported["inertia"], np.reshape(ref["inertia"], (3, 3)), atol=1e-6, rtol=1e-4)
    for side, spec in native["robots"].items():
        drives = target["robot_drives"][side]
        if set(drives) != set(spec["joint_names"]) or len(drives) != len(spec["joint_names"]):
            raise ValueError(f"Joint inventory differs for {side}")
        for i, name in enumerate(spec["joint_names"]):
            actual, label = drives[name], f"{side}/{name}"
            joint_path = robot_joint_path(spec, name)
            if actual["target"] != joint_path or not {"kp", "kd"} <= actual.keys():
                issues.append(f"drive_binding/{label}")
            for key, source in (("position", "joint_position"), ("velocity", "joint_velocity"), ("command", "joint_target")):
                compare(key, label, actual[key], spec[source][i])
            if "drive_properties" not in spec:
                continue
            ref = spec["drive_properties"]
            if "armature" in ref:
                compare("armature", label, actual["armature"], ref["armature"][i], atol=1e-7)
            for gain in ("kp", "kd"):
                if gain in actual:
                    compare(gain, label, actual[gain], ref[gain][i], atol=1e-5, rtol=1e-5)
            if "gain" in actual:
                compare("position_gain", label, actual["gain"], ref["kp"][i], atol=1e-5, rtol=1e-5)
            for index, bound in enumerate(limit_pair(ref["limits"][i])):
                value = actual["limits"][index]
                if (bound is None) != (value is None):
                    issues.append(f"joint_limit/{label}")
                elif value is not None:
                    compare("joint_limit", label, value, bound)
            force = ref["max_force"][i]
            expected = limit_pair([-force, force])
            for bound, value in zip(expected, actual["force_range"], strict=True):
                if (bound is None) != (value is None):
                    issues.append(f"force_limit/{label}")
                elif value is not None:
                    compare("force_limit", label, value, bound, rtol=1e-5)
    result = {"measures": measures, "differences": sorted(set(issues)),
              "native_drives_sampled": all("drive_properties" in s for s in native["robots"].values())}
    if target.get("robot_drive_binding") == "physx_runtime.v1":
        motor_parameters = {}
        for side, spec in native["robots"].items():
            for i, name in enumerate(spec["joint_names"]):
                drive = target["robot_drives"][side][name]
                authored = target["authored_robot_drives"][drive["target"]]
                source = spec["drive_properties"]
                motor_parameters[f"{side}/{name}"] = {
                    "native": {k: source[k][i] for k in ("kp", "kd", "armature", "max_force", "max_velocity")},
                    "authored": authored, "imported": {k: drive[k] for k in ("kp", "kd", "armature", "force_range")}}
        result["runtime_drive_parameters"] = motor_parameters
    return result

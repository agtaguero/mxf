"""Sample MotrixSim contact points and pre-impact velocities for RoboDojo's monitor."""

from collections import deque

import numpy as np


def placement_settings(monitor):
    monitor.bind_scene()
    if not monitor._bound or 0 not in monitor._origins:
        raise ValueError("Original placement monitor did not bind the selected scene")
    actors = [{"path": path, **({"robot": label[0], "finger": label[1]} if isinstance(label, tuple) else {"label": label})}
              for path, (index, label) in monitor._actors.items() if index == 0]
    return {"supports": dict(monitor.item_supports), "min_impulse_ns": monitor.min_contact_impulse,
            "origin": monitor._origins[0].tolist(), "actors": actors}


def add_placement_sensors(world, settings):
    """Match the original resolved actors to the compiled collision shapes, including static supports."""
    from motrixsim import msd

    if not settings:
        return {}
    hierarchy = world.hierarchy
    shapes = list(hierarchy.geoms)
    links = [body.link for body in hierarchy.bodies]
    while links:
        link = links.pop()
        shapes.extend(link.geoms)
        links.extend(link.children)
    paths, groups = {}, {}
    for actor in settings["actors"]:
        key = actor["label"] if "label" in actor else (actor["robot"], actor["finger"])
        paths[actor["path"].rstrip("/")] = key
        groups.setdefault(key, set())
    for geom in shapes:
        path = geom.name
        if not (geom.collision_mask.collide_group or geom.collision_mask.collide_with):
            continue
        while path and path not in paths:
            path = path.rpartition("/")[0]
        if path:
            groups[paths[path]].add(geom.name)
    fingers = [key for key in groups if isinstance(key, tuple)]
    if not fingers or any(len({f for r, f in fingers if r == robot}) < 2 for robot, _ in fingers):
        raise ValueError("Original placement monitor did not resolve both target finger pads")
    specs, added = {}, []
    for item, support in settings["supports"].items():
        for other in [support, *fingers]:
            if not groups.get(item) or not groups.get(other):
                raise ValueError(f"No MotrixSim collision shape for the placement pair {item}/{other}")
            for a in sorted(groups[item]):
                for b in sorted(groups[other]):
                    sensor = msd.ContactSensor()
                    sensor.name = f"placement_{len(added)}"
                    sensor.match_ = msd.ContactMatch.geom_pair(a, b)
                    sensor.reduce, sensor.max_num = msd.ContactSensorReduce.None_, PlacementMonitor.MAX_POINTS
                    report = msd.ContactSensorReport()
                    report.found, report.force, report.pos = True, True, True
                    sensor.report = report
                    added.append(sensor)
                    specs[sensor.name] = (item, other)
    sensors = world.sensors
    sensors.contact = [*sensors.contact, *added]
    world.sensors = sensors
    return specs


class PlacementMonitor:
    MAX_POINTS = 64

    def __init__(self, model, data, reference, sensors):
        self.model, self.data, self.sensors = model, data, sensors
        settings = reference["placement_monitor"]
        self.origin, self.threshold, self.dt = np.asarray(settings["origin"]), settings["min_impulse_ns"], reference["dt"]
        self.supports = settings["supports"]
        self.begin_action()

    def begin_action(self):
        self.held = set()
        self.points = {key: [] for key in self.supports}

    def after_step(self):
        pads, events = {}, []
        for name, (item, other) in self.sensors.items():
            packet = self.model.get_sensor_value(name, self.data)
            count = int(packet[0])
            if packet.shape != (1 + 6 * self.MAX_POINTS,) or count != packet[0] or not 0 <= count < self.MAX_POINTS:
                raise ValueError(f"Incomplete placement point-contact report from {name}")
            points = packet[1:1 + 6 * count].reshape(-1, 6)
            if not np.isfinite(points).all():
                raise ValueError(f"Nonfinite placement contact from {name}")
            for point in points:
                impulse = float(np.linalg.norm(point[:3])) * self.dt
                if impulse < self.threshold:
                    continue
                local = (point[3:] - self.origin).tolist()
                events.append({"item": item, "other": other, "impulse_ns": impulse, "position": local})
                if isinstance(other, tuple):
                    robot, finger = other
                    pads.setdefault((item, robot), set()).add(finger)
                else:
                    self.points[item].append(local)
        self.held.update(item for (item, _), fingers in pads.items() if len(fingers) >= 2)
        return events

    def frame(self):
        return {"held": sorted(self.held), "support_points": self.points}


def add_contact_sensors(world, reference):
    from motrixsim import msd

    if not reference.get("contact_velocity_labels"):
        return {}
    native = reference["contact_monitor_settings"]
    names, sensors = {}, world.sensors
    added = []
    for index, pair in enumerate(reference["contact_pairs"]):
        a, b = pair
        paths = [reference["objects"][label]["prim_path"] for label in pair]
        sensor = msd.ContactSensor()
        sensor.name = f"robodojo_contact_{index}"
        sensor.match_ = msd.ContactMatch.subtree_pair(*paths)
        sensor.reduce = msd.ContactSensorReduce.None_
        sensor.max_num = native["max_contact_count"]
        report = msd.ContactSensorReport()
        report.found, report.force, report.pos = True, True, True
        sensor.report = report
        added.append(sensor)
        names[a, b] = sensor.name
    sensors.contact = [*sensors.contact, *added]
    world.sensors = sensors
    return names


class ImpactMonitor:
    def __init__(self, model, data, reference, sensors):
        self.model, self.data, self.sensors = model, data, sensors
        self.origin = np.asarray(reference["env_origin"])
        self.bodies = {}
        for label in reference["contact_velocity_labels"]:
            obj = reference["objects"][label]
            name = obj["prim_path"]
            self.bodies[label] = (model.get_link(name),
                                  next(b for b in model.floating_bases if b.name == name),
                                  np.asarray(obj["rigid_state"]["com"]))
        settings = reference["contact_monitor_settings"]
        self.samples = {pair: deque(maxlen=settings["max_samples"]) for pair in sensors}
        self.previous = {pair: ([], []) for pair in sensors}
        self.max_points = settings["max_contact_count"]
        self.ticks = self.contact_ticks = 0
        self.max_force = 0.

    def before_step(self):
        states = {}
        for label, (link, base, com) in self.bodies.items():
            pose = link.get_pose(self.data)
            omega = base.get_global_angular_velocity(self.data)
            lin = base.get_global_linear_velocity(self.data) + np.cross(omega, link.get_rotation_mat(self.data) @ com)
            states[label] = {"pos": (pose[:3] - self.origin).tolist(), "quat": pose[[6, 3, 4, 5]].tolist(),
                             "com_local": com.tolist(), "lin": lin.tolist(), "ang": omega.tolist()}
        return states

    def after_step(self, states):
        self.ticks += 1
        events = []
        for pair, name in self.sensors.items():
            packet = self.model.get_sensor_value(name, self.data)
            count = int(packet[0])
            if packet.shape != (1 + 6 * self.max_points,) or count != packet[0] or not 0 <= count <= self.max_points:
                raise ValueError(f"Invalid point contact packet from {name}")
            points = packet[1:1 + count * 6].reshape(count, 6)
            if not np.isfinite(points).all():
                raise ValueError(f"Nonfinite point contact from {name}")
            points = points[points[:, 0] != 0]
            # Isaac's filtered contact view returns the scalar normal force in N.
            forces = points[:, 0].astype(float).tolist()
            positions = (points[:, 3:] - self.origin).tolist()
            old_pos, old_force = self.previous[pair]
            self.previous[pair] = positions, forces
            if forces:
                sample = {"pair": list(pair), "step": self.ticks, "positions": positions, "forces": forces,
                          "prev_positions": old_pos, "prev_forces": old_force, "states": states}
                self.samples[pair].append(sample)
                events.append(sample)
                self.max_force = max(self.max_force, max(abs(f) for f in forces))
        self.contact_ticks += bool(events)
        return events

    def frame(self):
        return [s for samples in self.samples.values() for s in samples]


def drop_on_first_key(args, model, initial, reference, fixed, sensors, *, height, stem):
    """Release the mallet under gravity on a separate copy of the task scene."""
    from motrixsim import SceneData
    from mxf.geometry import rotation
    from mxf.geometry import from_rotvec
    from mxf.records import file_sha256, write_array
    from mxf.benchmarks.robodojo.policy import JointActions
    from mxf.benchmarks.robodojo.reward import live_reward
    from mxf.benchmarks.robodojo.stack import BowlStack

    def marker(label, kind, name):
        desc = reference["objects"][label]["metadata"][kind]["functional"][name]
        if desc.get("base_link"):
            raise ValueError(f"Expected a root-relative functional point for {label}/{name}")
        return np.mean(np.asarray(desc["frame"])[:, :3], axis=0)

    root = np.asarray(fixed["xylophone"]["pose_wxyz"])
    key = root[:3] + rotation(root[[4, 5, 6, 3]]) @ marker("xylophone", "passive", "hit_0")
    # The handle extends along local +Y. Point it upwards so the head hits first.
    quat = from_rotvec(np.array([np.pi / 2, 0., 0.]))
    center = key + [0., 0., height] - rotation(quat) @ marker("mallet", "active", "beat")
    base = next(b for b in model.floating_bases if b.name == reference["objects"]["mallet"]["prim_path"])
    pos, vel = initial.dof_pos.copy(), initial.dof_vel.copy()
    pos[base.dof_pos_indices], vel[base.dof_vel_indices] = np.r_[center, quat], 0.
    data = SceneData(model)
    data.reset(model, pos, vel, forward_kinematic=True)
    trace = args.output / f"{stem}.json"
    with write_array(trace) as append:
        def record(row):
            append({k: row[k] for k in ("step", "point_contacts")})

        trial = BowlStack(model, data, reference, fixed_objects={k: v["pose_wxyz"] for k, v in fixed.items()},
                          rim_depth=args.rim_depth, grasp_tilt=args.grasp_tilt, grasp=args.grasp,
                          record_step=record, impact_sensors=sensors)
        controls = JointActions(trial, reference, args.source)
        scores = []
        with live_reward(args, trial, [controls.low, controls.high], log_name=f"{stem}-reward.log") as score:
            for _ in range(8):
                for _ in range(controls.substeps):
                    trial.tick()
                scores.append({"step": trial.step_count, **score(False, stage_count=True)})
    return {"key": "hit_0", "initial_head_height_above_key_m": height, "initial_velocity": [0., 0., 0.],
            "source_stages": len(reference["reward_rules"]["check_list"][0]), "scores": scores,
            "ticks": trial.step_count, "contact_ticks": trial.impact.contact_ticks,
            "peak_normal_force_n": trial.impact.max_force, "pairs": [list(pair) for pair in sensors],
            "trace_sha256": file_sha256(trace)}

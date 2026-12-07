"""Check the released kitchen door predicate on both sides of its physical threshold."""

import hashlib
import inspect
import json

import numpy as np


DOOR_TASKS = {verb + fixture for verb in ("Open", "Close") for fixture in
              ("Cabinet", "Fridge", "Microwave", "Oven", "Dishwasher", "ToasterOvenDoor")}


def fixture_spec(env, task):
    opening = task.startswith("Open")
    fixture = env.toaster_oven if task.endswith("ToasterOvenDoor") else env.fxtr
    method = fixture.is_open if opening else fixture.is_closed
    threshold = float(inspect.signature(method).parameters["th"].default)
    names = list(fixture._fridge_door_joint_names if task.endswith("Fridge") else fixture.door_joint_names)
    ranges = {n: list(map(float, fixture._joint_infos[n]["range"])) for n in names}
    if not ranges or not all(low < high for low, high in ranges.values()):
        raise ValueError(f"No native door travel for {task}")
    return fixture, {"opening": opening, "threshold": threshold, "joint_ranges": ranges,
                     **({"closing_latch": .01,
                         "fixture_update_sha256": hashlib.sha256(inspect.getsource(fixture.update_state).encode()).hexdigest()}
                        if task == "CloseToasterOvenDoor" else {}),
                     "native_predicate_sha256": hashlib.sha256(inspect.getsource(env._check_success).encode()).hexdigest(),
                     "fixture_predicate_sha256": hashlib.sha256(inspect.getsource(method).encode()).hexdigest()}


def fractions(spec):
    full, negative = (1., 0.) if spec["opening"] else (0., 1.)
    threshold = spec["threshold"]
    margin = min(.01, threshold / 2, (1 - threshold) / 2)
    anchors = (("negative", negative), ("partial", .45), ("below_threshold", threshold - margin),
               ("above_threshold", threshold + margin), ("complete", full))
    names = list(spec["joint_ranges"])
    result = [(label, dict.fromkeys(names, value)) for label, value in anchors]
    if "closing_latch" in spec:
        result.extend((label, dict.fromkeys(names, spec["closing_latch"] + offset))
                      for label, offset in (("inside_latch", -.0005), ("outside_latch", .0005)))
    if len(names) > 1:
        result.append(("one_leaf_incomplete", {**dict.fromkeys(names, full), names[-1]: negative}))
    return [*result, ("return_negative", dict.fromkeys(names, negative))]


def target_cases(env, task, target, scorer):
    _, spec = fixture_spec(env, task)
    samples = []
    for label, values in fractions(spec):
        pos, vel = target.data.dof_pos.copy(), target.data.dof_vel.copy()
        for name, fraction in values.items():
            joint = target.model.get_joint(name)
            lo, hi = spec["joint_ranges"][name]
            pos[joint.dof_pos_index] = lo + (hi - lo) * (1 - fraction if lo < 0 else fraction)
            vel[joint.dof_vel_index] = 0.
        target.data.reset(target.model, pos, vel, forward_kinematic=True)
        target.physics_step(target.data)
        measured = {n: target.model.get_joint(n).get_dof_pos(target.data).item() for n in values}
        success, _ = scorer.step(np.zeros(12))
        samples.append({"case": label, "joint_qpos": measured, "success": bool(success),
                        "post_joint_qpos": {n: target.model.get_joint(n).get_dof_pos(target.data).item() for n in values}})
    return {"specification": spec, "motrixsim": samples}


def original_cases(wrapper, task, target):
    import mujoco
    from mxf.benchmarks.robocasa.scoring import original_action
    env = wrapper.env
    fixture, spec = fixture_spec(env, task)
    if spec != target["specification"]:
        raise ValueError("The independent original fixture has different door joints or predicate")
    rows = []
    for sample in target["motrixsim"]:
        for name, pos in sample["joint_qpos"].items():
            env.sim.data.set_joint_qpos(name, pos)
        mujoco.mj_forward(env.sim.model._model, env.sim.data._data)
        measured = fixture.get_joint_state(env, list(spec["joint_ranges"]))
        row = {"case": sample["case"], "joint_qpos": {k: float(env.sim.data.get_joint_qpos(k)) for k in measured},
               "normalized_positions": {k: float(v) for k, v in measured.items()}, "before_success": bool(env._check_success())}
        env.timestep += 1
        env.cur_time += env.control_timestep
        env.sim.data._data.time += env.control_timestep
        env._post_action(original_action(wrapper, np.zeros(12)))
        row.update(success=bool(env._check_success()), post_joint_qpos={k: float(env.sim.data.get_joint_qpos(k)) for k in measured})
        rows.append(row)
    return rows


def verify(raw):
    spec = raw["specification"]
    labels = [tag for tag, _ in fractions(spec)]
    native, target = raw["mujoco"], raw["motrixsim"]
    if [r["case"] for r in native] != labels or [r["case"] for r in target] != labels:
        raise ValueError("Incomplete door boundary sequence")
    opening = spec["opening"]
    positives = {"complete", "above_threshold" if opening else "below_threshold"}
    for left, right in zip(native, target, strict=True):
        passed = left["case"] in positives
        angles = left["normalized_positions"]
        final = passed or ("closing_latch" in spec and left["case"] in ("inside_latch", "above_threshold"))
        if "closing_latch" in spec and ("before_success" not in left or "post_joint_qpos" not in right):
            raise ValueError("Missing measurements on both sides of the appliance update")
        if "post_joint_qpos" in right:
            if (set(right["post_joint_qpos"]) != set(angles) or set(left["post_joint_qpos"]) != set(angles) or
                    any(not np.isclose(left["post_joint_qpos"][k], right["post_joint_qpos"][k], rtol=0, atol=1e-6)
                        for k in angles)):
                raise ValueError(f"Original and target post-action door positions differ at {left['case']}")
        if (set(angles) != set(spec["joint_ranges"]) or left["joint_qpos"] != right["joint_qpos"] or
                set(left["joint_qpos"]) != set(angles) or any(not np.isfinite(x) for x in angles.values()) or
                all((x >= spec["threshold"] if opening else x <= spec["threshold"]) for x in angles.values()) != passed or
                left.get("before_success", passed) is not passed or left["success"] is not final or right["success"] is not final):
            raise ValueError(f"Door state, boundary or original predicate differs at {left['case']}")
        for name, (lo, hi) in spec["joint_ranges"].items():
            fraction = (left["joint_qpos"][name] - lo) / (hi - lo)
            if not np.isclose(angles[name], 1 - fraction if lo < 0 else fraction, rtol=0, atol=1e-6):
                raise ValueError(f"Original normalized angle differs from the measured joint at {left['case']}")
    return labels


def replay_motion(native, target, trace, folder, log):
    """Replay one policy's actions from independent resets without writing either door joint."""
    import sys
    from mxf.records import file_sha256
    from mxf.benchmarks.robocasa.scoring import KitchenScore

    _, spec = fixture_spec(native.env, native.config["task"])
    model = native.env.sim.model._model
    roots = {int(model.joint(name).bodyid[0]): name for name in spec["joint_ranges"]}
    doors, fingers = {}, []
    for i in range(model.ngeom):
        if not (model.geom_contype[i] or model.geom_conaffinity[i]):
            continue
        name = model.geom(i).name
        if name.startswith("gripper0_") and "finger" in name:
            fingers.append(name)
        body = int(model.geom_bodyid[i])
        while body and body not in roots:
            body = int(model.body_parentid[body])
        if body in roots:
            doors[name] = roots[body]
    if not doors or not fingers:
        raise ValueError("Native door or finger collision geometry is missing")
    finger_set = set(fingers)
    target.source_score = KitchenScore(target, folder, sys.executable, log)
    runs = {}
    for engine, env in (("mujoco", native), ("motrixsim", target)):
        def positions():
            if engine == "mujoco":
                return {n: float(native.env.sim.data.get_joint_qpos(n)) for n in spec["joint_ranges"]}
            return {n: float(target.model.get_joint(n).get_dof_pos(target.data).item()) for n in spec["joint_ranges"]}

        initial = positions()
        steps = []
        source_steps = 0
        command = None
        with trace.open() as stream:
            for tick in range(1, native.config["horizon"] + 1):
                line = next(stream, None)
                if line:
                    action = json.loads(line)
                    if action["step"] != tick:
                        raise ValueError("Nonconsecutive policy action in the physical door replay")
                    command = np.asarray(action["action"], dtype=float)
                    if command.shape != (12,) or not np.isfinite(command).all():
                        raise ValueError("Invalid action in the paired door replay")
                    source_steps = tick
                elif not steps or not steps[-1]["finger_contacts"]:
                    break
                # After the common action prefix, keep the last drive command only
                # while the fingers remain on the leaf and the original horizon allows.
                _, success, done = env.step(command)
                if engine == "mujoco":
                    sim = native.env.sim.data
                    pairs = [(model.geom(c.geom1).name, model.geom(c.geom2).name) for c in sim.contact[:sim.ncon]]
                else:
                    pairs = target.source_score.last_contact_pairs
                contacts = sorted({(a, b) for l, r in pairs for a, b in ((l, r), (r, l))
                                   if a in finger_set and b in doors})
                steps.append({"step": tick, "qpos": positions(), "finger_contacts": contacts,
                              "success": bool(success), "done": bool(done)})
                if success or done:
                    break
        runs[engine] = {"initial": initial, "replayed_actions": source_steps, "steps": steps}
    return {"specification": spec, "door_geoms": doors, "finger_geoms": sorted(fingers),
            "actions_sha256": file_sha256(trace), "action_source": trace.parent.name, "engines": runs}


def motion_readback(raw):
    """Require measured finger contact preceding positive travel on the corresponding leaf."""
    spec = raw["specification"]
    doors, fingers = raw["door_geoms"], set(raw["finger_geoms"])
    result = {}
    for engine in ("mujoco", "motrixsim"):
        initial, steps = (raw["engines"][engine][k] for k in ("initial", "steps"))
        ranges = spec["joint_ranges"]
        if (not steps or set(initial) != set(ranges) or not set(doors.values()) <= set(ranges) or
                not all(np.isfinite(v) for v in initial.values()) or
                [r["step"] for r in steps] != list(range(1, len(steps) + 1))):
            raise ValueError("Incomplete physical door trajectory")
        first_touch, progress = {}, {}
        previous = initial
        ticks = 0
        for row in steps:
            if (row["step"] < len(steps) and (row["done"] or row["success"]) or set(row["qpos"]) != set(ranges)
                    or not all(np.isfinite(v) for v in row["qpos"].values())):
                raise ValueError("Malformed or overrun door replay")
            for finger, geom in row["finger_contacts"]:
                if finger not in fingers or geom not in doors:
                    raise ValueError("Unbound finger or door in physical replay")
                leaf = doors[geom]
                first_touch.setdefault(leaf, previous[leaf])
            for leaf, start in first_touch.items():
                lo, hi = ranges[leaf]
                direction = (1 if spec["opening"] else -1) * (-1 if lo < 0 else 1)
                travel = direction * (row["qpos"][leaf] - start) / (hi - lo)
                progress[leaf] = max(progress.get(leaf, 0.), travel)
            ticks += bool(row["finger_contacts"])
            previous = row["qpos"]
        replayed = raw["engines"][engine].get("replayed_actions", len(steps))
        if not 0 < replayed <= len(steps) or any(not row["finger_contacts"] for row in steps[replayed-1:-1]):
            raise ValueError("The last physical door command was continued without contact")
        result[engine] = {"steps": len(steps), "replayed_actions": replayed, "held_command_steps": len(steps) - replayed,
                          "success": steps[-1]["success"], "contact_steps": ticks,
                          "travel_fraction_after_contact": progress}
    return result

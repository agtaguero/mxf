"""Same-state boundary fixtures for released ALOHA placement and contact predicates."""

import inspect
from pathlib import Path

import numpy as np

from mxf.records import file_sha256


# Object, reference object, coordinate source, thresholds for tested axes (m).
PLACEMENTS = {
    "place_a2b_left": ("object", "target_object", "relative", ()),
    "place_a2b_right": ("object", "target_object", "relative", ()),
    "move_pillbottle_pad": ("pillbottle", "pad", "table_height", (.03, .03, .005)),
    "move_stapler_pad": ("stapler", "pad", "stapler_orientation", (.02, .02, .01)),
    "place_object_stand": ("object", "displaystand", "relative", (.03, .03)),
    "place_container_plate": ("container", "plate", "relative", (.05, .05, .03)),
    "place_phone_stand": ("phone", "stand", "functional", (.045, .04, .04)),
    "place_empty_cup": ("cup", "coaster", "functional", (.035, .035, .015)),
    "stamp_seal": ("seal", "target", "relative", (.01, .01)),
}

HEIGHT_TASKS = {"shake_bottle", "shake_bottle_horizontally", "grab_roller", "adjust_bottle"}


def height_cases(task):
    if task == "grab_roller":
        return [("low", -.0002, .16, [.199, .199], False), ("lifted", .0002, .16, [.199, .199], True),
                ("left_open", .0002, .16, [.201, .199], False), ("right_open", .0002, .16, [.199, .201], False),
                ("lowered", -.0002, .16, [.199, .199], False)]
    rows = [("low", -.0002, .1502, [1., 1.], False), ("lifted", .0002, .1502, [1., 1.], True)]
    if task == "adjust_bottle":
        rows.extend([("wrong_side", .0002, -.1502, [1., 1.], False),
                     ("inside_lateral_limit", .0002, .1498, [1., 1.], False)])
    return [*rows, ("lowered", -.0002, .1502, [1., 1.], False)]


def verify_height(episode, task):
    from sapien import Pose
    from mxf.benchmarks.robotwin.task import object_pose_setter

    env = episode.env
    prop = env.roller if task == "grab_roller" else env.bottle
    threshold = .9 if task == "adjust_bottle" else .8
    if task.startswith("shake_bottle"):
        threshold += env.table_z_bias
    side = -1 if task == "adjust_bottle" and env.qpose_tag == 0 else 1
    original = prop.get_pose()
    initial_grips = [env.robot.get_left_gripper_val(), env.robot.get_right_gripper_val()]
    position = object_pose_setter(episode, prop.actor)

    def point():
        return np.asarray(prop.get_functional_point(0)[:3] if task == "adjust_bottle" else prop.get_pose().p)

    start = point().copy()
    checks = []
    try:
        for name, dz, x, grips, expected in height_cases(task):
            goal = np.array([x * side, 0., threshold + dz])
            position(Pose(original.p + goal - start, original.q))
            for arm, grip in zip(("left", "right"), grips, strict=True):
                env.robot.set_gripper(grip, arm)
            measured = point()
            np.testing.assert_allclose(measured, goal, atol=1e-5, rtol=0)
            success = bool(env.check_success())
            if success != expected:
                raise ValueError(f"Unexpected original height predicate at {task}/{name}: {measured}")
            checks.append({"case": name, "measured": [*measured, threshold, side],
                           "grippers": [env.robot.get_left_gripper_val(), env.robot.get_right_gripper_val()], "success": success})
    finally:
        position(original)
        for arm, grip in zip(("left", "right"), initial_grips, strict=True):
            env.robot.set_gripper(grip, arm)
    return {"source_sha256": file_sha256(Path(inspect.getfile(type(env)))), "fixture": "native_height_and_gripper_thresholds",
            "checks": checks}

PRESSES = {
    "click_bell": ("bell", 0, .025),
    "click_alarmclock": ("alarm", 0, .03),
    "press_stapler": ("stapler", 2, .03),
}

HINGES = {"open_microwave": "microwave", "open_laptop": "laptop", "turn_switch": "switch"}


def hinge_cases(task):
    cases = [("below_threshold", None, -1, .02, False), ("first_passing_angle", None, 1, .02, True)]
    if task != "turn_switch":
        expert = .7 if task == "open_microwave" else .5
        cases += [("below_expert_threshold", expert, -1, .02, False),
                  ("first_passing_expert_angle", expert, 1, .02, True)]
    if task == "open_laptop":
        cases += [("tcp_just_inside", None, 1, .0998, True),
                  ("other_tcp_near", None, 1, .1002, False)]
    return [*cases, ("closed_again", None, -1, .02, False)]


def hinge_frames(articulation, engine=None, name=None):
    """Read every moving and fixed link directly from the engine performing the fixture."""
    from sapien import Pose
    frames = {}
    for link in articulation.get_links():
        pose = link.entity.pose
        if engine is not None:
            key = name if link.is_root else f"{name}_{link.name}"
            world_pose = engine.model.get_link(key).get_pose(engine.data)
            pose = Pose(world_pose[:3], world_pose[[6, 3, 4, 5]])
        frames[link.name] = pose.to_transformation_matrix()[:3].tolist()
    return frames


def verify_hinge(episode, task):
    from contextlib import ExitStack
    from unittest.mock import patch

    env = episode.env
    actor = getattr(env, HINGES[task])
    engine = episode.engine
    original = np.array(actor.get_qpos(), copy=True)
    limits = actor.get_qlimits()[0]
    joint = None
    name = None
    if engine is not None:
        name, = [key for key, art in engine.articulations.items() if art == actor.actor]
        joint = engine.model.get_joint(engine.articulation_joints[name][0])
        np.testing.assert_allclose(np.asarray(joint.range).reshape(2), limits, atol=1e-5, rtol=0)

    def position(q):
        if engine is None:
            actor.set_qpos(q)
        else:
            pos = engine.data.dof_pos.copy()
            pos[joint.dof_pos_index] = q[0]
            engine.data.reset(engine.model, pos, engine.data.dof_vel.copy(), forward_kinematic=True)
            engine.sync_task_state()
            np.testing.assert_array_equal(np.asarray(joint.get_dof_pos(engine.data)).reshape(1), actor.get_qpos()[:1])

    samples = []
    try:
        for label, target, side, distance, expected in hinge_cases(task):
            if task == "open_microwave":
                threshold = limits[1] * (.6 if target is None else target)
            elif task == "open_laptop":
                threshold = limits[0] + (limits[1] - limits[0]) * (.4 if target is None else target)
            else:
                threshold = limits[1] - .05
            first = np.float32(threshold)
            if float(first) < float(threshold):
                first = np.nextafter(first, np.float32(np.inf))
            q = original.copy()
            q[0] = first if side > 0 else np.nextafter(first, np.float32(-np.inf))
            position(q)
            measured = [float(actor.get_qpos()[0]), float(threshold), *map(float, limits)]
            frames = hinge_frames(actor.actor, engine, name)
            with ExitStack() as stack:
                if task == "open_laptop":
                    point = np.asarray(actor.get_contact_point(1)[:3])
                    for arm in ("left", "right"):
                        shift = distance if env.arm_tag == arm else (.02 if label == "other_tcp_near" else .2)
                        tcp = [*(point + [shift, 0., 0.]), 1., 0., 0., 0.]
                        stack.enter_context(patch.object(env.robot, f"get_{arm}_tcp_pose", return_value=tcp))
                        measured += tcp[:3]
                    measured += point.tolist()
                success = bool(env.check_success() if target is None else env.check_success(target=target))
            if success != expected:
                raise ValueError(f"{task}/{label}: unexpected original result at angle {q[0]} and threshold {threshold}")
            samples.append({"case": label, "measured": measured, "link_frames": frames, "grippers": [
                env.robot.get_left_gripper_val(), env.robot.get_right_gripper_val()], "success": success})
    finally:
        position(original)
    fixture = "measured_hinge_with_supplied_tcp" if task == "open_laptop" else "measured_hinge"
    return {"source_sha256": file_sha256(Path(inspect.getfile(type(env)))), "fixture": fixture, "checks": samples}


def press_cases(task):
    xy = PRESSES[task][2]
    zero = [0., 0., 0.]
    rows = [("no_contact", [], 0., False)]
    for axis, limit in enumerate((xy, xy, .03)):
        for name, offset, passed in (("outside", .0002, False), ("inside", -.0002, True)):
            point = zero.copy()
            point[axis] = limit + offset
            rows.append((name + "_" + "xyz"[axis], [point], 0., passed))
    if task != "press_stapler":
        rows.extend([("wrong_gripper_closed", [zero], 1., False), ("closure_threshold", [zero], .2, False),
                     ("below_closure_threshold", [zero], .199, True)])
    else:
        rows.append(("touch_with_open_gripper", [zero], 1., True))
    return [*rows, ("second_point_touches", [[.1, 0., 0.], zero], 0., True),
            ("latched_after_release", [], 1., True), ("fresh_attempt_without_contact", [], 1., False)]


def verify_press(episode, task):
    from unittest.mock import patch
    from mxf.benchmarks.robotwin.task import CONTACT_POINT_ACTORS

    env = episode.env
    field, point_id, _ = PRESSES[task]
    actor = getattr(env, field)
    center = np.asarray(actor.get_contact_point(point_id)[:3], dtype=float)
    active = 0 if actor.get_pose().p[0] < 0 else 1
    saved = [env.robot.get_left_gripper_val(), env.robot.get_right_gripper_val()]
    latch = env.stage_success_tag
    samples = []
    try:
        for label, offsets, command, expected in press_cases(task):
            if label != "latched_after_release":
                env.stage_success_tag = False
            grips = [1. - command, 1. - command]
            grips[active] = command
            for arm, value in zip(("left", "right"), grips, strict=True):
                env.robot.set_gripper(value, arm)
            points = [center + offset for offset in offsets]
            def contact_positions(name):
                if name != CONTACT_POINT_ACTORS[task]:
                    raise ValueError(f"Original predicate queried a different task actor: {name}")
                return points
            with patch.object(env, "get_gripper_actor_contact_position", contact_positions):
                success = bool(env.check_success())
            if success != expected or bool(env.stage_success_tag) != expected:
                raise ValueError(f"{task}/{label}: unexpected original contact or latch outcome")
            samples.append({"case": label, "measured": [v.tolist() for v in points], "grippers": [
                env.robot.get_left_gripper_val(), env.robot.get_right_gripper_val()], "success": success})
    finally:
        env.stage_success_tag = latch
        for arm, value in zip(("left", "right"), saved, strict=True):
            env.robot.set_gripper(value, arm)
    return {"source_sha256": file_sha256(Path(inspect.getfile(type(env)))), "checks": samples,
            "fixture": "original_predicate_with_supplied_contact_points", "native_contact_center": center.tolist()}


def cases(task):
    _, _, mode, limits = PLACEMENTS[task]
    accepted = [0., 0., 0.]
    samples = []
    if task.startswith("place_a2b_"):
        direction = 1 if task.endswith("right") else -1
        accepted[0] = .12 * direction
        for name, x, y, passed in (("too_close", .0798, 0., False), ("inside_near", .0802, 0., True),
                                    ("too_far", .2002, 0., False), ("inside_far", .1998, 0., True),
                                    ("opposite_side", -.12, 0., False), ("outside_y", .12, .0502, False),
                                    ("inside_y", .12, .0498, True)):
            samples.append((name, [direction * x, y, 0.], passed))
    else:
        for axis, limit in enumerate(limits):
            for prefix, margin, passed in (("outside", .0002, False), ("inside", -.0002, True)):
                delta = accepted.copy()
                delta[axis] = limit + margin
                samples.append((prefix + "_" + "xyz"[axis], delta, passed))
        if task == "place_empty_cup":
            samples.append(("outside_circle", [.025, .025, 0.], False))
    aligned = [.5] * 4 if mode == "stapler_orientation" else [1., 0., 0., 0.]
    rows = [(k, offset, aligned, [1., 1.], passed) for k, offset, passed in samples]
    if mode == "stapler_orientation":
        rows.append(("wrong_orientation", accepted, [1., 0., 0., 0.], [1., 1.], False))
    rows.extend((name, accepted, aligned, grips, passed) for name, grips, passed in (
        ("left_closed", [.8, 1.], False), ("right_closed", [1., .8], False), ("both_released", [.801, .801], True)))
    rows.append(("moved_after_success", samples[0][1], aligned, [1., 1.], False))
    return rows


def verify_placement(episode, task):
    from sapien import Pose
    from mxf.benchmarks.robotwin.task import object_pose_setter

    env = episode.env
    prop_name, ref_name, mode, _ = PLACEMENTS[task]
    prop, ref = getattr(env, prop_name), getattr(env, ref_name)

    def point(wrapper):
        pose = wrapper.get_functional_point(0, "pose") if mode == "functional" else wrapper.get_pose()
        return np.asarray(pose.p, dtype=float).copy()

    anchor = point(ref)
    if mode == "table_height":
        anchor[2] = .741 + env.table_z_bias
    setter = object_pose_setter(episode, prop.actor)
    original = prop.actor.pose
    initial_grips = [env.robot.get_left_gripper_val(), env.robot.get_right_gripper_val()]
    rows = []
    try:
        for name, delta, quat, grips, expected in cases(task):
            setter(Pose(anchor, quat))
            displacement = point(prop) - anchor
            setter(Pose(anchor + delta - displacement, quat))
            for arm, grip in zip(("left", "right"), grips, strict=True):
                env.robot.set_gripper(grip, arm)
            measured = point(prop) - anchor
            np.testing.assert_allclose(measured, delta, atol=1e-5, rtol=0)
            success = bool(env.check_success())
            if success != expected:
                raise ValueError(f"{task}/{name}: original predicate returned {success} at {measured}")
            rows.append({"case": name, "measured": np.r_[measured, np.abs(prop.get_pose().q)].tolist(),
                         "grippers": [env.robot.get_left_gripper_val(), env.robot.get_right_gripper_val()], "success": success})
    finally:
        setter(original)
        for arm, grip in zip(("left", "right"), initial_grips, strict=True):
            env.robot.set_gripper(grip, arm)
    return {"source_sha256": file_sha256(Path(inspect.getfile(type(env)))), "checks": rows}

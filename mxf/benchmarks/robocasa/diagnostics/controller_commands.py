"""Compare PandaOmron controller outputs before the two integrators advance."""

import numpy as np

from mxf.benchmarks.robocasa.io import action as checked_action


def compare_commands(wrapper, target):
    import mujoco
    from mxf.benchmarks.robocasa.motrix import restore
    from mxf.benchmarks.robocasa.scoring import original_action

    # Run last, on the already compiled scene. At a rotated base the two
    # signs of the XY frame change are distinguishable even without motion.
    scene = target.config
    yaw = "mobilebase0_joint_mobile_yaw"
    joints = dict(scene["joints"])
    yaw_offset = 0.8
    joints[yaw] = {**joints[yaw], "qpos": [joints[yaw]["qpos"][0] + yaw_offset]}
    posed = {**scene, "joints": joints}
    target.data = restore(target.model, posed)
    cache = restore(target.model, posed)
    target.physics_step(cache)
    env = wrapper.env
    model, data = env.sim.model._model, env.sim.data._data
    for name, state in joints.items():
        data.joint(name).qpos[:] = state["qpos"]
        data.joint(name).qvel[:] = state["qvel"]
    for name, value in scene["initial_ctrl"].items():
        data.actuator(name).ctrl[:] = value
    mujoco.mj_forward(model, data)
    robot = env.robots[0]
    cc = robot.composite_controller
    cc.update_state()
    arm, torso = (cc.part_controllers[k] for k in ("right", "torso"))
    target.goal_pos, target.goal_ori = (np.array(scene[k]) for k in ("arm_goal_pos", "arm_goal_ori"))
    target.grip = np.array(scene["gripper_memory"])
    arm.goal_pos, arm.goal_ori = target.goal_pos.copy(), target.goal_ori.copy()
    robot.gripper["right"].current_action = target.grip.copy()

    # Achieved pose, accumulated desired pose, then a return to achieved pose.
    # Cross the gripper and mode thresholds and exercise input saturation.
    actions = [
        [.21, -.34, .15, .13, -.17, .31, .50, .35, -.19, .41, .24, .49],
        [-.30, .15, -.42, .21, .09, -.18, .49, -.55, .30, -.22, -.11, .50],
        [1.2, -.6, .3, -1.1, .4, -.2, .50, 1.1, -.85, -.3, .6, .49],
    ]
    # Direct actuator setpoints are in joint order: arm Nm, fingers m,
    # base m/s, m/s, rad/s and torso N.
    tolerances = {"arm_goal_m": 2e-5, "arm_goal_rotation": 2e-5, "torso_goal_m": 2e-6,
                  "right": .03, "right_gripper": 1e-6, "base": 2e-5, "torso": .1}
    samples = []
    for values in actions:
        action = checked_action(values)
        robot.control(original_action(wrapper, action), policy_step=True)
        target.prime = cache
        torso_goal = target.set_goals(action)
        target.servo(torso_goal)
        native = {"arm_goal_m": arm.goal_pos.copy(), "arm_goal_rotation": arm.goal_ori.copy(),
                  "torso_goal_m": torso.goal_qpos.item()}
        imported = {"arm_goal_m": target.goal_pos.copy(), "arm_goal_rotation": target.goal_ori.copy(),
                    "torso_goal_m": torso_goal}
        for part, names in scene["actuators"].items():
            if names:
                native[part] = [data.actuator(name).ctrl.item() for name in names]
                imported[part] = [act.get_ctrl(target.data).item() for act in target.act[part]]
        errors = {key: float(np.max(np.abs(np.asarray(native[key]) - imported[key]))) for key in tolerances}
        samples.append({"action": values, "mujoco": native, "motrixsim": imported, "max_abs_difference": errors})
    passed = all(row["max_abs_difference"][k] <= tol for row in samples for k, tol in tolerances.items())
    return {"matched": passed, "base_yaw_offset_rad": yaw_offset, "absolute_tolerance": tolerances, "steps": samples}

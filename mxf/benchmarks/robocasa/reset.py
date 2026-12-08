"""Capture the native PandaOmron reset and verify the imported joint and drive state."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from mxf.resources import digest
from mxf.runtime.mjcf import bundle_xml


RESET_FIELDS = ("joints", "initial_ctrl", "arm_rest", "arm_goal_pos", "arm_goal_ori", "gripper_memory", "base_initial_ori")


def native_protocol(env, task, instruction):
    from robocasa.utils.dataset_registry_utils import get_task_horizon

    try:
        horizon = get_task_horizon(task)
        source = "official_dataset_registry"
    except ValueError:
        horizon = int(env.horizon)
        source = "native_environment_default"
    return {"instruction": instruction, "horizon": horizon, "horizon_source": source}


def verify_protocol(scene, reference):
    if (type(scene.get("horizon")) is not int or scene["horizon"] <= 0
            or any(scene.get(k) != reference[k] for k in ("instruction", "horizon"))):
        raise ValueError("Kitchen instruction or horizon differs from the original kitchen")


def native_reset(env):
    from mxf.benchmarks.libero.native import snapshot

    robot = env.robots[0]
    controllers = robot.composite_controller.part_controllers
    arm = controllers["right"]
    return {
        "joints": snapshot(env),
        "initial_ctrl": dict(zip(env.sim.model.actuator_names, env.sim.data.ctrl.tolist(), strict=True)),
        "arm_rest": np.asarray(arm.initial_joint).tolist(),
        "arm_goal_pos": np.asarray(arm.goal_pos).tolist(),
        "arm_goal_ori": np.asarray(arm.goal_ori).tolist(),
        "gripper_memory": np.asarray(robot.gripper["right"].current_action).tolist(),
        "base_initial_ori": np.asarray(controllers["base"].init_ori).tolist(),
    }


def reset_digest(record):
    return digest({key: record[key] for key in RESET_FIELDS})


def verify_native_case(env, scene):
    sim = env.sim
    if (hashlib.sha256(bundle_xml(sim.model.get_xml()).encode()).hexdigest() != scene["xml_sha256"] or
            hashlib.sha256(np.asarray(sim.get_state().flatten(), dtype="<f8").tobytes()).hexdigest() != scene["initial_state_sha256"]):
        raise ValueError("Original task reconstruction differs from the sampled MotrixSim case")


def original_reset(folder, scene, python):
    reference = {}
    with np.load(folder / "reset-dynamics.npz", allow_pickle=False) as arrays:
        if "native_reset" in arrays:
            reference = json.loads(arrays["native_reset"].item())
    if "instruction" not in reference or "horizon" not in reference:
        # Older bundles lack an independent prompt or budget. Recover both from
        # the seeded native Gym alongside its named joint and controller state.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reset.json"
            subprocess.run([str(python), "-B", "-m", "mxf.benchmarks.robocasa.scoring", str(folder.resolve()),
                            "--reset-output", str(path)], check=True)
            recovered = json.loads(path.read_bytes())
            if reference and (reset_digest(reference) != reset_digest(recovered)
                              or any(reference[k] != recovered[k] for k in ("xml_sha256", "initial_state_sha256"))):
                raise ValueError("Recorded reset differs from the reconstructed original kitchen")
            reference = recovered
    if any(reference[k] != scene[k] for k in ("xml_sha256", "initial_state_sha256")):
        raise ValueError("Native reset belongs to a different kitchen case")
    verify_protocol(scene, reference)
    identity = reset_digest(reference)
    if identity != reset_digest(scene) or identity != scene.get("reset_state_sha256", identity):
        raise ValueError("Joint or controller reset differs from the original kitchen")
    return reference


def check_restored(reference, joints, controls):
    if joints.keys() != reference["joints"].keys() or controls.keys() != reference["initial_ctrl"].keys():
        raise ValueError("Kitchen reset joint or actuator inventory differs")
    errors = {}
    for field in ("qpos", "qvel"):
        largest = 0.
        for name, joint in joints.items():
            actual, expected = np.asarray(joint[field]), np.asarray(reference["joints"][name][field])
            if (actual.shape != expected.shape or not np.isfinite(actual).all()
                    or not np.allclose(actual, expected, rtol=0, atol=1e-5)):
                raise ValueError(f"Restored kitchen {field} differs for {name}")
            largest = max(largest, float(np.max(np.abs(actual - expected))))
        errors["max_abs_" + field + "_error"] = largest
    ctrl_error = 0.
    for name, value in controls.items():
        expected = reference["initial_ctrl"][name]
        value = np.asarray(value)
        if not np.isfinite(value.item()) or value.item() != np.asarray(expected, dtype=value.dtype).item():
            raise ValueError(f"Restored kitchen actuator command differs for {name}")
        ctrl_error = max(ctrl_error, abs(value.item() - expected))
    return {**errors, "max_abs_ctrl_error": ctrl_error, "initial_ctrl_matches_cast": True}

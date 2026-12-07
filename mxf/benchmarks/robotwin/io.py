"""Strict native Aloha-AgileX IO; no missing-arm or camera substitution.

The native evaluator exposes joint drive targets, not measured articulation
positions. Preserve that distinction and the upstream float32 model boundary.
"""
from __future__ import annotations

import hashlib

import numpy as np

PROFILE = "robotwin-aloha-agilex-joint.v1"
CAMERAS = {"head_camera": "cam_high", "left_camera": "cam_left_wrist",
           "right_camera": "cam_right_wrist"}
ORDER = ("left_arm_0:6", "left_gripper", "right_arm_0:6", "right_gripper")


def vector(value, size, label):
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu" or raw.shape != (size,):
        raise ValueError(f"{label} requires exactly {size} real numeric values")
    if not np.isfinite(raw).all() or np.any(np.abs(raw) > np.finfo(np.float32).max):
        raise ValueError(f"{label} must be finite float32-representable values")
    return np.array(raw, dtype=np.float32, copy=True)


def action(value):
    """Absolute native joint targets; leave native gripper saturation upstream."""
    return vector(value, 14, "bilateral action")


def action_chunk(value, *, max_actions=100):
    if type(max_actions) is not int or not 1 <= max_actions <= 1000:
        raise ValueError("Invalid frozen prediction horizon")
    raw = np.asarray(value)
    if raw.ndim != 2 or raw.shape[1] != 14 or not 1 <= raw.shape[0] <= max_actions:
        raise ValueError("Bilateral policy must return a nonempty bounded N×14 chunk")
    if raw.dtype.kind not in "fiu":
        raise ValueError("Bilateral chunk requires real numeric values")
    # An unused tail must not fail an episode before its first action. Validate
    # finite representability with action() only when each row is consumed.
    with np.errstate(over="ignore", invalid="ignore"):
        return np.array(raw, dtype=np.float32, copy=True)


def observation(native, instruction):
    """Copy all three actual HWC cameras and the exact ordered native state."""
    if not isinstance(instruction, str) or not instruction or len(instruction.encode()) > 16384:
        raise ValueError("A bounded native task instruction is required")
    if not isinstance(native, dict) or not isinstance(native.get("joint_action"), dict):
        raise ValueError("Native bilateral joint_action state is required")
    joints = native["joint_action"]
    state = np.concatenate([vector(joints["left_arm"], 6, "left arm state"),
                            vector([joints["left_gripper"]], 1, "left gripper state"),
                            vector(joints["right_arm"], 6, "right arm state"),
                            vector([joints["right_gripper"]], 1, "right gripper state")])
    images = {}
    for source, target in CAMERAS.items():
        pixels = native["observation"][source]["rgb"]
        if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8
                or pixels.ndim != 3 or pixels.shape[2] != 3
                or not all(1 <= size <= 2048 for size in pixels.shape[:2])):
            raise ValueError(f"{source} must supply bounded real uint8 HWC RGB")
        images[target] = pixels.copy()
    if sum(pixels.nbytes for pixels in images.values()) > 16 * 1024**2:
        raise ValueError("Native three-camera payload exceeds 16 MiB")
    return {"profile": PROFILE, "state": state, "images": images, "instruction": instruction}


def model_input(value):
    """Pi0.5's pinned Aloha input layout; resizing belongs to the model transform."""
    if value.get("profile") != PROFILE or set(value["images"]) != set(CAMERAS.values()):
        raise ValueError("Model input requires the registered bilateral camera profile")
    return {"state": vector(value["state"], 14, "bilateral state"),
            "images": {name: pixels.transpose(2, 0, 1).copy() for name, pixels in value["images"].items()},
            "prompt": value["instruction"]}


def summary(value):
    return {"profile": PROFILE, "state": value["state"].tolist(), "state_order": list(ORDER),
            "state_semantics": "native_joint_drive_targets_and_native_gripper_values",
            "joint_units": "radians", "gripper_units": "native_normalized_open_fraction",
            "instruction": value["instruction"],
            "images": {name: {"shape": list(pixels.shape), "dtype": "uint8", "orientation": "upright",
                               "sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}
                       for name, pixels in value["images"].items()}}

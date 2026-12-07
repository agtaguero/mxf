"""Lossless PandaOmron Gym observation/action boundary, independent of engines.

The official Gym wrapper already turns RGB upright and converts state to float32.
Its declared [-1, 1] state Box is not a normalization or clipping instruction.
"""
from __future__ import annotations

import hashlib
import numpy as np

PROFILE = "robocasa-pandaomron-pi05.v1"
CAMERAS = ("video.robot0_agentview_left", "video.robot0_agentview_right",
           "video.robot0_eye_in_hand")
STATE_FIELDS = (("state.end_effector_position_relative", 3),
                ("state.end_effector_rotation_relative", 4),
                ("state.base_position", 3), ("state.base_rotation", 4),
                ("state.gripper_qpos", 2))
STATE_ORDER = tuple(name for name, _ in STATE_FIELDS)
ACTION_ORDER = ("end_effector_position_delta:0:3", "end_effector_rotation_delta:3:6",
                "gripper_close:6", "base_x_y_yaw:7:10", "torso:10", "control_mode:11")
INSTRUCTION = "annotation.human.task_description"


def vector(value, size, label):
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu" or raw.shape != (size,):
        raise ValueError(f"{label} requires exactly {size} real numeric values")
    if not np.isfinite(raw).all() or np.any(np.abs(raw) > np.finfo(np.float32).max):
        raise ValueError(f"{label} must contain finite float32-representable values")
    return np.array(raw, dtype=np.float32, copy=True)


def action(value):
    """Preserve native float64 commands; controllers own saturation/thresholds."""
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu" or raw.shape != (12,):
        raise ValueError("PandaOmron action requires exactly 12 real numeric values")
    result = np.array(raw, dtype=np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError("PandaOmron action must contain finite float64 values")
    return result


def action_chunk(value, *, max_actions=50):
    if type(max_actions) is not int or not 1 <= max_actions <= 1000:
        raise ValueError("Invalid frozen prediction horizon")
    raw = np.asarray(value)
    if raw.ndim != 2 or raw.shape[1] != 12 or not 1 <= raw.shape[0] <= max_actions:
        raise ValueError("PandaOmron policy requires a nonempty bounded N×12 chunk")
    if raw.dtype.kind not in "fiu":
        raise ValueError("PandaOmron chunk requires real numeric values")
    # Only the commands actually consumed by the official executor require
    # finite values; an unused prediction tail cannot invalidate an episode.
    with np.errstate(over="ignore", invalid="ignore"):
        return np.array(raw, dtype=np.float64, copy=True)


def gym_action(value):
    """Same field slices as upstream convert_action; no thresholding here."""
    values = action(value)
    return {"action.end_effector_position": values[:3],
            "action.end_effector_rotation": values[3:6],
            "action.gripper_close": values[6:7], "action.base_motion": values[7:11],
            "action.control_mode": values[11:12]}


def _images(values):
    if not isinstance(values, dict) or set(values) != set(CAMERAS):
        raise ValueError("All three actual PandaOmron cameras are required")
    result = {}
    for name in CAMERAS:
        pixels = values[name]
        if not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8 or pixels.shape != (256, 256, 3):
            raise ValueError(f"{name} must be actual uint8 RGB HWC 256×256×3")
        result[name] = pixels.copy()
    return result


def _instruction(value):
    if not isinstance(value, str) or not value.strip() or len(value.encode("utf-8")) > 16384:
        raise ValueError("A bounded native task description is required")
    return value


def observation(native):
    if not isinstance(native, dict):
        raise ValueError("Official RoboCasa Gym observation must be a dictionary")
    required = set(CAMERAS) | set(STATE_ORDER) | {INSTRUCTION}
    if not required.issubset(native):
        raise ValueError(f"Missing native observation fields: {sorted(required - set(native))}")
    return {"profile": PROFILE,
            "state": np.concatenate([vector(native[name], size, name) for name, size in STATE_FIELDS]),
            "images": _images({name: native[name] for name in CAMERAS}),
            "instruction": _instruction(native[INSTRUCTION])}


def model_input(value):
    """Unresized HWC input; checkpoint-specific resizing belongs to the policy."""
    if value.get("profile") != PROFILE:
        raise ValueError("Model input requires the registered PandaOmron profile")
    return {"state": vector(value["state"], 16, "PandaOmron state"),
            "images": _images(value["images"]), "prompt": _instruction(value["instruction"])}


def summary(value):
    checked = model_input(value)
    return {"profile": PROFILE, "state": checked["state"].tolist(),
            "state_dtype": "float32", "state_order": list(STATE_ORDER),
            "quaternion_order": "xyzw", "instruction": checked["prompt"],
            "images": {name: {"shape": list(pixels.shape), "dtype": "uint8",
                               "orientation": "official_Gym_upright_no_additional_flip",
                               "sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}
                       for name, pixels in checked["images"].items()}}

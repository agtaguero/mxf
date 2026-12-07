"""Lossless transport of the official evaluator's already-preprocessed input.

Images are uint8 RGB 224x224 with the evaluator's orientation; state is the
native float32 16-vector in PandaOmron order. No resize, flip or normalization.
"""
import base64
import hashlib
import json

import numpy as np

SCHEMA = "robocasa-official-model-input.v1"
CAMERAS = ("observation/image", "observation/right_image", "observation/wrist_image")
FIELDS = {*CAMERAS, "observation/state", "prompt"}


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    if not isinstance(value, dict) or set(value) != FIELDS:
        raise ValueError("Expected exactly the official RoboCasa model input fields")
    state = value["observation/state"]
    if not isinstance(state, np.ndarray) or state.dtype != np.float32 or state.shape != (16,) or not np.isfinite(state).all():
        raise ValueError("Official PandaOmron state requires a finite float32 16-vector")
    prompt = value["prompt"]
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode()) > 16384:
        raise ValueError("A bounded native instruction is required")
    images = {}
    for name in CAMERAS:
        pixels = value[name]
        if not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8 or pixels.shape != (224, 224, 3):
            raise ValueError("Official model cameras require uint8 RGB 224x224x3: " + name)
        images[name] = base64.b64encode(pixels.tobytes()).decode("ascii")
    packet = {"schema": SCHEMA, "state": state.tolist(), "prompt": prompt, "images": images}
    return {**packet, "observation_sha256": _digest(packet)}


def decode(packet):
    if (not isinstance(packet, dict) or set(packet) != {"schema", "state", "prompt", "images", "observation_sha256"}
            or packet["schema"] != SCHEMA):
        raise ValueError("Unknown official model input packet")
    unsigned = {key: value for key, value in packet.items() if key != "observation_sha256"}
    if _digest(unsigned) != packet["observation_sha256"]:
        raise ValueError("Official model input digest changed")
    if not isinstance(packet["images"], dict) or set(packet["images"]) != set(CAMERAS):
        raise ValueError("All three actual model cameras are required")
    value = {"prompt": packet["prompt"], "observation/state": np.asarray(packet["state"], dtype=np.float32)}
    for name, encoded in packet["images"].items():
        if not isinstance(encoded, str) or len(encoded) != 224 * 224 * 4:
            raise ValueError("Official camera byte length changed")
        raw = base64.b64decode(encoded, validate=True)
        value[name] = np.frombuffer(raw, dtype=np.uint8).reshape(224, 224, 3).copy()
    # Require canonical float32 values and exact fields, without transforming them.
    if encode(value) != packet:
        raise ValueError("Noncanonical official model input")
    return value

"""Physical Intelligence's official pi05_libero, native JAX/Orbax inference.

Preprocessing follows examples/libero/main.py at SOURCE_REVISION. This module
does not load a model at import time, download resources, or step an environment.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import subprocess
import sys
import urllib.parse

import numpy as np
from mxf.paths import ROOT

SOURCE_REVISION = "215abfb217dbac7d5f1273282331b9b1866c0479"
SPECIFICATION = ROOT / "locks/libero"


def _axis_angle(quaternion: np.ndarray) -> np.ndarray:
    # Same xyzw conversion as the official LIBERO example; never mutate caller data.
    quat = quaternion.copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _prepare_observation(observation, instruction, image_tools):
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("pi05_libero requires a nonempty native language instruction")
    arrays = {}
    expected = {"agentview_image": ((256, 256, 3), np.uint8),
                "robot0_eye_in_hand_image": ((256, 256, 3), np.uint8),
                "robot0_eef_pos": ((3,), np.float32),
                "robot0_eef_quat": ((4,), np.float32),
                "robot0_gripper_qpos": ((2,), np.float32)}
    for key, (shape, dtype) in expected.items():
        array = np.asarray(observation[key])
        if array.shape != shape or array.dtype != dtype or not np.isfinite(array).all():
            raise ValueError(f"Invalid native LIBERO observation {key}: expected {dtype}{shape}")
        arrays[key] = array
    images = [image_tools.convert_to_uint8(image_tools.resize_with_pad(
        np.ascontiguousarray(arrays[key][::-1, ::-1]), 224, 224))
        for key in ("agentview_image", "robot0_eye_in_hand_image")]
    return {"observation/image": images[0], "observation/wrist_image": images[1],
            "observation/state": np.concatenate((arrays["robot0_eef_pos"],
                _axis_angle(arrays["robot0_eef_quat"]), arrays["robot0_gripper_qpos"])),
            "prompt": instruction}


class Adapter:
    prediction_horizon = 10
    execution_horizon = 5

    def __init__(self, checkpoint_dir: Path, source_path: Path, device="cuda:0"):
        import json

        if device not in {"cuda", "cuda:0"}:
            raise ValueError("The local pi05_libero runtime requires the first visible CUDA device")
        checkpoint_dir, source_path = Path(checkpoint_dir).resolve(), Path(source_path).resolve()
        specification = json.loads((SPECIFICATION / "source.json").read_text())
        for relative, expected in specification["files_sha256"].items():
            if hashlib.sha256((source_path / relative).read_bytes()).hexdigest() != expected:
                raise ValueError(f"OpenPI source file changed: {relative}")
        checkpoint_spec = json.loads((SPECIFICATION / "checkpoint.json").read_text())
        for item in checkpoint_spec["files"]:
            path = checkpoint_dir / item["relative_path"]
            if not path.is_file() or path.stat().st_size != item["size"]:
                raise ValueError(f"Official checkpoint object missing or incomplete: {item['relative_path']}")
        if (checkpoint_dir / "model.safetensors").exists():
            raise ValueError("This binding uses official Orbax weights, not an unregistered PyTorch conversion")

        # Disable JAX's default 75% upfront allocation; model processes run sequentially.
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        sys.path.insert(0, str(source_path / "src"))
        sys.path.insert(0, str(source_path / "packages/openpi-client/src"))
        import jax
        import openpi
        from openpi_client import image_tools
        from openpi.policies import policy_config
        from openpi.shared import download
        from openpi.training import config

        if not Path(openpi.__file__).resolve().is_relative_to(source_path / "src"):
            raise ValueError("Imported OpenPI differs from the frozen source checkout")
        self._jax, self._device = jax, jax.devices("gpu")[0]
        self._image_tools = image_tools
        tokenizer_path = checkpoint_dir / "tokenizer/paligemma_tokenizer.model"

        def local_only(url, **_kwargs):
            if str(url) == "gs://big_vision/paligemma_tokenizer.model":
                return tokenizer_path
            if urllib.parse.urlparse(str(url)).scheme:
                raise RuntimeError(f"Inference attempted an unregistered remote resource: {url}")
            path = Path(url)
            if not path.exists():
                raise FileNotFoundError(path)
            return path.resolve()

        # The official tokenizer requests its GCS URI even with local weights.
        # Redirect it to the preverified local file while constructing transforms;
        # reject every other remote request and leave official sources untouched.
        original_download = download.maybe_download
        download.maybe_download = local_only
        try:
            model_config = config.get_config("pi05_libero")
            if model_config.model.action_horizon != self.prediction_horizon:
                raise ValueError("Official action horizon changed")
            with jax.default_device(self._device):
                self._policy = policy_config.create_trained_policy(model_config, checkpoint_dir)
        finally:
            download.maybe_download = original_download
        self.metadata = {
            "model_family": "pi0.5", "checkpoint": "gs://openpi-assets/checkpoints/pi05_libero",
            "source_repository": specification["repository"], "source_revision": SOURCE_REVISION,
            "framework": "jax", "compute_dtype": "bfloat16", "device": str(self._device),
            "prediction_horizon": self.prediction_horizon, "execution_horizon": self.execution_horizon,
            "image_preprocessing": "two raw 256x256 RGB cameras; rotate 180 degrees; official PIL bilinear resize_with_pad to 224",
            "state_preprocessing": "eef_pos(3) + xyzw quaternion to axis-angle(3) + gripper_qpos(2); official quantile normalization",
            "action_preprocessing": "official checkpoint unnormalization and first seven dimensions; no extra delta transform; environment-equivalent clip [-1,1]",
            "gripper_transform": "identity; official pi05 LIBERO reference sends native gripper command without inversion or binarization",
            "reference_warmup_steps": 10, "reference_libero10_max_steps": 520,
            "versions": {name: importlib.metadata.version(name) for name in
                         ("jax", "jaxlib", "flax", "orbax-checkpoint", "numpy", "transformers")},
        }
        self.reset(0)

    def reset(self, seed: int):
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError("Policy episode seed must be a uint32 integer")
        with self._jax.default_device(self._device):
            self._policy._rng = self._jax.random.key(seed)

    def reset_episode(self):
        """OpenPI has no episode history here; keep its advancing JAX key."""
        pass

    def predict_chunk(self, observation: dict[str, np.ndarray], instruction: str) -> np.ndarray:
        inputs = _prepare_observation(observation, instruction, self._image_tools)
        with self._jax.default_device(self._device):
            actions = np.asarray(self._policy.infer(inputs)["actions"], dtype=np.float32)
        if actions.shape != (self.prediction_horizon, 7) or not np.isfinite(actions).all():
            raise RuntimeError("pi05_libero returned invalid native action commands")
        return np.ascontiguousarray(np.clip(actions, -1.0, 1.0), dtype=np.float32)

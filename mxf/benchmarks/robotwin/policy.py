"""Isolated, bounded RoboTwin Pi05 inference. Transport tests are not model acceptance.

The worker uses the frozen OpenPI JAX implementation. Its RNG starts at key(0),
advances once per infer, and is not reseeded by the upstream episode reset.
"""
from __future__ import annotations
from mxf.runtime.policy_process import JsonPolicyTransport
from mxf.runtime.policy_protocol import (PolicyError, PolicyTimeout as PolicyTimeout, PolicyRemoteError as PolicyRemoteError,
    json_bytes as _json, digest_bytes as _digest, binding_identity, safe_file as _safe_file,
    is_sha256 as _sha, validate_rng as _validate_rng, file_sha256 as _file_sha)

import argparse
import base64
import contextlib
import dataclasses
import importlib.metadata
import io as binary_io
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from mxf.runtime.processes import await_startup_gate, bind_parent_lifetime
from . import io
from mxf.runtime.environment import allowed_environment

PROTOCOL = "robotwin-policy-json.v2"
MAX_PACKET = 24 * 1024**2
MAX_PIXELS_BYTES = 16 * 1024**2
HORIZON = 50
SOURCE_REVISION = "215abfb217dbac7d5f1273282331b9b1866c0479"
POLICY_SHA256 = "a2ac5236e23b11d0f5a840d4a8fef148d89dba921d5452ec5dfcd5a6ffa46f20"
ARCHIVE_SHA256 = "957b07d4319746c70ed5173c2b0ae11b96872410d139931de603d9b4c974ee1c"
CHECKPOINT_PREFIX = "RoboTwin-lerobot_v30-aloha_agilex-joint-0/29999"
RUNTIME_PACKAGES = ("jax", "jaxlib", "flax", "orbax-checkpoint", "numpy", "torch", "transformers",
                    "ml-dtypes", "tensorstore", "sentencepiece", "pillow", "einops")


def _image(value):
    if (not isinstance(value, np.ndarray) or value.dtype != np.uint8 or value.ndim != 3
            or value.shape[2] != 3 or not all(1 <= n <= 2048 for n in value.shape[:2])):
        raise ValueError("Policy cameras require bounded uint8 HWC RGB")
    return np.ascontiguousarray(value)


def _observation_identity(value):
    return _digest(_json({"profile": value["profile"], "state_sha256": value["state_sha256"],
                          "instruction_sha256": value["instruction_sha256"],
                          "images": {k: {"shape": v["shape"], "sha256": v["sha256"]}
                                     for k, v in value["images"].items()}}))


def encode_observation(value):
    """Lossless PNG transport with hashes of original RGB pixels and float32 state."""
    if value.get("profile") != io.PROFILE or set(value["images"]) != set(io.CAMERAS.values()):
        raise ValueError("Exactly the registered three-camera bilateral profile is required")
    state = io.vector(value["state"], 14, "bilateral state").astype("<f4")
    instruction = value["instruction"]
    if not isinstance(instruction, str) or not instruction or len(instruction.encode()) > 16384:
        raise ValueError("A bounded native instruction is required")
    images = {k: _image(v) for k, v in value["images"].items()}
    if sum(x.nbytes for x in images.values()) > MAX_PIXELS_BYTES:
        raise ValueError("Three-camera raw payload exceeds budget")
    packed = {}
    for name, pixels in images.items():
        stream = binary_io.BytesIO()
        Image.fromarray(pixels).save(stream, format="PNG")
        packed[name] = {"shape": list(pixels.shape), "sha256": _digest(pixels.tobytes()),
                        "png_base64": base64.b64encode(stream.getvalue()).decode("ascii")}
    result = {"profile": io.PROFILE, "state": state.tolist(), "state_sha256": _digest(state.tobytes()),
              "instruction": instruction, "instruction_sha256": _digest(instruction.encode()), "images": packed}
    result["observation_sha256"] = _observation_identity(result)
    return result


def decode_observation(value):
    if value.get("profile") != io.PROFILE or set(value["images"]) != set(io.CAMERAS.values()):
        raise ValueError("Wrong bilateral camera profile")
    state = io.vector(value["state"], 14, "transport state").astype("<f4")
    instruction = value["instruction"]
    if not isinstance(instruction, str) or not instruction or len(instruction.encode()) > 16384:
        raise ValueError("Invalid transport instruction")
    if _digest(state.tobytes()) != value["state_sha256"] or _digest(instruction.encode()) != value["instruction_sha256"]:
        raise ValueError("Raw state/instruction SHA256 mismatch")
    images, total = {}, 0
    for name, item in value["images"].items():
        shape = item["shape"]
        if (not isinstance(shape, list) or len(shape) != 3 or any(type(n) is not int for n in shape)
                or shape[2] != 3 or not all(1 <= n <= 2048 for n in shape[:2])):
            raise ValueError("Invalid camera shape")
        total += math.prod(shape)
        if total > MAX_PIXELS_BYTES:
            raise ValueError("Decoded images exceed budget")
        if not isinstance(item["png_base64"], str) or len(item["png_base64"]) > MAX_PACKET:
            raise ValueError("Encoded image exceeds budget")
        data = base64.b64decode(item["png_base64"], validate=True)
        with Image.open(binary_io.BytesIO(data)) as image:
            if image.format != "PNG" or image.mode != "RGB" or image.size != (shape[1], shape[0]):
                raise ValueError("PNG metadata differs from original RGB shape")
            pixels = np.asarray(image).copy()
        if _digest(pixels.tobytes()) != item["sha256"]:
            raise ValueError("Original RGB SHA256 mismatch")
        images[name] = pixels
    if _observation_identity(value) != value["observation_sha256"]:
        raise ValueError("Observation SHA256 mismatch")
    return {"profile": io.PROFILE, "state": state, "instruction": instruction, "images": images}


def _pack_action_chunk(value):
    """JSON-safe float32 bits, including predictions that may never be consumed."""
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu" or raw.ndim != 2 or raw.size > 50 * 32:
        raise ValueError("Invalid bounded numeric action chunk")
    with np.errstate(over="ignore", invalid="ignore"):
        raw = np.ascontiguousarray(raw, dtype="<f4")
    return {"encoding": "float32-le-base64", "shape": list(raw.shape),
            "data": base64.b64encode(raw.tobytes()).decode("ascii")}


def _unpack_action_chunk(value, shape):
    """Decode the worker's float32 envelope; plain JSON lists are not accepted."""
    size = math.prod(shape) * 4
    if (not isinstance(value, dict) or set(value) != {"encoding", "shape", "data"}
            or value["encoding"] != "float32-le-base64"
            or value["shape"] != list(shape)
            or any(type(n) is not int for n in value["shape"])
            or not isinstance(value["data"], str) or len(value["data"]) != 4 * ((size + 2) // 3)):
        raise ValueError("Invalid frozen action chunk encoding or shape")
    raw = base64.b64decode(value["data"], validate=True)
    if len(raw) != size:
        raise ValueError("Invalid frozen action chunk byte count")
    return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()


def _chunk(value):
    result = io.action_chunk(value, max_actions=HORIZON)
    if result.shape != (HORIZON, 14):
        raise ValueError("Pi05 requires the complete native 50x14 action chunk")
    return result


def _decode_chunk(value):
    return _chunk(_unpack_action_chunk(value, (HORIZON, 14)))


class JsonPolicyProcess(JsonPolicyTransport):
    protocol = PROTOCOL
    max_packet = MAX_PACKET
    forward_operations = frozenset({'predict'})

    def _validate_metadata(self, metadata):
        if (metadata.get("profile") != io.PROFILE or metadata.get("prediction_horizon") != HORIZON
                or metadata.get("action_width") != 14):
            raise PolicyError("Worker declared incompatible bilateral model dimensions")

    def _validate_state(self, state):
        _validate_state(state, self.identity_sha256)

    def predict_chunk(self, observation, instruction=None):
        if instruction is not None:
            observation = {**observation, "instruction": instruction}
        encoded = encode_observation(observation)
        response = self._request("predict", encoded)
        try:
            actions = _decode_chunk(response["actions"])
            evidence = response["forward"]
            if evidence.get("real_model_forward") is not True and not self.allow_synthetic:
                raise ValueError("A real checkpoint forward is required")
            if (type(evidence.get("index")) is not int or evidence["index"] != self.forward_count + 1
                    or evidence.get("observation_sha256") != encoded["observation_sha256"]
                    or evidence.get("actions_sha256") != _digest(actions.astype("<f4").tobytes())
                    or evidence.get("identity_sha256") != self.identity_sha256):
                raise ValueError("Forward evidence does not match request/actions/model")
            for key in ("rng_before", "rng_after"):
                _validate_rng(evidence[key])
            if self._last_rng is not None and evidence["rng_before"] != self._last_rng:
                raise ValueError("Forward RNG is discontinuous with acknowledged state")
            self.forward_count, self.last_forward = evidence["index"], evidence
            self._last_rng = evidence["rng_after"]
            return actions
        except Exception as error:
            self.close(error=error)
            raise PolicyError(f"Invalid native policy forward: {error}") from error


def _validate_state(value, identity):
    if (not isinstance(value, dict) or value.get("schema") != "robotwin-pi05-rng.v1"
            or value.get("identity_sha256") != identity or value.get("policy_sha256") != POLICY_SHA256
            or type(value.get("forward_count")) is not int or value["forward_count"] < 0):
        raise ValueError("Unsupported or mismatched frozen policy RNG state")
    _validate_rng(value["rng"])


def validate_pi05_binding(binding):
    from mxf.resources import policy_paths
    return policy_paths("robotwin", binding)


class Pi05Backend:
    def __init__(self, binding):
        versions = {name: importlib.metadata.version(name) for name in RUNTIME_PACKAGES}
        if (binding.get("runtime_packages") != versions
                or binding.get("python_version") != ".".join(map(str, sys.version_info[:3]))):
            raise ValueError("Actual model Python/dependency versions differ from frozen binding")
        verified = validate_pi05_binding(binding)
        self.identity_sha256 = binding_identity(binding)
        self.forward_count, self.case_metadata = 0, {}
        os.environ.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        sys.path[:0] = [str(verified["source"] / "src"), str(verified["source"] / "packages/openpi-client/src")]
        import jax
        import openpi
        from openpi.policies import policy_config
        from openpi.shared import download, normalize
        from openpi.training import config
        if not Path(openpi.__file__).resolve().is_relative_to(verified["source"]):
            raise ValueError("OpenPI imported outside frozen source root")
        self.jax, self.device = jax, jax.devices("gpu")[0]
        base = config.get_config(binding["config"]["base"])
        data = dataclasses.replace(base.data, adapt_to_pi=False, use_delta_joint_actions=True,
                                   assets=config.AssetsConfig(assets_dir=str(verified["checkpoint"] / "assets"),
                                                              asset_id=binding["config"]["asset_id"]))
        selected = dataclasses.replace(base, data=data)
        if not selected.model.pi05 or selected.model.action_horizon != HORIZON or selected.model.action_dim != 32:
            raise ValueError("Frozen Pi05 architecture is incompatible")
        stats = normalize.load(verified["norm"].parent)
        for key in ("state", "actions"):
            for field in ("mean", "std", "q01", "q99"):
                values = np.asarray(getattr(stats[key], field))
                if values.shape != (14,) or not np.isfinite(values).all():
                    raise ValueError("Checkpoint normalization must cover exactly 14 finite native dimensions")
        original = download.maybe_download

        def local_only(url, **_):
            if str(url) == "gs://big_vision/paligemma_tokenizer.model":
                return verified["tokenizer"]
            path = Path(url)
            if "://" in str(url) or not path.exists():
                raise ValueError(f"Unregistered model resource requested: {url}")
            return path

        download.maybe_download = local_only
        try:
            with jax.default_device(self.device):
                self.policy = policy_config.create_trained_policy(selected, verified["checkpoint"], norm_stats=stats)
        finally:
            download.maybe_download = original
        self.metadata = {"profile": io.PROFILE, "prediction_horizon": HORIZON, "action_width": 14,
                         "model_ready": False, "source_revision": SOURCE_REVISION,
                         "runtime_packages": versions, "python_version": binding["python_version"],
                         "config": binding["config"], "identity_sha256": self.identity_sha256,
                         "rng_semantics": "initial_key_0; infer_split_once; episode_reset_does_not_reseed",
                         "forward_counter_semantics": "policy.infer calls including calls that raised",
                         "state_restore": "frozen_rng_and_forward_count_only; no_inflight_chunk_replay"}
        if self.rng()["key_data"] != [0, 0]:
            raise ValueError("Unexpected initial official policy RNG")

    def rng(self):
        value = {"implementation": str(self.jax.random.key_impl(self.policy._rng)),
                 "key_data": np.asarray(self.jax.random.key_data(self.policy._rng)).tolist()}
        _validate_rng(value)
        return value

    def prepare_case(self, metadata):
        self.case_metadata = metadata
        return {"prepared": True, "rng": self.rng()}

    def reset(self):
        return {"reset": True, "rng": self.rng(), "reseeded": False}

    def predict(self, payload):
        obs, before = decode_observation(payload), self.rng()
        self.forward_count += 1
        with self.jax.default_device(self.device):
            actions = _chunk(self.policy.infer(io.model_input(obs))["actions"])
        evidence = {"index": self.forward_count, "identity_sha256": self.identity_sha256,
                    "observation_sha256": payload["observation_sha256"], "rng_before": before, "rng_after": self.rng(),
                    "actions_sha256": _digest(actions.astype("<f4").tobytes()), "real_model_forward": True}
        return {"actions": actions, "forward": evidence}

    def export_state(self):
        return {"schema": "robotwin-pi05-rng.v1", "identity_sha256": self.identity_sha256,
                "policy_sha256": POLICY_SHA256, "forward_count": self.forward_count, "rng": self.rng()}

    def restore_state(self, state):
        _validate_state(state, self.identity_sha256)
        if self.forward_count:
            raise ValueError("Only a fresh model process can restore acknowledged RNG state")
        with self.jax.default_device(self.device):
            self.policy._rng = self.jax.random.wrap_key_data(np.asarray(state["rng"]["key_data"], dtype=np.uint32),
                                                            impl="threefry2x32")
        self.forward_count = state["forward_count"]
        return self.export_state()


def serve(backend_factory):
    """Keep even native-library fd1 prints off the JSON protocol stream."""
    protocol_out = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    backend = None
    sequence = 0
    while True:
        line = sys.stdin.buffer.readline(MAX_PACKET + 1)
        if not line:
            return
        request = {}
        verified_request = False
        try:
            if len(line) > MAX_PACKET or not line.endswith(b"\n"):
                raise ValueError("Input packet budget exceeded")
            request = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            if not isinstance(request, dict):
                request = {}
                raise ValueError("Request must be an object")
            if (request.get("protocol") != PROTOCOL or type(request.get("request_id")) is not int
                    or request["request_id"] != sequence + 1):
                raise ValueError("Invalid request protocol or sequence")
            sequence += 1
            if backend is None:
                if request["op"] != "hello":
                    raise ValueError("First request must be hello")
                backend = backend_factory()
            if request["identity_sha256"] != backend.identity_sha256:
                raise ValueError("Frozen model binding identity mismatch")
            op, payload = request["op"], request["payload"]
            if not isinstance(payload, dict):
                raise ValueError("Payload must be an object")
            verified_request = True
            if op == "hello":
                result = backend.metadata
            elif op == "prepare_case":
                result = backend.prepare_case(payload)
            elif op == "reset":
                if payload:
                    raise ValueError("Episode reset cannot reseed")
                result = backend.reset()
            elif op == "predict":
                result = backend.predict(payload)
                result = {**result, "actions": _pack_action_chunk(result["actions"])}
            elif op == "export_state":
                result = backend.export_state()
            elif op == "restore_state":
                result = backend.restore_state(payload)
            else:
                raise ValueError("Unsupported policy operation")
            response = {"protocol": PROTOCOL, "request_id": sequence,
                        "identity_sha256": backend.identity_sha256, "ok": True, "result": result}
            packet = _json(response) + b"\n"
            if len(packet) > MAX_PACKET:
                raise ValueError("Output packet budget exceeded")
            protocol_out.write(packet)
        except Exception as error:
            state = None
            if verified_request and backend is not None:
                with contextlib.suppress(Exception):
                    candidate_state = backend.export_state()
                    _validate_state(candidate_state, backend.identity_sha256)
                    state = candidate_state
            protocol_out.write(_json({"protocol": PROTOCOL, "request_id": request.get("request_id"),
                                      "identity_sha256": request.get("identity_sha256"), "ok": False,
                                      "error": f"{type(error).__name__}: {str(error)[:2000]}",
                                      "policy_state": state}) + b"\n")
            if state is None:
                return  # An unobservable RNG boundary cannot safely continue.


QUALIFICATION_PARENT_ENV = "MXF_ROBOTWIN_PARENT_PID"


def parent_pid_argument(value):
    # SupervisedProcess supplies its own PID after it creates the gated worker.
    if value == "supervisor":
        value = os.environ.get(QUALIFICATION_PARENT_ENV, "")
    pid = int(value)
    if pid <= 1:
        raise ValueError("Expected a live supervisor PID")
    return pid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("worker", "validate-binding", "forward"))
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--observation", type=Path, help="Lossless encoded observation JSON for real forward")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--parent-pid", type=parent_pid_argument)
    parser.add_argument("--startup-gate-fd", type=int)
    args = parser.parse_args()
    if args.parent_pid is not None or args.startup_gate_fd is not None:
        if args.mode == "worker":
            if args.parent_pid is None or args.startup_gate_fd is None:
                parser.error("worker lifetime binding requires both parent and gate")
            await_startup_gate(args.startup_gate_fd, args.parent_pid)
        elif args.parent_pid is not None and args.startup_gate_fd is None:
            bind_parent_lifetime(args.parent_pid)
        else:
            parser.error("only the model worker accepts a startup gate")
    binding = json.loads(args.binding.read_text())
    if args.mode == "worker":
        serve(lambda: Pi05Backend(binding))
    elif args.mode == "validate-binding":
        validate_pi05_binding(binding)
        print(json.dumps({"identity_sha256": binding_identity(binding), "files_verified": True, "model_ready": False}))
    else:
        if args.observation is None or args.report is None or args.report.exists():
            parser.error("forward requires --observation and a new --report path")
        payload = json.loads(args.observation.read_text())
        decode_observation(payload)
        with contextlib.redirect_stdout(sys.stderr):
            backend = Pi05Backend(binding)
            result = backend.predict(payload)
        actions = _chunk(result["actions"])
        if not np.isfinite(actions).all():
            raise ValueError("Model qualification requires an entirely finite action chunk")
        args.report.write_text(json.dumps({"schema": "robotwin-pi05-forward.v1", "identity_sha256": binding_identity(binding),
                                           "metadata": backend.metadata, "forward": result["forward"],
                                           "actions": actions.tolist(), "shape": [50, 14], "finite": True,
                                           "model_ready": False, "native_control_verified": False}, indent=2) + "\n")


if __name__ == "__main__":
    main()

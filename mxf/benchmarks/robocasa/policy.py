"""Frozen RoboCasa pi0.5 policy-only inference; never imports the training stack.

The official pretrained policy predicts 50 native 12D commands; the executor uses
five at a time. Its key starts at zero and episode reset does not reseed it.
Metadata and transport validation alone never mark a model READY.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from mxf.paths import ROOT
import sys

import numpy as np

from . import io, native_input
from mxf.runtime import policy_protocol as _transport

PROTOCOL = "robocasa-policy-json.v3"
MAX_PACKET = 4 * 1024**2
HORIZON, EXECUTION_HORIZON = 50, 5
SOURCE_REVISION = "5a6beda9ff99da30b4e1b59320f6a32971d7c397"
SOURCE_REPO = "https://github.com/robocasa-benchmark/openpi"
SOURCE_CONTENT_SHA256 = "0e9553aeec8c1db5da6fc68f7f5d55286967b10c4d293d4910404252d50e8ec4"
CHECKPOINT_REVISION = "c484448aba1a9b60a04c9b0ca117241518ea69f3"
CHECKPOINT_REPO = "robocasa/robocasa365_checkpoints"
CHECKPOINT_PREFIX = "pi05_pretrain_human300/multitask_learning/75000"
CHECKPOINT_CONTENT_SHA256 = "7122093315789ebdb324234ba3138442e9d31a3b0a0bd248a216acd601129dc8"
POLICY_SHA256 = "a2ac5236e23b11d0f5a840d4a8fef148d89dba921d5452ec5dfcd5a6ffa46f20"
NORM_SHA256 = "4aed1af411bd0e0f49d2b0e6d6832b11b8682917231a07173fbc30fd493bbdee"
TOKENIZER_SHA256 = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
SPECIFICATION = ROOT / "locks/robocasa"
CAMERAS = ("video.robot0_agentview_left", "video.robot0_agentview_right", "video.robot0_eye_in_hand")
MODEL_CONFIG = {"pi05": True, "action_dim": 32, "action_horizon": 50, "max_token_len": 200,
                "discrete_state_input": True, "dtype": "bfloat16", "paligemma_variant": "gemma_2b",
                "action_expert_variant": "gemma_300m"}
REQUIRED_VERSIONS = {"jax": "0.5.3", "jaxlib": "0.5.3", "flax": "0.10.2",
                     "orbax-checkpoint": "0.11.13", "torch": "2.7.1", "transformers": "4.53.2",
                     "numpy": "1.26.4", "ml-dtypes": "0.4.1", "tensorstore": "0.1.74",
                     # The fixed upstream gemma_pytorch module imports pytest at runtime.
                     "pytest": "8.3.5", "iniconfig": "2.1.0", "pluggy": "1.6.0", "packaging": "25.0"}
RUNTIME_PACKAGES = (*REQUIRED_VERSIONS, "sentencepiece", "pillow", "einops", "openpi-client",
                    "jaxtyping", "beartype", "etils", "fsspec", "typing-extensions")
_json, _digest, _file_sha = _transport.json_bytes, _transport.digest_bytes, _transport.file_sha256
binding_identity = _transport.binding_identity
PolicyError, PolicyTimeout = _transport.PolicyError, _transport.PolicyTimeout


def _read_json(path):
    return Path(path).read_bytes() and json.loads(Path(path).read_bytes())


def validate_pi05_binding(binding):
    from mxf.resources import policy_paths
    paths = policy_paths("robocasa", binding)
    validate_norm_stats(_read_json(paths["norm"]))
    return paths


def validate_norm_stats(value):
    stats = value.get("norm_stats", {})
    if set(stats) != {"state", "actions"}:
        raise ValueError("Both state and action normalization are required")
    for item in stats.values():
        if set(item) != {"mean", "std", "q01", "q99"} or item["q01"] is not None or item["q99"] is not None:
            raise ValueError("RoboCasa checkpoint uses mean/std, not quantile normalization")
        for field in ("mean", "std"):
            values = np.asarray(item[field], dtype=np.float64)
            if values.shape != (32,) or not np.isfinite(values).all() or (field == "std" and (values < 0).any()):
                raise ValueError("Normalization requires 32 finite dimensions and nonnegative standard deviation")


def _observation(value):
    checked = io.model_input(value)
    return {"profile": io.PROFILE, "state": checked["state"],
            "images": checked["images"], "instruction": checked["prompt"]}


def encode_observation(value):
    value = _observation(value)
    result = {"profile": io.PROFILE, "state": value["state"].tolist(), "instruction": value["instruction"],
              "images": {k: base64.b64encode(np.ascontiguousarray(v).tobytes()).decode("ascii")
                         for k, v in value["images"].items()}}
    result["observation_sha256"] = _digest(_json(result))
    return result


def decode_observation(value):
    if not isinstance(value, dict) or set(value) != {"profile", "state", "images", "instruction", "observation_sha256"}:
        raise ValueError("Invalid native observation packet")
    unsigned = {k: v for k, v in value.items() if k != "observation_sha256"}
    if len(_json(value)) > MAX_PACKET or _digest(_json(unsigned)) != value["observation_sha256"]:
        raise ValueError("Observation budget/digest mismatch")
    if not isinstance(value["images"], dict) or set(value["images"]) != set(CAMERAS):
        raise ValueError("Invalid native camera set")
    images = {}
    for name, encoded in value["images"].items():
        if not isinstance(encoded, str) or len(encoded) != 262144:
            raise ValueError("Unexpected raw RGB payload length")
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) != 256 * 256 * 3:
            raise ValueError("Unexpected decoded RGB length")
        images[name] = np.frombuffer(raw, dtype=np.uint8).reshape(256, 256, 3).copy()
    return _observation({**unsigned, "images": images})


def model_input(value, image_tools):
    value = _observation(value)
    result = {"observation/state": value["state"].copy(), "prompt": value["instruction"]}
    for native, model_key in ((CAMERAS[0], "observation/image"), (CAMERAS[1], "observation/right_image"),
                              (CAMERAS[2], "observation/wrist_image")):
        # The gym wrapper already flipped MuJoCo images. No LIBERO 180-degree rotation.
        result[model_key] = image_tools.convert_to_uint8(image_tools.resize_with_pad(
            np.ascontiguousarray(value["images"][native]), 224, 224))
    return result


def _chunk(value):
    if isinstance(value, dict):
        size = HORIZON * 12 * 8
        if (set(value) != {"encoding", "shape", "data"}
                or value["encoding"] != "float64-le-base64"
                or value["shape"] != [HORIZON, 12]
                or any(type(n) is not int for n in value["shape"])
                or not isinstance(value["data"], str) or len(value["data"]) != 4 * ((size + 2) // 3)):
            raise ValueError("Invalid frozen RoboCasa float64 action encoding or shape")
        raw = base64.b64decode(value["data"], validate=True)
        if len(raw) != size:
            raise ValueError("Invalid frozen RoboCasa action byte count")
        value = np.frombuffer(raw, dtype="<f8").reshape(HORIZON, 12)
    result = io.action_chunk(value, max_actions=HORIZON)
    if result.shape != (HORIZON, 12):
        raise ValueError("A complete native RoboCasa 50x12 action chunk is required")
    return np.ascontiguousarray(result)  # Preserve native commands; no implicit clipping.


def _pack_action_chunk(value):
    """Keep native float64 bits, including unused nonfinite prediction tails."""
    raw = _chunk(value).astype("<f8", copy=False)
    return {"encoding": "float64-le-base64", "shape": list(raw.shape),
            "data": base64.b64encode(raw.tobytes()).decode("ascii")}


def _validate_state(value, identity):
    if (not isinstance(value, dict) or value.get("schema") != "robocasa-pi05-rng.v1"
            or value.get("identity_sha256") != identity or value.get("policy_sha256") != POLICY_SHA256
            or type(value.get("forward_count")) is not int or value["forward_count"] < 0):
        raise ValueError("Mismatched frozen RoboCasa policy RNG state")
    _transport.validate_rng(value["rng"])


def _load_policy(verified):
    """Construct the published inference graph without training config/data imports."""
    os.environ.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.dont_write_bytecode = True
    source = verified["source"]
    if any(name == "openpi" or name.startswith(("openpi.", "openpi_client")) for name in sys.modules):
        raise ValueError("Policy process must start without a previously imported OpenPI")
    sys.path[:0] = [str(source / "src"), str(source / "packages/openpi-client/src")]
    import jax
    import jax.numpy as jnp
    from openpi import transforms
    from openpi.models import model, pi0_config, tokenizer
    from openpi.policies import policy, robocasa_policy
    from openpi.shared import download, normalize
    from openpi_client import image_tools
    for name, module in list(sys.modules.items()):
        if name == "openpi" or name.startswith(("openpi.", "openpi_client")):
            filename = getattr(module, "__file__", None)
            locations = [filename] if filename else list(getattr(module, "__path__", ()))
            if not locations or any(not Path(path).resolve().is_relative_to(source) for path in locations):
                raise ValueError(f"Imported module outside frozen source: {name}")

    def local_only(url, **_):
        if str(url) != "gs://big_vision/paligemma_tokenizer.model":
            raise ValueError(f"Unregistered model resource requested: {url}")
        return verified["tokenizer"]

    # This dedicated worker keeps resource acquisition disabled for its lifetime.
    download.maybe_download = local_only
    device = jax.devices("gpu")[0]  # Missing GPU is a failure, never a CPU/synthetic fallback.
    config = pi0_config.Pi0Config(**MODEL_CONFIG)
    stats = normalize.load(verified["norm"].parent)
    with jax.default_device(device):
        loaded = config.load(model.restore_params(verified["checkpoint"] / "params", dtype=jnp.bfloat16))
        result = policy.Policy(loaded, transforms=[
            transforms.InjectDefaultPrompt(None),
            robocasa_policy.RobocasaInputs(action_dim=32, model_type=config.model_type),
            transforms.Normalize(stats, use_quantiles=False),
            transforms.InjectDefaultPrompt(None), transforms.ResizeImages(224, 224),
            transforms.TokenizePrompt(tokenizer.PaligemmaTokenizer(200), discrete_state_input=True),
            transforms.PadStatesAndActions(32),
        ], output_transforms=[transforms.Unnormalize(stats, use_quantiles=False),
                              robocasa_policy.RobocasaOutputs()])
    return result, jax, device, image_tools


class Pi05Backend:
    def __init__(self, binding):
        verified = validate_pi05_binding(binding)
        self.identity_sha256 = binding_identity(binding)
        self.policy, self.jax, self.device, self.image_tools = _load_policy(verified)
        self.forward_count = 0
        self.metadata = {"profile": io.PROFILE, "prediction_horizon": HORIZON,
                         "execution_horizon": EXECUTION_HORIZON, "action_width": 12, "action_dtype": "float64",
                         "model_ready": False, "real_model": True, "source_revision": SOURCE_REVISION,
                         "checkpoint_revision": CHECKPOINT_REVISION, "config": dict(MODEL_CONFIG),
                         "normalization": "mean_std_32d", "identity_sha256": self.identity_sha256,
                         "runtime_packages": binding["runtime_packages"], "python_version": binding["python_version"],
                         "rng_semantics": "initial_key_0; infer_split_once; episode_reset_does_not_reseed",
                         "forward_counter_semantics": "policy.infer calls including calls that raised"}
        if self.rng()["key_data"] != [0, 0]:
            raise ValueError("Official policy must start with key(0)")

    def rng(self):
        result = {"implementation": str(self.jax.random.key_impl(self.policy._rng)),
                  "key_data": np.asarray(self.jax.random.key_data(self.policy._rng)).tolist()}
        _transport.validate_rng(result)
        return result

    def reset(self):
        return {"reset": True, "reseeded": False, "rng": self.rng()}

    def prepare_case(self, metadata):
        return {"prepared": True, "rng": self.rng()}

    def predict(self, payload):
        inputs = model_input(decode_observation(payload), self.image_tools)
        return self._predict(inputs, payload["observation_sha256"])

    def predict_native(self, payload):
        # The original evaluator has already applied its image preprocessing.
        return self._predict(native_input.decode(payload), payload["observation_sha256"])

    def _predict(self, inputs, observation_sha256):
        before = self.rng()
        self.forward_count += 1
        with self.jax.default_device(self.device):
            actions = _chunk(self.policy.infer(inputs)["actions"])
        return {"actions": actions, "forward": {
            "index": self.forward_count, "identity_sha256": self.identity_sha256, "real_model_forward": True,
            "observation_sha256": observation_sha256, "actions_sha256": _digest(actions.astype("<f8").tobytes()),
            "rng_before": before, "rng_after": self.rng()}}

    def export_state(self):
        return {"schema": "robocasa-pi05-rng.v1", "identity_sha256": self.identity_sha256,
                "policy_sha256": POLICY_SHA256, "forward_count": self.forward_count, "rng": self.rng()}

    def restore_state(self, state):
        _validate_state(state, self.identity_sha256)
        if self.forward_count:
            raise ValueError("RNG restore requires a fresh policy process")
        with self.jax.default_device(self.device):
            self.policy._rng = self.jax.random.wrap_key_data(np.asarray(state["rng"]["key_data"], dtype=np.uint32),
                                                            impl="threefry2x32")
        self.forward_count = state["forward_count"]
        return self.export_state()


def serve(backend_factory):
    """Bounded sequenced stdio; an unknown RNG boundary terminates the worker."""
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    backend, sequence = None, 0
    while True:
        line = sys.stdin.buffer.readline(MAX_PACKET + 1)
        if not line:
            return
        request, verified = {}, False
        try:
            if len(line) > MAX_PACKET or not line.endswith(b"\n"):
                raise ValueError("Input packet budget exceeded")
            request = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            if not isinstance(request, dict):
                request = {}
                raise ValueError("Request must be an object")
            if (request.get("protocol") != PROTOCOL or type(request.get("request_id")) is not int
                    or request["request_id"] != sequence + 1 or not isinstance(request.get("payload"), dict)):
                raise ValueError("Invalid request protocol, sequence or payload")
            sequence += 1
            if backend is None:
                if request.get("op") != "hello":
                    raise ValueError("First request must be hello")
                backend = backend_factory()
            if request.get("identity_sha256") != backend.identity_sha256:
                raise ValueError("Frozen binding identity mismatch")
            verified = True
            op, payload = request["op"], request["payload"]
            if op in {"hello", "reset", "export_state"} and payload:
                raise ValueError("Operation requires empty payload; reset cannot reseed")
            if op == "hello":
                result = backend.metadata
            elif op in {"reset", "export_state"}:
                result = getattr(backend, op)()
            elif op in {"predict", "predict_native", "restore_state", "prepare_case"}:
                result = getattr(backend, op)(payload)
                if op in {"predict", "predict_native"}:
                    result = {**result, "actions": _pack_action_chunk(result["actions"])}
            else:
                raise ValueError("Unsupported policy operation")
            response = {"protocol": PROTOCOL, "request_id": sequence, "identity_sha256": backend.identity_sha256,
                        "ok": True, "result": result}
            packet = _json(response) + b"\n"
            if len(packet) > MAX_PACKET:
                raise ValueError("Output packet budget exceeded")
            output.write(packet)
        except Exception as error:
            state = None
            if verified and backend is not None:
                with contextlib.suppress(Exception):
                    candidate = backend.export_state()
                    _validate_state(candidate, backend.identity_sha256)
                    state = candidate
            output.write(_json({"protocol": PROTOCOL, "request_id": request.get("request_id"),
                                "identity_sha256": request.get("identity_sha256"), "ok": False,
                                "error": f"{type(error).__name__}: {str(error)[:2000]}", "policy_state": state}) + b"\n")
            if state is None:
                return


QUALIFICATION_PARENT_ENV = "MXF_ROBOCASA_QUALIFICATION_PARENT_PID"


def parent_pid_argument(value):
    if value == "supervisor":
        value = os.environ.get(QUALIFICATION_PARENT_ENV, "")
    pid = int(value)
    if pid <= 1:
        raise ValueError("Expected a live supervisor PID")
    return pid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate-binding", "forward", "worker"))
    for name in ("binding", "model-root", "source-root", "tokenizer", "observation", "report"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--parent-pid", type=parent_pid_argument)
    parser.add_argument("--startup-gate-fd", type=int)
    args = parser.parse_args()
    if args.startup_gate_fd is not None:
        if args.mode != "worker" or args.parent_pid is None:
            parser.error("Worker startup gate requires a supervisor PID")
        _transport.await_startup_gate(args.startup_gate_fd, args.parent_pid)
    elif args.parent_pid is not None:
        _transport.bind_parent_lifetime(args.parent_pid)
    if args.binding is None:
        parser.error("A frozen --binding is required")
    binding = _read_json(args.binding)
    if args.mode == "worker":
        serve(lambda: Pi05Backend(binding))
    elif args.mode == "validate-binding":
        validate_pi05_binding(binding)
        print(json.dumps({"identity_sha256": binding_identity(binding), "files_verified": True, "model_ready": False}))
    else:
        if args.observation is None or args.report is None or args.report.exists():
            parser.error("forward requires encoded --observation and a new --report")
        payload = _read_json(args.observation)
        decode_observation(payload)
        with contextlib.redirect_stdout(sys.stderr):
            backend = Pi05Backend(binding)
            result = backend.predict(payload)
        actions = _chunk(result["actions"])
        if not np.isfinite(actions).all():
            raise ValueError("Model qualification requires an entirely finite action chunk")
        with args.report.open("x") as stream:
            json.dump({"schema": "robocasa-pi05-forward.v1", "identity_sha256": binding_identity(binding),
                       "metadata": backend.metadata, **result, "actions": actions.tolist(), "shape": [50, 12], "finite": True,
                       "model_ready": False, "native_control_verified": False}, stream, indent=2)


if __name__ == "__main__":
    main()

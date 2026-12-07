"""Shared policy errors, SHA and RNG wire validation; no model imports."""
import hashlib
import json
from .processes import await_startup_gate as await_startup_gate, bind_parent_lifetime as bind_parent_lifetime
from pathlib import Path

class PolicyError(RuntimeError):
    """Inference cannot safely continue; no request is automatically replayed."""


class PolicyTimeout(PolicyError):
    pass


class PolicyRemoteError(PolicyError):
    """An identified worker explicitly rejected a request, with its RNG state."""

    def __init__(self, message, *, policy_state=None):
        super().__init__(message)
        self.policy_state = policy_state


def is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(data)
    return h.hexdigest()


def validate_rng(value):
    if (not isinstance(value, dict) or value.get("implementation") != "threefry2x32"
            or not isinstance(value.get("key_data"), list) or len(value["key_data"]) != 2
            or any(type(x) is not int or not 0 <= x < 2**32 for x in value["key_data"])):
        raise ValueError("Unsupported serialized JAX RNG key")


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def binding_identity(binding):
    return digest_bytes(json_bytes(binding))


def safe_file(root, relative):
    path = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or not path.resolve().is_relative_to(root):
        raise ValueError("Manifest path escapes its frozen root")
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Required frozen file missing: {relative}")
    return path

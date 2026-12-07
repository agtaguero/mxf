"""Sequential local calls to native policies in their own Python environments.

No pickle, dynamic imports, inference retries or policy-state reconstruction.
The execution supervisor owns both processes; a failed call aborts the stream.
This transport does not interpret cameras, actions, resets or model RNG.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
import select
import socket
import time
import struct

import numpy as np

PROTOCOL = "native-policy-local.v1"
MAX_PACKET_BYTES = 256 * 1024**2  # Includes the native end-of-episode action plot.
ARRAY_TAG = "__native_array__"


def encode(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "buif" or value.ndim > 5:
            raise ValueError("Native policy arrays must be numeric with at most five axes")
        if value.nbytes > MAX_PACKET_BYTES:
            raise ValueError("Native array exceeds the packet budget")
        array = np.ascontiguousarray(value)
        return {ARRAY_TAG: True, "dtype": array.dtype.str, "shape": list(value.shape),
                "data": base64.b64encode(array.tobytes()).decode("ascii")}
    if isinstance(value, np.generic):
        return encode(np.asarray(value))
    if isinstance(value, dict):
        if ARRAY_TAG in value or any(not isinstance(key, str) for key in value):
            raise ValueError("Native policy mappings require string keys without the reserved array tag")
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported native policy value: {type(value).__name__}")


def decode(value):
    if isinstance(value, dict):
        if ARRAY_TAG not in value:
            return {key: decode(item) for key, item in value.items()}
        if set(value) != {ARRAY_TAG, "dtype", "shape", "data"} or value[ARRAY_TAG] is not True:
            raise ValueError("Invalid native array record")
        dtype, shape = np.dtype(value["dtype"]), value["shape"]
        if (dtype.kind not in "buif" or not isinstance(shape, list) or len(shape) > 5
                or any(type(size) is not int or size < 0 for size in shape)):
            raise ValueError("Invalid native array dtype or shape")
        size = dtype.itemsize
        for dimension in shape:
            size *= dimension
        if size > MAX_PACKET_BYTES:
            raise ValueError("Native array exceeds the packet budget")
        raw = base64.b64decode(value["data"], validate=True)
        if len(raw) != size:
            raise ValueError("Native array byte count differs from its shape")
        return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
    if isinstance(value, list):
        return [decode(item) for item in value]
    return value


def _receive_exact(connection, count, check=None):
    result = bytearray()
    while len(result) < count:
        if check:
            check()
            if not select.select([connection], [], [], .2)[0]:
                continue
        try:
            block = connection.recv(min(count - len(result), 1024 * 1024))
        except BlockingIOError:
            if check is None:
                raise
            continue
        if not block:
            raise EOFError("Native policy connection closed during a message")
        result.extend(block)
    return result


def receive(connection, check=None):
    count, = struct.unpack("!I", _receive_exact(connection, 4, check))
    if not 1 <= count <= MAX_PACKET_BYTES:
        raise ValueError("Native policy packet exceeds the allowed size")
    return decode(json.loads(_receive_exact(connection, count, check),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant {value}"))))


def send(connection, value, check=None):
    payload = json.dumps(encode(value), separators=(",", ":"), allow_nan=False).encode()
    if not 1 <= len(payload) <= MAX_PACKET_BYTES:
        raise ValueError("Native policy packet exceeds the allowed size")
    frame = struct.pack("!I", len(payload)) + payload
    if check is None:
        connection.sendall(frame)
        return
    pending = memoryview(frame)
    while pending:
        check()
        if not select.select([], [connection], [], .2)[1]:
            continue
        try:
            count = connection.send(pending)
        except BlockingIOError:
            continue
        if not count:
            raise EOFError("Native policy connection closed during a message")
        pending = pending[count:]


class Client:
    def __init__(self, path, identity, *, timeout_seconds=300, cancelled=None):
        self.cancelled = cancelled
        self.identity, self.sequence = identity, 0
        self.connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.connection.settimeout(timeout_seconds)
        try:
            self.connection.connect(str(path))
        except BaseException:
            self.connection.close()
            raise

    def call(self, method, *args, **kwargs):
        self.sequence += 1
        try:
            timeout = self.connection.gettimeout()
            deadline = time.monotonic() + timeout if timeout is not None else None
            def check():
                if self.cancelled():
                    raise InterruptedError("Native companion request cancelled")
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("Native companion request exceeded the execution deadline")

            poll = check if self.cancelled is not None else None
            if poll:
                poll()
                self.connection.setblocking(False)
            send(self.connection, {"protocol": PROTOCOL, "identity": self.identity,
                "sequence": self.sequence, "method": method, "args": args, "kwargs": kwargs}, poll)
            response = receive(self.connection, poll)
            if poll:
                self.connection.settimeout(timeout)
            if (not isinstance(response, dict) or response.get("protocol") != PROTOCOL
                    or response.get("identity") != self.identity or response.get("sequence") != self.sequence):
                raise ValueError("Native policy response identity or sequence differs")
            if response.get("ok") is not True:
                raise RuntimeError("Native policy call failed: " + str(response.get("error")))
            return response["result"]
        except BaseException:
            self.close()
            raise  # An ambiguous call must never be retried against the same RNG stream.

    def close(self):
        self.connection.close()


class NativePolicy:
    """The native evaluator's policy interface, without preprocessing or resets."""
    def __init__(self, client):
        self.client = client

    def reset(self, task_description):
        return self.client.call("reset", task_description)

    def step(self, image, task_description=None):
        return self.client.call("step", image, task_description)

    def visualize_epoch(self, predicted_raw_actions, images, save_path):
        return self.client.call("visualize_epoch", predicted_raw_actions, images, save_path=str(save_path))


def serve(path, identity, methods, *, ready, timeout_seconds=300, accept_timeout_seconds=None):
    """Serve one evaluator, using only explicit methods supplied by trusted code.

    The private socket parent must already exist. Never unlink a prior socket:
    a duplicate launch must not replace a live policy. No model warmup is sent.
    """
    path = Path(path)
    if path.parent.is_symlink() or path.parent.stat().st_mode & 0o077:
        raise ValueError("Native policy socket parent must be private (0700)")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))
        path.chmod(0o600)
        try:
            listener.listen(1)
            listener.settimeout(timeout_seconds if accept_timeout_seconds is None else accept_timeout_seconds)
            ready()
            connection, _ = listener.accept()
            with connection:
                connection.settimeout(timeout_seconds)
                sequence = 0
                while True:
                    try:
                        request = receive(connection)
                    except EOFError:
                        return
                    sequence += 1
                    if (not isinstance(request, dict) or request.get("protocol") != PROTOCOL
                            or request.get("identity") != identity or request.get("sequence") != sequence
                            or request.get("method") not in methods or not isinstance(request.get("args"), list)
                            or not isinstance(request.get("kwargs"), dict)):
                        raise ValueError("Native policy request does not match its frozen stream")
                    header = {"protocol": PROTOCOL, "identity": identity, "sequence": sequence}
                    try:
                        result = methods[request["method"]](*request["args"], **request["kwargs"])
                    except Exception as error:
                        send(connection, {**header, "ok": False,
                            "error": f"{type(error).__name__}: {error}"[:4096]})
                        raise  # Preserve the original traceback and terminate this policy stream.
                    send(connection, {**header, "ok": True, "result": result})
        finally:
            path.unlink()

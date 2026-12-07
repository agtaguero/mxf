"""Shared bounded JSON policy transport, process lifetime and RNG continuity."""
from abc import ABC, abstractmethod
import contextlib
import json
import logging
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import time

from .policy_protocol import (PolicyError, PolicyTimeout, PolicyRemoteError,
    is_sha256 as _sha, json_bytes as _json, validate_rng as _validate_rng)
from .processes import process_identity
from .environment import allowed_environment


class JsonPolicyTransport(ABC):
    """A profile supplies its protocol, packet bound and state/metadata checks."""

    @property
    @abstractmethod
    def protocol(self) -> str:
        """Wire protocol identifier; profiles may provide a class constant."""

    @property
    @abstractmethod
    def max_packet(self) -> int:
        """Maximum request/response bytes; profiles may provide a class constant."""

    @property
    @abstractmethod
    def forward_operations(self) -> frozenset[str]:
        """Operations allowed to advance policy RNG on a remote failure."""

    @abstractmethod
    def _validate_metadata(self, metadata):
        """Reject a worker handshake incompatible with the profile."""

    @abstractmethod
    def _validate_state(self, state):
        """Reject RNG state incompatible with the profile and model identity."""

    def __init__(self, command, identity_sha256, *, timeout=120, startup_timeout=300, stderr_path=None,
                 allow_synthetic=False, pass_fds=(), process_started=None, process_starting=None, bind_parent=False,
                 defer_handshake=False):
        if (not isinstance(command, (list, tuple)) or not command or
                any(not isinstance(x, str) or not x for x in command) or not _sha(identity_sha256)):
            raise ValueError("Explicit command argv and model identity SHA256 are required")
        if any(not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in (timeout, startup_timeout)):
            raise ValueError("Finite positive request timeouts are required")
        self.identity_sha256, self.timeout = identity_sha256, timeout
        self.allow_synthetic = allow_synthetic
        self._sequence, self._buffer, self._closed = 0, bytearray(), False
        self._stderr = None
        self._hello_deadline = None
        self.last_forward = None
        self.last_error = None
        self.cleanup_error = None
        self._last_rng = None
        self.forward_count = 0
        if (not isinstance(pass_fds, (list, tuple)) or
                any(type(fd) is not int or fd < 3 for fd in pass_fds)):
            raise ValueError("Inherited execution leases must be explicit file descriptors")
        self._stderr = open(stderr_path, "ab", buffering=0) if stderr_path else None
        gate_read = gate_write = None
        try:
            argv = list(command)
            inherited = tuple(dict.fromkeys(pass_fds))
            if bind_parent:
                gate_read, gate_write = os.pipe()
                argv += ["--parent-pid", str(os.getpid()), "--startup-gate-fd", str(gate_read)]
                inherited += (gate_read,)
                if process_starting:
                    gate_stat = os.fstat(gate_read)
                    process_starting({"device": gate_stat.st_dev, "inode": gate_stat.st_ino})
            self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self._stderr, start_new_session=True, bufsize=0,
                                            close_fds=True, pass_fds=inherited,
                                            cwd=Path(__file__).resolve().parents[2],
                                            env=allowed_environment(PYTHONDONTWRITEBYTECODE="1"))
            self.process_identity = process_identity(self.process.pid)
            if process_started:
                process_started(self.process_identity)
            if gate_read is not None:
                os.close(gate_read)
                gate_read = None
                os.write(gate_write, b"1")
                os.close(gate_write)
                gate_write = None
            os.set_blocking(self.process.stdin.fileno(), False)
            os.set_blocking(self.process.stdout.fileno(), False)
            if defer_handshake:
                # The peer loads and compiles after hello. The simulator can now build
                # its own scene before it needs a reply. No scored request is in flight.
                self._hello_deadline = time.monotonic() + startup_timeout
                self._write_packet(self._packet("hello", {}), self._hello_deadline)
            else:
                self._accept_hello(self._request("hello", {}, timeout=startup_timeout))
        except BaseException as error:
            self.close(error=error)
            raise
        finally:
            for fd in (gate_read, gate_write):
                if fd is not None:
                    os.close(fd)

    def _accept_hello(self, metadata):
        self._validate_metadata(metadata)
        if metadata.get("synthetic_worker") and not self.allow_synthetic:
            raise PolicyError("Synthetic worker is only allowed in explicit transport tests")
        self.metadata = metadata

    def wait_until_ready(self):
        if self._hello_deadline is not None:
            deadline, self._hello_deadline = self._hello_deadline, None
            try:
                self._accept_hello(self._request("hello", {}, sent_deadline=deadline))
            except BaseException as error:
                self.close(error=error)
                raise

    def _exchange(self, packet, timeout):
        deadline = time.monotonic() + timeout
        self._write_packet(packet, deadline)
        return self._read_response(deadline)

    def _write_packet(self, packet, deadline):
        sent = 0
        while sent < len(packet):
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([], [self.process.stdin], [], remaining)[1]:
                raise PolicyTimeout("Policy request write timed out; action outcome is unknown")
            sent += os.write(self.process.stdin.fileno(), packet[sent:])

    def _read_response(self, deadline):
        while b"\n" not in self._buffer:
            remaining = deadline - time.monotonic()
            if not select.select([self.process.stdout], [], [], max(0, remaining))[0]:
                raise PolicyTimeout("Policy response timed out; no request will be replayed")
            data = os.read(self.process.stdout.fileno(), 65536)
            if not data:
                raise PolicyError(f"Policy worker exited without a response (exit={self.process.poll()})")
            self._buffer.extend(data)
            if len(self._buffer) > self.max_packet:
                raise PolicyError("Policy response exceeds packet budget")
        line, _, rest = self._buffer.partition(b"\n")
        self._buffer = bytearray(rest)
        return json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON {x}")))

    def _packet(self, operation, payload):
        request = {"protocol": self.protocol, "request_id": self._sequence + 1, "identity_sha256": self.identity_sha256,
                   "op": operation, "payload": payload}
        packet = _json(request) + b"\n"
        if len(packet) > self.max_packet:
            raise ValueError("Policy request exceeds packet budget")
        return packet

    def _request(self, operation, payload, *, timeout=None, sent_deadline=None):
        if self._closed:
            raise PolicyError("Policy process is closed")
        if operation != "hello":
            self.wait_until_ready()
        packet = self._packet(operation, payload)
        self._sequence += 1
        try:
            response = (self._read_response(sent_deadline) if sent_deadline is not None else
                        self._exchange(packet, self.timeout if timeout is None else timeout))
            if (not isinstance(response, dict) or response.get("protocol") != self.protocol
                    or type(response.get("request_id")) is not int or response["request_id"] != self._sequence
                    or response.get("identity_sha256") != self.identity_sha256):
                raise PolicyError("Policy response request/model identity mismatch")
            if response.get("ok") is not True:
                if (response.get("ok") is not False or not isinstance(response.get("error"), str)
                        or not 1 <= len(response["error"]) <= 4096):
                    raise PolicyError("Malformed worker error response")
                state = response.get("policy_state")
                if operation != "hello":
                    self._validate_state(state)
                    maximum = self.forward_count + (operation in self.forward_operations)
                    if not self.forward_count <= state["forward_count"] <= maximum:
                        raise PolicyError("Remote error returned an impossible inference count")
                    if (state["forward_count"] == self.forward_count and self._last_rng is not None
                            and state["rng"] != self._last_rng):
                        raise PolicyError("Remote error changed RNG without an inference call")
                    self.forward_count, self._last_rng = state["forward_count"], state["rng"]
                self.last_error = {"operation": operation, "error": response["error"], "policy_state": state}
                raise PolicyRemoteError(f"Policy worker rejected {operation}: {response['error']}", policy_state=state)
            if not isinstance(response.get("result"), dict):
                raise PolicyError("Policy response result must be an object")
            return response["result"]
        except BaseException as error:
            if isinstance(error, PolicyRemoteError):
                if operation == "hello":
                    self.close(error=error)
                raise
            self.close(error=error)
            if isinstance(error, (PolicyError, KeyboardInterrupt, SystemExit)):
                raise
            raise PolicyError(f"Invalid policy response: {error}") from error

    def prepare_case(self, **metadata):
        return self._request("prepare_case", metadata)

    def reset(self, seed=None):
        if seed is not None:
            raise ValueError("Episode reset does not reseed the policy RNG")
        result = self._request("reset", {})
        try:
            _validate_rng(result["rng"])
        except (ValueError, KeyError) as error:
            self.close(error=error)
            raise PolicyError(f"Invalid reset RNG evidence: {error}") from error
        if result.get("reseeded") is not False or (self._last_rng is not None and result.get("rng") != self._last_rng):
            error = PolicyError("Episode reset changed the policy RNG")
            self.close(error=error)
            raise error
        self._last_rng = result["rng"]
        return result

    def export_state(self):
        state = self._request("export_state", {})
        try:
            self._validate_state(state)
            if state["forward_count"] != self.forward_count:
                raise ValueError("Worker RNG state count differs from acknowledged forwards")
            if self._last_rng is not None and state["rng"] != self._last_rng:
                raise ValueError("Worker RNG changed outside an acknowledged inference")
        except Exception as error:
            self.close(error=error)
            raise PolicyError(f"Invalid worker RNG state: {error}") from error
        self._last_rng = state["rng"]
        return state

    def restore_state(self, state):
        self._validate_state(state)
        if self.forward_count:
            raise PolicyError("State restore is only allowed before this process performs any forward")
        result = self._request("restore_state", state)
        if result != state:
            error = PolicyError("Worker did not restore the exact frozen RNG state")
            self.close(error=error)
            raise error
        self.forward_count = state["forward_count"]
        self._last_rng = state["rng"]
        return result

    def close(self, *, error=None):
        """Close owned streams and stop the child, preserving a primary failure.

        A failed cleanup remains available as ``cleanup_error`` and in the log;
        without a primary failure it is raised. Closing this transport does not
        certify process reaping or permit the supervisor to release capacity.
        """
        self._closed = True
        process = getattr(self, "process", None)
        try:
            with contextlib.ExitStack() as streams:
                if self._stderr:
                    streams.callback(self._stderr.close)
                if process:
                    for stream in (process.stdin, process.stdout):
                        if stream:
                            streams.callback(stream.close)
                    if process.poll() is not None:
                        return
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=2)
        except Exception as cleanup_error:
            self.cleanup_error = cleanup_error
            if error is None:
                raise
            logging.getLogger(__name__).exception("Policy cleanup failed while preserving the primary failure")
        finally:
            self._stderr = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, traceback):
        self.close(error=error)

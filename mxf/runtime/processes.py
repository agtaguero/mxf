"""Lifetime binding for a policy child and its owner."""
import os
from pathlib import Path
import signal
import sys


def process_identity(pid):
    """Linux identity stable across PID reuse; no command-line trust required."""
    raw = Path(f"/proc/{pid}/stat").read_text()
    fields = raw[raw.rfind(")") + 2:].split()
    return {"pid": pid, "pgrp": int(fields[2]), "session": int(fields[3]),
            "start_ticks": int(fields[19]),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}


def bind_parent_lifetime(expected_parent):
    """Called before a child may import GPU libraries or open a model."""
    if sys.platform != "linux" or type(expected_parent) is not int or expected_parent <= 1:
        raise RuntimeError("A live Linux supervisor is required")
    import ctypes
    if (os.getppid() != expected_parent or
            ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or
            os.getppid() != expected_parent):
        raise RuntimeError("Model supervisor exited before lifetime binding")


def await_startup_gate(fd, expected_parent):
    bind_parent_lifetime(expected_parent)
    try:
        # The supervisor opens the gate only after syncing the child's identity.
        # The owning task enforces its deadline. EOF cancels startup and parent
        # death terminates this process even while the registration is pending.
        if os.read(fd, 1) != b"1":
            raise RuntimeError("Model startup was not acknowledged by its supervisor")
        if os.getppid() != expected_parent:
            raise RuntimeError("Model supervisor exited before startup acknowledgement")
    finally:
        os.close(fd)

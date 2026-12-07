"""Keep local integration workloads outside the desktop's memory cgroup."""

import ctypes
import os
from pathlib import Path
import shutil
import signal
import sys


GIB = 1024**3
# Shared across all of this user's MXF launchers. An active scope also
# prevents two independent campaigns from taking the same free host memory.
UNIT = "mxf-benchmark-work"
BUDGETS = {"scene": 5 * GIB, "assets": 3 * GIB, "large_assets": 8 * GIB, "episode": 24 * GIB}


def group_paths():
    membership = next((line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                       if line.startswith("0::")), None)
    if membership is None:
        raise RuntimeError("The local benchmark requires a cgroup v2 memory limit")
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        head, _, tail = line.partition(" - ")
        if tail.split()[0] != "cgroup2":
            continue
        fields = head.split()
        root, mount = (Path(v.replace("\\040", " ")) for v in fields[3:5])
        path = Path(membership)
        if not path.is_relative_to(root):
            continue
        return mount / path.relative_to(root), mount
    raise RuntimeError("Cannot locate the effective benchmark memory cgroup")


def group_limits():
    directory, mount = group_paths()
    limits, swaps = [], []
    while True:
        for name, values in (("memory.max", limits), ("memory.swap.max", swaps)):
            file = directory / name
            if file.exists():
                raw = file.read_text().strip()
                if raw != "max":
                    values.append(int(raw))
        if directory == mount:
            break
        directory = directory.parent
    return min(limits, default=None), min(swaps, default=None)


def in_desktop_application():
    directory, _ = group_paths()
    # Both transient scopes and application services can own a desktop.
    return any(part.startswith("app-") and part.endswith((".scope", ".service")) for part in directory.parts)


def caller_has_job_limit():
    directory, mount = group_paths()
    # A quota on the entire login session or the user's slice does not isolate
    # a direct CLI run from other applications. An explicitly limited external
    # job, including a batch container, retains its own memory contract.
    while True:
        name = directory.name
        if name.endswith(".slice") or name.startswith(("user@", "session-")):
            break
        ceiling = directory / "memory.max"
        if ceiling.is_file() and ceiling.read_text().strip() != "max":
            return True
        if directory == mount:
            break
        directory = directory.parent
    return False


def bind_to_parent(expected):
    # prctl must be followed by a parent check to cover death before the call.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot bind benchmark process lifetime to its parent")
    if os.getppid() != expected:
        raise RuntimeError("The benchmark launcher is no longer supervising this process")


def memory_after_worker():
    directory, _ = group_paths()
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    result = {"coordinator_rss_kib": int(status["VmRSS"].split()[0])}
    stat = directory / "memory.stat"
    if stat.is_file():
        info = dict(line.split() for line in stat.read_text().splitlines())
        result["scope_anon_bytes"] = int(info["anon"])
    for filename, key in (("memory.swap.current", "scope_swap_bytes"), ("memory.swap.peak", "scope_swap_peak_bytes"),
                          ("memory.current", "scope_current_bytes"), ("memory.peak", "scope_peak_bytes")):
        if (directory / filename).is_file():
            result[key] = int((directory / filename).read_text())
    events = directory / "memory.events"
    if events.is_file():
        result["scope_memory_events"] = {name: int(count) for name, count in
                                         (line.split() for line in events.read_text().splitlines())}
    return result


def ensure_budget(profile):
    hard = BUDGETS[profile]
    if os.environ.get("MXF_SCOPE_OWNER_PID") == str(os.getpid()):
        bind_to_parent(int(os.environ["MXF_SCOPE_PARENT_PID"]))
    limit, swap = group_limits()
    if limit is not None and limit <= hard and swap == 0 and not in_desktop_application() and caller_has_job_limit():
        return limit
    if os.environ.get("MXF_BOUNDED_LAUNCH") == profile:
        raise RuntimeError("The workload did not enter its requested memory and swap limits")
    meminfo = {k: int(v.split()[0]) * 1024 for k, v in
               (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
               if k in ("MemAvailable", "MemTotal")}
    reserve = max(4 * GIB, meminfo["MemTotal"] // 4)
    hard = min(hard, meminfo["MemAvailable"] - reserve)
    if limit is not None:
        hard = min(hard, limit)
    if hard < min(BUDGETS[profile], 2 * GIB):
        raise RuntimeError(f"Insufficient free host RAM for {profile} with the desktop reserve")
    binary = shutil.which("systemd-run")
    if binary is None:
        raise RuntimeError("Run the local benchmark inside a memory-limited cgroup v2 or with systemd-run")
    environment = {**os.environ, "MXF_BOUNDED_LAUNCH": profile}
    if in_desktop_application():
        parent = os.getppid()
        bind_to_parent(parent)
        environment.update(MXF_SCOPE_OWNER_PID=str(os.getpid()), MXF_SCOPE_PARENT_PID=str(parent))
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(binary, [
        binary, "--user", "--scope", "--quiet", "--collect", f"--unit={UNIT}",
        "-p", f"MemoryMax={hard}", "-p", f"MemoryHigh={hard * 9 // 10}", "-p", "MemorySwapMax=0",
        "--", sys.executable, *sys.orig_argv[1:],
    ], environment)

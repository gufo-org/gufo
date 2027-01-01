"""Best-effort background CPU accounting for a local benchmark server."""

from __future__ import annotations

import functools
import os
import sys
import time
from pathlib import Path


def _linux_seconds(pid: int) -> tuple[float, float]:
    ticks = os.sysconf("SC_CLK_TCK")
    with Path("/proc/stat").open("rb") as f:
        fields = f.readline().split()
    # User, nice, system, IRQ, soft IRQ. Guest time is already in user/nice.
    busy = sum(int(fields[i]) for i in (1, 2, 3, 6, 7))
    # comm can contain spaces and closing parentheses. Field 3 starts after it.
    process = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
    return busy / ticks, (int(process[11]) + int(process[12])) / ticks


@functools.cache
def _kernel32():
    import ctypes
    from ctypes import wintypes as w

    kernel = ctypes.WinDLL("kernel32")
    # GetSystemTimes only covers the calling thread's processor group.
    if kernel.GetActiveProcessorGroupCount() != 1:
        return None
    ptr = ctypes.POINTER(w.FILETIME)
    kernel.GetSystemTimes.argtypes = [ptr] * 3
    kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    kernel.OpenProcess.restype = w.HANDLE
    kernel.GetProcessTimes.argtypes = [w.HANDLE] + [ptr] * 4
    kernel.CloseHandle.argtypes = [w.HANDLE]
    return kernel


def _windows_seconds(pid: int) -> tuple[float, float] | None:
    from ctypes import wintypes as w

    kernel = _kernel32()
    if kernel is None:
        return None
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        system = [w.FILETIME() for _ in range(3)]
        process = [w.FILETIME() for _ in range(4)]
        if not kernel.GetSystemTimes(*system) or not kernel.GetProcessTimes(handle, *process):
            return None
        idle, privileged, user, kernel_time, user_time = [
            (t.dwHighDateTime << 32) + t.dwLowDateTime for t in system + process[2:]]
        # Windows includes idle time in the system kernel counter.
        return (privileged + user - idle) / 1e7, (kernel_time + user_time) / 1e7
    finally:
        kernel.CloseHandle(handle)


Sample = tuple[float, float, float]


def sample(pid: int | None) -> Sample | None:
    if pid is None:
        return None
    try:
        if sys.platform == "win32":
            times = _windows_seconds(pid)
        elif sys.platform == "linux":
            times = _linux_seconds(pid)
        else:
            return None
        return (time.perf_counter(), *times) if times else None
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def other_cpus(before: Sample | None, after: Sample | None) -> float | None:
    """Average logical CPUs busy outside the server, including the client."""
    if before is None or after is None:
        return None
    elapsed, busy, server = (b - a for a, b in zip(before, after))
    if elapsed <= 0 or busy < 0 or server < 0:
        return None
    return max(0.0, busy - server) / elapsed

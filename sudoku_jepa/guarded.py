"""Serialize MLX jobs and stop the worker on elevated macOS memory pressure."""

import ctypes
import fcntl
import multiprocessing as mp
import os
import signal
import sys
import threading
from pathlib import Path

import psutil

MIB = 1024**2
MLX_LIMIT = 1536 * MIB
RSS_LIMIT = 2560 * MIB
CACHE_LIMIT = 64 * MIB
MIN_AVAILABLE = 8192 * MIB
LOCKS = Path.home() / ".cache" / "sudoku-jepa"


def _check(rss, mlx):
    if sys.platform == "darwin":
        level = ctypes.c_int()
        size = ctypes.c_size_t(ctypes.sizeof(level))
        if (
            ctypes.CDLL(None).sysctlbyname(
                b"kern.memorystatus_vm_pressure_level",
                ctypes.byref(level),
                ctypes.byref(size),
                None,
                0,
            )
            or level.value != 1
        ):
            raise MemoryError("Memory pressure is elevated or unavailable")
    if psutil.virtual_memory().available < MIN_AVAILABLE:
        raise MemoryError("Less than 8 GiB available")
    if rss > RSS_LIMIT or mlx > MLX_LIMIT:
        raise MemoryError("MLX job exceeded its memory budget")


def _lock(file):
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("A Sudoku-JEPA job is already running") from exc


def _worker(fn, peak):
    # Retain a separate lock if the supervisor exits unexpectedly.
    with (LOCKS / "worker.lock").open("a") as lock:
        _lock(lock)
        import mlx.core as mx

        mx.set_memory_limit(MLX_LIMIT)
        mx.set_cache_limit(CACHE_LIMIT)
        done = threading.Event()
        parent = mp.parent_process()

        def watch():
            while not done.wait(0.1):
                if parent is None or not parent.is_alive():
                    os._exit(1)
                peak.value = mx.get_peak_memory()

        thread = threading.Thread(target=watch, daemon=True)
        thread.start()
        try:
            fn()
        finally:
            done.set()
            thread.join()
            peak.value = mx.get_peak_memory()


def _terminate(signum, frame):
    raise SystemExit(128 + signum)


def guarded(fn):
    """Run a top-level callable in a monitored child, from a script's main block."""
    LOCKS.mkdir(exist_ok=True, parents=True)
    with (LOCKS / "supervisor.lock").open("a") as lock:
        _lock(lock)
        _check(0, 0)
        ctx = mp.get_context("spawn")
        peak = ctx.Value("Q", 0, lock=False)
        proc = ctx.Process(target=_worker, args=(fn, peak))
        proc.start()
        prior = signal.signal(signal.SIGTERM, _terminate)
        try:
            child = psutil.Process(proc.pid)
            while proc.is_alive():
                try:
                    _check(child.memory_info().rss, peak.value)
                except psutil.NoSuchProcess:
                    break
                proc.join(0.15)
            proc.join()
            _check(0, peak.value)
            if proc.exitcode:
                raise SystemExit(proc.exitcode)
        finally:
            signal.signal(signal.SIGTERM, prior)
            if proc.is_alive():
                proc.kill()
                proc.join()

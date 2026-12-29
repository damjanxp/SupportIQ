"""Warm latency of single requests, measured from raw text to scores."""

import ctypes
import os
import platform
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from supportiq.ml.bundle import load_bundle

WARM_UP = 20
TIMED = 200


def measure_latency(directory: Path, texts: Sequence[str]) -> dict[str, Any]:
    """Time one bundle. Use a fresh process per bundle for a correct peak memory."""
    clock = time.perf_counter()
    bundle = load_bundle(directory)
    load_seconds = time.perf_counter() - clock

    requests = [texts[i % len(texts)] for i in range(WARM_UP + TIMED)]
    times = []
    for text in requests:
        clock = time.perf_counter()
        bundle.predict([text])
        times.append((time.perf_counter() - clock) * 1000)
    timed = times[WARM_UP:]
    return {
        "device": getattr(bundle.encoder, "device", "cpu"),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "load_seconds": round(load_seconds, 2),
        "warm_up_requests": WARM_UP,
        "timed_requests": TIMED,
        "median_ms": round(float(np.median(timed)), 2),
        "p95_ms": round(float(np.percentile(timed, 95)), 2),
        "bundle_megabytes": round(
            sum(path.stat().st_size for path in directory.iterdir()) / 1e6, 1
        ),
        "peak_memory_megabytes": _peak_memory_megabytes(),
    }


def _peak_memory_megabytes() -> float | None:
    if sys.platform != "win32":
        import resource

        unit = 1e6 if sys.platform == "darwin" else 1e3
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit, 1)

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("others", ctypes.c_size_t * 7),
        ]

    counters = Counters(cb=ctypes.sizeof(Counters))
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    query = kernel.K32GetProcessMemoryInfo
    query.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    if not query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return round(counters.PeakWorkingSetSize / 1e6, 1)

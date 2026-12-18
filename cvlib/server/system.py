"""Machine status for the GUI: GPUs (nvidia-smi when present, else torch), CPU and disk."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from typing import Any

_cache: dict[str, Any] = {"t": 0.0, "gpus": []}


def gpu_status(max_age: float = 2.0) -> list[dict[str, Any]]:
    if time.time() - _cache["t"] < max_age:
        return _cache["gpus"]
    gpus: list[dict[str, Any]] = []
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,"
                                  "temperature.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5, check=True).stdout
            for line in out.strip().splitlines():
                idx, name, util, used, total, temp = (x.strip() for x in line.split(","))
                gpus.append({"index": int(idx), "name": name, "util": _num(util), "memory_used": _num(used),
                             "memory_total": _num(total), "temperature": _num(temp)})
        except (OSError, subprocess.SubprocessError, ValueError):
            gpus = []
    if not gpus:
        try:
            import torch

            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                gpus.append({"index": i, "name": p.name, "util": None, "memory_used": None,
                             "memory_total": round(p.total_memory / 2**20), "temperature": None})
        except Exception:  # pragma: no cover - CUDA probing must never break the API
            pass
    _cache.update(t=time.time(), gpus=gpus)
    return gpus


def _num(v: str) -> float | None:
    try:
        return float(v)
    except ValueError:
        return None


def system_info(home: str) -> dict[str, Any]:
    import torch

    import cvlib

    disk = shutil.disk_usage(home) if os.path.isdir(home) else None
    return {
        "version": cvlib.__version__, "python": platform.python_version(), "torch": torch.__version__,
        "platform": platform.platform(), "cpu_count": os.cpu_count(), "cvlib_home": home,
        "cuda": torch.version.cuda if torch.cuda.is_available() else None, "gpus": gpu_status(),
        "disk": {"total": disk.total, "free": disk.free} if disk else None,
    }

"""GPU state from ``nvidia-smi`` (torch when it is missing): load, memory and whose processes hold it."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

_lock = threading.Lock()
_cache: dict[str, Any] = {"t": 0.0, "gpus": []}
QUERY = "index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu"


def _smi(*args: str) -> list[list[str]]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    out = subprocess.run([smi, *args, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                         check=True).stdout
    return [[x.strip() for x in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def _num(v: str) -> float | None:
    try:
        return float(v)
    except ValueError:  # "[N/A]", "[Not Supported]"
        return None


def query_gpus() -> list[dict[str, Any]]:
    """One entry per GPU of ``nvidia-smi``, numbered like it, with ``processes`` (``pid``, ``memory`` in MiB)."""
    try:
        rows = _smi(f"--query-gpu={QUERY}")
    except (OSError, subprocess.SubprocessError):
        return []
    gpus: list[dict[str, Any]] = []
    for r in rows:
        if len(r) < 7 or not r[0].isdigit():
            continue
        # a comma inside the name would shift the numbers: they are read from the end
        util, used, total, temp = r[-4:]
        gpus.append({"index": int(r[0]), "uuid": r[1], "name": ", ".join(r[2:-4]), "util": _num(util),
                     "memory_used": _num(used), "memory_total": _num(total), "temperature": _num(temp),
                     "processes": []})
    if gpus:
        try:
            apps = _smi("--query-compute-apps=gpu_uuid,pid,used_memory")
        except (OSError, subprocess.SubprocessError):
            apps = []
        by_uuid = {g["uuid"]: g for g in gpus}
        for a in apps:
            if len(a) >= 3 and a[0] in by_uuid and a[1].isdigit():
                by_uuid[a[0]]["processes"].append({"pid": int(a[1]), "memory": _num(a[2])})
    return gpus


def may_have_gpu() -> bool:
    """Whether PyTorch may find a GPU ``nvidia-smi`` did not tell of (ROCm, Jetson, WSL, a container without the
    tool). Without any device of a driver there is none, and the seconds PyTorch takes to load can be saved."""
    if sys.platform == "linux":
        return any(glob.glob(f"/dev/{p}") for p in ("nvidia*", "nvhost*", "nvgpu*", "nvmap", "kfd", "dxg"))
    if sys.platform == "win32":
        import ctypes.util

        return ctypes.util.find_library("nvcuda") is not None
    return False  # macOS has no CUDA


def gpu_status(max_age: float = 2.0) -> list[dict[str, Any]]:
    """GPUs of this machine, at most ``max_age`` seconds old."""
    with _lock:
        if time.time() - _cache["t"] < max_age:
            return _cache["gpus"]
        gpus = query_gpus()
        if not gpus and may_have_gpu():
            try:
                import torch

                for i in range(torch.cuda.device_count()):
                    p = torch.cuda.get_device_properties(i)
                    gpus.append({"index": i, "name": p.name, "util": None, "memory_used": None,
                                 "memory_total": round(p.total_memory / 2**20), "temperature": None,
                                 "processes": []})
            except Exception:  # pragma: no cover - CUDA probing must never break its caller
                pass
        _cache.update(t=time.time(), gpus=gpus)
        return gpus


def process_info(pid: int) -> dict[str, Any] | None:
    """Owner and command of a process (``None`` when it cannot be seen, e.g. from inside a container)."""
    try:
        import psutil

        p = psutil.Process(pid)
        with p.oneshot():
            return {"user": p.username(), "mine": _same_user(p), "command": p.cmdline()}
    except ImportError:
        pass
    except Exception:  # noqa: BLE001  (gone, or not ours to look at)
        return None
    proc = Path(f"/proc/{pid}")
    try:
        uid = proc.stat().st_uid
        command = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
    except OSError:
        return None
    try:
        import pwd

        user = pwd.getpwuid(uid).pw_name
    except (ImportError, KeyError):
        user = str(uid)
    return {"user": user, "mine": uid == os.getuid(), "command": [c for c in command if c]}


def _same_user(p: Any) -> bool:
    if hasattr(os, "getuid"):
        return p.uids().real == os.getuid()
    import psutil

    return p.username() == psutil.Process().username()


def is_server(info: dict[str, Any] | None) -> bool:
    """This user's ``cvlib serve``: the model it keeps for quick inference does not block the queue. A training started
    by hand, or by another queue, does."""
    if not info or not info["mine"]:
        return False
    head = info["command"][:8]
    at = next((i for i, c in enumerate(head) if Path(c).stem == "cvlib"), None)
    return at is not None and "serve" in head[at + 1:at + 2]


def taken_by_others(gpu: dict[str, Any], limit_mb: float) -> bool:
    """Whether other processes hold more than ``limit_mb`` of this GPU, on which no job of the queue runs.

    ``nvidia-smi`` lists no processes inside a container; then all the memory in use counts, unless this very process
    has a model on the GPU."""
    used = gpu.get("memory_used")
    if used is None or used <= limit_mb:
        return False
    known = [p for p in gpu.get("processes") or [] if p["memory"] is not None]
    if known:
        own = sum(p["memory"] for p in known if is_server(process_info(p["pid"])))
        return used - own > limit_mb
    return not _uses_gpu(gpu["index"])


def _uses_gpu(index: int) -> bool:
    import sys

    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return False
    return index < torch.cuda.device_count() and torch.cuda.memory_reserved(index) > 0

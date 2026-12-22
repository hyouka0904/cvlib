"""Provenance records: everything needed to trace a result back to its code,
configuration and hardware (git commit, recipe hash, GPU, driver, CUDA,
PyTorch, seed)."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=10, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_info(root: Path = REPO_ROOT) -> dict[str, Any]:
    if shutil.which("git") is None or not (root / ".git").exists():
        return {"commit": None, "dirty": None, "branch": None}
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], root)
    return {
        "commit": _run(["git", "rev-parse", "HEAD"], root),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], root),
        "dirty": bool(status) if status is not None else None,
    }


def gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {"cuda_available": torch.cuda.is_available(), "devices": []}
    if torch.cuda.is_available():
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info["devices"].append({"name": p.name, "memory_gb": round(p.total_memory / 2**30, 1),
                                    "capability": f"{p.major}.{p.minor}"})
        if shutil.which("nvidia-smi"):
            drv = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
            info["driver"] = drv.splitlines()[0] if drv else None
    return info


def environment_info() -> dict[str, Any]:
    import cvlib

    return {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cvlib": getattr(cvlib, "__version__", None),
        "git": git_info(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "gpu": gpu_info(),
    }


def recipe_hash(recipe: dict[str, Any]) -> str:
    """SHA256 of the resolved recipe (keys sorted), stable across formatting changes of the file."""
    blob = json.dumps(recipe, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def file_hash(path: str | Path) -> str:
    from cvlib.weights.download import sha256sum

    return sha256sum(Path(path))


def provenance(recipe: dict[str, Any] | None = None, recipe_path: str | Path | None = None,
               seed: int | None = None) -> dict[str, Any]:
    rec: dict[str, Any] = {"env": environment_info()}
    if recipe is not None:
        rec["recipe_sha256"] = recipe_hash(recipe)
    if recipe_path is not None:
        rec["recipe_path"] = str(recipe_path)
        rec["recipe_file_sha256"] = file_hash(recipe_path)
    if seed is not None:
        rec["seed"] = seed
    return rec

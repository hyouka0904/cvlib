"""Machine status for the GUI: GPUs, CPU and disk."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import platform
import runpy
import shutil
from pathlib import Path
from typing import Any

from cvlib.scheduler.gpu import gpu_status

__all__ = ["gpu_status", "system_info"]


def _torch_build() -> dict[str, Any]:
    """Version of the installed PyTorch and of its CUDA, read from its files: loading it takes seconds, and this is
    asked for before the server has loaded anything."""
    spec = importlib.util.find_spec("torch")
    out: dict[str, Any] = {"__version__": None, "cuda": None}
    if spec is not None and spec.origin:
        with contextlib.suppress(OSError):
            out.update({k: v for k, v in runpy.run_path(str(Path(spec.origin).with_name("version.py"))).items()
                        if k in out})
    return out


def system_info(home: str) -> dict[str, Any]:
    import cvlib

    torch, gpus = _torch_build(), gpu_status()
    disk = shutil.disk_usage(home) if os.path.isdir(home) else None
    return {
        "version": cvlib.__version__, "python": platform.python_version(), "torch": torch["__version__"],
        "platform": platform.platform(), "cpu_count": os.cpu_count(), "cvlib_home": home,
        "cuda": torch["cuda"] if gpus else None, "gpus": gpus,
        "disk": {"total": disk.total, "free": disk.free} if disk else None,
    }

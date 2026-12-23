"""Machine status for the GUI: GPUs, CPU and disk."""

from __future__ import annotations

import os
import platform
import shutil
from typing import Any

from cvlib.scheduler.gpu import gpu_status

__all__ = ["gpu_status", "system_info"]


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

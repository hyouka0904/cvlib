"""Files that one thread or process replaces while another reads them.

POSIX lets a file be replaced while it is open. Windows does not: ``os.replace`` and ``unlink`` fail with
``PermissionError`` while somebody has the file open, and opening it fails the same way at the moment it is replaced.
Both pass after a short wait, so these functions try again before they give up.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")


def retry_busy(fn: Callable[[], T], timeout: float = 2.0) -> T:
    """``fn()``, tried again on ``PermissionError`` for up to ``timeout`` seconds; the last error is raised."""
    end, wait = time.monotonic() + timeout, 0.01
    while True:
        try:
            return fn()
        except PermissionError:
            if time.monotonic() + wait > end:
                raise
        time.sleep(wait)
        wait = min(wait * 2, 0.25)


def replace_file(tmp: str | Path, path: str | Path, timeout: float = 2.0) -> None:
    """``os.replace``, waiting for readers of ``path`` to finish."""
    retry_busy(lambda: os.replace(tmp, path), timeout)


def read_file(path: str | Path, timeout: float = 2.0) -> bytes:
    """The bytes of a file that may be replaced at this moment."""
    return retry_busy(Path(path).read_bytes, timeout)


def remove_file(path: str | Path, timeout: float = 2.0) -> None:
    """Delete a file if it is there, waiting for its readers to finish."""
    retry_busy(lambda: Path(path).unlink(missing_ok=True), timeout)

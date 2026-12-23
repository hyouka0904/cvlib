"""Cross-platform process helpers: a file lock that marks a live job, and process-tree termination."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import IO, Any

LOCK_NAME = ".job.lock"
EXIT_NAME = ".job_exit"


class FileLock:
    """Exclusive, non-blocking lock on a file; released when the holder exits (even if it crashes)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._f: IO[Any] | None = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        f = self.path.open("a+")
        try:
            if sys.platform == "win32":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return False
        self._f = f
        return True

    def release(self) -> None:
        if self._f is None:
            return
        try:
            if sys.platform == "win32":
                import msvcrt

                self._f.seek(0)
                msvcrt.locking(self._f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._f.fileno(), fcntl.LOCK_UN)
        finally:
            self._f.close()
            self._f = None


def is_locked(work_dir: Path) -> bool:
    """True while a worker holds the job lock in ``work_dir``."""
    lock = FileLock(Path(work_dir) / LOCK_NAME)
    if lock.acquire():
        lock.release()
        return False
    return True


def popen_kwargs() -> dict[str, Any]:
    """Start the worker in its own process group so the whole tree can be stopped."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def terminate_tree(pid: int, force: bool = False) -> None:
    """Stop a worker and everything it started (SIGTERM, or SIGKILL with ``force``)."""
    if pid <= 1:  # never a worker: 1 is the system itself, 0 the caller's own group
        return
    if sys.platform == "win32":
        if not force:  # taskkill without /F asks windows to close; a console program has none and goes on running
            try:
                os.kill(pid, signal.CTRL_BREAK_EVENT)  # to the worker's process group
                return
            except (OSError, SystemError):  # another console (a server without one), or already gone
                pass
        args = ["taskkill", "/T", "/PID", str(pid)] + (["/F"] if force else [])
        subprocess.run(args, capture_output=True, check=False)
        return
    try:
        os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass

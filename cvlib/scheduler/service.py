"""One scheduler per database, and the background service that runs it.

Whoever runs the queue (``cvlib daemon``, ``cvlib serve`` or ``cvlib queue run``) holds a lock next to the database, so
a second scheduler never hands out the same GPUs. The lock goes with the process, also when it crashes. A small JSON
file beside it says who holds it and with which settings.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from cvlib.scheduler.proc import FileLock
from cvlib.weights.download import cvlib_home


def _base(db: str | Path | None) -> Path:
    if db is None:
        return cvlib_home() / "cvlib.db"
    text = str(db)
    if text.startswith("sqlite:///") and len(text) > len("sqlite:///"):
        return Path(text[len("sqlite:///"):]).resolve()
    if "://" in text:  # another database server: the lock covers the schedulers of this machine
        return cvlib_home() / f"db-{hashlib.sha256(text.encode()).hexdigest()[:12]}"
    return Path(text).resolve()


def service_files(db: str | Path | None = None) -> dict[str, Path]:
    base = _base(db)
    return {k: base.with_name(f"{base.name}.scheduler.{k}") for k in ("lock", "json", "stop", "log")}


class SchedulerLock:
    """The right to run the queue of one database."""

    def __init__(self, db: str | Path | None, kind: str, settings: dict[str, Any] | None = None) -> None:
        self.files = service_files(db)
        self.kind, self.settings = kind, settings or {}
        self._lock = FileLock(self.files["lock"])
        self.held = False

    def acquire(self, wait: float = 0.0) -> bool:
        """``wait``: seconds to try again, for a caller that asks once (``status`` holds the lock for a moment)."""
        end = time.time() + wait
        while not self.held and not (got := self._lock.acquire()) and time.time() < end:
            time.sleep(0.05)
        if not self.held and got:
            self.held = True
            with contextlib.suppress(OSError):  # of a holder that crashed; Windows: somebody is reading it
                self.files["json"].unlink(missing_ok=True)
            self.files["stop"].unlink(missing_ok=True)
            tmp = self.files["json"].with_name(f"{self.files['json'].name}.{os.getpid()}")
            tmp.write_text(json.dumps({"kind": self.kind, "pid": os.getpid(), "host": socket.gethostname(),
                                       "started": time.time(), **self.settings}), encoding="utf-8")
            try:
                tmp.replace(self.files["json"])
            except OSError:  # Windows: somebody is reading it right now
                tmp.unlink(missing_ok=True)
        return self.held

    def release(self) -> None:
        if self.held:
            self.files["json"].unlink(missing_ok=True)
            self._lock.release()
            self.held = False


def status(db: str | Path | None = None) -> dict[str, Any] | None:
    """Who runs the queue (``kind``, ``pid``, ``host``, ``started``, ``gpus``, ...), or ``None`` when nobody does."""
    files = service_files(db)
    if not files["lock"].exists():
        return None
    probe = FileLock(files["lock"])
    if probe.acquire():
        probe.release()
        return None
    try:
        info = json.loads(files["json"].read_text(encoding="utf-8"))
        known = isinstance(info, dict) and not (info.get("host") == socket.gethostname() and _is_gone(info.get("pid")))
        return info if known else {"kind": "unknown"}
    except (OSError, ValueError):  # just starting, or just stopping
        return {"kind": "unknown"}


def _is_gone(pid: Any) -> bool:
    """The file can still be that of a holder that crashed, while the next one is about to write its own."""
    try:
        import psutil
    except ImportError:  # comes with the terminal interface
        return False
    return isinstance(pid, int) and not psutil.pid_exists(pid)


KIND_NAMES = {"daemon": "the background service (cvlib daemon)", "serve": "cvlib serve", "queue": "cvlib queue run"}


def describe(info: dict[str, Any]) -> str:
    who = KIND_NAMES.get(info.get("kind", ""), "another scheduler")
    return f"{who}, pid {info['pid']} on {info['host']}" if info.get("pid") and info.get("host") else who


def start(db: str | Path | None = None, args: list[str] | None = None, timeout: float = 60.0) -> dict[str, Any]:
    """Start the background service and wait until it runs the queue. Returns its status; when a scheduler runs
    already, that one's. ``RuntimeError`` with the end of its log when it does not come up."""
    if info := status(db):
        return info
    files = service_files(db)
    files["log"].parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "cvlib", "daemon", *(["--db", str(db)] if db else []), "run", *(args or [])]
    if sys.platform == "win32":  # a hidden console of its own, which its jobs share
        detach: dict[str, Any] = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    else:
        detach = {"start_new_session": True}
    with files["log"].open("ab") as log:
        os.chmod(files["log"], 0o600)
        begin = log.tell()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **detach)
    end = time.time() + timeout
    while time.time() < end:
        info = status(db)
        if info and info.get("pid"):
            return info
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    with files["log"].open("rb") as f:
        f.seek(begin)
        tail = f.read().decode(errors="replace").strip().splitlines()[-5:]
    raise RuntimeError("the background service did not start" + (": " + "\n".join(tail) if tail else ""))


def stop(db: str | Path | None = None, timeout: float = 30.0) -> bool:
    """Ask the background service to end; its jobs keep running and the next scheduler takes them over. ``False`` when
    none runs. ``RuntimeError`` when the queue is run by something else, or the service does not answer."""
    info = status(db)
    if info is None:
        return False
    if info.get("kind") not in ("daemon", "unknown"):
        raise RuntimeError(f"the queue is run by {describe(info)}; stop that program instead")
    files = service_files(db)
    files["stop"].touch()
    end = time.time() + timeout
    while time.time() < end:
        if status(db) is None:
            return True
        time.sleep(0.1)
    files["stop"].unlink(missing_ok=True)
    raise RuntimeError(f"{describe(info)} did not stop within {timeout:.0f} s")


def stop_requested(db: str | Path | None = None) -> bool:
    return service_files(db)["stop"].exists()


def logout_kills() -> bool:
    """Whether this host ends all of a user's processes at logout (systemd's ``KillUserProcesses``)."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        out = subprocess.run(["busctl", "get-property", "org.freedesktop.login1", "/org/freedesktop/login1",
                              "org.freedesktop.login1.Manager", "KillUserProcesses"], capture_output=True, text=True,
                             timeout=3, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return out.strip() == "b true"


LOGOUT_HINT = ("this host ends all your processes when you log out (KillUserProcesses). To keep the queue running, run "
               "`loginctl enable-linger` once and start the service with `systemd-run --user --scope cvlib daemon run`")

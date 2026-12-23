"""The server behind the window: ``cvlib serve --for-app`` on this computer, or on another one through ``ssh``.

One ``ssh`` process does everything: it signs in with the user's own keys and settings, forwards one local port to the
server, and starts the server. The server listens only on the other machine itself, tells its key through the same
connection, and ends with it; running jobs belong to the background service there and go on.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import os
import random
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cvlib.app import askpass, hosts
from cvlib.app.hosts import AppError
from cvlib.home import cvlib_home

NEAR = 10  # ports to try from the usual one of a machine
PORT_IN_USE = 98  # exit code of ``cvlib serve --for-app``
NOT_FOUND = 127
NO_INSTALL = "cvlib-not-found"
Prompt = Callable[[str, str], "str | None"]

# run by `sh` on the other machine; without a single quote, so every login shell passes it on as it is
FIND = ('c="$(command -v cvlib)"; for f in "$HOME/.local/bin/cvlib" "$HOME/cvlib/.venv/bin/cvlib"; do '
        '[ -z "$c" ] && [ -x "$f" ] && c="$f"; done; '
        f'[ -n "$c" ] || {{ echo {NO_INSTALL} >&2; exit {NOT_FOUND}; }}; exec "$c" ')


def ssh_program() -> str:
    found = os.environ.get("CVLIB_SSH") or shutil.which("ssh")
    if not found:
        raise AppError("the program `ssh` was not found (Windows: Settings > Optional features > OpenSSH Client)")
    return found


def remote_command(port: int, command: str = "") -> str:
    """The command line for the other machine. ``command`` is how the user starts cvlib there, by default looked for."""
    serve = f"serve --for-app --port {port}"
    script = f"exec {command.strip()} {serve}" if command.strip() else FIND + serve
    if any(c in script for c in "\n\r\0"):
        raise AppError("the command must be one line")
    return "exec sh -lc " + shlex.quote(script)


def ssh_args(host: str, local_port: int, remote_port: int, command: str = "") -> list[str]:
    name, port = hosts.parse_host(host)
    return [ssh_program(), "-T", *(["-p", str(port)] if port else []), "-o", "ExitOnForwardFailure=yes",
            "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
            "-L", f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}", "--", name, remote_command(remote_port, command)]


def free_port(wanted: int | None = None) -> int:
    """A free local port, ``wanted`` or one shortly after it if possible: a page keeps its settings per address, and
    a second window for the same machine should get the same one each time, too."""
    for port in (*(range(wanted, wanted + NEAR) if wanted else ()), 0):
        with socket.socket() as s:
            if sys.platform != "win32":  # else a port that was used a minute ago counts as taken
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except (OSError, OverflowError):
                continue
    raise AppError("this computer has no free port")


class _Prompts:
    """Listens for the questions of ``ssh`` (:mod:`cvlib.app.askpass`)."""

    def __init__(self, ask: Prompt) -> None:
        self.ask, self.secret = ask, secrets.token_urlsafe(24)
        self._sock = socket.create_server(("127.0.0.1", 0))
        threading.Thread(target=self._run, daemon=True, name="askpass").start()

    def env(self) -> dict[str, str]:
        port = self._sock.getsockname()[1]
        return {askpass.ENV: f"{port}:{self.secret}", "SSH_ASKPASS": _askpass_program(),
                "SSH_ASKPASS_REQUIRE": "force", "DISPLAY": os.environ.get("DISPLAY") or "none"}

    def _run(self) -> None:
        while True:
            try:
                con, _ = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._answer, args=(con,), daemon=True, name="askpass-answer").start()

    def _answer(self, con: socket.socket) -> None:
        with contextlib.suppress(OSError, ValueError, TypeError, AttributeError), con:
            con.settimeout(10)
            with con.makefile("rw", encoding="utf-8", newline="\n") as f:
                q = json.loads(f.readline(20_000))
                if not hmac.compare_digest(str(q.get("secret")).encode(), self.secret.encode()):
                    return
                f.write(json.dumps({"answer": self.ask(str(q.get("text")), str(q.get("kind")))}) + "\n")
                f.flush()

    def close(self) -> None:
        with contextlib.suppress(OSError):  # Linux: closing alone does not end a waiting accept()
            self._sock.shutdown(socket.SHUT_RDWR)
        self._sock.close()


def _askpass_program() -> str:
    if sys.platform == "win32":
        for folder in (Path(sys.executable).parent, Path(sys.executable).parent / "Scripts"):
            if (folder / "cvlib-askpass.exe").is_file():
                return str(folder / "cvlib-askpass.exe")
        raise AppError("cvlib-askpass.exe is missing: install cvlib again")
    path = cvlib_home() / "app" / "askpass.sh"
    text = f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -m cvlib.app.askpass "$@"\n'
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    path.chmod(0o700)
    return str(path)


class Connection:
    """One server. ``open`` returns when it answers; afterwards ``url`` is the page to show."""

    def __init__(self, host: str = hosts.LOCAL, command: str = "", ask: Prompt | None = None,
                 db: str | None = None) -> None:
        if host != hosts.LOCAL:
            hosts.parse_host(host)
        self.host, self.command, self.db = host, command, db
        self.ask: Prompt = ask or (lambda text, kind: None)
        self.port, self.token, self.info = 0, "", {}  # type: ignore[var-annotated]
        self._proc: subprocess.Popen[str] | None = None
        self._errors: deque[str] = deque(maxlen=30)
        self._cancelled = False

    @property
    def local(self) -> bool:
        return self.host == hosts.LOCAL

    @property
    def name(self) -> str:
        return "" if self.local else self.host

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def url(self) -> str:
        return f"{self.base}/?token={self.token}"

    def open(self, timeout: float = 90.0) -> None:
        """Start the server, or start it again at the same address after it was lost. ``AppError`` says why not."""
        self.close()
        self._cancelled = False
        for attempt in range(4):
            known = self.port or hosts.entry(self.host).get("port")
            port = free_port(known if isinstance(known, int) else None)
            try:
                self._open_once(port, timeout)
            except _PortInUse:
                if attempt == 3:
                    raise AppError("no free port was found on the other machine") from None
                continue
            usual = hosts.entry(self.host).get("port")
            usual = usual if isinstance(usual, int) and usual <= self.port < usual + NEAR else self.port
            hosts.remember(self.host, port=usual, **({} if self.local else {"command": self.command}))
            return

    def _open_once(self, port: int, timeout: float) -> None:
        prompts = None
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        if self.local:
            remote_port = port
            cmd = [sys.executable, "-m", "cvlib", "serve", "--for-app", "--port", str(port),
                   *(["--db", self.db] if self.db else [])]
        else:
            remote_port = random.SystemRandom().randrange(20_000, 60_000)
            cmd = ssh_args(self.host, port, remote_port, self.command)
            prompts = _Prompts(self._ask)
            env.update(prompts.env())
        kw: dict[str, Any] = {"start_new_session": True}  # no terminal of its own: ssh asks through the window
        if sys.platform == "win32":
            kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
        self._errors.clear()
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, encoding="utf-8", errors="replace", env=env, **kw)
        except OSError as e:
            if prompts:
                prompts.close()
            raise AppError(f"{cmd[0]} could not be started: {e}") from None
        self._proc = proc
        ready: list[dict[str, Any]] = []
        event = threading.Event()

        def read_out() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:  # login scripts may print too
                if line.startswith('{"cvlib_app"'):
                    with contextlib.suppress(ValueError):
                        ready.append(json.loads(line))
                        event.set()
            event.set()

        def read_err() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                self._errors.append(line.rstrip())

        errors = threading.Thread(target=read_err, daemon=True, name="app-errors")
        errors.start()
        threading.Thread(target=read_out, daemon=True, name="app-output").start()
        try:
            self._asked = 0.0  # seconds spent on questions: the user may take their time
            start = time.monotonic()
            while not event.wait(0.1):
                if time.monotonic() - start - self._asked > timeout and not self._asking:
                    raise AppError(self._problem(f"no answer within {timeout:.0f} s"))
            if self._cancelled:
                raise AppError("cancelled")
            if not ready:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(10)
                errors.join(2)
                raise AppError(self._problem(f"ended with code {proc.poll()}"))
            self.info = ready[0]
            if self.info.get("error") == "port":
                raise _PortInUse
            if self.info.get("error"):
                raise AppError(str(self.info["error"]))
            self.port, self.token = port, str(self.info["token"])
            if int(self.info["port"]) != remote_port:
                raise AppError("the server chose another port")
        except BaseException:
            self.close()
            raise
        finally:
            if prompts:
                prompts.close()

    _asking = False
    _asked = 0.0

    def _ask(self, text: str, kind: str) -> str | None:
        start = time.monotonic()
        self._asking = True
        try:
            answer = self.ask(text, kind)
        finally:
            self._asking = False
            self._asked += time.monotonic() - start
        if answer is None and kind != "none":
            self._cancelled = True
            self._stop()
        return answer

    def _problem(self, fallback: str) -> str:
        lines = [e for e in self._errors if e.strip()]
        text = "\n".join(lines)
        where = self.name or "this computer"
        if NO_INSTALL in text or (self._proc is not None and self._proc.poll() == NOT_FOUND):
            return (f"cvlib was not found on {where}. Install it there, or give the command that starts it, for "
                    "example ~/cvlib/.venv/bin/cvlib")
        if "unrecognized arguments: --for-app" in text:
            return f"cvlib on {where} is too old for the app: update it there"
        useful = [e for e in lines if not e.startswith(("Warning: Permanently added", "**"))]
        return "\n".join(useful[-4:]) or f"cvlib on {where} did not start: {fallback}"

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def cancel(self) -> None:
        """Give up an ``open`` that is under way (from another thread)."""
        self._cancelled = True
        self._stop()

    def _stop(self) -> None:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()

    def close(self) -> None:
        """End the server; the jobs it queued go on. It ends by itself when its input is closed."""
        proc, self._proc = self._proc, None
        if proc is None:
            return
        with contextlib.suppress(OSError):
            assert proc.stdin is not None
            proc.stdin.close()
        try:
            proc.wait(6)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class _PortInUse(Exception):
    pass

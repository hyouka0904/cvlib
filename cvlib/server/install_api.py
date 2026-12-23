"""The installation in the GUI: version, update, added packages (:mod:`cvlib.selfinstall`)."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from cvlib import __version__, selfinstall
from cvlib.custom.sources import enabled


class InstallIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["update", "add", "remove"]
    package: str = Field(default="", max_length=200)


class Runner:
    """Runs one ``cvlib self`` command at a time and keeps the end of what it wrote."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.busy: str | None = None
        self.result: dict[str, Any] | None = None

    def start(self, action: str, args: list[str]) -> bool:
        with self.lock:
            if self.busy:
                return False
            self.busy, self.result = action, None
        threading.Thread(target=self._run, args=(action, args), name="cvlib-install", daemon=True).start()
        return True

    def _run(self, action: str, args: list[str]) -> None:
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        try:
            r = subprocess.run([sys.executable, "-m", "cvlib", "self", *args], stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **flags)
            result = {"action": action, "ok": r.returncode == 0,
                      "text": r.stdout.decode(errors="replace").strip()[-2000:]}
        except OSError as e:
            result = {"action": action, "ok": False, "text": str(e)}
        with self.lock:
            self.busy, self.result = None, result


def install_router() -> APIRouter:
    r, runner = APIRouter(prefix="/install"), Runner()

    @r.get("")
    def info() -> dict[str, Any]:
        """``managed``: set up by the installer, so it can be changed here. ``installed``: the version on the disk,
        which is newer than ``version`` until the program is started again."""
        root = selfinstall.current_root()
        state = selfinstall.read_state(root) if root else None
        return {"managed": state is not None, "version": __version__,
                "installed": state.version if state else __version__,
                "packages": state.packages if state else [], "busy": runner.busy, "result": runner.result}

    @r.get("/latest")
    def latest() -> dict[str, Any]:
        """Asks GitHub; only when the user presses the button."""
        try:
            return {"version": selfinstall.release()["version"]}
        except selfinstall.InstallError as e:
            raise HTTPException(502, str(e)) from None

    @r.post("", status_code=202)
    def change(body: InstallIn) -> dict[str, Any]:
        if selfinstall.current_root() is None:
            raise HTTPException(409, "this cvlib was not set up by the installer; use git, uv or pip to change it")
        args = [body.action]
        if body.action != "update":
            if not enabled():  # a package is code that runs here, like one's own modules
                raise HTTPException(403, "adding packages is switched off on this server, because other machines can "
                                         "reach it")
            try:
                name = selfinstall.requirement(body.package)
            except selfinstall.InstallError as e:
                raise HTTPException(422, str(e)) from None
            args.append(name)
        if not runner.start(body.action, args):
            raise HTTPException(409, "another change is still going on")
        return info()

    return r

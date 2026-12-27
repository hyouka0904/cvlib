"""What the app remembers in ``$CVLIB_HOME/app.json``: the machines, the local ports and the language.
Never a password or key."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from cvlib.home import cvlib_home

KEEP = 20
LANGS = ("en", "zh-TW")
LOCAL = ""  # the name of this computer
HOST_RE = re.compile(r"[^\s\-'\"\\/@:][^\s'\"\\/@:]*")


class AppError(ValueError):
    """Something the user can put right; the text is shown."""


def parse_host(text: str) -> tuple[str, int | None]:
    """``[user@]host[:port]`` as ``(what ssh is given, port)``. A name of ``~/.ssh/config`` is a host too."""
    host, port = text.strip(), None
    if m := re.fullmatch(r"([^:]+):(\d{1,5})", host):
        host, port = m[1], int(m[2])
        if not 0 < port < 65536:
            raise AppError(f"{port} is not a port")
    parts = host.split("@")
    if len(parts) > 2 or not all(HOST_RE.fullmatch(p) for p in parts):
        raise AppError(f"'{text.strip()}' is not a machine: write user@host, user@host:port or a name from "
                       "~/.ssh/config")
    return host, port


def _read() -> dict[str, Any]:
    try:
        data = json.loads((cvlib_home() / "app.json").read_text(encoding="utf-8"))
        hosts = [h for h in data["hosts"] if isinstance(h, dict) and isinstance(h.get("name"), str)]
        return {"hosts": hosts, "language": data.get("language")}
    except (OSError, ValueError, KeyError, TypeError):
        return {"hosts": []}


def _write(data: dict[str, Any]) -> None:
    path = cvlib_home() / "app.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".app.json.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def recent() -> list[dict[str, Any]]:
    """The machines used before, the last one first: ``{"name", "command", "used"}``."""
    hosts = [{"name": h["name"], "command": str(h.get("command") or ""), "used": float(h.get("used") or 0)}
             for h in _read()["hosts"] if h["name"] != LOCAL]
    return sorted(hosts, key=lambda h: -h["used"])


def language() -> str:
    """The language chosen on the start page; empty: that of the system."""
    lang = _read().get("language")
    return lang if lang in LANGS else ""


def set_language(lang: str) -> None:
    if lang in LANGS:
        _write({**_read(), "language": lang})


def entry(name: str) -> dict[str, Any]:
    return next((h for h in _read()["hosts"] if h["name"] == name), {})


def remember(name: str, **values: Any) -> None:
    data = _read()
    old = next((h for h in data["hosts"] if h["name"] == name), {"name": name})
    rest = [h for h in data["hosts"] if h["name"] != name]
    data["hosts"] = [{**old, **values, "used": time.time()}, *rest][:KEEP]
    _write(data)


def forget(name: str) -> None:
    data = _read()
    data["hosts"] = [h for h in data["hosts"] if h["name"] != name]
    _write(data)

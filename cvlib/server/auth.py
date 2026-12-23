"""The key of the server. Every request needs it: a user of the same machine can reach ``127.0.0.1`` too.

A browser opens the address that ``cvlib serve`` prints (``/?token=...``); the server keeps the key in a cookie and
drops it from the address. Programs send ``Authorization: Bearer <key>``.
"""

from __future__ import annotations

import hmac
import html
import os
import secrets
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode

from starlette.requests import HTTPConnection
from starlette.responses import HTMLResponse, JSONResponse

from cvlib.weights.download import cvlib_home

PAGE = """<!doctype html><meta charset="utf-8"><title>cvlib</title>
<style>body{font:16px system-ui;max-width:34rem;margin:15vh auto;padding:0 1rem;background:#10121b;color:#cdd6f4}
input,button{font:inherit;padding:.5rem .7rem;border-radius:.5rem;border:1px solid #45475a;
background:#1e2030;color:inherit}
input{width:20rem;max-width:100%}code{color:#a6e3a1}</style>
<h1>cvlib</h1><p>Open the address that <code>cvlib serve</code> printed, or enter its key.<br>
請開啟 <code>cvlib serve</code> 印出的網址，或輸入其中的金鑰。</p>
<form method="get" action="/"><input name="token" type="password" autofocus aria-label="key">
<button>OK</button></form>"""


def token_file() -> Path:
    return cvlib_home() / "server_token"


def server_token() -> str:
    """The key of this user's server, made on first use. It stays the same, so open pages survive a restart."""
    path = token_file()
    try:
        text = path.read_text(encoding="ascii").strip()
        if len(text) >= 20:
            return text
    except (OSError, ValueError):
        pass
    token = secrets.token_urlsafe(24)
    path.unlink(missing_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as f:
        f.write(token + "\n")
    return token


class TokenAuth:
    """ASGI middleware: HTTP requests and WebSockets without the key are refused."""

    def __init__(self, app: Any, token: str) -> None:
        self.app, self.token = app, token.encode()

    def _is_key(self, value: str | None) -> bool:
        return bool(value) and hmac.compare_digest(value.encode("utf-8", "replace"), self.token)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        con = HTTPConnection(scope)
        try:
            cookie = f"cvlib_{con.url.port or 80}"  # a browser shares cookies between the ports of a host
        except ValueError:  # a broken Host header
            cookie = "cvlib"
        scheme, _, bearer = con.headers.get("authorization", "").partition(" ")
        ok = self._is_key(con.cookies.get(cookie)) or (scheme.lower() == "bearer" and self._is_key(bearer.strip()))
        page = scope["type"] == "http" and scope["method"] == "GET" and not scope["path"].startswith("/api")
        if page and self._is_key(con.query_params.get("token")):
            rest = urlencode([(k, v) for k, v in parse_qsl(scope["query_string"].decode("latin-1"),
                                                           keep_blank_values=True) if k != "token"])
            path = "/" + scope["path"].lstrip("/\\")  # never an address of another host ("//host")
            # a page that moves on by itself, not a redirect: after a click on another site a redirect would still count
            # as coming from there, and the browser would hold the cookie back
            target = html.escape(quote(path) + (f"?{rest}" if rest else ""))
            answer: Any = HTMLResponse(f'<!doctype html><meta http-equiv="refresh" content="0;url={target}">',
                                       headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})
            answer.set_cookie(cookie, self.token.decode(), max_age=60 * 60 * 24 * 365, httponly=True, samesite="strict")
            await answer(scope, receive, send)
        elif ok:
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await receive()
            await send({"type": "websocket.close", "code": 1008})
        elif page and "text/html" in con.headers.get("accept", ""):
            await HTMLResponse(PAGE, 401)(scope, receive, send)
        else:
            await JSONResponse({"detail": "the server's key is missing or wrong"}, 401)(scope, receive, send)

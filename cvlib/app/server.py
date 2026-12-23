"""``cvlib serve --for-app``: the server of one app window (:mod:`cvlib.app.connection`).

It listens on this machine only, tells port and key in one line on its output, and ends when its input is closed, which
also happens when an SSH connection breaks. Jobs are run by the background service, so they go on.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
from typing import Any

PROTOCOL = 1


def _tell(out: Any, **values: Any) -> None:
    out.write(json.dumps({"cvlib_app": PROTOCOL, **values}) + "\n")
    out.flush()


def _listen(port: int) -> socket.socket:
    s = socket.socket()
    # nobody else may take the port over: on Windows SO_REUSEADDR would let them, elsewhere it only skips the wait
    # after an earlier server
    s.setsockopt(socket.SOL_SOCKET, getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR), 1)
    try:
        s.bind(("127.0.0.1", port))
        s.listen(128)
    except OSError:
        s.close()
        raise
    return s


def serve_for_app(port: int, db: str | None = None) -> int:
    from cvlib.app.connection import PORT_IN_USE

    out, sys.stdout = sys.stdout, sys.stderr  # the app reads the output: nothing else belongs there
    try:
        sock = _listen(port)
    except OSError:
        _tell(out, error="port")
        return PORT_IN_USE
    try:
        import uvicorn

        from cvlib import __version__
        from cvlib.scheduler import service
        from cvlib.server import ServerConfig, create_app
        from cvlib.server.auth import server_token
    except ImportError as e:
        _tell(out, error=f"cvlib is installed without its server part: pip install \"cvlib[server]\" ({e})")
        return 1
    try:
        service.start(db)
    except (RuntimeError, OSError) as e:
        _tell(out, error=str(e))
        return 1
    token = server_token()
    app = create_app(ServerConfig(db=db, token=token, run_scheduler=False))

    class Server(uvicorn.Server):
        async def startup(self, sockets: list[socket.socket] | None = None) -> None:
            await super().startup(sockets)
            if self.started:
                _tell(out, port=sock.getsockname()[1], token=token, version=__version__, host=socket.gethostname(),
                      pid=os.getpid())

        def handle_exit(self, sig: int, frame: Any) -> None:
            app.state.streams.stop_all()
            super().handle_exit(sig, frame)

    server = Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=3))

    def until_closed() -> None:
        while sys.stdin.buffer.read(4096):
            pass
        app.state.streams.stop_all()
        server.should_exit = True

    threading.Thread(target=until_closed, daemon=True, name="app-input").start()
    server.run(sockets=[sock])
    return 0

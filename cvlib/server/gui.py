"""The built web GUI on ``/``. The only place where the server knows that there is one: everything else is the API,
which any interface can use (``cvlib serve --no-gui`` leaves this out)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

STATIC_DIR = Path(__file__).parent / "static"  # written by `npm run build` in web/


class SPA(StaticFiles):
    """The files of the GUI; an unknown path is a page of its router. The names in ``assets/`` change with their
    content, so a browser keeps those files; it asks for the page itself every time."""

    async def get_response(self, path: str, scope):
        # StaticFiles hands over an os.path-normalised path: "api\\x" on Windows
        top = path.replace("\\", "/").split("/", 1)[0]
        try:
            answer = await super().get_response(path, scope)
        except HTTPException as e:
            if e.status_code != 404 or top in ("api", "assets"):
                raise  # an unknown API path or a script of another version is a 404, not the GUI
            answer = FileResponse(Path(self.directory) / "index.html")
        answer.headers["Cache-Control"] = "public, max-age=31536000, immutable" if top == "assets" else "no-cache"
        return answer


def mount_gui(app: FastAPI, folder: Path | None = None) -> None:
    """Serve the GUI of ``folder``, or a hint how to build it. Call it last: it takes every path that is left."""
    folder = folder or STATIC_DIR
    if (folder / "index.html").is_file():
        app.mount("/", SPA(directory=folder, html=True), name="web")
        return

    @app.get("/", response_class=PlainTextResponse, include_in_schema=False)
    def no_gui() -> str:
        return ("cvlib server is running. The web GUI is not built into this installation; "
                "build it with `npm run build` in web/, or use the API at /docs.")

"""The folders of the server's machine, for choosing a file where the desktop's own window cannot (a browser, or an app
connected to another machine). Names only, never contents."""

from __future__ import annotations

import os
import string
import sys
from pathlib import Path
from typing import Any

from cvlib.home import cvlib_home

IMAGES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
VIDEOS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
KINDS: dict[str, tuple[str, ...] | None] = {
    "folder": IMAGES + VIDEOS,  # shown so that one sees what a folder holds
    "image": IMAGES, "video": VIDEOS, "media": IMAGES + VIDEOS, "python": (".py",),
    "weights": (".pt", ".pth", ".safetensors", ".onnx"),
    "onnx": (".onnx",), "results": (".json", ".csv", ".tsv", ".txt"),
    "data": (".json", ".jsonl", ".zip", ".txt", ".xml", ".yaml", ".yml"),
    "shape": (".ply", ".obj", ".glb", ".gltf"), "any": None,
}
MAX_ENTRIES = 2000


def places() -> list[dict[str, str]]:
    out = [("home", Path.home()), ("cvlib", cvlib_home())]
    if sys.platform == "win32":
        out += [(f"{c}:", Path(f"{c}:\\")) for c in string.ascii_uppercase if os.path.exists(f"{c}:\\")]
    else:
        out.append(("/", Path("/")))
    return [{"name": n, "path": str(p)} for n, p in out if p.is_dir()]


def list_folder(path: str = "", kind: str = "any") -> dict[str, Any]:
    """Folders and the files of a kind in ``path`` (default: the home folder; for a file: the folder it is in).
    ``ValueError`` says why a folder cannot be shown."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    try:
        folder = Path(path.strip() or Path.home()).expanduser()
        if not folder.is_absolute():
            folder = Path.home() / folder
        while not folder.is_dir() and folder != folder.parent and path.strip():  # a file, or something half typed
            folder = folder.parent
        folder = Path(os.path.normpath(folder))
        ends, dirs, files, cut = KINDS[kind], [], [], False
        with os.scandir(folder) as entries:
            for e in entries:
                if e.name.startswith(".") or not e.name.isprintable():  # broken names cannot be sent
                    continue
                try:
                    if e.is_dir():
                        dirs.append(e.name)
                    elif ends is None or e.name.lower().endswith(ends):
                        files.append(e.name)
                except OSError:  # a broken link, a drive that is gone
                    continue
                if len(dirs) + len(files) >= MAX_ENTRIES:
                    cut = True
                    break
    except PermissionError:
        raise ValueError(f"you may not look into {folder}") from None
    except (OSError, ValueError, RuntimeError) as e:
        raise ValueError(f"{path} cannot be shown: {getattr(e, 'strerror', None) or e}") from None
    return {"path": str(folder), "parent": None if folder == folder.parent else str(folder.parent),
            "separator": os.sep, "folders": sorted(dirs, key=str.lower), "files": sorted(files, key=str.lower),
            "more": cut, "places": places()}

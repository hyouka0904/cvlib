"""Download third-party weights from their official sources into a local cache.

Weights are never stored in the repository. The cache lives under
``$CVLIB_HOME/weights`` (default ``~/.cvlib/weights``) and every file is checked
against its SHA256.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path


def cvlib_home() -> Path:
    return Path(os.environ.get("CVLIB_HOME", Path.home() / ".cvlib"))


@dataclass(frozen=True)
class WeightSource:
    name: str
    url: str
    sha256: str
    converter: str  # key in cvlib.weights.convert.CONVERTERS
    license: str


# Official COCO checkpoints. Add an entry only after checking its license.
SOURCES: dict[str, WeightSource] = {
    "yolox_s": WeightSource(
        "yolox_s",
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth",
        "f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30",
        "yolox_official",
        "Apache-2.0",
    ),
}


def sha256sum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, cache_dir: Path | None = None) -> Path:
    """Return the local path of weight ``name``, downloading it if needed."""
    src = SOURCES[name]
    cache = cache_dir or cvlib_home() / "weights"
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / Path(src.url).name
    if dest.exists() and sha256sum(dest) == src.sha256:
        return dest
    fd, tmp = tempfile.mkstemp(dir=cache, suffix=".part")
    os.close(fd)
    try:
        with urllib.request.urlopen(src.url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        digest = sha256sum(Path(tmp))
        if digest != src.sha256:
            raise RuntimeError(f"checksum mismatch for {name}: expected {src.sha256}, got {digest}")
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return dest

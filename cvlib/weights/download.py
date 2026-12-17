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


# Official checkpoints (COCO detectors and ImageNet backbones). Add an entry
# only after checking its license.
SOURCES: dict[str, WeightSource] = {
    "yolox_s": WeightSource(
        "yolox_s",
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth",
        "f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30",
        "yolox_official",
        "Apache-2.0",
    ),
    "rtdetr_r18vd": WeightSource(
        "rtdetr_r18vd",
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth",
        "3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0",
        "rtdetr_official",
        "Apache-2.0",
    ),
    "resnet18_vd_imagenet": WeightSource(
        "resnet18_vd_imagenet",
        "https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet18_vd_pretrained_from_paddle.pth",
        "911a745b62e173c8f4b9af513c2ea295428cf23f1bbfe9048381500f140fd720",
        "presnet_imagenet",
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

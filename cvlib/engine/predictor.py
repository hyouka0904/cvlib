"""Single-image inference from a recipe and weights, plus content hashes used to identify inputs.

Used by pipeline model nodes and by tracking. Weights are identified by content: a local checkpoint
by the SHA-256 of its file, an official source by its registered hash. Hashes of large files are
remembered (keyed by path, size and modification time) in ``$CVLIB_HOME/cache/hashes.json``.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

_HASH_LOCK = threading.Lock()


def _hash_index() -> Path:
    from cvlib.weights.download import cvlib_home

    return cvlib_home() / "cache" / "hashes.json"


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's content, remembered by (path, size, mtime) so a large video is read once."""
    from cvlib.weights.download import sha256sum

    p = Path(path).resolve()
    st = p.stat()
    key = f"{p}|{st.st_size}|{st.st_mtime_ns}"
    index = _hash_index()
    with _HASH_LOCK:
        try:
            known = json.loads(index.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            known = {}
        if key in known:
            return known[key]
    digest = sha256sum(p)
    with _HASH_LOCK:
        try:
            known = json.loads(index.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            known = {}
        known = {k: v for k, v in known.items() if not k.startswith(f"{p}|")}
        known[key] = digest
        index.parent.mkdir(parents=True, exist_ok=True)
        tmp = index.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(known), encoding="utf-8")
        tmp.replace(index)
    return digest


def weights_spec(value: str) -> dict[str, Any]:
    """``--weights`` value -> :func:`cvlib.api.load_pretrained` config: an official source name, a
    ``path:converter`` pair, or a cvlib checkpoint path."""
    from cvlib.weights.convert import CONVERTERS
    from cvlib.weights.download import SOURCES

    if value in SOURCES:
        return {"source": value}
    # path:converter, but only for a known converter: a Windows path ("C:\\w\\x.pt") has a colon too
    path, _, converter = value.rpartition(":")
    if path and converter in CONVERTERS and not Path(value).exists():
        return {"path": path, "converter": converter}
    return {"path": value}


def weights_identity(value: str) -> dict[str, Any]:
    """What the weights are, by content: ``{"weights", "kind", "sha256"}``."""
    from cvlib.weights.download import SOURCES

    spec = weights_spec(value)
    if "source" in spec:
        return {"weights": value, "kind": "official", "sha256": SOURCES[value].sha256}
    p = Path(spec["path"])
    return {"weights": value, "kind": "file", "path": str(p.resolve()),
            "sha256": file_sha256(p) if p.is_file() else None}


def model_signature(recipe: dict[str, Any]) -> str:
    """Hash of what decides a model's predictions besides its weights: graph, classes, scale, input size,
    resize mode and postprocess settings."""
    from cvlib.api import graph_spec_from_recipe

    spec = graph_spec_from_recipe(recipe)
    keys = ("num_classes", "scale", "head_node", "graph_overrides", "postprocess")
    blob = {"graph": repr(spec), "recipe": {k: recipe.get(k) for k in keys},
            "img_size": (recipe.get("data") or {}).get("img_size")}
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()


class Predictor:
    """A detector or instance-segmentation model loaded for inference on single BGR images."""

    def __init__(self, recipe_path: str | Path, weights: str, overrides: list[str] | None = None,
                 device: str | None = None, conf: float = 0.05, num_classes: int | None = None) -> None:
        import torch

        from cvlib.api import detector_from_recipe, load_pretrained
        from cvlib.core.config import load_recipe
        from cvlib.data.names import recipe_class_names
        from cvlib.tasks import recipe_task

        recipe = load_recipe(recipe_path, overrides)
        if num_classes is not None:
            recipe["num_classes"] = num_classes
        recipe.setdefault("num_classes", 80)
        recipe["postprocess"] = {**(recipe.get("postprocess") or {}), "score_thr": float(conf)}
        self.recipe = recipe
        self.task = recipe_task(recipe).name
        self.device = torch.device(device if device and device != "auto" else
                                   ("cuda" if torch.cuda.is_available() else "cpu"))
        det = detector_from_recipe(recipe, with_criterion=False)
        self.report = load_pretrained(det, weights_spec(weights))
        self.det = det.to(self.device).eval()
        size = (recipe.get("data") or {}).get("img_size", 640)
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.names = recipe_class_names(recipe)
        self.num_classes = int(recipe["num_classes"])
        self.signature = model_signature(recipe)

    def __call__(self, image: np.ndarray) -> tuple[Any, list[list[float] | None] | None]:
        """``(Detections in original pixels on the CPU, mask polygons or None)``."""
        import torch

        from cvlib.data.transforms import resize_image
        from cvlib.server.inference import detection_polygons

        with torch.inference_mode():
            img, r = resize_image(image, self.size, self.det.input_spec.resize,
                                  self.det.input_spec.resize_pad_value())
            x = torch.from_numpy(img).permute(2, 0, 1).float()[None].to(self.device)
            d = self.det.predict(x)[0].to("cpu").unresize(r)
        return d, detection_polygons(d, r, image.shape[:2])

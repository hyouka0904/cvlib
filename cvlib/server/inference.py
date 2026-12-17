"""Image inference for the GUI, with a small cache of loaded detectors."""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np


def class_names(recipe: dict[str, Any]) -> list[str] | None:
    """Recipe ``class_names``, else the validation set's categories, else COCO / VOC names by class count."""
    from cvlib.data.names import COCO80, VOC20

    if recipe.get("class_names"):
        return list(recipe["class_names"])
    ann = ((recipe.get("data") or {}).get("val") or {}).get("ann_file")
    if ann and Path(str(ann)).is_file():
        try:
            cats = json.loads(Path(str(ann)).read_text(encoding="utf-8")).get("categories") or []
            return [c["name"] for c in sorted(cats, key=lambda c: c["id"])]
        except (OSError, ValueError, KeyError):
            pass
    return {80: COCO80, 20: VOC20}.get(int(recipe.get("num_classes") or 0))


class _Loaded:
    def __init__(self, det: Any, size: tuple[int, int], names: list[str] | None, device: Any, weights: str) -> None:
        self.det, self.size, self.names, self.device, self.weights = det, size, names, device, weights
        self.lock = threading.Lock()


class InferenceService:
    def __init__(self, device: str | None = None, cache_size: int = 2) -> None:
        self.device = device
        self.cache_size = cache_size
        self._cache: OrderedDict[tuple, _Loaded] = OrderedDict()
        self._lock = threading.Lock()

    def _device(self):
        import torch

        return torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def load(self, recipe_path: Path, weights: str | None, overrides: list[str] | None = None) -> _Loaded:
        key = (str(recipe_path), recipe_path.stat().st_mtime, weights, tuple(overrides or ()))
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        from cvlib.api import detector_from_recipe, load_pretrained
        from cvlib.cli.main import _weights_arg
        from cvlib.core.config import load_recipe

        recipe = load_recipe(recipe_path, overrides)
        recipe.setdefault("num_classes", 80)
        device = self._device()
        det = detector_from_recipe(recipe, with_criterion=False)
        report = load_pretrained(det, _weights_arg(weights)).summary() if weights else "random initialisation"
        det = det.to(device).eval()
        size = (recipe.get("data") or {}).get("img_size", 640)
        size = (size, size) if isinstance(size, int) else tuple(size)
        loaded = _Loaded(det, size, class_names(recipe), device, report)
        with self._lock:
            self._cache[key] = loaded
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return loaded

    def predict(self, image: np.ndarray, recipe_path: Path, weights: str | None, conf: float = 0.3,
                overrides: list[str] | None = None) -> dict[str, Any]:
        import torch

        from cvlib.data.transforms import resize_image

        m = self.load(recipe_path, weights, overrides)
        t0 = time.perf_counter()
        with m.lock, torch.inference_mode():
            img, r = resize_image(image, m.size, m.det.input_spec.resize, m.det.input_spec.resize_pad_value())
            x = torch.from_numpy(img).permute(2, 0, 1).float()[None].to(m.device)
            d = m.det.predict(x)[0].to("cpu").unresize(r)
        ms = (time.perf_counter() - t0) * 1000
        dets = []
        for b, s, lab in zip(d.boxes.tolist(), d.scores.tolist(), d.labels.tolist()):
            if s < conf:
                continue
            lab = int(lab)
            name = m.names[lab] if m.names and 0 <= lab < len(m.names) else str(lab)
            dets.append({"box": [round(v, 1) for v in b], "score": round(s, 4), "label": lab, "name": name})
        return {"width": int(image.shape[1]), "height": int(image.shape[0]), "detections": dets,
                "time_ms": round(ms, 1), "device": str(m.device), "weights": m.weights, "class_names": m.names}

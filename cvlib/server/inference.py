"""Image inference for the GUI, with a small cache of loaded detectors."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from cvlib.data.names import recipe_class_names as class_names


def parse_boxes(boxes: Any) -> list[list[float]]:
    """Instance boxes ``[[x, y, w, h], ...]`` of finite numbers with positive width and height (ValueError)."""
    msg = "boxes is a list of [x, y, w, h] boxes of finite numbers with positive width and height"
    if not isinstance(boxes, list):
        raise ValueError(msg)
    out = []
    for b in boxes:
        try:
            v = [float(x) for x in b] if isinstance(b, (list, tuple)) else []
        except (TypeError, ValueError):
            raise ValueError(f"{msg}; got {b!r}") from None
        if len(v) != 4 or not all(math.isfinite(x) for x in v) or v[2] <= 0 or v[3] <= 0:
            raise ValueError(f"{msg}; got {b!r}")
        out.append(v)
    return out

class _Loaded:
    def __init__(self, det: Any, size: tuple[int, int], names: list[str] | None, device: Any, weights: str) -> None:
        self.det, self.size, self.names, self.device, self.weights = det, size, names, device, weights
        self.lock = threading.Lock()
        self.num_classes: int | None = None
        self.classifier: Any = None  # a ClassifierPredictor when the recipe is an image classifier
        self.segmenter: Any = None  # a SegmentationPredictor when the recipe is a semantic segmenter
        self.keypointer: Any = None  # a KeypointPredictor when the recipe is a keypoint model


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
        # a checkpoint path is rewritten during training (best.pt), so its mtime is part of the key
        wfile = Path(weights) if weights else None
        wtime = wfile.stat().st_mtime_ns if wfile is not None and wfile.is_file() else None
        key = (str(recipe_path), recipe_path.stat().st_mtime, weights, wtime, tuple(overrides or ()))
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        from cvlib.api import detector_from_recipe, load_pretrained
        from cvlib.cli.main import _weights_arg
        from cvlib.core.config import load_recipe
        from cvlib.tasks import recipe_task

        recipe = load_recipe(recipe_path, overrides)
        if recipe_task(recipe).name == "keypoint":
            from cvlib.engine.predictor import KeypointPredictor

            if not weights:
                raise ValueError("a keypoint model needs weights: its skeleton comes from the checkpoint")
            kp = KeypointPredictor(recipe_path, weights, overrides, str(self._device()))
            loaded = _Loaded(kp.det, kp.cfg.input_size, kp.names, kp.device, kp.report.summary())
            loaded.keypointer = kp
            with self._lock:
                self._cache[key] = loaded
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            return loaded
        if recipe_task(recipe).name == "semantic_seg":
            from cvlib.engine.predictor import SegmentationPredictor

            if not weights:
                raise ValueError("a segmenter needs weights: its classes come from the checkpoint")
            seg = SegmentationPredictor(recipe_path, weights, overrides, str(self._device()))
            loaded = _Loaded(seg.det, seg.size, seg.names, seg.device, seg.report.summary())
            loaded.num_classes, loaded.segmenter = seg.num_classes, seg
            with self._lock:
                self._cache[key] = loaded
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            return loaded
        if recipe_task(recipe).name == "classify":
            from cvlib.engine.predictor import ClassifierPredictor

            if not weights:
                raise ValueError("a classifier needs weights: its classes come from the checkpoint")
            pred = ClassifierPredictor(recipe_path, weights, overrides, str(self._device()))
            loaded = _Loaded(pred.det, pred.size, pred.names, pred.device, pred.report.summary())
            loaded.num_classes, loaded.classifier = pred.num_classes, pred
            with self._lock:
                self._cache[key] = loaded
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            return loaded
        recipe.setdefault("num_classes", 80)
        device = self._device()
        det = detector_from_recipe(recipe, with_criterion=False)
        report = load_pretrained(det, _weights_arg(weights)).summary() if weights else "random initialisation"
        det = det.to(device).eval()
        size = (recipe.get("data") or {}).get("img_size", 640)
        size = (size, size) if isinstance(size, int) else tuple(size)
        loaded = _Loaded(det, size, class_names(recipe), device, report)
        loaded.num_classes = int(recipe["num_classes"])
        with self._lock:
            self._cache[key] = loaded
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return loaded

    def predict(self, image: np.ndarray, recipe_path: Path, weights: str | None, conf: float = 0.3,
                overrides: list[str] | None = None, boxes: list[list[float]] | None = None) -> dict[str, Any]:
        """``boxes`` (keypoint models): instance boxes ``[x, y, w, h]``; without them the whole image is one."""
        import torch

        from cvlib.data.transforms import resize_image

        m = self.load(recipe_path, weights, overrides)
        t0 = time.perf_counter()
        if m.keypointer is not None:
            h, w = image.shape[:2]
            whole = not boxes
            boxes = [[0.0, 0.0, float(w), float(h)]] if whole else parse_boxes(boxes)
            with m.lock:
                kps = m.keypointer.predict(image, boxes)
            inst = [{"index": i, "box": [round(v, 2) for v in b], **m.keypointer.describe(k)}
                    for i, (b, k) in enumerate(zip(boxes, kps))]
            return {"width": int(w), "height": int(h), "detections": [], "keypoints": inst,
                    "skeleton": m.keypointer.skeleton.to_dict(), "whole_image_box": whole,
                    "time_ms": round((time.perf_counter() - t0) * 1000, 1), "device": str(m.device),
                    "weights": m.weights, "class_names": m.names, "task": "keypoint"}
        if m.segmenter is not None:
            import base64

            import cv2

            from cvlib.data.segmentation import colorize

            with m.lock:
                idx, _ = m.segmenter.segment(image)
                ids = m.segmenter.to_ids(idx)
            ok, png = cv2.imencode(".png", colorize(ids, m.segmenter.classes))
            return {"width": int(image.shape[1]), "height": int(image.shape[0]), "detections": [],
                    "segmentation": {**m.segmenter.describe(ids),
                                     "color_png": base64.b64encode(png.tobytes()).decode("ascii")},
                    "time_ms": round((time.perf_counter() - t0) * 1000, 1), "device": str(m.device),
                    "weights": m.weights, "class_names": m.names, "task": "semantic_seg"}
        if m.classifier is not None:
            with m.lock:
                res = m.classifier.describe(m.classifier.classify([image])[0], 5)
            return {"width": int(image.shape[1]), "height": int(image.shape[0]), "detections": [],
                    "classification": res, "time_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "device": str(m.device), "weights": m.weights, "class_names": m.names, "task": "classify"}
        with m.lock, torch.inference_mode():
            img, r = resize_image(image, m.size, m.det.input_spec.resize, m.det.input_spec.resize_pad_value())
            x = torch.from_numpy(img).permute(2, 0, 1).float()[None].to(m.device)
            d = m.det.predict(x)[0].to("cpu").unresize(r)
        ms = (time.perf_counter() - t0) * 1000
        keep = d.scores >= conf
        d = type(d)(d.boxes[keep], d.scores[keep], d.labels[keep],
                    d.masks[keep] if d.masks is not None else None, d.mask_stride)
        polygons = detection_polygons(d, r, image.shape[:2])
        dets = []
        for i, (b, s, lab) in enumerate(zip(d.boxes.tolist(), d.scores.tolist(), d.labels.tolist())):
            lab = int(lab)
            name = m.names[lab] if m.names and 0 <= lab < len(m.names) else str(lab)
            dets.append({"box": [round(v, 1) for v in b], "score": round(s, 4), "label": lab, "name": name})
            if polygons is not None:  # instance segmentation: the mask outline, or None when it is empty
                dets[-1]["polygon"] = polygons[i]
        return {"width": int(image.shape[1]), "height": int(image.shape[0]), "detections": dets,
                "time_ms": round(ms, 1), "device": str(m.device), "weights": m.weights, "class_names": m.names,
                "task": "instance_seg" if d.masks is not None else "detect"}


def detection_polygons(d: Any, ratio: Any, orig_size: tuple[int, int]) -> list[list[float] | None] | None:
    """Mask outline of each detection as a flat polygon in original pixels (see
    :func:`cvlib.ops.masks.mask_to_polygon` for the limits), or None for a detection-only model.
    ``d`` must already be unresized to the original image."""
    from cvlib.ops.masks import mask_to_polygon

    if d.masks is None:
        return None
    out: list[list[float] | None] = []
    for k in range(0, len(d), 32):
        part = type(d)(d.boxes[k:k + 32], d.scores[k:k + 32], d.labels[k:k + 32], d.masks[k:k + 32], d.mask_stride)
        for m in part.image_masks(ratio, orig_size).numpy():
            out.append(mask_to_polygon(m)[0])
    return out

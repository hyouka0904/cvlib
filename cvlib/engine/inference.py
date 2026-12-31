"""Inference on single images for the interfaces and pre-labelling, with a small cache of loaded models."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np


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


class LoadedModel:
    """A model with weights that reads one picture. The classes below are the kinds there are; callers do not ask which
    one they hold. Pictures are BGR; the results are in their pixels."""

    task = "detect"
    needs = ""  # why it cannot do without weights
    reads = "image"  # as the ``inputs`` of a kit

    def __init__(self, pred: Any, size: tuple[int, int], weights: str) -> None:
        self.pred, self.det, self.device, self.size, self.weights = pred, pred.det, pred.device, size, weights
        self.names: list[str] | None = None
        self.num_classes: int | None = None
        self.lock = threading.RLock()

    def run(self, images: list[np.ndarray]) -> Any:
        """One ordinary pass through the network, for those who watch it (:mod:`cvlib.analysis.explain`)."""
        raise NotImplementedError

    def answer(self, image: np.ndarray, conf: float, boxes: list[list[float]] | None, second: np.ndarray | None
               ) -> dict[str, Any]:
        """What the task adds to the record of :meth:`InferenceService.predict`."""
        raise NotImplementedError

    def live(self, conf: float) -> Callable[[np.ndarray], tuple[np.ndarray, dict[str, Any]]]:
        """A function from a picture to the annotated picture and the result."""
        raise NotImplementedError


class _Detector(LoadedModel):
    def __init__(self, recipe: Path, weights: str | None, overrides: list[str] | None, device: str) -> None:
        from cvlib.engine.predictor import Predictor

        p = Predictor(recipe, weights, overrides, device)
        super().__init__(p, p.size, p.summary)
        self.names, self.num_classes = p.names, p.num_classes

    def run(self, images: list[np.ndarray]) -> Any:
        return self.pred(images[0], 0.3)

    def answer(self, image: np.ndarray, conf: float, boxes: Any, second: Any) -> dict[str, Any]:
        with self.lock:
            d, polygons = self.pred(image, conf)
        return {"detections": describe_detections(d, self.names, polygons),
                "task": "instance_seg" if d.masks is not None else "detect"}

    def live(self, conf: float) -> Callable[[np.ndarray], tuple[np.ndarray, dict[str, Any]]]:
        from cvlib.viz import draw_detections

        def f(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
            with self.lock:
                d, polygons = self.pred(image, conf)
            return (draw_detections(image, d, self.names, polygons),
                    {"detections": describe_detections(d, self.names, polygons)})

        return f


class _Classifier(LoadedModel):
    task, needs = "classify", "a classifier needs weights: its classes come from the checkpoint"

    def __init__(self, recipe: Path, weights: str, overrides: list[str] | None, device: str) -> None:
        from cvlib.engine.predictor import ClassifierPredictor

        p = ClassifierPredictor(recipe, weights, overrides, device)
        super().__init__(p, p.size, p.report.summary())
        self.names, self.num_classes = p.names, p.num_classes

    def run(self, images: list[np.ndarray]) -> Any:
        return self.pred.classify(images[:1])

    def _classes(self, image: np.ndarray) -> dict[str, Any]:
        with self.lock:
            return self.pred.describe(self.pred.classify([image])[0], 5)

    def answer(self, image: np.ndarray, conf: float, boxes: Any, second: Any) -> dict[str, Any]:
        return {"classification": self._classes(image)}

    def live(self, conf: float) -> Callable[[np.ndarray], tuple[np.ndarray, dict[str, Any]]]:
        from cvlib.viz import draw_classification

        def f(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
            res = self._classes(image)
            return draw_classification(image, res), res

        return f


class _Segmenter(LoadedModel):
    task, needs = "semantic_seg", "a segmenter needs weights: its classes come from the checkpoint"

    def __init__(self, recipe: Path, weights: str, overrides: list[str] | None, device: str) -> None:
        from cvlib.engine.predictor import SegmentationPredictor

        p = SegmentationPredictor(recipe, weights, overrides, device)
        super().__init__(p, p.size, p.report.summary())
        self.names, self.num_classes = p.names, p.num_classes

    def run(self, images: list[np.ndarray]) -> Any:
        return self.pred.segment(images[0])

    def _ids(self, image: np.ndarray) -> np.ndarray:
        with self.lock:
            return self.pred.to_ids(self.pred.segment(image)[0])

    def answer(self, image: np.ndarray, conf: float, boxes: Any, second: Any) -> dict[str, Any]:
        from cvlib.data.segmentation import colorize

        ids = self._ids(image)
        return {"segmentation": {**self.pred.describe(ids), "color_png": _encoded(colorize(ids, self.pred.classes),
                                                                                  ".png")}}

    def live(self, conf: float) -> Callable[[np.ndarray], tuple[np.ndarray, dict[str, Any]]]:
        from cvlib.data.segmentation import overlay

        def f(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
            ids = self._ids(image)
            return overlay(image, ids, self.pred.classes), self.pred.describe(ids)

        return f


class _Keypoints(LoadedModel):
    """Without boxes the whole picture is one instance."""

    task, needs = "keypoint", "a keypoint model needs weights: its skeleton comes from the checkpoint"

    def __init__(self, recipe: Path, weights: str, overrides: list[str] | None, device: str) -> None:
        from cvlib.engine.predictor import KeypointPredictor

        p = KeypointPredictor(recipe, weights, overrides, device)
        super().__init__(p, p.cfg.input_size, p.report.summary())
        self.names = p.names

    def _points(self, image: np.ndarray, boxes: list[list[float]] | None = None) -> tuple[list[Any], list[Any]]:
        boxes = boxes or [[0.0, 0.0, float(image.shape[1]), float(image.shape[0])]]
        with self.lock:
            return boxes, self.pred.predict(image, boxes)

    def run(self, images: list[np.ndarray]) -> Any:
        return self._points(images[0])

    def answer(self, image: np.ndarray, conf: float, boxes: Any, second: Any) -> dict[str, Any]:
        used, points = self._points(image, parse_boxes(boxes) if boxes else None)
        return {"keypoints": [{"index": i, "box": [round(v, 2) for v in b], **self.pred.describe(k)}
                              for i, (b, k) in enumerate(zip(used, points))],
                "skeleton": self.pred.skeleton.to_dict(), "whole_image_box": not boxes}

    def live(self, conf: float) -> Callable[[np.ndarray], tuple[np.ndarray, dict[str, Any]]]:
        from cvlib.viz import draw_keypoints

        def f(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
            k = self._points(image)[1][0]
            return (draw_keypoints(image, [{"keypoints": k.tolist()}], self.pred.skeleton.edges, conf),
                    self.pred.describe(k))

        return f


class _Kit(LoadedModel):
    """A task kit (:mod:`cvlib.kits`) or an own experiment."""

    def __init__(self, recipe: dict[str, Any], weights: str | None, device: str) -> None:
        from cvlib.kits.run import kit_model

        p = kit_model(recipe, weights, device)
        super().__init__(p, p.kit.size, p.summary)
        self.names, self.task, self.reads = p.kit.names() or None, p.kit.task, p.kit.inputs

    def _predict(self, source: Any, conf: float) -> Any:
        with self.lock:
            self.pred.kit.conf = conf
            return self.pred.predict(source)

    def run(self, images: list[np.ndarray]) -> Any:
        return self.pred.predict(images[:2] if self.reads == "pair" else images[0])

    def answer(self, image: np.ndarray, conf: float, boxes: Any, second: np.ndarray | None) -> dict[str, Any]:
        if self.reads not in ("image", "pair"):
            raise ValueError(f"the task '{self.task}' reads a video, not one image: use the video mode")
        if self.reads == "pair" and second is None:
            raise ValueError("this model compares two images: choose a second one")
        p = self._predict([image, second] if self.reads == "pair" else image, conf)
        return {"output": {"data": p.data, "tables": p.tables,
                           "image_jpg": _encoded(p.image, ".jpg") if p.image is not None else None}}

    def live(self, conf: float) -> Callable[[np.ndarray], tuple[np.ndarray, dict[str, Any]]]:
        if self.reads not in ("image", "pair"):
            raise ValueError(f"the task '{self.task}' needs a whole video or pose tracks, not a live picture")
        before: list[np.ndarray] = []

        def f(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
            source: Any = image
            if self.reads == "pair":  # with the picture before
                source = [before[0] if before and before[0].shape == image.shape else image, image]
                before[:] = [image]
            p = self._predict(source, conf)
            return (p.image if p.image is not None else image), p.data

        return f


_KINDS: dict[str, Any] = {k.task: k for k in (_Classifier, _Segmenter, _Keypoints)}


def _encoded(image: np.ndarray, suffix: str) -> str | None:
    import base64

    import cv2

    ok, buf = cv2.imencode(suffix, image, [cv2.IMWRITE_JPEG_QUALITY, 92] if suffix == ".jpg" else [])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


class InferenceService:
    def __init__(self, device: str | None = None, cache_size: int = 2) -> None:
        self.device = device
        self.cache_size = cache_size
        self._cache: OrderedDict[tuple, LoadedModel] = OrderedDict()
        self._lock = threading.Lock()

    def load(self, recipe_path: Path, weights: str | None, overrides: list[str] | None = None) -> LoadedModel:
        from cvlib.custom.sources import files_stamp

        # a checkpoint path is rewritten during training (best.pt), so its mtime is part of the key
        wfile = Path(weights) if weights else None
        wtime = wfile.stat().st_mtime_ns if wfile is not None and wfile.is_file() else None
        key = (str(recipe_path), recipe_path.stat().st_mtime, weights, wtime, tuple(overrides or ()),
               files_stamp())  # own modules can change under a model without a copy of its code
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        from cvlib.core.config import load_recipe
        from cvlib.engine.predictor import pick_device
        from cvlib.tasks import recipe_task

        recipe, device = load_recipe(recipe_path, overrides, weights), str(pick_device(self.device))
        task = recipe_task(recipe)
        kind = _KINDS.get(task.name, _Detector)
        if kind.needs and not weights:
            raise ValueError(kind.needs)
        loaded = _Kit(recipe, weights, device) if task.kit else kind(recipe_path, weights, overrides, device)
        with self._lock:
            self._cache[key] = loaded
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return loaded

    def predict(self, image: np.ndarray, recipe_path: Path, weights: str | None, conf: float = 0.3,
                overrides: list[str] | None = None, boxes: list[list[float]] | None = None,
                second: np.ndarray | None = None) -> dict[str, Any]:
        """``boxes`` (keypoint models): instance boxes ``[x, y, w, h]``; without them the whole image is one.
        ``second``: the second image of a model that compares two (optical flow)."""
        m = self.load(recipe_path, weights, overrides)
        t0 = time.perf_counter()
        found = m.answer(image, conf, boxes, second)
        return {"width": int(image.shape[1]), "height": int(image.shape[0]), "detections": [],
                "time_ms": round((time.perf_counter() - t0) * 1000, 1), "device": str(m.device), "weights": m.weights,
                "class_names": m.names, "task": m.task, **found}

    def renderer(self, recipe_path: Path, weights: str | None, conf: float = 0.3, overrides: list[str] | None = None
                 ) -> Callable[[np.ndarray], tuple[np.ndarray, dict[str, Any]]]:
        """For live pictures: a function from a picture to the annotated picture and the result. A keypoint model reads
        the whole picture as one instance; optical flow compares a picture with the one before."""
        import torch

        return torch.no_grad()(self.load(recipe_path, weights, overrides).live(conf))


def describe_detections(d: Any, names: list[str] | None, polygons: list[list[float] | None] | None
                        ) -> list[dict[str, Any]]:
    """The JSON records of detections; ``polygons``: of :func:`detection_polygons`."""
    out = []
    for i, (b, s, lab) in enumerate(zip(d.boxes.tolist(), d.scores.tolist(), d.labels.tolist())):
        lab = int(lab)
        name = names[lab] if names and 0 <= lab < len(names) else str(lab)
        out.append({"box": [round(v, 1) for v in b], "score": round(s, 4), "label": lab, "name": name})
        if polygons is not None:  # instance segmentation: the mask outline, or None when it is empty
            out[-1]["polygon"] = polygons[i]
    return out


def detection_polygons(d: Any, ratio: Any, orig_size: tuple[int, int]) -> list[list[float] | None] | None:
    """Mask outline of each detection as a flat polygon in original pixels (see
    :func:`cvlib.ops.masks.mask_to_polygon` for the limits), or None for a detection-only model.
    ``d`` must already be unresized to the original image."""
    from cvlib.ops.masks import mask_to_polygon

    if d.masks is None:
        return None
    out: list[list[float] | None] = []
    for k in range(0, len(d), 32):
        part = d.pick(slice(k, k + 32))
        for m in part.image_masks(ratio, orig_size).numpy():
            out.append(mask_to_polygon(m)[0])
    return out

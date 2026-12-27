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

from cvlib.data.names import fill_num_classes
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
        self.lock = threading.RLock()
        self.num_classes: int | None = None
        self.classifier: Any = None  # a ClassifierPredictor when the recipe is an image classifier
        self.segmenter: Any = None  # a SegmentationPredictor when the recipe is a semantic segmenter
        self.keypointer: Any = None  # a KeypointPredictor when the recipe is a keypoint model
        self.kit: Any = None  # a KitModel when the task is a kit (cvlib.kits)


class InferenceService:
    def __init__(self, device: str | None = None, cache_size: int = 2) -> None:
        self.device = device
        self.cache_size = cache_size
        self._cache: OrderedDict[tuple, _Loaded] = OrderedDict()
        self._lock = threading.Lock()

    def load(self, recipe_path: Path, weights: str | None, overrides: list[str] | None = None) -> _Loaded:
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
        from cvlib.api import detector_from_recipe, load_pretrained
        from cvlib.core.config import load_recipe
        from cvlib.engine import predictor as P  # noqa: N812
        from cvlib.tasks import recipe_task

        recipe = load_recipe(recipe_path, overrides, weights)
        task, device = recipe_task(recipe).name, P.pick_device(self.device)
        if recipe_task(recipe).kit:
            from cvlib.kits.run import kit_model

            pred = kit_model(recipe, weights, str(device))
            loaded = _Loaded(pred.det, pred.kit.size, pred.kit.names() or None, pred.device, pred.summary)
            loaded.kit = pred
        elif task in ("keypoint", "semantic_seg", "classify"):  # their classes or skeleton are in the checkpoint
            cls, attr, noun, held = {
                "keypoint": (P.KeypointPredictor, "keypointer", "keypoint model", "skeleton comes"),
                "semantic_seg": (P.SegmentationPredictor, "segmenter", "segmenter", "classes come"),
                "classify": (P.ClassifierPredictor, "classifier", "classifier", "classes come")}[task]
            if not weights:
                raise ValueError(f"a {noun} needs weights: its {held} from the checkpoint")
            pred = cls(recipe_path, weights, overrides, str(device))
            size = pred.cfg.input_size if task == "keypoint" else pred.size
            loaded = _Loaded(pred.det, size, pred.names, pred.device, pred.report.summary())
            loaded.num_classes = None if task == "keypoint" else pred.num_classes
            setattr(loaded, attr, pred)
        else:
            loaded_classes = fill_num_classes(recipe)
            det = detector_from_recipe(recipe, with_criterion=False)
            report = load_pretrained(det, P.weights_spec(weights)).summary() if weights else "random initialisation"
            loaded = _Loaded(det.to(device).eval(), P.input_size(recipe), class_names(recipe), device, report)
            loaded.num_classes = loaded_classes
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
        if m.kit is not None:
            return self._predict_kit(m, image, second, conf, t0)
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
        d, polygons, ms = self._detect(m, image, conf)
        dets = self._detections(m, d, polygons)
        return {"width": int(image.shape[1]), "height": int(image.shape[0]), "detections": dets,
                "time_ms": round(ms, 1), "device": str(m.device), "weights": m.weights, "class_names": m.names,
                "task": "instance_seg" if d.masks is not None else "detect"}

    @staticmethod
    def _detect(m: _Loaded, image: np.ndarray, conf: float) -> tuple[Any, list[list[float] | None] | None, float]:
        """``(Detections, mask outlines or None, milliseconds without the outlines)``."""
        import torch

        from cvlib.data.transforms import resize_image

        t0 = time.perf_counter()
        with m.lock, torch.inference_mode():
            img, r = resize_image(image, m.size, m.det.input_spec.resize, m.det.input_spec.resize_pad_value())
            x = torch.from_numpy(img).permute(2, 0, 1).float()[None].to(m.device)
            d = m.det.predict(x)[0].to("cpu").unresize(r)
        ms = (time.perf_counter() - t0) * 1000
        d = d.pick(d.scores >= conf)
        return d, detection_polygons(d, r, image.shape[:2]), ms

    @staticmethod
    def _detections(m: _Loaded, d: Any, polygons: list[list[float] | None] | None) -> list[dict[str, Any]]:
        dets = []
        for i, (b, s, lab) in enumerate(zip(d.boxes.tolist(), d.scores.tolist(), d.labels.tolist())):
            lab = int(lab)
            name = m.names[lab] if m.names and 0 <= lab < len(m.names) else str(lab)
            dets.append({"box": [round(v, 1) for v in b], "score": round(s, 4), "label": lab, "name": name})
            if polygons is not None:  # instance segmentation: the mask outline, or None when it is empty
                dets[-1]["polygon"] = polygons[i]
        return dets

    def renderer(self, recipe_path: Path, weights: str | None, conf: float = 0.3, overrides: list[str] | None = None
                 ) -> Callable[[np.ndarray], tuple[np.ndarray, dict[str, Any]]]:
        """For live pictures: a function from a picture to the annotated picture and the result. A keypoint model reads
        the whole picture as one instance; optical flow compares a picture with the one before."""
        import torch

        from cvlib.data.segmentation import overlay
        from cvlib.viz import draw_classification, draw_detections, draw_keypoints

        m = self.load(recipe_path, weights, overrides)
        before: list[np.ndarray] = []

        def kit(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
            source: Any = image
            if m.kit.kit.inputs == "pair":
                source = [before[0] if before and before[0].shape == image.shape else image, image]
                before[:] = [image]
            with m.lock:
                m.kit.kit.conf = conf
                p = m.kit.predict(source)
            return (p.image if p.image is not None else image), p.data

        def keypoints(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
            box = [0.0, 0.0, float(image.shape[1]), float(image.shape[0])]
            with m.lock:
                k = m.keypointer.predict(image, [box])[0]
            sk = m.keypointer.skeleton
            return draw_keypoints(image, [{"keypoints": k.tolist()}], sk.edges, conf), m.keypointer.describe(k)

        def segments(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
            with m.lock:
                ids = m.segmenter.to_ids(m.segmenter.segment(image)[0])
            return overlay(image, ids, m.segmenter.classes), m.segmenter.describe(ids)

        def classes(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
            with m.lock:
                res = m.classifier.describe(m.classifier.classify([image])[0], 5)
            return draw_classification(image, res), res

        def detections(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
            d, polygons, _ = self._detect(m, image, conf)
            return draw_detections(image, d, m.names, polygons), {"detections": self._detections(m, d, polygons)}

        if m.kit is not None and m.kit.kit.inputs not in ("image", "pair"):
            raise ValueError(f"the task '{m.kit.kit.task}' needs a whole video or pose tracks, not a live picture")
        f = (kit if m.kit is not None else keypoints if m.keypointer is not None else segments
             if m.segmenter is not None else classes if m.classifier is not None else detections)
        return torch.no_grad()(f)

    @staticmethod
    def _predict_kit(m: _Loaded, image: np.ndarray, second: np.ndarray | None, conf: float, t0: float
                     ) -> dict[str, Any]:
        import base64

        import cv2

        kit = m.kit.kit
        if kit.inputs not in ("image", "pair"):
            raise ValueError(f"the task '{kit.task}' reads a video, not one image: use the video mode")
        if kit.inputs == "pair" and second is None:
            raise ValueError("this model compares two images: choose a second one")
        with m.lock:
            kit.conf = conf
            p = m.kit.predict([image, second] if kit.inputs == "pair" else image)
        png = None
        if p.image is not None:
            ok, buf = cv2.imencode(".jpg", p.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            png = base64.b64encode(buf.tobytes()).decode("ascii") if ok else None
        return {"width": int(image.shape[1]), "height": int(image.shape[0]), "detections": [],
                "output": {"data": p.data, "tables": p.tables, "image_jpg": png},
                "time_ms": round((time.perf_counter() - t0) * 1000, 1), "device": str(m.device),
                "weights": m.weights, "class_names": m.names, "task": kit.task}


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

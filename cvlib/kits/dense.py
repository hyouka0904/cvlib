"""Transforms shared by the tasks that predict a value per pixel: an image together with its label maps."""

from __future__ import annotations

import random
from typing import Any

import cv2
import numpy as np

from cvlib.data.transforms import augment_hsv


class JointTransform:
    """Random scale, crop, horizontal flip and colour jitter of an image and maps of the same size.

    ``augment`` keys of the recipe: ``scale`` [min, max] of the short side relative to the crop, ``hflip`` probability,
    ``hsv`` colour jitter."""

    def __init__(self, size: tuple[int, int], cfg: dict[str, Any] | None = None) -> None:
        cfg = cfg or {}
        self.size = size
        self.scale = tuple(float(v) for v in cfg.get("scale", (1.0, 1.5)))
        self.hflip = float(cfg.get("hflip", 0.5))
        self.hsv = bool(cfg.get("hsv", True))

    def __call__(self, image: np.ndarray, maps: dict[str, np.ndarray], fill: dict[str, float] | None = None
                 ) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
        """``(image, maps, zoom)`` of the crop size; ``zoom`` is the random part of the scale.
        Maps are resampled with their nearest value; the part of a crop outside the image gets ``fill``."""
        h, w = image.shape[:2]
        th, tw = self.size
        zoom = random.uniform(*self.scale)
        f = max(th / h, tw / w) * zoom
        nh, nw = max(1, round(h * f)), max(1, round(w * f))
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
        maps = {k: cv2.resize(v, (nw, nh), interpolation=cv2.INTER_NEAREST) for k, v in maps.items()}
        y, x = random.randint(0, max(nh - th, 0)), random.randint(0, max(nw - tw, 0))
        flip = random.random() < self.hflip

        def cut(a: np.ndarray, value: float) -> np.ndarray:
            a = a[y:y + th, x:x + tw]
            if a.shape[:2] != (th, tw):
                a = cv2.copyMakeBorder(a, 0, th - a.shape[0], 0, tw - a.shape[1], cv2.BORDER_CONSTANT,
                                       value=(value,) * 4)
            return np.ascontiguousarray(a[:, ::-1] if flip else a)

        image = cut(image, 114)
        if self.hsv:
            augment_hsv(image)
        return image, {k: cut(v, (fill or {}).get(k, 0)) for k, v in maps.items()}, zoom


def resize_multiple(image: np.ndarray, size: tuple[int, int], multiple: int) -> np.ndarray:
    """Resize to fit into ``size`` with the aspect ratio kept and both sides a multiple of ``multiple``."""
    h, w = image.shape[:2]
    f = min(size[0] / h, size[1] / w)
    nh, nw = (max(multiple, min(int(v * f / multiple + 0.5) * multiple, s - s % multiple))
              for v, s in ((h, size[0]), (w, size[1])))
    return cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)


def colorize(values: np.ndarray, valid: np.ndarray | None = None, colormap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
    """A map of numbers as colours between its 2nd and 98th percentile; invalid pixels are black."""
    ok = np.isfinite(values) if valid is None else valid
    if not ok.any():
        return np.zeros((*values.shape, 3), np.uint8)
    lo, hi = np.percentile(values[ok], (2, 98))
    v = np.clip((np.nan_to_num(values) - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    out = cv2.applyColorMap(v, colormap)
    out[~ok] = 0
    return out

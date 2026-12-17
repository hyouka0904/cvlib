"""Training and evaluation transforms.

All transforms are plain classes (no lambdas) so they pickle under the
``spawn`` start method used on Windows.

The mosaic / random affine / mixup pipeline follows YOLOX
(https://github.com/Megvii-BaseDetection/YOLOX, Apache License 2.0),
reimplemented for cvlib.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

PAD_VALUE = 114


@dataclass
class AugmentConfig:
    mosaic_prob: float = 1.0
    mixup_prob: float = 1.0
    hsv_prob: float = 1.0
    flip_prob: float = 0.5
    degrees: float = 10.0
    translate: float = 0.1
    mosaic_scale: tuple[float, float] = (0.1, 2.0)
    mixup_scale: tuple[float, float] = (0.5, 1.5)
    shear: float = 2.0
    min_box_size: float = 1.0
    max_labels: int = 120

    @staticmethod
    def from_cfg(cfg: dict[str, Any] | None) -> AugmentConfig:
        cfg = dict(cfg or {})
        for k in ("mosaic_scale", "mixup_scale"):
            if k in cfg:
                cfg[k] = tuple(cfg[k])
        return AugmentConfig(**cfg)


def letterbox(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Resize keeping aspect ratio, place at top-left of a padded canvas."""
    h, w = image.shape[:2]
    r = min(size[0] / h, size[1] / w)
    canvas = np.full((size[0], size[1], 3), PAD_VALUE, dtype=np.uint8)
    resized = cv2.resize(image, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return canvas, r


def augment_hsv(img: np.ndarray, hgain: float = 5, sgain: float = 30, vgain: float = 30) -> None:
    gains = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain]
    gains *= np.random.randint(0, 2, 3)
    gains = gains.astype(np.int16)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + gains[0]) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] + gains[1], 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] + gains[2], 0, 255)
    cv2.cvtColor(hsv.astype(img.dtype), cv2.COLOR_HSV2BGR, dst=img)


def _to_chw_float(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32)


class ValTransform:
    """Letterbox to ``size``. Returns ``(image CHW float32 BGR 0-255, boxes, labels, meta)``;
    ``meta["ratio"]`` maps network coordinates back to the original image."""

    def __init__(self, size: tuple[int, int] | int) -> None:
        self.size = (size, size) if isinstance(size, int) else tuple(size)

    def __call__(self, image, boxes, labels, meta):
        img, r = letterbox(image, self.size)
        meta = {**meta, "ratio": r}
        return _to_chw_float(img), boxes * r, labels, meta


class TrainTransform:
    """HSV jitter, horizontal flip, letterbox, and removal of tiny boxes."""

    def __init__(self, size: tuple[int, int] | int, aug: AugmentConfig | None = None) -> None:
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.aug = aug or AugmentConfig()

    def __call__(self, image, boxes, labels, meta):
        image = image.copy()
        if random.random() < self.aug.hsv_prob:
            augment_hsv(image)
        if random.random() < self.aug.flip_prob:
            image = image[:, ::-1].copy()
            if len(boxes):
                w = image.shape[1]
                boxes = boxes.copy()
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
        img, r = letterbox(image, self.size)
        boxes = boxes * r
        if len(boxes):
            wh = boxes[:, 2:] - boxes[:, :2]
            keep = (wh > self.aug.min_box_size).all(1)
            boxes, labels = boxes[keep], labels[keep]
        boxes, labels = boxes[: self.aug.max_labels], labels[: self.aug.max_labels]
        return _to_chw_float(img), boxes.astype(np.float32), labels, {**meta, "ratio": r}


def random_affine(
    img: np.ndarray, boxes: np.ndarray, out_size: tuple[int, int], degrees: float,
    translate: float, scales: tuple[float, float], shear: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random rotation / scale / shear / translation. Returns image, boxes and kept-index mask."""
    h_out, w_out = out_size
    angle = random.uniform(-degrees, degrees)
    scale = random.uniform(*scales)
    R = cv2.getRotationMatrix2D(angle=angle, center=(0, 0), scale=scale)
    M = np.ones((2, 3))
    sx = math.tan(random.uniform(-shear, shear) * math.pi / 180)
    sy = math.tan(random.uniform(-shear, shear) * math.pi / 180)
    M[0] = R[0] + sy * R[1]
    M[1] = R[1] + sx * R[0]
    M[0, 2] = random.uniform(-translate, translate) * w_out
    M[1, 2] = random.uniform(-translate, translate) * h_out
    img = cv2.warpAffine(img, M, dsize=(w_out, h_out), borderValue=(PAD_VALUE,) * 3)
    n = len(boxes)
    keep = np.ones(n, dtype=bool)
    if n:
        corners = np.ones((4 * n, 3))
        corners[:, :2] = boxes[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(4 * n, 2)
        corners = (corners @ M.T).reshape(n, 8)
        xs, ys = corners[:, [0, 2, 4, 6]], corners[:, [1, 3, 5, 7]]
        new = np.stack([xs.min(1), ys.min(1), xs.max(1), ys.max(1)], 1)
        new[:, [0, 2]] = new[:, [0, 2]].clip(0, w_out)
        new[:, [1, 3]] = new[:, [1, 3]].clip(0, h_out)
        wh = new[:, 2:] - new[:, :2]
        keep = (wh > 1).all(1)
        boxes = new.astype(np.float32)
    return img, boxes, keep


class MosaicDataset:
    """Wraps a dataset with mosaic, random affine and mixup, then ``post``.

    Set ``enable_mosaic = False`` for the final no-augmentation epochs.
    """

    def __init__(self, dataset: Any, size: tuple[int, int] | int, aug: AugmentConfig, post: Any) -> None:
        self.dataset = dataset
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.aug = aug
        self.post = post
        self.enable_mosaic = True

    def __len__(self) -> int:
        return len(self.dataset)

    def _load_resized(self, idx: int):
        image, boxes, labels, meta = self.dataset.load(idx)
        h, w = image.shape[:2]
        r = min(self.size[0] / h, self.size[1] / w)
        image = cv2.resize(image, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        return image, boxes * r, labels, meta

    def _mosaic(self, idx: int):
        h_in, w_in = self.size
        yc = int(random.uniform(0.5 * h_in, 1.5 * h_in))
        xc = int(random.uniform(0.5 * w_in, 1.5 * w_in))
        indices = [idx] + [random.randint(0, len(self.dataset) - 1) for _ in range(3)]
        canvas = np.full((h_in * 2, w_in * 2, 3), PAD_VALUE, dtype=np.uint8)
        all_boxes, all_labels = [], []
        meta = None
        for i, j in enumerate(indices):
            img, boxes, labels, m = self._load_resized(j)
            meta = meta or m
            h, w = img.shape[:2]
            if i == 0:  # top-left
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
            elif i == 1:  # top-right
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, w_in * 2), yc
                x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
            elif i == 2:  # bottom-left
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(h_in * 2, yc + h)
                x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
            else:  # bottom-right
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, w_in * 2), min(h_in * 2, yc + h)
                x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)
            canvas[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
            if len(boxes):
                b = boxes.copy()
                b[:, [0, 2]] += x1a - x1b
                b[:, [1, 3]] += y1a - y1b
                all_boxes.append(b)
                all_labels.append(labels)
        boxes = np.concatenate(all_boxes, 0) if all_boxes else np.zeros((0, 4), np.float32)
        labels = np.concatenate(all_labels, 0) if all_labels else np.zeros((0,), np.int64)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, 2 * w_in)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, 2 * h_in)
        img, boxes, keep = random_affine(
            canvas, boxes, (h_in, w_in), self.aug.degrees, self.aug.translate, self.aug.mosaic_scale, self.aug.shear)
        return img, boxes[keep], labels[keep], meta

    def _mixup(self, img, boxes, labels):
        j = random.randint(0, len(self.dataset) - 1)
        other, o_boxes, o_labels, _ = self.dataset.load(j)
        h_in, w_in = self.size
        jit = random.uniform(*self.aug.mixup_scale)
        flip = random.random() < 0.5
        r = min(h_in / other.shape[0], w_in / other.shape[1])
        canvas = np.full((h_in, w_in, 3), PAD_VALUE, dtype=np.uint8)
        resized = cv2.resize(other, (int(other.shape[1] * r), int(other.shape[0] * r)))
        canvas[: resized.shape[0], : resized.shape[1]] = resized
        canvas = cv2.resize(canvas, (int(w_in * jit), int(h_in * jit)))
        o_boxes = o_boxes * r * jit
        if flip:
            canvas = canvas[:, ::-1]
            if len(o_boxes):
                o_boxes[:, [0, 2]] = canvas.shape[1] - o_boxes[:, [2, 0]]
        big = np.full((max(h_in, canvas.shape[0]), max(w_in, canvas.shape[1]), 3), PAD_VALUE, dtype=np.uint8)
        big[: canvas.shape[0], : canvas.shape[1]] = canvas
        x0 = random.randint(0, big.shape[1] - w_in)
        y0 = random.randint(0, big.shape[0] - h_in)
        crop = big[y0:y0 + h_in, x0:x0 + w_in]
        if len(o_boxes):
            o_boxes = o_boxes.copy()
            o_boxes[:, [0, 2]] = (o_boxes[:, [0, 2]] - x0).clip(0, w_in)
            o_boxes[:, [1, 3]] = (o_boxes[:, [1, 3]] - y0).clip(0, h_in)
            keep = ((o_boxes[:, 2:] - o_boxes[:, :2]) > 1).all(1)
            o_boxes, o_labels = o_boxes[keep], o_labels[keep]
        img = (0.5 * img.astype(np.float32) + 0.5 * crop.astype(np.float32)).astype(np.uint8)
        return img, np.concatenate([boxes, o_boxes.astype(np.float32)], 0), np.concatenate([labels, o_labels], 0)

    def __getitem__(self, idx: int):
        if self.enable_mosaic and random.random() < self.aug.mosaic_prob:
            img, boxes, labels, meta = self._mosaic(idx)
            if random.random() < self.aug.mixup_prob and len(self.dataset) > 1:
                img, boxes, labels = self._mixup(img, boxes, labels)
            return self.post(img, boxes, labels, meta)
        return self.post(*self.dataset.load(idx))

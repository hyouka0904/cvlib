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
from typing import Any, Literal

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


def _shrink(image: np.ndarray, r: float) -> np.ndarray:
    """Resize by ``r``; a side never drops below one pixel (extremely long or tall images)."""
    h, w = image.shape[:2]
    return cv2.resize(image, (max(1, int(w * r)), max(1, int(h * r))), interpolation=cv2.INTER_LINEAR)


def letterbox(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Resize keeping aspect ratio, place at top-left of a padded canvas."""
    h, w = image.shape[:2]
    r = min(size[0] / h, size[1] / w)
    canvas = np.full((size[0], size[1], 3), PAD_VALUE, dtype=np.uint8)
    resized = _shrink(image, r)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return canvas, r


def stretch(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, tuple[float, float]]:
    """Resize to exactly ``size`` (H, W) without keeping the aspect ratio (DETR-style)."""
    h, w = image.shape[:2]
    out = cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    return out, (size[1] / w, size[0] / h)


def keep_ratio(image: np.ndarray, size: tuple[int, int], pad_value: Any = 0,
               size_divisor: int = 32) -> tuple[np.ndarray, tuple[float, float]]:
    """Scale the short side to ``size[0]`` unless the long side would exceed ``size[1]``
    (Faster R-CNN / FCOS style), then pad bottom-right to a multiple of ``size_divisor``."""
    h, w = image.shape[:2]
    short, max_long = size
    r = min(short / min(h, w), max_long / max(h, w))
    nw, nh = max(1, int(w * r)), max(1, int(h * r))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    d = max(1, size_divisor)
    ph, pw = -(-nh // d) * d, -(-nw // d) * d
    if (ph, pw) != (nh, nw):
        canvas = np.empty((ph, pw, 3), dtype=image.dtype)
        canvas[:] = np.asarray(pad_value, dtype=image.dtype)
        canvas[:nh, :nw] = resized
        resized = canvas
    return resized, (nw / w, nh / h)


def _resize_pil(image: np.ndarray, size: tuple[int, int], mode: str) -> np.ndarray:
    """Pillow's resize to ``(W, H)``: antialiased when shrinking, as ImageNet models are evaluated."""
    from PIL import Image

    return np.asarray(Image.fromarray(image).resize(size, getattr(Image.Resampling, mode.upper())))


def center_crop(image: np.ndarray, size: tuple[int, int], crop_ratio: float = 0.875,
                interpolation: str = "linear") -> tuple[np.ndarray, float]:
    """Classification evaluation resize: scale the short side to ``min(size) / crop_ratio`` and cut the centre
    ``size`` (H, W) out (the ImageNet "resize 256, crop 224" rule). ``interpolation``: ``linear`` (OpenCV, not
    antialiased), or ``bilinear`` / ``bicubic`` as Pillow does them (antialiased; what published ImageNet
    accuracies are measured with)."""
    h, w = image.shape[:2]
    r = (min(size) / crop_ratio) / min(h, w)
    nw, nh = max(size[1], int(round(w * r))), max(size[0], int(round(h * r)))
    resized = (cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR) if interpolation == "linear"
               else _resize_pil(image, (nw, nh), interpolation))
    y0, x0 = (nh - size[0]) // 2, (nw - size[1]) // 2
    return np.ascontiguousarray(resized[y0:y0 + size[0], x0:x0 + size[1]]), r


ResizeMode = Literal["letterbox", "stretch", "keep_ratio", "center_crop"]


def resize_image(image: np.ndarray, size: tuple[int, int], mode: str = "letterbox",
                 pad_value: Any = None, crop: dict[str, Any] | None = None) -> tuple[np.ndarray, tuple[float, float]]:
    """Resize for the network. Returns the image and ``(rx, ry)``: network pixels per original pixel.

    ``size`` is ``(H, W)`` for ``letterbox`` / ``stretch`` and ``(short side, max long side)`` for
    ``keep_ratio`` (output padded to a multiple of 32, so its size varies per image). ``crop``: options of
    :func:`center_crop`.
    """
    if mode == "letterbox":
        out, r = letterbox(image, size)
        return out, (r, r)
    if mode == "stretch":
        return stretch(image, size)
    if mode == "keep_ratio":
        return keep_ratio(image, size, 0 if pad_value is None else pad_value)
    if mode == "center_crop":  # classification only: the ratio does not map boxes (the crop has an offset)
        out, r = center_crop(image, size, **(crop or {}))
        return out, (r, r)
    raise ValueError(f"unknown resize mode '{mode}' (expected 'letterbox', 'stretch', 'keep_ratio' or "
                     "'center_crop')")


def _scale_boxes(boxes: np.ndarray, ratio: tuple[float, float]) -> np.ndarray:
    return boxes * np.array([ratio[0], ratio[1], ratio[0], ratio[1]], dtype=np.float32)


def augment_hsv(img: np.ndarray, hgain: float = 5, sgain: float = 30, vgain: float = 30) -> None:
    gains = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain]
    gains *= np.random.randint(0, 2, 3)
    gains = gains.astype(np.int16)
    values = np.arange(256, dtype=np.int16)
    table = np.stack([(values + gains[0]) % 180, np.clip(values + gains[1], 0, 255),
                      np.clip(values + gains[2], 0, 255)], 1).astype(np.uint8)[None]
    hsv = cv2.LUT(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), table)
    cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR, dst=img)


def _pad_meta(pad_value: Any) -> tuple[float, float, float]:
    """Per-channel (BGR) fill used when a batch of different-sized images is padded."""
    if pad_value is None:
        return (float(PAD_VALUE),) * 3
    v = np.broadcast_to(np.asarray(pad_value, dtype=np.float32), (3,))
    return (float(v[0]), float(v[1]), float(v[2]))


def _to_chw_float(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32)


class ValTransform:
    """Resize to ``size`` (letterbox or stretch). Returns ``(image CHW float32 BGR 0-255, boxes, labels, meta)``;
    ``meta["ratio"]`` is ``(rx, ry)``, mapping original coordinates to network coordinates."""

    def __init__(self, size: tuple[int, int] | int, resize: str = "letterbox", pad_value: Any = None) -> None:
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.resize = resize
        self.pad_value = pad_value

    def __call__(self, image, boxes, labels, meta):
        img, r = resize_image(image, self.size, self.resize, self.pad_value)
        meta = {**meta, "ratio": r, "pad_value": _pad_meta(self.pad_value)}
        return _to_chw_float(img), _scale_boxes(boxes, r), labels, meta


class TrainTransform:
    """HSV jitter, horizontal flip, resize (letterbox or stretch), and removal of tiny boxes."""

    def __init__(self, size: tuple[int, int] | int, aug: AugmentConfig | None = None,
                 resize: str = "letterbox", pad_value: Any = None) -> None:
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.aug = aug or AugmentConfig()
        self.resize = resize
        self.pad_value = pad_value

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
        img, r = resize_image(image, self.size, self.resize, self.pad_value)
        boxes = _scale_boxes(boxes, r)
        if len(boxes):
            wh = boxes[:, 2:] - boxes[:, :2]
            keep = (wh > self.aug.min_box_size).all(1)
            boxes, labels = boxes[keep], labels[keep]
        boxes, labels = boxes[: self.aug.max_labels], labels[: self.aug.max_labels]
        meta = {**meta, "ratio": r, "pad_value": _pad_meta(self.pad_value)}
        return _to_chw_float(img), boxes.astype(np.float32), labels, meta


def random_affine(
    img: np.ndarray, boxes: np.ndarray, out_size: tuple[int, int], degrees: float,
    translate: float, scales: tuple[float, float], shear: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random rotation / scale / shear / translation. Returns image, boxes and kept-index mask."""
    h_out, w_out = out_size
    M = random_affine_matrix(out_size, degrees, translate, scales, shear)
    img = cv2.warpAffine(img, M, dsize=(w_out, h_out), borderValue=(PAD_VALUE,) * 3)
    n = len(boxes)
    keep = np.ones(n, dtype=bool)
    if n:
        new = affine_boxes(boxes, M, out_size)
        wh = new[:, 2:] - new[:, :2]
        keep = (wh > 1).all(1)
        boxes = new.astype(np.float32)
    return img, boxes, keep


def random_affine_matrix(out_size: tuple[int, int], degrees: float, translate: float,
                         scales: tuple[float, float], shear: float) -> np.ndarray:
    """``2x3`` matrix of a random rotation (about the origin), scale, shear and translation."""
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
    return M


def affine_boxes(boxes: np.ndarray, M: np.ndarray, out_size: tuple[int, int]) -> np.ndarray:
    """Boxes enclosing the transformed corners of ``boxes``, clipped to ``out_size`` (H, W)."""
    n = len(boxes)
    corners = np.ones((4 * n, 3))
    corners[:, :2] = boxes[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(4 * n, 2)
    corners = (corners @ M.T).reshape(n, 8)
    xs, ys = corners[:, [0, 2, 4, 6]], corners[:, [1, 3, 5, 7]]
    new = np.stack([xs.min(1), ys.min(1), xs.max(1), ys.max(1)], 1)
    new[:, [0, 2]] = new[:, [0, 2]].clip(0, out_size[1])
    new[:, [1, 3]] = new[:, [1, 3]].clip(0, out_size[0])
    return new


# --------------------------------------------------------------------------- instance segmentation
@dataclass
class SegAugmentConfig:
    """Augmentations of the ``seg`` pipeline. Each one moves the image, the boxes and the instance
    polygons together; mosaic / mixup / multi-scale are not part of it."""

    hsv_prob: float = 1.0
    flip_prob: float = 0.5
    affine_prob: float = 0.5
    degrees: float = 10.0
    translate: float = 0.1
    scale: tuple[float, float] = (0.5, 1.5)
    shear: float = 2.0
    min_box_size: float = 2.0
    max_labels: int = 120

    @staticmethod
    def from_cfg(cfg: dict[str, Any] | None) -> SegAugmentConfig:
        cfg = dict(cfg or {})
        unsupported = sorted(set(cfg) & {"mosaic_prob", "mixup_prob", "mosaic_scale", "mixup_scale"})
        if any(float(cfg[k]) > 0 for k in unsupported if k.endswith("_prob")):
            raise ValueError(f"the 'seg' augment pipeline does not support {', '.join(unsupported)}: "
                             "mosaic and mixup are not implemented for masks; remove them from the recipe")
        for k in unsupported:
            cfg.pop(k)
        if "scale" in cfg:
            cfg["scale"] = tuple(cfg["scale"])
        return SegAugmentConfig(**cfg)


class SegTrainTransform:
    """Training transform for instance segmentation (``augment.pipeline: seg``).

    Takes the items of ``COCODetection(with_masks=True)``: HSV jitter, horizontal flip, resize and an
    optional random affine are applied to the image, the boxes and the polygons. Polygons are then
    rasterised at the network resolution, each instance's box is recomputed from its mask, and the masks
    are area-downsampled to ``mask_stride`` (the model's prototype stride). Instances that become too small
    are removed from boxes, labels, masks and ``has_mask`` together.

    Instances without a polygon (box-only annotations) keep their box and class; their mask is empty and
    ``has_mask`` is False, so the criterion leaves them out of the mask loss.

    Set ``strong = False`` for the final no-augmentation epochs (HSV and affine off, flip kept)."""

    def __init__(self, size: tuple[int, int] | int, aug: SegAugmentConfig | None = None,
                 resize: str = "letterbox", pad_value: Any = None, mask_stride: int = 4) -> None:
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.aug = aug or SegAugmentConfig()
        self.resize = resize
        self.pad_value = pad_value
        self.mask_stride = mask_stride
        self.strong = True

    def __call__(self, image, boxes, labels, meta):
        from cvlib.ops.masks import downsample, mask_box, rasterize

        meta = dict(meta)
        polygons = meta.pop("polygons", None)
        has_mask = meta.pop("has_mask", None)
        n = len(boxes)
        if polygons is None:
            polygons = [[] for _ in range(n)]
            has_mask = np.zeros(n, bool)
        polygons = [[q.astype(np.float32).copy() for q in parts] for parts in polygons]
        boxes = boxes.astype(np.float32).copy()
        image = image.copy()
        if self.strong and random.random() < self.aug.hsv_prob:
            augment_hsv(image)
        if random.random() < self.aug.flip_prob:
            image = image[:, ::-1].copy()
            w = image.shape[1]
            if n:
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
            for parts in polygons:
                for q in parts:
                    q[:, 0] = w - q[:, 0]
        img, r = resize_image(image, self.size, self.resize, self.pad_value)
        boxes = _scale_boxes(boxes, r)
        scale = np.array(r, np.float32)
        polygons = [[q * scale for q in parts] for parts in polygons]
        h, w = img.shape[:2]
        if self.strong and random.random() < self.aug.affine_prob:
            M = random_affine_matrix((h, w), self.aug.degrees, self.aug.translate, self.aug.scale, self.aug.shear)
            fill = _pad_meta(self.pad_value)
            img = cv2.warpAffine(img, M, dsize=(w, h), borderValue=fill)
            if n:
                boxes = affine_boxes(boxes, M, (h, w)).astype(np.float32)
            polygons = [[(q @ M[:, :2].T + M[:, 2]).astype(np.float32) for q in parts] for parts in polygons]
        ms = self.mask_stride
        masks = np.zeros((n, -(-h // ms), -(-w // ms)), np.uint8)
        keep = np.zeros(n, bool)
        for i in range(n):
            if has_mask[i]:
                full = rasterize(polygons[i], h, w)
                box = mask_box(full)
                if box is None:  # the whole instance left the image
                    continue
                boxes[i] = box
                masks[i] = downsample(full, ms)
            else:
                boxes[i, [0, 2]] = boxes[i, [0, 2]].clip(0, w)
                boxes[i, [1, 3]] = boxes[i, [1, 3]].clip(0, h)
            keep[i] = bool(((boxes[i, 2:] - boxes[i, :2]) > self.aug.min_box_size).all())
        idx = np.flatnonzero(keep)[: self.aug.max_labels]
        meta.update(ratio=r, pad_value=_pad_meta(self.pad_value), masks=masks[idx],
                    has_mask=np.asarray(has_mask, bool)[idx], mask_stride=ms)
        return _to_chw_float(img), boxes[idx], labels[idx], meta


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
        return _shrink(image, r), boxes * r, labels, meta

    def _mosaic(self, idx: int):
        canvas, boxes, labels, meta = self._mosaic_canvas(idx)
        img, boxes, keep = random_affine(
            canvas, boxes, self.size, self.aug.degrees, self.aug.translate, self.aug.mosaic_scale, self.aug.shear)
        return img, boxes[keep], labels[keep], meta

    def _mosaic_canvas(self, idx: int):
        """Four images (each resized to fit ``size``) around a random centre on a 2x canvas."""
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
        return canvas, boxes, labels, meta

    def _mixup(self, img, boxes, labels):
        j = random.randint(0, len(self.dataset) - 1)
        other, o_boxes, o_labels, _ = self.dataset.load(j)
        h_in, w_in = self.size
        jit = random.uniform(*self.aug.mixup_scale)
        flip = random.random() < 0.5
        r = min(h_in / other.shape[0], w_in / other.shape[1])
        canvas = np.full((h_in, w_in, 3), PAD_VALUE, dtype=np.uint8)
        resized = _shrink(other, r)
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
        img = (img & crop) + ((img ^ crop) >> 1)  # half of each, rounded down, without leaving uint8
        return img, np.concatenate([boxes, o_boxes.astype(np.float32)], 0), np.concatenate([labels, o_labels], 0)

    def __getitem__(self, idx: int):
        if self.enable_mosaic and random.random() < self.aug.mosaic_prob:
            img, boxes, labels, meta = self._mosaic(idx)
            if random.random() < self.aug.mixup_prob and len(self.dataset) > 1:
                img, boxes, labels = self._mixup(img, boxes, labels)
            return self.post(img, boxes, labels, meta)
        return self.post(*self.dataset.load(idx))


# --------------------------------------------------------------------------- DETR-style pipeline
# Photometric distortion, zoom-out and IoU crop follow the SSD-style ops of
# torchvision.transforms.v2 used by RT-DETR's COCO recipe, reimplemented with
# NumPy / OpenCV on BGR uint8 images.


@dataclass
class DETRAugmentConfig:
    photometric_prob: float = 0.5
    zoom_out_prob: float = 0.5
    zoom_out_side: tuple[float, float] = (1.0, 4.0)
    zoom_out_fill: int = 0
    iou_crop_prob: float = 0.8
    flip_prob: float = 0.5
    min_box_size: float = 1.0

    @staticmethod
    def from_cfg(cfg: dict[str, Any] | None) -> DETRAugmentConfig:
        cfg = dict(cfg or {})
        if "zoom_out_side" in cfg:
            cfg["zoom_out_side"] = tuple(cfg["zoom_out_side"])
        return DETRAugmentConfig(**cfg)


def photometric_distort(img: np.ndarray, p: float = 0.5) -> np.ndarray:
    """Random brightness, contrast, saturation, hue and channel permutation (SSD-style)."""
    x = img.astype(np.float32)

    def gray(a: np.ndarray) -> np.ndarray:
        return (0.114 * a[..., 0] + 0.587 * a[..., 1] + 0.299 * a[..., 2])[..., None]

    def contrast(a: np.ndarray) -> np.ndarray:
        f = random.uniform(0.5, 1.5)
        return np.clip(f * a + (1 - f) * gray(a).mean(), 0, 255)

    if random.random() < p:
        x = np.clip(x * random.uniform(0.875, 1.125), 0, 255)
    contrast_first = random.random() < 0.5
    if contrast_first and random.random() < p:
        x = contrast(x)
    if random.random() < p:
        f = random.uniform(0.5, 1.5)
        x = np.clip(f * x + (1 - f) * gray(x), 0, 255)
    if random.random() < p:
        hsv = cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + int(round(random.uniform(-0.05, 0.05) * 180))) % 180
        x = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    if not contrast_first and random.random() < p:
        x = contrast(x)
    if random.random() < p:
        x = x[..., np.random.permutation(3)]
    return np.ascontiguousarray(x.astype(np.uint8))


def zoom_out(img: np.ndarray, boxes: np.ndarray, side: tuple[float, float], fill: int):
    """Place the image at a random position on a larger canvas (``side`` x the original size)."""
    h, w = img.shape[:2]
    r = random.uniform(*side)
    ch, cw = int(h * r), int(w * r)
    top, left = int((ch - h) * random.random()), int((cw - w) * random.random())
    canvas = np.full((ch, cw, 3), fill, dtype=np.uint8)
    canvas[top:top + h, left:left + w] = img
    if len(boxes):
        boxes = boxes + np.array([left, top, left, top], dtype=np.float32)
    return canvas, boxes


def _iou_with_box(boxes: np.ndarray, box: np.ndarray) -> np.ndarray:
    lt = np.maximum(boxes[:, :2], box[:2])
    rb = np.minimum(boxes[:, 2:], box[2:])
    inter = np.clip(rb - lt, 0, None).prod(1)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(1)
    return inter / (area + (box[2:] - box[:2]).prod() - inter + 1e-9)


IOU_CROP_OPTIONS = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)


def iou_crop(img: np.ndarray, boxes: np.ndarray, labels: np.ndarray, trials: int = 40, max_rounds: int = 50,
             scale: tuple[float, float] = (0.3, 1.0), aspect: tuple[float, float] = (0.5, 2.0)):
    """SSD random crop: keep boxes whose centres fall inside a crop that overlaps some box by
    at least a randomly chosen IoU. Leaves the sample unchanged if it has no boxes."""
    if not len(boxes):
        return img, boxes, labels
    h, w = img.shape[:2]
    for _ in range(max_rounds):
        min_iou = random.choice(IOU_CROP_OPTIONS)
        if min_iou >= 1.0:
            return img, boxes, labels
        for _ in range(trials):
            nw = int(w * random.uniform(*scale))
            nh = int(h * random.uniform(*scale))
            if nh == 0 or not aspect[0] <= nw / nh <= aspect[1]:
                continue
            left, top = int((w - nw) * random.random()), int((h - nh) * random.random())
            right, bottom = left + nw, top + nh
            if left == right or top == bottom:
                continue
            c = (boxes[:, :2] + boxes[:, 2:]) / 2
            inside = (left < c[:, 0]) & (c[:, 0] < right) & (top < c[:, 1]) & (c[:, 1] < bottom)
            if not inside.any():
                continue
            crop = np.array([left, top, right, bottom], dtype=np.float32)
            if _iou_with_box(boxes[inside], crop).max() < min_iou:
                continue
            b = boxes[inside].copy()
            b[:, [0, 2]] = b[:, [0, 2]].clip(left, right) - left
            b[:, [1, 3]] = b[:, [1, 3]].clip(top, bottom) - top
            return img[top:bottom, left:right], b, labels[inside]
    return img, boxes, labels


class DETRTrainTransform:
    """Photometric distortion, zoom-out, IoU crop, flip and resize (stretch by default)."""

    def __init__(self, size: tuple[int, int] | int, aug: DETRAugmentConfig | None = None,
                 resize: str = "stretch", max_labels: int = 120) -> None:
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.aug = aug or DETRAugmentConfig()
        self.resize = resize
        self.max_labels = max_labels
        self.strong = True  # False in the final no-augmentation epochs (flip and resize only)

    def _sanitize(self, boxes: np.ndarray, labels: np.ndarray):
        if not len(boxes):
            return boxes, labels
        keep = ((boxes[:, 2:] - boxes[:, :2]) >= self.aug.min_box_size).all(1)
        return boxes[keep], labels[keep]

    def __call__(self, image, boxes, labels, meta):
        a = self.aug
        boxes = boxes.astype(np.float32)
        if self.strong and a.photometric_prob > 0:  # each sub-operation fires with this probability
            image = photometric_distort(image, p=a.photometric_prob)
        if self.strong and random.random() < a.zoom_out_prob:
            image, boxes = zoom_out(image, boxes, a.zoom_out_side, a.zoom_out_fill)
        if self.strong and random.random() < a.iou_crop_prob:
            image, boxes, labels = iou_crop(image, boxes, labels)
        boxes, labels = self._sanitize(boxes, labels)
        if random.random() < a.flip_prob:
            image = image[:, ::-1]
            if len(boxes):
                w = image.shape[1]
                boxes = boxes.copy()
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
        img, r = resize_image(np.ascontiguousarray(image), self.size, self.resize)
        boxes, labels = self._sanitize(_scale_boxes(boxes, r), labels)
        boxes, labels = boxes[: self.max_labels], labels[: self.max_labels]
        return _to_chw_float(img), boxes.astype(np.float32), labels, {**meta, "ratio": r}


# --------------------------------------------------------------------------- RTMDet pipeline
# Mosaic -> random resize -> random crop -> HSV -> flip -> pad -> cached mixup, and a
# large-scale-jitter second stage, following MMDetection's RTMDet recipe (Apache License 2.0),
# reimplemented with NumPy / OpenCV.


@dataclass
class RTMDetAugmentConfig:
    mosaic_prob: float = 1.0
    mixup_prob: float = 1.0
    hsv_prob: float = 1.0
    flip_prob: float = 0.5
    resize_ratio: tuple[float, float] = (0.1, 2.0)  # random resize range, relative to 2x size (stage 1) / size
    mixup_cache: int = 20  # recent stage-1 samples kept for mixup
    cache_random_pop: bool = True  # drop a random cached sample when full (False: the oldest)
    min_box_size: float = 0.0
    max_labels: int = 300
    crop_retries: int = 10  # re-crop when a crop loses every box (MMDetection: allow_negative_crop=False)

    @staticmethod
    def from_cfg(cfg: dict[str, Any] | None) -> RTMDetAugmentConfig:
        cfg = dict(cfg or {})
        if "resize_ratio" in cfg:
            cfg["resize_ratio"] = tuple(cfg["resize_ratio"])
        return RTMDetAugmentConfig(**cfg)


def _crop(img: np.ndarray, boxes: np.ndarray, labels: np.ndarray, size: tuple[int, int], min_size: float):
    h, w = img.shape[:2]
    y0 = random.randint(0, max(h - size[0], 0))
    x0 = random.randint(0, max(w - size[1], 0))
    crop = img[y0:y0 + size[0], x0:x0 + size[1]]
    if len(boxes):
        boxes = boxes - np.array([x0, y0, x0, y0], dtype=np.float32)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, crop.shape[1])
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, crop.shape[0])
        keep = ((boxes[:, 2:] - boxes[:, :2]) > min_size).all(1)
        boxes, labels = boxes[keep], labels[keep]
    return crop, boxes, labels


class RTMDetTrainDataset(MosaicDataset):
    """RTMDet training data. Stage 1 (``enable_mosaic``): mosaic on a 2x canvas, random resize
    (``resize_ratio`` x 2 x size), random crop to ``size``, HSV, flip, pad, then mixup with a recent sample.
    Stage 2: the same without mosaic / mixup, resize relative to ``size``."""

    def __init__(self, dataset: Any, size: tuple[int, int] | int, aug: RTMDetAugmentConfig) -> None:
        super().__init__(dataset, size, AugmentConfig(mosaic_prob=aug.mosaic_prob, mixup_prob=aug.mixup_prob), None)
        self.raug = aug
        self._cache: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def _stage(self, img, boxes, labels, base: tuple[int, int]):
        r = random.uniform(*self.raug.resize_ratio)
        scale = min(base[0] * r / img.shape[0], base[1] * r / img.shape[1])
        nh, nw = max(1, int(img.shape[0] * scale + 0.5)), max(1, int(img.shape[1] * scale + 0.5))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        rb = boxes * np.array([nw / img.shape[1], nh / img.shape[0]] * 2, dtype=np.float32) if len(boxes) else boxes
        for _ in range(max(1, self.raug.crop_retries)):
            out, ob, ol = _crop(resized, rb, labels, self.size, self.raug.min_box_size)
            if len(ob) or not len(rb):
                break
        out = out.copy()
        if random.random() < self.raug.hsv_prob:
            augment_hsv(out)
        if random.random() < self.raug.flip_prob:
            out = out[:, ::-1].copy()
            if len(ob):
                ob = ob.copy()
                ob[:, [0, 2]] = out.shape[1] - ob[:, [2, 0]]
        canvas = np.full((self.size[0], self.size[1], 3), PAD_VALUE, dtype=np.uint8)
        canvas[: out.shape[0], : out.shape[1]] = out
        return canvas, ob.astype(np.float32).reshape(-1, 4), ol

    def _mixup_cached(self, img, boxes, labels):
        self._cache.append((img, boxes, labels))
        if len(self._cache) > self.raug.mixup_cache:
            self._cache.pop(random.randrange(len(self._cache)) if self.raug.cache_random_pop else 0)
        if len(self._cache) <= 1 or random.random() >= self.raug.mixup_prob:
            return img, boxes, labels
        o_img, o_boxes, o_labels = self._cache[random.randrange(len(self._cache))]
        if not len(o_boxes):
            return img, boxes, labels
        if random.random() < 0.5:
            o_img = o_img[:, ::-1]
            o_boxes = o_boxes.copy()
            o_boxes[:, [0, 2]] = o_img.shape[1] - o_boxes[:, [2, 0]]
        mixed = (0.5 * img.astype(np.float32) + 0.5 * o_img.astype(np.float32)).astype(np.uint8)
        return mixed, np.concatenate([boxes, o_boxes], 0), np.concatenate([labels, o_labels], 0)

    def __getitem__(self, idx: int):
        if self.enable_mosaic:
            if random.random() < self.raug.mosaic_prob:
                img, boxes, labels, meta = self._mosaic_canvas(idx)
            else:
                img, boxes, labels, meta = self.dataset.load(idx)
            img, boxes, labels = self._stage(img, boxes, labels, (2 * self.size[0], 2 * self.size[1]))
            img, boxes, labels = self._mixup_cached(img, boxes, labels)
        else:
            img, boxes, labels, meta = self.dataset.load(idx)
            img, boxes, labels = self._stage(img, boxes, labels, self.size)
        boxes, labels = boxes[: self.raug.max_labels], labels[: self.raug.max_labels]
        return _to_chw_float(img), boxes, labels, {**meta, "ratio": (1.0, 1.0)}

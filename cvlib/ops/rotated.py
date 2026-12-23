"""Rotated boxes ``(cx, cy, w, h, angle)`` in pixels and radians. With y pointing down, the angle turns the width side
clockwise on the picture; the corners are ``c + R (+-w/2, +-h/2)`` with ``R = [[cos, -sin], [sin, cos]]`` (OpenCV's
``boxPoints``). The normal form has ``w >= h`` and an angle in [-pi/2, pi/2)."""

from __future__ import annotations

import cv2
import numpy as np


def normalize(boxes: np.ndarray) -> np.ndarray:
    """The normal form of ``[N, 5]`` boxes."""
    b = np.array(boxes, np.float32).reshape(-1, 5)
    swap = b[:, 2] < b[:, 3]
    b[swap, 2], b[swap, 3] = b[swap, 3], b[swap, 2].copy()
    b[swap, 4] += np.pi / 2
    b[:, 4] = (b[:, 4] + np.pi / 2) % np.pi - np.pi / 2
    return b


def corners(boxes: np.ndarray) -> np.ndarray:
    """``[N, 4, 2]`` corner points in order."""
    b = np.asarray(boxes, np.float64).reshape(-1, 5)
    c, s = np.cos(b[:, 4])[:, None], np.sin(b[:, 4])[:, None]
    x = b[:, 2:3] / 2 * np.array([[-1, 1, 1, -1]])
    y = b[:, 3:4] / 2 * np.array([[-1, -1, 1, 1]])
    return np.stack([b[:, :1] + x * c - y * s, b[:, 1:2] + x * s + y * c], 2)


def from_polygon(points: np.ndarray) -> np.ndarray:
    """The smallest rotated box around a polygon ``[K, 2]``, in normal form."""
    (cx, cy), (w, h), a = cv2.minAreaRect(np.asarray(points, np.float32).reshape(-1, 1, 2))
    return normalize(np.array([[cx, cy, w, h, np.deg2rad(a)]]))[0]


def rotated_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``[N, M]`` intersection over union."""
    a, b = np.asarray(a, np.float64).reshape(-1, 5), np.asarray(b, np.float64).reshape(-1, 5)
    out = np.zeros((len(a), len(b)), np.float32)
    if not len(a) or not len(b):
        return out
    pa, pb = corners(a), corners(b)
    lo = np.maximum(pa.min(1)[:, None], pb.min(1)[None])
    hi = np.minimum(pa.max(1)[:, None], pb.max(1)[None])
    area_a, area_b = a[:, 2] * a[:, 3], b[:, 2] * b[:, 3]
    for i, j in zip(*np.nonzero(((hi - lo) > 0).all(2))):
        inter = cv2.intersectConvexConvex(pa[i].astype(np.float32), pb[j].astype(np.float32))[0]
        union = area_a[i] + area_b[j] - inter
        out[i, j] = min(inter / union, 1.0) if union > 0 else 0.0
    return out


def rotated_nms(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, thr: float) -> np.ndarray:
    """Indices kept by class-wise greedy suppression, best score first."""
    keep = []
    for c in np.unique(labels):
        order = np.flatnonzero(labels == c)
        order = order[np.argsort(-scores[order], kind="stable")]
        while len(order):
            keep.append(order[0])
            order = order[1:][rotated_iou(boxes[order[0]], boxes[order[1:]])[0] <= thr]
    k = np.array(keep, int)
    return k[np.argsort(-scores[k], kind="stable")]

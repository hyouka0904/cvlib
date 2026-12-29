"""Shapes with corners: boxes, rotated boxes and polygons of the annotation store.

A ``rotated_box`` is ``[cx, cy, w, h, angle]`` in pixels and degrees. The angle turns the box clockwise on the picture;
``w`` runs along the direction of the angle. The store keeps a box as it was drawn (for text, ``w`` is the reading
direction); training files hold the normal form of :mod:`cvlib.ops.rotated`, whose longer side is ``w``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def box_corners(geometry: Sequence[float]) -> np.ndarray:
    """``[4, 2]`` corners of a rotated box: left top, right top, right bottom, left bottom before it was turned."""
    from cvlib.ops.rotated import corners

    cx, cy, w, h, deg = geometry
    return corners(np.array([[cx, cy, w, h, math.radians(deg)]]))[0]


def outline(a: dict[str, Any]) -> np.ndarray | None:
    """The corner points ``[K, 2]`` of a shape; ``None`` for a shape without an area."""
    g, kind = a["geometry"], a.get("shape_type", "bbox")
    if kind == "bbox":
        x, y, w, h = g
        return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)
    if kind == "rotated_box":
        return box_corners(g)
    if kind == "polygon" and len(g) >= 6:
        return np.asarray(g, float).reshape(-1, 2)
    return None


def quad_to_box(quad: np.ndarray, tolerance: float = 0.06) -> list[float] | None:
    """Four corners in reading order (left top first, clockwise) as a rotated box; ``None`` when they are not one:
    when a corner is farther than ``tolerance`` of the longer side from the box."""
    p = np.asarray(quad, float).reshape(-1, 2)
    if len(p) != 4:
        return None
    c = p.mean(0)
    along = (p[1] - p[0] + p[2] - p[3]) / 2
    down = (p[3] - p[0] + p[2] - p[1]) / 2
    w, h = float(np.hypot(*along)), float(np.hypot(*down))
    if min(w, h) <= 0:
        return None
    box = [float(c[0]), float(c[1]), w, h, math.degrees(math.atan2(along[1], along[0]))]
    if np.abs(box_corners(box) - p).max() > max(1.0, tolerance * max(w, h)):
        return None
    return [round(v, 2) for v in box]


def polygon_to_box(points: np.ndarray) -> list[float]:
    """The smallest rotated box around points, in normal form."""
    from cvlib.ops.rotated import from_polygon

    cx, cy, w, h, a = (float(v) for v in from_polygon(np.asarray(points, np.float32)))
    return [round(v, 2) for v in (cx, cy, w, h, math.degrees(a))]


def normal_box(geometry: Sequence[float]) -> list[float]:
    """A rotated box with its longer side first and an angle in [-90, 90)."""
    from cvlib.ops.rotated import normalize

    cx, cy, w, h, deg = geometry
    b = normalize(np.array([[cx, cy, w, h, math.radians(deg)]]))[0]
    return [round(float(v), 2) for v in (*b[:4], math.degrees(b[4]))]


def shape_mask(shapes: Sequence[dict[str, Any]], height: int, width: int) -> np.ndarray:
    """Pixels inside any of the shapes, ``bool [H, W]``."""
    from cvlib.ops.masks import rasterize

    out = np.zeros((height, width), bool)
    for a in shapes:
        p = outline(a)
        if p is not None:
            out |= rasterize([p.astype(np.float32)], height, width).astype(bool)
    return out


def mask_shape(mask: np.ndarray, kind: str) -> list[float] | None:
    """What an object's mask is as a shape of ``kind`` (``bbox``, ``polygon`` or ``rotated_box``): the outline of its
    largest part, its box, or the smallest rotated box around it. ``None`` for an empty mask."""
    from cvlib.ops.masks import mask_to_polygon

    poly, _ = mask_to_polygon(mask)
    if poly is None:
        return None
    p = np.asarray(poly).reshape(-1, 2)
    if kind == "polygon":
        return poly
    if kind == "rotated_box":
        return polygon_to_box(p)
    (x1, y1), (x2, y2) = p.min(0), p.max(0)
    return [round(float(v), 2) for v in (x1, y1, x2 - x1, y2 - y1)]


def polygon_area(points: Sequence[float]) -> float:
    """Area of a polygon given as flat ``[x1, y1, x2, y2, ...]`` (shoelace formula)."""
    xs, ys = points[0::2], points[1::2]
    n = len(xs)
    return abs(sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i] for i in range(n))) / 2


def shape_box(a: dict[str, Any]) -> list[float] | None:
    """The upright ``[x, y, w, h]`` box around a shape (None for tags and masks)."""
    g = a["geometry"]
    if a.get("shape_type", "bbox") in ("bbox", "keypoints"):
        return list(g)
    if a.get("shape_type") == "polygon" and len(g) >= 6:
        xs, ys = g[0::2], g[1::2]
        return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
    if a.get("shape_type") == "rotated_box":
        p = box_corners(g)
        (x1, y1), (x2, y2) = p.min(0).tolist(), p.max(0).tolist()
        return [x1, y1, x2 - x1, y2 - y1]
    return None


def shape_area(a: dict[str, Any]) -> float:
    g = a["geometry"]
    return polygon_area(g) if a.get("shape_type") == "polygon" else float(g[2] * g[3])


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two ``[x, y, w, h]`` boxes."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def join_parts(parts: list[np.ndarray]) -> np.ndarray | None:
    """One outline of an object that something in front of it cuts into several: each part is connected to the ones
    before it by a line without width between their nearest points."""
    if not parts:
        return None
    # all the same way round, so that the areas add up
    turn = [np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) for p in parts]
    parts = [p if t > 0 else p[::-1] for p, t in zip(parts, turn)]
    out = parts[0]
    for p in parts[1:]:
        d = ((out[:, None] - p[None]) ** 2).sum(-1)
        i, j = np.unravel_index(int(d.argmin()), d.shape)
        out = np.concatenate([out[:i + 1], p[j:], p[:j + 1], out[i:]])
    return out


def turned_box(points: np.ndarray) -> list[float]:
    """The rotated box of four corners, or the smallest one around other points."""
    box = quad_to_box(points)
    return normal_box(box) if box is not None else polygon_to_box(points)

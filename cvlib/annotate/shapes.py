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

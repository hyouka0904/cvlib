"""Synthetic "kites" with five keypoints (skeleton ``kite5``): the shape, its colours and how it is drawn.

Shared by ``scripts/make_synthetic_kpt.py`` (still images) and :mod:`cvlib.tracking.synthetic_pose` (videos), so
a keypoint model trained on the images sees the same kites in the videos. Coordinates follow cvlib's convention
(continuous pixels, ``(0, 0)`` = top-left image corner)."""

from __future__ import annotations

import cv2
import numpy as np

KEYPOINTS = ["top", "left", "right", "bottom", "centre"]
EDGES = [[0, 1], [0, 2], [1, 3], [2, 3], [0, 4], [4, 3]]
FLIP = [[1, 2]]
COLORS = [(255, 255, 255), (40, 40, 230), (230, 80, 30), (40, 200, 40), (30, 220, 230)]  # BGR
# kite shape in units of its size: (dx, dy) before rotation
SHAPE = np.array([[0.0, -1.0], [-0.55, -0.15], [0.75, 0.2], [0.1, 1.0], [0.0, 0.0]])


def category() -> dict:
    return {"id": 1, "name": "kite", "supercategory": "shape", "keypoints": KEYPOINTS,
            "skeleton": [[a + 1, b + 1] for a, b in EDGES], "flip_pairs": [[a + 1, b + 1] for a, b in FLIP],
            "sigmas": None}


def kite_points(cx: float, cy: float, size: float, angle: float) -> np.ndarray:
    """The five keypoints ``[5, 2]`` of a kite centred at ``(cx, cy)``."""
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return (SHAPE * [size * 0.8, size]) @ rot.T + [cx, cy]


def draw_kite(img: np.ndarray, pts: np.ndarray) -> None:
    """Grey edges, then a dot of each keypoint's colour centred on its continuous coordinate (in place)."""
    for i, j in EDGES:
        p, q = pts[i] * 16, pts[j] * 16  # sub-pixel line ends (shift=4)
        cv2.line(img, tuple(int(round(v)) for v in p - 8), tuple(int(round(v)) for v in q - 8), (150, 150, 150),
                 2, cv2.LINE_AA, shift=4)
    for k, p in enumerate(pts):
        c = (p - 0.5) * 16
        cv2.circle(img, (int(round(c[0])), int(round(c[1]))), 3 * 16, COLORS[k], -1, cv2.LINE_AA, shift=4)


def kite_box(pts: np.ndarray, w: int, h: int, margin: float = 4.0) -> tuple[float, float, float, float]:
    """The ground-truth box ``x0, y0, x1, y1`` of a kite: its points widened by ``margin``, clipped to the image."""
    x0, y0 = np.clip(pts.min(0) - margin, 0, [w, h])
    x1, y1 = np.clip(pts.max(0) + margin, 0, [w, h])
    return float(x0), float(y0), float(x1), float(y1)

"""IoU cost matrices and thresholded linear assignment."""

from __future__ import annotations

import numpy as np

BLOCKED = 1e6  # cost of a pair that may never match (different classes)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in ``a`` [N, 4] with every box in ``b`` [M, 4] (xyxy)."""
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_a = np.prod(np.clip(a[:, 2:] - a[:, :2], 0, None), axis=1)
    area_b = np.prod(np.clip(b[:, 2:] - b[:, :2], 0, None), axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def gate_classes(cost: np.ndarray, track_labels: np.ndarray, det_labels: np.ndarray) -> np.ndarray:
    """Block pairs of different classes."""
    if cost.size:
        cost = np.where(np.asarray(track_labels)[:, None] != np.asarray(det_labels)[None, :], BLOCKED, cost)
    return cost


def linear_assignment(cost: np.ndarray, thresh: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Minimum-cost matching keeping pairs with ``cost <= thresh``.

    Returns ``(matches, unmatched rows, unmatched columns)``."""
    from scipy.optimize import linear_sum_assignment

    n, m = cost.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    # pairs above the threshold must not take part, or they could push a valid pair out of the optimum
    c = np.where(cost > thresh, thresh + 1.0, cost)
    rows, cols = linear_sum_assignment(c)
    matches = [(int(r), int(k)) for r, k in zip(rows, cols) if cost[r, k] <= thresh]
    mr = {r for r, _ in matches}
    mc = {k for _, k in matches}
    return matches, [r for r in range(n) if r not in mr], [k for k in range(m) if k not in mc]

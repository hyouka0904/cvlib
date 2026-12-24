"""How near a reconstructed surface is to the real one: Chamfer distance, F-score and normal consistency.

Both surfaces become points, spread evenly over them; the distance from each point to the nearest one of the other
side is all that is measured. The numbers therefore depend on the number of points, on the unit and on whether the
shapes were aligned first: :class:`Protocol` says these things and goes into every record.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from cvlib.scene import SceneError
from cvlib.scene.shapes import Shape, sample

ALIGN = ("none", "rigid", "similarity")


@dataclass(frozen=True)
class Protocol:
    """``threshold``: of the F-score, in the unit of the reference; else ``relative`` times the diagonal of its box.
    ``align``: ``rigid`` turns and moves the result onto the reference, ``similarity`` also scales it (ICP; the result
    has to face roughly the same way already)."""

    points: int = 100_000
    threshold: float | None = None
    relative: float = 0.01
    align: str = "none"
    seed: int = 0
    unit: str = ""

    def text(self) -> str:
        limit = f"{self.relative * 100:g}% of the size"
        if self.threshold is not None:
            limit = f"{self.threshold:g} {self.unit}".strip()
        how = "not aligned" if self.align == "none" else f"{self.align} alignment"
        unit = f", in {self.unit}" if self.unit and self.threshold is None else ""
        return f"threshold {limit}, {self.points} points, {how}{unit}"


def _umeyama(a: np.ndarray, b: np.ndarray, scale: bool) -> np.ndarray:
    """The 4 x 4 that brings points ``a`` nearest to ``b``."""
    ma, mb = a.mean(0), b.mean(0)
    x, y = a - ma, b - mb
    u, d, vt = np.linalg.svd(y.T @ x / len(a))
    s = np.array([1, 1, np.sign(np.linalg.det(u) * np.linalg.det(vt))])
    r = u @ np.diag(s) @ vt
    k = float((d * s).sum() / max((x**2).sum() / len(a), 1e-300)) if scale else 1.0
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = k * r, mb - k * r @ ma
    return m


def _apply(m: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ m[:3, :3].T + m[:3, 3]


def _slide(a: np.ndarray, b: np.ndarray, n: np.ndarray, scale: bool) -> np.ndarray:
    """The small motion of ``a`` after which its points lie on the planes through ``b`` with normals ``n``."""
    c = a.mean(0)
    x = a - c
    rows = np.concatenate([np.cross(x, n), n, *([(n * x).sum(1, keepdims=True)] if scale else [])], 1)
    s, *_ = np.linalg.lstsq(rows, (n * (b - a)).sum(1), rcond=1e-6)
    w = np.clip(s[:3], -0.5, 0.5)
    angle = np.linalg.norm(w)
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / max(angle, 1e-300)
    r = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
    if scale:
        r = r * np.clip(1 + s[6], 0.5, 2)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, c + s[3:6] - r @ c
    return m


def align(pred: np.ndarray, ref: np.ndarray, scale: bool, normals: np.ndarray | None = None) -> np.ndarray:
    """ICP with the nearest 90 % of the pairs in both directions, from where the shape is and from the middle of the
    reference; the better end counts. ``normals`` of the reference make it faster and more exact."""
    rng = np.random.default_rng(0)
    a = pred[rng.choice(len(pred), min(len(pred), 10_000), False)]
    keep = rng.choice(len(ref), min(len(ref), 10_000), False)
    b, n = ref[keep], None if normals is None else normals[keep]
    tree = cKDTree(b)
    middle = np.eye(4)
    k = 1.0
    if scale:
        k = float(np.sqrt(((b - b.mean(0)) ** 2).sum() / len(b) / max(((a - a.mean(0)) ** 2).sum() / len(a), 1e-300)))
    middle[:3, :3] *= k
    middle[:3, 3] = b.mean(0) - k * a.mean(0)
    best: tuple[float, np.ndarray] = (np.inf, np.eye(4))
    for m in (np.eye(4), middle):
        last, slow = np.inf, 0
        for step in range(300):
            p = _apply(m, a)
            d, i = tree.query(p, workers=-1)
            e, j = cKDTree(p).query(b, workers=-1)
            w = np.concatenate([d, e])
            error = float(np.sort(w)[: int(0.9 * len(w))].mean())
            if error < best[0]:
                best = (error, m)
            slow = slow + 1 if error > last * (1 - 1e-4) else 0
            if slow > 4 or not np.isfinite(error):
                break
            last = min(error, last)
            near = w <= np.quantile(w, 0.9)
            y = np.concatenate([b[i], b])[near]
            if n is not None and step >= 5:
                m = _slide(np.concatenate([p, p[j]])[near], y, np.concatenate([n[i], n])[near], scale) @ m
            else:
                m = _umeyama(np.concatenate([a, a[j]])[near], y, scale)
    return best[1]


def compare(pred: Shape, ref: Shape, protocol: Protocol | None = None) -> dict[str, Any]:
    """``accuracy``: mean distance from the result to the reference; ``completeness``: the other way round;
    ``chamfer``: their average; ``chamfer_sq``: the sum of the mean squared distances, as many papers define it;
    ``precision``, ``recall`` and ``f_score`` at the threshold; ``normals``: mean \\|cosine\\| between the normals of
    nearest points (``None`` without normals); ``floor``: the chamfer of two different sets of points of the reference
    itself, below which nothing can be told."""
    c = protocol or Protocol()
    if c.align not in ALIGN:
        raise SceneError(f"align is one of {', '.join(ALIGN)}")
    if not 100 <= c.points <= 5_000_000:
        raise SceneError("points must be between 100 and 5000000")
    q, qn, _ = sample(ref, c.points, c.seed)
    p, pn, _ = sample(pred, c.points, c.seed + 1)
    size = float(np.linalg.norm(np.ptp(q, 0)))
    limit = c.threshold if c.threshold is not None else c.relative * size
    if not limit > 0:
        raise SceneError("the threshold must be positive")
    m = np.eye(4)
    if c.align != "none":
        m = align(p, q, c.align == "similarity", qn)
        p = _apply(m, p)
        if pn is not None:
            pn = pn @ m[:3, :3].T
            pn = pn / np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-300)
    tree = cKDTree(q)
    a, i = tree.query(p, workers=-1)
    b, j = cKDTree(p).query(q, workers=-1)
    precision, recall = float((a <= limit).mean()), float((b <= limit).mean())
    normals = None
    if pn is not None and qn is not None:
        qn = qn / np.maximum(np.linalg.norm(qn, axis=1, keepdims=True), 1e-300)
        pn = pn / np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-300)
        normals = float((np.abs((pn * qn[i]).sum(1)).mean() + np.abs((qn * pn[j]).sum(1)).mean()) / 2)
    other, _, _ = sample(ref, c.points, c.seed + 2)
    floor = float(tree.query(other, workers=-1)[0].mean()) if ref.kind == "mesh" else 0.0
    return {"chamfer": float(a.mean() + b.mean()) / 2, "accuracy": float(a.mean()), "completeness": float(b.mean()),
            "chamfer_sq": float((a**2).mean() + (b**2).mean()), "precision": precision, "recall": recall,
            "f_score": 2 * precision * recall / (precision + recall) if precision + recall else 0.0, "normals": normals,
            "threshold": limit, "size": size, "floor": floor, "points": [len(p), len(q)], "transform": m.tolist(),
            "protocol": asdict(c)}

"""3-D files as the browser gets them: little-endian arrays behind a JSON header, thinned out when they are too large.

``b"CVS1"``, the length of the header (uint32), the header (JSON, filled up with spaces to a multiple of 4), the arrays.
The header: ``kind`` (``points``, ``mesh``, ``splats``), ``name``, ``count`` and ``total`` (points or splats; for a
mesh its triangles), ``shown`` (``all``, ``part`` or ``surface points`` of a mesh), ``center``, ``radius``, ``note`` and
``arrays`` (``{name: [type, offset, length]}``, offsets from the end of the header).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from cvlib.scene.shapes import Shape, sample

LIMITS = {"points": 1_500_000, "splats": 600_000, "mesh": 1_000_000}


def pack(s: Shape, limit: int = 0, name: str = "") -> bytes:
    kind = s.kind
    most = LIMITS[kind] if limit <= 0 else min(limit, LIMITS[kind])
    total = len(s.faces) if kind == "mesh" else len(s.vertices)  # type: ignore[arg-type]
    arrays: dict[str, np.ndarray] = {}
    shown = "all" if total <= most else "part"
    if kind == "splats":
        sp = s.splats or {}
        keep = np.arange(total)
        if shown == "part":  # what is large and solid counts most
            weight = sp["opacity"] * np.sort(sp["scales"], 1)[:, 1:].prod(1)
            keep = np.sort(np.argpartition(-np.nan_to_num(weight), most)[:most])
        xyz = s.vertices[keep]
        rgb = s.colors[keep] if s.colors is not None else np.full((len(keep), 3), 128, np.uint8)
        alpha = np.clip(sp["opacity"][keep] * 255 + 0.5, 0, 255).astype(np.uint8)
        arrays = {"position": xyz.astype("<f4"), "color": np.column_stack([rgb, alpha]),
                  "covariance": _covariance(sp["scales"][keep], sp["rotations"][keep]).astype("<f4")}
    elif kind == "mesh" and shown == "all":
        xyz = s.vertices
        arrays = {"position": xyz.astype("<f4"), "index": s.faces.astype("<u4")}  # type: ignore[union-attr]
        if s.colors is not None:
            arrays["color"] = s.colors
    else:
        if kind == "mesh":
            shown = "surface points"
        if kind == "mesh" or shown == "part":
            xyz, normals, colors = sample(s, most)
        else:
            xyz, normals, colors = s.vertices, s.normals, s.colors
        arrays = {"position": xyz.astype("<f4")}
        if colors is not None:
            arrays["color"] = np.asarray(colors, np.uint8)
        elif normals is not None:  # shaded, or a surface without colours would be one flat patch
            n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            light = 70 + 160 * np.abs(n @ np.array([0.36, -0.48, 0.8]))
            arrays["color"] = np.repeat(light[:, None], 3, 1).astype(np.uint8)
    center, radius = extent(xyz)
    count = len(arrays["index"]) if "index" in arrays else len(xyz)
    return _write({"kind": kind, "name": name, "count": count, "total": total, "shown": shown, "note": s.note,
                   "center": center.tolist(), "radius": radius}, arrays)


def extent(xyz: np.ndarray) -> tuple[np.ndarray, float]:
    """Centre and radius without a few points far away, which every reconstruction has."""
    if not len(xyz):
        return np.zeros(3), 1.0
    some = xyz[:: max(1, len(xyz) // 200_000)]
    lo, hi = np.percentile(some, [1, 99], axis=0) if len(some) > 100 else (some.min(0), some.max(0))
    return (lo + hi) / 2, float(max(np.linalg.norm(hi - lo) / 2, 1e-6))


def _covariance(scale: np.ndarray, q: np.ndarray) -> np.ndarray:
    """xx, xy, xz, yy, yz, zz of every Gaussian."""
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q.T
    r = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    m = r * scale[:, None]
    c = m @ m.transpose(0, 2, 1)
    return c[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]


def _write(head: dict[str, Any], arrays: dict[str, np.ndarray]) -> bytes:
    parts, at, table = [], 0, {}
    for k, a in arrays.items():
        a = np.ascontiguousarray(a)
        data = a.tobytes()
        table[k] = [{"f": "f4", "u": f"u{a.dtype.itemsize}"}[a.dtype.kind], at, a.size]
        data += b"\0" * (-len(data) % 4)
        parts.append(data)
        at += len(data)
    text = json.dumps({**head, "arrays": table}).encode()
    text += b" " * (-len(text) % 4)
    return b"CVS1" + len(text).to_bytes(4, "little") + text + b"".join(parts)

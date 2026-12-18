"""Drawing helpers."""

from __future__ import annotations

import cv2
import numpy as np


def _color(label: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(label * 7919 + 13)
    return tuple(int(c) for c in rng.integers(64, 256, 3))


def draw_detections(image: np.ndarray, det, class_names: list[str] | None = None,
                    polygons: list | None = None) -> np.ndarray:
    """Boxes and labels; with ``polygons`` (one flat ``[x1, y1, ...]`` list or None per detection, original
    pixels) each instance's outline is also filled semi-transparently."""
    out = image.copy()
    if polygons:
        overlay = out.copy()
        for poly, label in zip(polygons, det.labels.tolist()):
            if poly:
                pts = np.round(np.asarray(poly, np.float32).reshape(-1, 2)).astype(np.int32)
                cv2.fillPoly(overlay, [pts], _color(int(label)))
        out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    for box, score, label in zip(det.boxes.tolist(), det.scores.tolist(), det.labels.tolist()):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        c = _color(int(label))
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        name = class_names[int(label)] if class_names else str(int(label))
        cv2.putText(out, f"{name} {score:.2f}", (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    return out


def video_writer(path, fps: float, size: tuple[int, int]):
    """H.264 when OpenCV has it (plays in browsers), else MPEG-4 Part 2. ``size`` is (width, height)."""
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"cannot write video {path}")

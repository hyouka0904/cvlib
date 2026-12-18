"""Drawing helpers."""

from __future__ import annotations

import cv2
import numpy as np


def _color(label: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(label * 7919 + 13)
    return tuple(int(c) for c in rng.integers(64, 256, 3))


def draw_detections(image: np.ndarray, det, class_names: list[str] | None = None) -> np.ndarray:
    out = image.copy()
    for box, score, label in zip(det.boxes.tolist(), det.scores.tolist(), det.labels.tolist()):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        c = _color(int(label))
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        name = class_names[int(label)] if class_names else str(int(label))
        cv2.putText(out, f"{name} {score:.2f}", (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    return out

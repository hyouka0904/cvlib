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


def _label(out: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int], scale: float = 0.5) -> None:
    """Text on a filled background, kept inside the image."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    h, w = out.shape[:2]
    x = int(min(max(x, 0), max(w - tw - 2, 0)))
    y = int(min(max(y, th + 2), h - base - 1))
    cv2.rectangle(out, (x, y - th - 2), (x + tw + 2, y + base), color, -1)
    cv2.putText(out, text, (x + 1, y - 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)


def draw_classification(image: np.ndarray, result: dict) -> np.ndarray:
    """The whole-image class (``result["name"]``, ``result["score"]``) as a banner in the top-left corner."""
    out = image.copy()
    scale = max(0.4, min(out.shape[:2]) / 400)
    text = f"{result.get('name', result.get('label'))} {float(result.get('score', 0)):.2f}"
    _label(out, text, 2, 2 + int(20 * scale), _color(int(result.get("label", 0))), scale)
    return out


def draw_box_classifications(image: np.ndarray, items: list[dict]) -> np.ndarray:
    """Detections with the class of their crop. Each item: ``box`` (original pixels), ``index`` (detection
    number), ``det_name``, ``det_score`` and, unless the crop was skipped, ``cls_name``, ``cls_score``,
    ``cls_label``. The label reads ``#n det score > cls score`` with n = index + 1 (the GUI's # column;
    the JSON keeps the 0-based detection index)."""
    out = image.copy()
    h, w = out.shape[:2]
    for it in items:
        box = it.get("box")
        if box is None or not all(np.isfinite(box)):  # an invalid detection has no place to draw
            continue
        # far-away corners would overflow OpenCV's int coordinates: clamp just outside the image
        x1, x2 = (int(round(min(max(v, -w), 2 * w))) for v in (box[0], box[2]))
        y1, y2 = (int(round(min(max(v, -h), 2 * h))) for v in (box[1], box[3]))
        cls = it.get("cls_label")
        c = _color(int(cls)) if cls is not None else (160, 160, 160)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        text = f"#{it['index'] + 1} {it.get('det_name', '')} {float(it.get('det_score', 0)):.2f}"
        text += (f" > {it['cls_name']} {float(it['cls_score']):.2f}" if cls is not None
                 else f" > skipped ({it.get('skip_reason', '')})")
        _label(out, text, x1, y1 - 2, c, 0.4)
    return out


def video_writer(path, fps: float, size: tuple[int, int]):
    """H.264 when OpenCV has it (plays in browsers), else MPEG-4 Part 2. ``size`` is (width, height)."""
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"cannot write video {path}")

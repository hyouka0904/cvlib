"""Drawing helpers."""

from __future__ import annotations

import functools
import os
import sys
import tempfile

import cv2
import numpy as np


def _color(label: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(label * 7919 + 13)
    return tuple(int(c) for c in rng.integers(64, 256, 3))


def _corners(box, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Pixel corners of a finite ``[x1, y1, x2, y2]`` box; far-away ones, which would overflow OpenCV's int
    coordinates, are clamped just outside the image."""
    h, w = shape[:2]
    x1, x2 = (int(round(min(max(v, -w), 2 * w))) for v in (box[0], box[2]))
    y1, y2 = (int(round(min(max(v, -h), 2 * h))) for v in (box[1], box[3]))
    return x1, y1, x2, y2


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
        if not all(np.isfinite(box)):  # an invalid detection has no place to draw
            continue
        x1, y1, x2, y2 = _corners(box, out.shape)
        c = _color(int(label))
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        name = class_names[int(label)] if class_names and 0 <= int(label) < len(class_names) else str(int(label))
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
    for it in items:
        box = it.get("box")
        if box is None or not all(np.isfinite(box)):  # an invalid detection has no place to draw
            continue
        x1, y1, x2, y2 = _corners(box, out.shape)
        cls = it.get("cls_label")
        c = _color(int(cls)) if cls is not None else (160, 160, 160)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        text = f"#{it['index'] + 1} {it.get('det_name', '')} {float(it.get('det_score', 0)):.2f}"
        text += (f" > {it['cls_name']} {float(it['cls_score']):.2f}" if cls is not None
                 else f" > skipped ({it.get('skip_reason', '')})")
        _label(out, text, x1, y1 - 2, c, 0.4)
    return out


KPT_COLORS = [(255, 255, 255), (40, 40, 230), (230, 80, 30), (40, 200, 40), (30, 220, 230), (200, 60, 200),
              (0, 140, 255), (255, 200, 0), (120, 255, 120), (180, 120, 60)]


def draw_keypoints(image: np.ndarray, instances: list[dict], edges: list[list[int]], conf_thr: float = 0.0,
                   names: list[str] | None = None) -> np.ndarray:
    """Skeletons. Each instance: ``keypoints`` ``[[x, y, score], ...]`` (original continuous pixels), optional
    ``box`` ``[x, y, w, h]``, ``label`` text and ``color`` (BGR; default: one per instance). Points under
    ``conf_thr`` and their edges are not drawn."""
    out = image.copy()
    h, w = out.shape[:2]
    lw = max(1, int(round(min(h, w) / 300)))
    r = max(2, lw + 1)

    def pix(p: list[float]) -> tuple[int, int]:  # continuous coordinate -> pixel index, clamped near the image
        return (int(np.floor(min(max(p[0], -w), 2 * w))), int(np.floor(min(max(p[1], -h), 2 * h))))

    for n, inst in enumerate(instances):
        kps = inst.get("keypoints") or []
        box = inst.get("box")
        c = tuple(inst["color"]) if inst.get("color") is not None else _color(n + 1)
        if box is not None and all(np.isfinite(box)):
            x, y, bw, bh = box
            cv2.rectangle(out, pix([x, y]), pix([x + bw, y + bh]), c, lw)
            if inst.get("label"):
                _label(out, str(inst["label"]), int(x), int(y) - 2, c, 0.4)
        ok = [len(p) >= 2 and np.isfinite(p[0]) and np.isfinite(p[1]) and (len(p) < 3 or p[2] >= conf_thr)
              for p in kps]
        for a, b in edges:
            if a < len(kps) and b < len(kps) and ok[a] and ok[b]:
                cv2.line(out, pix(kps[a]), pix(kps[b]), c, lw, cv2.LINE_AA)
        for j, p in enumerate(kps):
            if ok[j]:
                cv2.circle(out, pix(p), r, KPT_COLORS[j % len(KPT_COLORS)], -1, cv2.LINE_AA)
                cv2.circle(out, pix(p), r, (0, 0, 0), 1, cv2.LINE_AA)
    return out


@functools.lru_cache(maxsize=1)
def _has_h264() -> bool:
    """Whether OpenCV can write H.264 here. Asked once and without its messages: a log that says ERROR although the
    video is written in the other format looks like a failed run."""
    sys.stderr.flush()
    keep = os.dup(2)
    try:
        with tempfile.TemporaryDirectory() as d, open(os.devnull, "wb") as null:
            os.dup2(null.fileno(), 2)
            writer = cv2.VideoWriter(os.path.join(d, "a.mp4"), cv2.VideoWriter_fourcc(*"avc1"), 25.0, (320, 240))
            ok = writer.isOpened()
            writer.release()
            return ok
    finally:
        os.dup2(keep, 2)
        os.close(keep)


def video_writer(path, fps: float, size: tuple[int, int]):
    """H.264 when OpenCV has it (plays in browsers), else MPEG-4 Part 2. ``size`` is (width, height)."""
    for codec in ("avc1", "mp4v") if _has_h264() else ("mp4v",):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"cannot write video {path}")

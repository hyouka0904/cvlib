"""Classification reports shared by the kits that name what happens in a clip or a sequence, and reading clips."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def class_report(probs: np.ndarray, labels: np.ndarray, names: list[str]
                 ) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """``(metrics, tables)``: top-1 (and top-5 from six classes), mean class accuracy, and what is confused."""
    pred = probs.argmax(1)
    ok = pred == labels
    seen = sorted(set(labels.tolist()))
    metrics = {"top1": float(ok.mean()), "mean_class": float(np.mean([ok[labels == c].mean() for c in seen]))}
    if len(names) > 5:
        top = np.argsort(-probs, 1)[:, :5]
        metrics["top5"] = float((top == labels[:, None]).any(1).mean())
    rows = [[names[c], int((labels == c).sum()), float(ok[labels == c].mean()),
             float(ok[pred == c].mean()) if (pred == c).any() else None] for c in seen]
    wrong = Counter((int(a), int(b)) for a, b in zip(labels[~ok], pred[~ok]))
    tables = [{"title": "per_class", "columns": ["class", "samples", "recall", "precision"], "rows": rows}]
    if wrong:
        tables.append({"title": "confused", "columns": ["class", "predicted", "samples"],
                       "rows": [[names[a], names[b], n] for (a, b), n in wrong.most_common(20)]})
    return metrics, tables


def score_table(probs: np.ndarray, names: list[str], n: int = 10) -> dict[str, Any]:
    order = np.argsort(-probs)[:n]
    return {"title": "scores", "columns": ["class", "score"],
            "rows": [[names[i], round(float(probs[i]), 4)] for i in order]}


def video_info(path: str | Path) -> tuple[int, float]:
    """``(frames, frames per second)``; a file that cannot be opened raises :class:`ValueError`."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot read the video {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        return max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0), fps if fps and fps > 0 else 25.0
    finally:
        cap.release()


FAR = 120  # frames from the start; nearer ones are not worth a seek


@lru_cache(maxsize=4096)
def _seeks_right(path: str, _: float) -> bool:
    """Whether a seek in this file lands on the frame that decoding from the start gives: not so in some codecs."""
    probes, seen = (FAR - 1, FAR // 2 + 3), {}
    cap = cv2.VideoCapture(path)
    try:
        for i in range(FAR):
            if not cap.grab():
                return False
            if i in probes:
                seen[i] = cap.retrieve()[1]
        for i in probes:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok or not np.array_equal(frame, seen[i]):
                return False
        return True
    finally:
        cap.release()


def read_frames(path: str | Path, positions: list[int]) -> list[np.ndarray]:
    """The frames at ``positions`` (ascending); past the end of the video its last frame is repeated. Jumps to the first
    one when that is far into a file whose seeks were found to be exact, else reads from the start."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot read the video {path}")
    want, got, last, i = set(positions), {}, None, 0
    try:
        if positions[0] >= FAR and _seeks_right(str(path), Path(path).stat().st_mtime):
            cap.set(cv2.CAP_PROP_POS_FRAMES, positions[0])
            ok, frame = cap.read()
            if ok:
                got[positions[0]], last, i = frame, frame, positions[0] + 1
            else:  # past the end
                cap.release()
                cap = cv2.VideoCapture(str(path))
        while i <= positions[-1] and cap.grab():
            if i in want or i == positions[-1]:
                ok, frame = cap.retrieve()
                if ok:
                    got[i] = last = frame
            i += 1
        if last is None and i:  # shorter than the first position
            cap.release()
            cap = cv2.VideoCapture(str(path))
            while cap.grab():
                ok, frame = cap.retrieve()
                last = frame if ok else last
    finally:
        cap.release()
    if last is None:
        raise ValueError(f"the video {path} has no readable frame")
    out, before = [], None
    for p in positions:
        before = got.get(p, before if before is not None else last)
        out.append(before)
    return out


def caption(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    f = max(0.45, image.shape[1] / 900)
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, f, 1)
    cv2.rectangle(out, (0, 0), (w + 12, h + 14), (20, 20, 20), -1)
    cv2.putText(out, text, (6, h + 6), cv2.FONT_HERSHEY_SIMPLEX, f, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def filmstrip(frames: list[np.ndarray], n: int = 4, side: int = 200) -> np.ndarray:
    pick = [frames[round(i * (len(frames) - 1) / max(n - 1, 1))] for i in range(n)]
    f = side / max(max(p.shape[:2]) for p in pick)
    tiles = []
    for p in pick:
        p = cv2.resize(p, (max(1, round(p.shape[1] * f)), max(1, round(p.shape[0] * f))))
        tiles.append(cv2.copyMakeBorder(p, 0, side - p.shape[0], 0, 4, cv2.BORDER_CONSTANT))
    return np.concatenate(tiles, 1)


def windows(path: str | Path, length: int) -> Iterator[tuple[int, list[np.ndarray]]]:
    """Consecutive stretches of ``length`` frames; the last one may be shorter."""
    from cvlib.kits.base import read_video

    part: list[np.ndarray] = []
    start = 0
    for i, _, frame in read_video(path):
        part.append(frame)
        if len(part) == length:
            yield start, part
            part, start = [], i + 1
    if part:
        yield start, part

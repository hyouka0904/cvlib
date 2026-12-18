"""Video items: reading frames and the keyframe model of tracks.

A video stores only keyframes: annotations with a ``track_id`` and the ``frame`` they were set on.
Between two keyframes of a track the box moves linearly; after the last keyframe it stays where it
is until the end of the video. A keyframe whose attributes hold ``"_outside": true`` ends the track
at that frame (the object left the view); a later keyframe brings it back. Annotations without a
``track_id`` exist on their own frame only, and image tags (frame 0) apply to the whole video.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
OUTSIDE = "_outside"


def is_outside(a: dict[str, Any]) -> bool:
    return bool((a.get("attributes") or {}).get(OUTSIDE))


def video_info(path: str | Path) -> tuple[int, int, int, float]:
    """``(width, height, frames, fps)``; zeros when the file cannot be opened."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return 0, 0, 0, 0.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if n <= 0:  # some containers do not store the count
            n = 0
            while cap.grab():
                n += 1
        return w, h, n, fps if fps > 0 else 25.0
    finally:
        cap.release()


class FrameReader:
    """Decodes single frames, keeping a few captures open so that stepping forward does not seek."""

    def __init__(self, keep: int = 4) -> None:
        self.keep = keep
        self._caps: OrderedDict[str, tuple[Any, int]] = OrderedDict()  # path -> (capture, next frame index)
        self._lock = threading.Lock()

    def read(self, path: str | Path, frame: int) -> Any | None:
        import cv2

        key = str(path)
        with self._lock:
            cap, pos = self._caps.pop(key, (None, -1))
            if cap is None:
                cap, pos = cv2.VideoCapture(key), 0
                if not cap.isOpened():
                    return None
            if frame != pos:
                if pos < frame <= pos + 8:  # a short skip forward is cheaper to decode than a seek
                    for _ in range(frame - pos):
                        cap.grab()
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, img = cap.read()
            self._caps[key] = (cap, frame + 1 if ok else -1)
            while len(self._caps) > self.keep:
                _, (old, _) = self._caps.popitem(last=False)
                old.release()
            return img if ok else None

    def close(self) -> None:
        with self._lock:
            for cap, _ in self._caps.values():
                cap.release()
            self._caps.clear()


READER = FrameReader()


def _lerp(a: Sequence[float], b: Sequence[float], t: float) -> list[float]:
    return [round(x + (y - x) * t, 2) for x, y in zip(a, b, strict=True)]


def tracks(anns: Iterable[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    """Keyframes per track, sorted by frame."""
    out: dict[int, list[dict[str, Any]]] = {}
    for a in anns:
        if a.get("track_id") is not None and a.get("shape_type", "bbox") != "tag":
            out.setdefault(int(a["track_id"]), []).append(a)
    for keys in out.values():
        keys.sort(key=lambda a: int(a.get("frame", 0)))
    return out


def _track_at(keys: list[dict[str, Any]], frame: int) -> dict[str, Any] | None:
    prev = None
    for k in keys:
        if int(k.get("frame", 0)) <= frame:
            prev = k
        else:
            nxt = k
            break
    else:
        nxt = None
    if prev is None or is_outside(prev):
        return None
    f0 = int(prev.get("frame", 0))
    if f0 == frame:
        return prev
    out = dict(prev, frame=frame, source="interpolated", id=None)
    if nxt is not None and not is_outside(nxt) and prev.get("shape_type", "bbox") == nxt.get("shape_type", "bbox") \
            and len(prev["geometry"]) == len(nxt["geometry"]):
        out["geometry"] = _lerp(prev["geometry"], nxt["geometry"], (frame - f0) / (int(nxt["frame"]) - f0))
    return out


def shapes_at(anns: Sequence[dict[str, Any]], frame: int, by_track: dict[int, list[dict[str, Any]]] | None = None
              ) -> list[dict[str, Any]]:
    """The shapes visible on a frame: tracked ones (keyframe or interpolated) and untracked ones of the frame."""
    by_track = tracks(anns) if by_track is None else by_track
    out = [a for a in anns if a.get("track_id") is None and a.get("shape_type", "bbox") != "tag"
           and int(a.get("frame", 0)) == frame]
    for keys in by_track.values():
        a = _track_at(keys, frame)
        if a is not None:
            out.append(a)
    return out


def annotated_frames(anns: Sequence[dict[str, Any]], frames: int, step: int = 1) -> list[int]:
    """Frames worth exporting: every keyframe that shows something, plus every ``step``-th frame a track covers."""
    step = max(1, int(step))
    keep: set[int] = set()
    for a in anns:
        if a.get("shape_type", "bbox") != "tag" and not is_outside(a):
            keep.add(int(a.get("frame", 0)))
    for keys in tracks(anns).values():
        for i, k in enumerate(keys):
            if is_outside(k):
                continue
            end = int(keys[i + 1]["frame"]) if i + 1 < len(keys) else max(frames, int(k["frame"]) + 1)
            start = int(k["frame"])
            keep.update(f for f in range(start - start % step + step, end, step) if f > start)
    return sorted(f for f in keep if frames <= 0 or f < frames)

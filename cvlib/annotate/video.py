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

import numpy as np

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
OUTSIDE = "_outside"
LOW_CONF = 0.1  # weaker detections are of no use for tracks
DELETED = "_deleted"  # a predicted keypoint instance a person deleted (see cvlib.annotate.posevideo)


def is_outside(a: dict[str, Any]) -> bool:
    """Whether the annotation is only a marker (the end of a track, a deleted prediction) and shows nothing."""
    attrs = a.get("attributes") or {}
    return bool(attrs.get(OUTSIDE) or attrs.get(DELETED))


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
                # a short skip forward is cheaper to decode than a seek; after a failed read (pos -1)
                # the position is unknown, so seek
                if 0 <= pos < frame <= pos + 8:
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
    out = dict(prev, frame=frame, source="interpolated", id=None, flag="")  # flags belong to the keyframe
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


def link_tracks(per_frame: Sequence[tuple[int, list[dict[str, Any]]]], first_id: int = 1, conf: float = 0.3,
                fps: float = 30.0) -> list[dict[str, Any]]:
    """Link detections on sampled frames into keyframe tracks with ByteTrack (:mod:`cvlib.tracking.bytetrack`).

    ``per_frame`` lists ``(frame, boxes)`` in frame order; a box is an annotation dict with ``geometry``
    ``[x, y, w, h]``, ``label_id`` and ``confidence``. Boxes from ``conf`` on start tracks; weaker ones only continue
    one, which keeps a half-hidden object. An object missed for up to a second stays one track, its boxes in between
    interpolated; a box seen on a single sample is dropped, except on the first. A track ends with an outside marker
    on the sample after its last box."""
    from cvlib.tracking.base import FrameDetections
    from cvlib.tracking.bytetrack import ByteTrack, ByteTrackParams

    # objects move further between samples than between neighbouring frames, so less overlap is asked for
    tracker = ByteTrack(ByteTrackParams(track_thresh=conf, new_track_thresh=conf, track_low_thresh=min(LOW_CONF, conf),
                                        match_thresh=0.9, fuse_score=False))
    tracker.reset(fps or 30.0)
    found: dict[int, tuple[Any, list[tuple[int, dict[str, Any]]]]] = {}  # by track object, tentative ones too
    frames = [f for f, _ in per_frame]
    for frame, boxes in per_frame:
        xywh = np.array([b["geometry"] for b in boxes], np.float64).reshape(-1, 4)
        tracker.update(FrameDetections(np.concatenate([xywh[:, :2], xywh[:, :2] + xywh[:, 2:]], 1),
                                       np.array([b.get("confidence") or 0.0 for b in boxes]),
                                       np.array([b["label_id"] for b in boxes], np.int64)), frame)
        for t in tracker.tracks:
            if t.det >= 0:
                found.setdefault(id(t), (t, []))[1].append((frame, boxes[t.det]))
    out: list[dict[str, Any]] = []
    kept = [keys for t, keys in found.values() if t.id]
    for tid, keys in enumerate(sorted(kept, key=lambda k: k[0][0]), first_id):
        out += [dict(b, frame=f, track_id=tid) for f, b in keys]
        last, box = keys[-1]
        if last != frames[-1]:
            out.append(dict(box, frame=frames[frames.index(last) + 1], track_id=tid,
                            attributes={**box.get("attributes", {}), OUTSIDE: True}))
    return out

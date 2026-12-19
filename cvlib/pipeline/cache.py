"""Cache of per-frame detections, so trackers can be compared and tuned without re-running the model.

An entry is keyed by everything that decides the detections: the video's content (SHA-256), the
weights' content, the model signature (graph, classes, input size, resize mode, postprocess), the
detection settings (confidence floor, class filter, masks) and the frames read (start, end, stride).
Change any of them and the key changes. An entry is written only after a sequence was processed to
the end (a cancelled run leaves no partial entry), into a temporary folder that is then renamed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from cvlib.tracking.base import FrameDetections

CACHE_VERSION = 1


def cache_root() -> Path:
    from cvlib.weights.download import cvlib_home

    return cvlib_home() / "cache" / "detections"


def cache_key(**parts: Any) -> str:
    return hashlib.sha256(json.dumps({"v": CACHE_VERSION, **parts}, sort_keys=True, default=str).encode()).hexdigest()


class CachedDetections:
    def __init__(self, frames: dict[int, tuple[FrameDetections, list | None]], meta: dict[str, Any]) -> None:
        self.frames = frames
        self.meta = meta

    def get(self, frame: int) -> tuple[FrameDetections, list | None]:
        return self.frames.get(frame, (FrameDetections.empty(), [] if self.meta.get("masks") else None))


class CacheWriter:
    def __init__(self, cache: DetectionCache, key: str, meta: dict[str, Any]) -> None:
        self.cache, self.key, self.meta = cache, key, dict(meta)
        self.idx: list[int] = []
        self.boxes: list[np.ndarray] = []
        self.scores: list[np.ndarray] = []
        self.labels: list[np.ndarray] = []
        self.polygons: list[list | None] = []

    def add(self, frame: int, dets: FrameDetections, polygons: list | None) -> None:
        self.idx.append(int(frame))
        self.boxes.append(dets.boxes)
        self.scores.append(dets.scores)
        self.labels.append(dets.labels)
        self.polygons.append(polygons)

    def commit(self) -> Path:
        root = self.cache.root
        root.mkdir(parents=True, exist_ok=True)
        tmp = root / f".{self.key}.{uuid.uuid4().hex[:8]}.tmp"
        tmp.mkdir()
        counts = np.array([len(b) for b in self.boxes], np.int64)
        np.savez_compressed(tmp / "detections.npz", frames=np.array(self.idx, np.int64), counts=counts,
                            boxes=np.concatenate(self.boxes) if self.boxes else np.zeros((0, 4)),
                            scores=np.concatenate(self.scores) if self.scores else np.zeros(0),
                            labels=np.concatenate(self.labels) if self.labels else np.zeros(0, np.int64))
        if self.meta.get("masks"):
            (tmp / "polygons.json").write_text(json.dumps(self.polygons), encoding="utf-8")
        self.meta["frames_cached"] = len(self.idx)
        (tmp / "meta.json").write_text(json.dumps(self.meta, indent=1, default=str), encoding="utf-8")
        dest = root / self.key
        if dest.exists():  # another run finished the same entry first: keep it
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            tmp.rename(dest)
        return dest


class DetectionCache:
    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root else cache_root()

    def load(self, key: str) -> CachedDetections | None:
        d = self.root / key
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            with np.load(d / "detections.npz") as z:  # read each array once, and release the file (Windows)
                idx, counts = z["frames"], z["counts"]
                boxes, scores, labels = z["boxes"], z["scores"], z["labels"]
            polys = json.loads((d / "polygons.json").read_text(encoding="utf-8")) if meta.get("masks") else None
        except Exception:  # missing, half-written or corrupt (bad zip, missing array): recompute
            return None
        if int(counts.sum()) != len(boxes) or len(idx) != len(counts) or (polys is not None and len(polys) != len(idx)):
            return None
        frames: dict[int, tuple[FrameDetections, list | None]] = {}
        off = 0
        for i, (f, n) in enumerate(zip(idx.tolist(), counts.tolist())):
            sl = slice(off, off + n)
            frames[f] = (FrameDetections(boxes[sl], scores[sl], labels[sl]), polys[i] if polys is not None else None)
            off += n
        return CachedDetections(frames, meta)

    def writer(self, key: str, meta: dict[str, Any]) -> CacheWriter:
        return CacheWriter(self, key, meta)

    def entries(self) -> list[dict[str, Any]]:
        out = []
        if self.root.is_dir():
            for d in sorted(self.root.iterdir()):
                if d.is_dir() and not d.name.startswith("."):
                    try:
                        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    size = sum(f.stat().st_size for f in d.iterdir())
                    out.append({"key": d.name, "bytes": size, **meta})
        return out

    def clear(self) -> int:
        n = 0
        if self.root.is_dir():
            for d in self.root.iterdir():
                shutil.rmtree(d, ignore_errors=True)
                n += 1
        return n

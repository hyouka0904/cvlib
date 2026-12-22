"""Synthetic multi-object tracking videos with exact ground truth.

A sequence is fully determined by its seed. It contains, by construction:

* empty frames (at the start and in a gap in the middle);
* two objects of the same class crossing each other, and two of different classes crossing;
* objects passing behind a static occluder (a bar drawn on top), fully hidden for a few frames;
* objects leaving through the image border, one disappearing in place, new ones entering later;
* one object that leaves the image and comes back with the same ground-truth ID;
* random extra objects (same classes and shapes as ``scripts/make_synthetic.py``).

Frames are rendered on demand (:meth:`SyntheticSequence.frame`), so a long sequence never sits in
memory. Ground truth is MOTChallenge-style: one box per visible object and frame, amodal (the whole
object, clipped to the image), with its visible fraction. Objects that are completely hidden have no
ground-truth row on those frames.

These videos are for tests and for comparing trackers under controlled conditions. Results on them
are *synthetic* and are never reported as MOT17 / MOT20 numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cvlib.imageio import imwrite

CLASSES = ["square", "circle", "triangle"]


@dataclass
class Piece:
    """Linear motion of an object's top-left corner over frames ``[f0, f1)``."""

    f0: int
    f1: int
    x0: float
    y0: float
    vx: float
    vy: float

    def at(self, f: int) -> tuple[float, float]:
        return self.x0 + self.vx * (f - self.f0), self.y0 + self.vy * (f - self.f0)


@dataclass
class SynthObject:
    gid: int
    cls: int
    size: int
    color: tuple[int, int, int]
    pieces: list[Piece] = field(default_factory=list)

    def pos(self, f: int) -> tuple[float, float] | None:
        for p in self.pieces:
            if p.f0 <= f < p.f1:
                return p.at(f)
        return None


@dataclass
class GTBox:
    gid: int
    cls: int
    box: tuple[float, float, float, float]  # xyxy, clipped to the image
    visibility: float


class SyntheticSequence:
    def __init__(self, seed: int = 0, frames: int = 240, width: int = 320, height: int = 240, fps: float = 25.0,
                 name: str | None = None, extra_objects: int = 3, noise: float = 4.0) -> None:
        if frames < 60:
            raise ValueError("a synthetic sequence needs at least 60 frames")
        self.seed, self.n, self.w, self.h, self.fps = seed, frames, width, height, fps
        self.name = name or f"synth-{seed:03d}"
        self.noise = noise
        rng = np.random.default_rng(seed)
        bg = rng.normal(40, 18, (height // 8 + 1, width // 8 + 1, 3)).clip(0, 90).astype(np.uint8)
        self.background = cv2.resize(bg, (width, height), interpolation=cv2.INTER_CUBIC)
        bar_w = max(12, width // 13)
        bx = int(width * 0.62)
        self.occluder = (bx, 0, bx + bar_w, height)
        self.objects = self._plan(rng, extra_objects)
        self._gt = [self._frame_gt(f) for f in range(frames)]

    # ------------------------------------------------------------------ the scenario
    def _plan(self, rng: np.random.Generator, extra: int) -> list[SynthObject]:
        n, W, H = self.n, self.w, self.h
        e0 = max(4, n // 24)  # empty at the start
        mid0, mid1 = n // 2, n // 2 + max(4, n // 24)  # empty gap
        objs: list[SynthObject] = []

        def color() -> tuple[int, int, int]:
            return tuple(int(c) for c in rng.integers(130, 256, 3))

        def add(cls: int, size: int, *pieces: Piece) -> SynthObject:
            o = SynthObject(len(objs) + 1, cls, size, color(), list(pieces))
            objs.append(o)
            return o

        def across(f0: int, f1: int, x0: float, y0: float, x1: float, y1: float) -> Piece:
            return Piece(f0, f1, x0, y0, (x1 - x0) / (f1 - f0), (y1 - y0) / (f1 - f0))

        a0, a1 = e0, mid0 - 2  # first half (objects must be gone before the gap)
        b0, b1 = mid1, n - 1
        s = max(16, min(W, H) // 9)
        # same-class crossing, horizontally
        y = H * 0.25
        add(0, s, across(a0, a1, -s * 0.6, y, W - s * 0.4, y + 6))
        add(0, s, across(a0 + 2, a1, W - s * 0.4, y + 10, -s * 0.6, y + 2))
        # different classes crossing, vertically
        x = W * 0.25
        add(1, s, across(a0, a1, x, -s * 0.6, x + 8, H - s * 0.4))
        add(2, s, across(a0 + 4, a1, x + 12, H - s * 0.4, x + 2, -s * 0.6))
        # behind the occluder: small enough to be fully hidden for a few frames
        ox0, _, ox1, _ = self.occluder
        small = max(8, (ox1 - ox0) - 6)
        add(1, small, across(a0 + 6, a1 - 4, ox0 - small * 4, H * 0.6, ox1 + small * 3, H * 0.62))
        # disappears in place (no exit)
        add(2, s, across(a0 + 3, (a0 + a1) // 2, W * 0.1, H * 0.78, W * 0.3, H * 0.75))
        # second half: objects entering, one leaving and coming back with the same id
        span = b1 - b0
        out_at, back_at = b0 + span // 3, b0 + span // 3 + max(6, span // 8)
        add(0, s, across(b0, out_at, W * 0.55, H * 0.15, W + 2, H * 0.18),
            across(back_at, b1, W + 2, H * 0.3, W * 0.4, H * 0.35))
        add(1, s, across(b0 + 5, b1, -s + 1, H * 0.5, W * 0.45, H * 0.55))
        add(2, s, across(b0 + 10, b1 - 10, W * 0.3, H + 1 - s * 0.2, W * 0.7, -s + 1))
        # behind the occluder again, other direction
        add(0, small, across(b0 + 4, b1 - 6, ox1 + small * 4, H * 0.82, ox0 - small * 5, H * 0.8))
        for _ in range(extra):  # random objects inside one half
            lo, hi = (a0, a1) if rng.random() < 0.5 else (b0, b1)
            f0 = int(rng.integers(lo, hi - 20))
            f1 = int(rng.integers(f0 + 15, hi))
            size = int(rng.integers(max(12, s - 6), s + 10))
            x0, y0 = rng.uniform(0, W - size), rng.uniform(0, H - size)
            x1, y1 = np.clip(x0 + rng.normal(0, W / 3), -size / 2, W - size / 2), \
                np.clip(y0 + rng.normal(0, H / 3), -size / 2, H - size / 2)
            add(int(rng.integers(0, len(CLASSES))), size, across(f0, f1, x0, y0, float(x1), float(y1)))
        self.empty_frames = sorted(set(range(0, e0)) | set(range(mid0 - 2, mid1)))
        return objs

    # ------------------------------------------------------------------ rendering
    def _mask(self, o: SynthObject, f: int) -> np.ndarray | None:
        p = o.pos(f)
        if p is None:
            return None
        m = np.zeros((self.h, self.w), np.uint8)
        x, y, s = int(round(p[0])), int(round(p[1])), o.size
        if o.cls == 0:
            cv2.rectangle(m, (x, y), (x + s - 1, y + s - 1), 1, -1)
        elif o.cls == 1:
            cv2.circle(m, (x + s // 2, y + s // 2), s // 2, 1, -1)
        else:
            cv2.fillPoly(m, [np.array([[x + s // 2, y], [x, y + s - 1], [x + s - 1, y + s - 1]], np.int32)], 1)
        return m.astype(bool)

    def _frame_gt(self, f: int) -> list[GTBox]:
        masks = [(o, self._mask(o, f)) for o in self.objects]
        x0, y0, x1, y1 = self.occluder
        cover = np.zeros((self.h, self.w), bool)
        cover[y0:y1, x0:x1] = True
        out = []
        for o, m in reversed(masks):  # later objects are drawn on top of earlier ones
            if m is None:
                continue
            total = int(m.sum())
            if total == 0:
                continue
            visible = int((m & ~cover).sum())
            cover |= m
            if visible == 0:
                continue
            p = o.pos(f)
            bx0, by0 = max(0.0, p[0]), max(0.0, p[1])
            bx1, by1 = min(float(self.w), p[0] + o.size), min(float(self.h), p[1] + o.size)
            if bx1 - bx0 < 2 or by1 - by0 < 2:
                continue
            out.append(GTBox(o.gid, o.cls, (round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)),
                             round(visible / total, 3)))
        return sorted(out, key=lambda g: g.gid)

    def gt(self, f: int) -> list[GTBox]:
        return self._gt[f]

    def frame(self, f: int) -> np.ndarray:
        """BGR image of frame ``f``."""
        img = self.background.copy()
        for o in self.objects:
            m = self._mask(o, f)
            if m is not None:
                img[m] = o.color
        x0, y0, x1, y1 = self.occluder
        img[y0:y1, x0:x1] = (95, 95, 95)
        if self.noise > 0:
            rng = np.random.default_rng((self.seed, f))
            img = np.clip(img.astype(np.int16) + rng.normal(0, self.noise, img.shape).astype(np.int16), 0, 255)
            img = img.astype(np.uint8)
        return img

    def __len__(self) -> int:
        return self.n

    # ------------------------------------------------------------------ files
    def gt_lines(self) -> list[str]:
        """MOTChallenge ``gt.txt`` lines: ``frame,id,x,y,w,h,1,class,visibility`` (frames and classes from 1)."""
        lines = []
        for f in range(self.n):
            for g in self._gt[f]:
                x0, y0, x1, y1 = g.box
                lines.append(f"{f + 1},{g.gid},{x0:.2f},{y0:.2f},{x1 - x0:.2f},{y1 - y0:.2f},1,{g.cls + 1},"
                             f"{g.visibility:.3f}")
        return lines

    def write(self, out: str | Path, images: bool = False) -> Path:
        """``out/<name>.mp4`` plus a MOTChallenge sequence folder ``out/<name>/`` (``gt/gt.txt``,
        ``seqinfo.ini``, and ``img1/`` with ``images``) and ``out/labels.txt``. Returns the video path."""
        from cvlib.viz import video_writer

        out = Path(out)
        seq = out / self.name
        (seq / "gt").mkdir(parents=True, exist_ok=True)
        video = out / f"{self.name}.mp4"
        writer = video_writer(video, self.fps, (self.w, self.h))
        try:
            for f in range(self.n):
                img = self.frame(f)
                writer.write(img)
                if images:
                    (seq / "img1").mkdir(exist_ok=True)
                    imwrite(str(seq / "img1" / f"{f + 1:06d}.jpg"), img)
        finally:
            writer.release()
        (seq / "gt" / "gt.txt").write_text("\n".join(self.gt_lines()) + "\n", encoding="utf-8")
        (seq / "seqinfo.ini").write_text(
            f"[Sequence]\nname={self.name}\nimDir=img1\nframeRate={self.fps:g}\nseqLength={self.n}\n"
            f"imWidth={self.w}\nimHeight={self.h}\nimExt=.jpg\n", encoding="utf-8")
        (out / "labels.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
        return video


def simulate_detections(seq: SyntheticSequence, seed: int = 0, miss: float = 0.05, false_pos: float = 0.3,
                        jitter: float = 0.04, occluded_vis: float = 0.6, wrong_class: float = 0.0
                        ) -> list[Any]:
    """Detections a detector of known quality would give, one :class:`FrameDetections` per frame.

    Visible objects score 0.6–0.95; objects with less than ``occluded_vis`` visible score 0.15–0.45
    (what ByteTrack's second association is for) and are missed more often. ``false_pos`` is the
    mean number of false boxes per frame (scores 0.1–0.55). Used to test trackers without a model, so
    detection errors are known exactly and kept apart from tracking errors."""
    from cvlib.tracking.base import FrameDetections

    rng = np.random.default_rng(seed)
    out = []
    for f in range(len(seq)):
        boxes, scores, labels = [], [], []
        for g in seq.gt(f):
            p_miss = miss + (0.25 * (1 - g.visibility) if g.visibility < occluded_vis else 0.0)
            if rng.random() < p_miss:
                continue
            x0, y0, x1, y1 = g.box
            w, h = x1 - x0, y1 - y0
            d = rng.normal(0, jitter, 4) * [w, h, w, h]
            boxes.append([x0 + d[0], y0 + d[1], x1 + d[2], y1 + d[3]])
            scores.append(rng.uniform(0.15, 0.45) if g.visibility < occluded_vis else rng.uniform(0.6, 0.95))
            cls = g.cls
            if wrong_class > 0 and rng.random() < wrong_class:
                cls = int(rng.integers(0, len(CLASSES)))
            labels.append(cls)
        for _ in range(rng.poisson(false_pos)):
            s = rng.uniform(10, 40)
            x, y = rng.uniform(0, seq.w - s), rng.uniform(0, seq.h - s)
            boxes.append([x, y, x + s, y + s])
            scores.append(rng.uniform(0.1, 0.55))
            labels.append(int(rng.integers(0, len(CLASSES))))
        out.append(FrameDetections(np.array(boxes).reshape(-1, 4), np.array(scores), np.array(labels)))
    return out


def write_detection_dataset(out: str | Path, seeds: list[int], every: int = 4, min_visibility: float = 0.3,
                            **seq_kwargs: Any) -> Path:
    """A COCO detection dataset (``images/``, ``annotations.json``) from frames of synthetic sequences,
    for training a detector that the tracking tests and benchmarks can then use. Objects less than
    ``min_visibility`` visible are left out."""
    import json

    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    for seed in seeds:
        seq = SyntheticSequence(seed, **seq_kwargs)
        for f in range(0, len(seq), every):
            name = f"{seq.name}_{f:05d}.jpg"
            imwrite(str(out / "images" / name), seq.frame(f))
            images.append({"id": len(images) + 1, "file_name": name, "width": seq.w, "height": seq.h})
            for g in seq.gt(f):
                if g.visibility < min_visibility:
                    continue
                x0, y0, x1, y1 = g.box
                anns.append({"id": len(anns) + 1, "image_id": len(images), "category_id": g.cls + 1,
                             "bbox": [x0, y0, round(x1 - x0, 2), round(y1 - y0, 2)],
                             "area": round((x1 - x0) * (y1 - y0), 2), "iscrowd": 0})
    path = out / "annotations.json"
    path.write_text(json.dumps({"images": images, "annotations": anns,
                                "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]}),
                    encoding="utf-8")
    return path

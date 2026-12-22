"""Synthetic pose-tracking videos: moving kites (skeleton ``kite5``) with exact track IDs and keypoints per frame.

A sequence is fully determined by its seed and contains, by construction:

* blank frames (at the start and in a gap in the middle);
* two kites crossing each other (their boxes overlap for several frames);
* a kite passing behind a static occluder bar, fully hidden for a few frames (shorter than ByteTrack's buffer:
  a tracker can keep its ID);
* a kite leaving through the right border (boxes and points past the edge) and one entering from the top;
* a kite that vanishes for longer than ByteTrack's buffer and comes back in the same place with the same
  ground-truth ID (a tracker gives it a new one);
* a non-square frame (default 320 × 192).

Frames are drawn on demand. Ground truth per frame and object: ID, box ``[x0, y0, x1, y1]`` (the points widened
by 4 px and clipped to the image, as in ``scripts/make_synthetic_kpt.py``) and keypoints ``[x, y, v]``
(continuous pixels; ``v`` = 2 visible, 1 behind the occluder, 0 outside the image). An object whose points are all
hidden or outside has no row on that frame. Written as a video, a MOTChallenge folder and ``keypoints.json``.

For tests and controlled comparisons only: results on these videos are *synthetic*.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cvlib.data.synthetic_kpt import category, draw_kite, kite_box, kite_points
from cvlib.tracking.synthetic import Piece


@dataclass
class PoseObject:
    gid: int
    size: float
    angle: float
    pieces: list[Piece] = field(default_factory=list)  # motion of the kite's centre

    def centre(self, f: int) -> tuple[float, float] | None:
        for p in self.pieces:
            if p.f0 <= f < p.f1:
                return p.at(f)
        return None


@dataclass
class PoseGT:
    gid: int
    box: tuple[float, float, float, float]
    keypoints: np.ndarray  # [5, 3]
    visibility: float  # fraction of the points inside the image that are not hidden


class SyntheticPoseSequence:
    def __init__(self, seed: int = 0, frames: int = 90, width: int = 320, height: int = 192, fps: float = 10.0,
                 name: str | None = None, noise: float = 3.0) -> None:
        if frames < 60:
            raise ValueError("a synthetic pose sequence needs at least 60 frames")
        self.seed, self.n, self.w, self.h, self.fps, self.noise = seed, frames, width, height, fps, noise
        self.name = name or f"pose-{seed:03d}"
        rng = np.random.default_rng(seed)
        self.background = (rng.integers(0, 35, (height, width, 3)) + int(rng.integers(30, 70))).astype(np.uint8)
        bar = 30
        bx = int(width * 0.68)
        self.occluder = (bx, 0, bx + bar, height)
        self.objects = self._plan(rng)
        self._gt = [self._frame_gt(f) for f in range(frames)]

    def _plan(self, rng: np.random.Generator) -> list[PoseObject]:
        n, W, H = self.n, self.w, self.h
        e0 = 4
        mid0 = n // 2 - 3
        mid1 = mid0 + 4
        objs: list[PoseObject] = []

        def add(size: float, *pieces: Piece) -> PoseObject:
            o = PoseObject(len(objs) + 1, size + float(rng.uniform(-2, 2)), float(rng.uniform(-0.4, 0.4)),
                           list(pieces))
            objs.append(o)
            return o

        def across(f0: int, f1: int, x0: float, y0: float, x1: float, y1: float, dy: float = 0.0) -> Piece:
            return Piece(f0, f1, x0, y0 + dy, (x1 - x0) / (f1 - f0), (y1 - y0) / (f1 - f0))

        def jitter(scale: float = 0.06) -> float:  # every seed places the kites a little differently
            return float(rng.uniform(-scale, scale) * H)

        a0, a1 = e0, mid0
        # two kites crossing (boxes overlap around the middle of the first half)
        d = jitter()  # the crossing pair moves together, so its boxes still overlap
        add(20, across(a0, a1, W * 0.08, H * 0.30, W * 0.60, H * 0.36, d))
        add(19, across(a0, a1, W * 0.60, H * 0.40, W * 0.08, H * 0.32, d))
        # behind the occluder: small enough to vanish completely for a few frames
        ox0, _, ox1, _ = self.occluder
        add(12, across(a0, a1, ox0 - 70, H * 0.75, ox1 + 40, H * 0.72, jitter(0.04)))
        b0, b1 = mid1, n
        # leaves through the right border
        add(20, across(b0, b1, W * 0.45, H * 0.22, W + 30, H * 0.26, jitter(0.04)))
        # enters from the top
        add(18, across(b0 + 3, b1, W * 0.25 + jitter(), -20, W * 0.30, H * 0.55))
        # vanishes for longer than ByteTrack's buffer (30 frames at 30 fps = 10 frames here), comes back
        span = b1 - b0
        out_at, back_at = b0 + span // 3, b0 + span // 3 + max(16, span // 3)
        d = jitter(0.04)
        add(19, across(b0, out_at, W * 0.12, H * 0.78, W * 0.22, H * 0.76, d),
            across(back_at, b1, W * 0.22, H * 0.76, W * 0.30, H * 0.74, d))
        self.empty_frames = sorted(set(range(0, e0)) | set(range(mid0, mid1)))
        self.long_gap = (out_at, back_at)
        return objs

    def _points(self, o: PoseObject, f: int) -> np.ndarray | None:
        c = o.centre(f)
        return None if c is None else kite_points(c[0], c[1], o.size, o.angle)

    def _frame_gt(self, f: int) -> list[PoseGT]:
        x0, _, x1, _ = self.occluder
        out = []
        for o in self.objects:
            pts = self._points(o, f)
            if pts is None:
                continue
            inside = (pts[:, 0] >= 0) & (pts[:, 0] < self.w) & (pts[:, 1] >= 0) & (pts[:, 1] < self.h)
            # a point is hidden when its dot (radius 3) is entirely behind the bar
            hidden = (pts[:, 0] - 3 >= x0) & (pts[:, 0] + 3 <= x1)
            vis = np.where(inside, np.where(hidden, 1, 2), 0)
            if not (vis == 2).any():  # nothing of it can be seen
                continue
            bx0, by0, bx1, by1 = kite_box(pts, self.w, self.h)
            if bx1 - bx0 < 4 or by1 - by0 < 4:
                continue
            kps = np.concatenate([pts, vis[:, None]], 1)
            kps[vis == 0, :2] = 0
            out.append(PoseGT(o.gid, (round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)), kps,
                              round(float((vis == 2).sum() / max(1, inside.sum())), 3)))
        return out

    def gt(self, f: int) -> list[PoseGT]:
        return self._gt[f]

    def frame(self, f: int) -> np.ndarray:
        img = self.background.copy()
        for o in self.objects:
            pts = self._points(o, f)
            if pts is not None:
                draw_kite(img, pts)
        x0, y0, x1, y1 = self.occluder
        img[y0:y1, x0:x1] = (110, 110, 110)
        if self.noise > 0:
            rng = np.random.default_rng((self.seed, f))
            img = np.clip(img.astype(np.int16) + rng.normal(0, self.noise, img.shape).astype(np.int16), 0, 255)
            img = img.astype(np.uint8)
        return img

    def __len__(self) -> int:
        return self.n

    def gt_lines(self) -> list[str]:
        """MOTChallenge ``gt.txt``: ``frame,id,x,y,w,h,1,class,visibility`` (frames and classes from 1)."""
        lines = []
        for f in range(self.n):
            for g in self._gt[f]:
                x0, y0, x1, y1 = g.box
                lines.append(f"{f + 1},{g.gid},{x0:.2f},{y0:.2f},{x1 - x0:.2f},{y1 - y0:.2f},1,1,{g.visibility:.3f}")
        return lines

    def keypoints_json(self) -> dict[str, Any]:
        """Ground-truth keypoints per frame (cvlib's frame and coordinate conventions)."""
        return {"sequence": self.name, "fps": self.fps, "width": self.w, "height": self.h, "frames_total": self.n,
                "category": category(), "empty_frames": self.empty_frames, "long_gap": list(self.long_gap),
                "occluder": list(self.occluder),
                "frames": [{"frame": f, "objects": [{"id": g.gid, "box": list(g.box), "visibility": g.visibility,
                                                     "keypoints": [round(float(v), 2) for v in g.keypoints.reshape(-1)]}
                                                    for g in self._gt[f]]} for f in range(self.n)]}

    def write(self, out: str | Path) -> Path:
        """``out/<name>.mp4``, ``out/<name>/gt/gt.txt``, ``out/<name>/seqinfo.ini``, ``out/<name>/keypoints.json``
        and ``out/labels.txt``. Returns the video path."""
        from cvlib.viz import video_writer

        out = Path(out)
        seq = out / self.name
        (seq / "gt").mkdir(parents=True, exist_ok=True)
        video = out / f"{self.name}.mp4"
        writer = video_writer(video, self.fps, (self.w, self.h))
        try:
            for f in range(self.n):
                writer.write(self.frame(f))
        finally:
            writer.release()
        (seq / "gt" / "gt.txt").write_text("\n".join(self.gt_lines()) + "\n", encoding="utf-8")
        (seq / "seqinfo.ini").write_text(
            f"[Sequence]\nname={self.name}\nframeRate={self.fps:g}\nseqLength={self.n}\nimWidth={self.w}\n"
            f"imHeight={self.h}\n", encoding="utf-8")
        (seq / "keypoints.json").write_text(json.dumps(self.keypoints_json()), encoding="utf-8")
        (out / "labels.txt").write_text("kite\n", encoding="utf-8")
        return video


def seeds(text: str) -> list[int]:
    """``"0-2,7"`` -> ``[0, 1, 2, 7]``."""
    out: list[int] = []
    for part in filter(None, text.split(",")):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def frames_dataset(out: Path, split: str, sequences: list[SyntheticPoseSequence], every: int) -> dict[str, Any]:
    """Every ``every``-th frame of the sequences as a COCO keypoint dataset (images in ``out/images``); blank frames
    are left out."""
    from cvlib.imageio import imwrite

    images: list[dict[str, Any]] = []
    anns: list[dict[str, Any]] = []
    for seq in sequences:
        for f in range(0, seq.n, every):
            gts = seq.gt(f)
            if not gts:
                continue
            name = f"images/{split}_{seq.seed:03d}_{f:03d}.png"
            imwrite(out / name, seq.frame(f))
            images.append({"id": len(images) + 1, "file_name": name, "width": seq.w, "height": seq.h})
            for g in gts:
                x0, y0, x1, y1 = g.box
                kps = [round(float(v), 2) for v in g.keypoints.reshape(-1)]
                anns.append({"id": len(anns) + 1, "image_id": len(images), "category_id": 1, "iscrowd": 0,
                             "bbox": [x0, y0, round(x1 - x0, 2), round(y1 - y0, 2)],
                             "area": round((x1 - x0) * (y1 - y0), 2), "keypoints": kps,
                             "num_keypoints": int(sum(v > 0 for v in kps[2::3])), "track_id": g.gid})
    return {"task": "keypoint", "info": {"description": "cvlib synthetic pose-tracking frames"}, "images": images,
            "annotations": anns, "categories": [category()]}

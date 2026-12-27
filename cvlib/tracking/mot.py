"""MOTChallenge text files and per-sequence track data.

A line is ``frame,id,x,y,w,h,conf,class,visibility`` (frames from 1, boxes as top-left + size in
pixels). Ground truth uses ``conf`` as a flag (0 = ignore this box); predictions use it for the score
and cvlib writes the class (from 1) in column 8 and -1 in column 9. Readers accept 6 to 10 columns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class FrameBoxes:
    ids: np.ndarray  # [N] int
    boxes: np.ndarray  # [N, 4] xyxy
    classes: np.ndarray  # [N] int (from 1; 1 when the file has none)
    scores: np.ndarray  # [N] conf column
    visibility: np.ndarray | None = None

    @classmethod
    def empty(cls) -> FrameBoxes:
        return cls(np.zeros(0, np.int64), np.zeros((0, 4)), np.zeros(0, np.int64), np.zeros(0))

    def __len__(self) -> int:
        return len(self.ids)

    def select(self, keep: np.ndarray) -> FrameBoxes:
        vis = self.visibility[keep] if self.visibility is not None else None
        return FrameBoxes(self.ids[keep], self.boxes[keep], self.classes[keep], self.scores[keep], vis)


@dataclass
class SequenceTracks:
    """Boxes per frame (0-based frame index) of one sequence."""

    frames: int
    data: dict[int, FrameBoxes] = field(default_factory=dict)

    def at(self, f: int) -> FrameBoxes:
        return self.data.get(f) or FrameBoxes.empty()

    def ids(self) -> list[int]:
        return sorted({int(i) for fb in self.data.values() for i in fb.ids})

    def classes(self) -> list[int]:
        return sorted({int(c) for fb in self.data.values() for c in fb.classes})


def parse_mot(text: str, frames: int | None = None) -> SequenceTracks:
    rows: dict[int, list[list[float]]] = {}
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.replace(" ", "").split(",")
        if len(parts) < 6:
            raise ValueError(f"line {n}: expected at least 6 comma-separated values, got {len(parts)}")
        try:
            v = [float(x) for x in parts[:9]]
        except ValueError:
            raise ValueError(f"line {n}: not a number in '{line}'") from None
        if not all(np.isfinite(v[:8])):  # visibility may be anything; nan/inf elsewhere has no meaning
            raise ValueError(f"line {n}: frame, id, box and class must be finite numbers")
        v += [1.0, -1.0, -1.0][len(v) - 6:] if len(v) < 9 else []
        f = int(v[0]) - 1
        if f < 0:
            raise ValueError(f"line {n}: frames start at 1")
        rows.setdefault(f, []).append(v)
    n_frames = max(rows, default=-1) + 1
    if frames is not None:
        n_frames = max(n_frames, frames)
    seq = SequenceTracks(n_frames)
    for f, rs in rows.items():
        a = np.array(rs, np.float64)
        boxes = np.stack([a[:, 2], a[:, 3], a[:, 2] + a[:, 4], a[:, 3] + a[:, 5]], 1)
        classes = np.where(a[:, 7] > 0, a[:, 7], 1).astype(np.int64)
        seq.data[f] = FrameBoxes(a[:, 1].astype(np.int64), boxes, classes, a[:, 6], a[:, 8])
    return seq


def read_mot(path: str | Path, frames: int | None = None) -> SequenceTracks:
    path = Path(path)
    if frames is None:  # seqinfo.ini next to gt/ gives the length (trailing empty frames count)
        ini = path.parent.parent / "seqinfo.ini"
        if ini.is_file():
            for line in ini.read_text(encoding="utf-8").splitlines():
                key, _, value = line.partition("=")
                if key.strip().lower() == "seqlength":
                    frames = int(value)
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"{path} is no MOT file: it is no text") from None
    return parse_mot(text, frames)


def format_mot(seq: SequenceTracks, gt: bool = False) -> str:
    lines = []
    for f in sorted(seq.data):
        fb = seq.data[f]
        for k in range(len(fb)):
            x0, y0, x1, y1 = fb.boxes[k]
            tail = f"{fb.classes[k]},{fb.visibility[k]:.3f}" if gt and fb.visibility is not None else \
                f"{fb.classes[k]},-1"
            lines.append(f"{f + 1},{fb.ids[k]},{x0:.2f},{y0:.2f},{x1 - x0:.2f},{y1 - y0:.2f},"
                         f"{fb.scores[k]:.4g},{tail}")
    return "\n".join(lines) + ("\n" if lines else "")


def subsample(seq: SequenceTracks, start: int = 0, end: int | None = None, stride: int = 1) -> SequenceTracks:
    """Only the frames ``start, start + stride, ...`` before ``end``: ground truth restricted to the frames a
    run actually read, so frames it never saw do not count as missed."""
    end = seq.frames if end is None else min(end, seq.frames)
    out = SequenceTracks(seq.frames)
    out.data = {f: fb for f, fb in seq.data.items() if start <= f < end and (f - start) % stride == 0}
    return out


def write_mot(seq: SequenceTracks, path: str | Path, gt: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_mot(seq, gt), encoding="utf-8")
    return path


def from_outputs(outputs: list, frames: int, label_offset: int = 1) -> SequenceTracks:
    """Tracker outputs (:class:`cvlib.tracking.base.TrackOutput`, matched tracks only) as a sequence."""
    seq = SequenceTracks(frames)
    for o in outputs:
        a = o.active()
        if len(a):
            seq.data[int(a.frame)] = FrameBoxes(a.ids.astype(np.int64), a.boxes.copy(),
                                                a.labels.astype(np.int64) + label_offset, a.scores.copy())
    return seq


def from_synthetic(seq) -> SequenceTracks:
    """Ground truth of a :class:`cvlib.tracking.synthetic.SyntheticSequence`."""
    out = SequenceTracks(len(seq))
    for f in range(len(seq)):
        g = seq.gt(f)
        if g:
            out.data[f] = FrameBoxes(np.array([b.gid for b in g], np.int64), np.array([b.box for b in g], float),
                                     np.array([b.cls + 1 for b in g], np.int64), np.ones(len(g)),
                                     np.array([b.visibility for b in g]))
    return out

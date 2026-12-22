"""Skeleton sequences for action recognition: preprocessing, windows and the training dataset.

One track of a pose-tracking result (:func:`cvlib.pipeline.pose.read_pose_series`) becomes fixed-size windows.
Training and inference call the same function (:func:`track_windows`) with the same :class:`SequenceConfig`, so a
window looks the same in both. Steps, all on **one** track:

1. **Missing points.** A point is valid when it was estimated on that frame, is finite and its confidence is at
   least ``min_point_score``. Everything else is missing: it stays masked, it never becomes a coordinate.
2. **Gaps.** Where the track has no valid point for longer than ``max_gap`` seconds the track is cut into *runs*;
   no window crosses the cut. Shorter gaps stay inside the window as masked samples (nothing is filled in).
3. **Frame rate.** Each run is sampled at ``fps`` samples per second of video time, whatever the video's own rate.
   A sample between two frames is interpolated linearly when the point is valid on both neighbours; otherwise it
   takes the nearer neighbour if that one is valid; otherwise it is missing.
4. **Windows.** ``window`` samples every ``stride`` samples; the last window of a run is moved back so that it ends
   at the run's end. A run shorter than ``window`` gives one window whose tail is padding (masked).
5. **Normalisation.** ``window``: minus the mean box centre of the window, divided by the median of
   ``max(w, h)`` of its boxes: movement across the image is kept, in units of the object's size. ``frame``: each
   sample minus its own box centre (pose only, movement removed), same scale.
6. **Input tensor** ``[3, window, K]``: x, y and the validity mask. x and y of missing points are 0 and their mask
   is 0, so a model can tell them from a real point at the window's centre (mask 1).

A window whose share of valid points (padding counts as missing) is below ``min_valid`` has too little data: it is
left out of training, and is *unknown* at inference.

**Frames.** ``start_frame`` and ``end_frame`` are 0-based video frames and both belong to the segment.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cvlib.data.classification import class_map
from cvlib.data.keypoints import Skeleton

NORMALIZE = ("window", "frame")
CHANNELS = 3  # x, y, valid


class SequenceConfigError(ValueError):
    pass


@dataclass(frozen=True)
class SequenceConfig:
    """The ``sequence`` section of an action recipe. It is stored in the checkpoint: a model only makes sense with
    the preprocessing it was trained with."""

    fps: float = 10.0  # samples per second after resampling
    window: int = 16  # samples per window
    stride: int = 8  # samples between windows
    normalize: str = "window"
    min_point_score: float = 0.2  # points below this confidence are missing
    max_gap: float = 0.5  # seconds without any valid point before the track is cut
    min_valid: float = 0.5  # share of valid points a window needs

    def __post_init__(self) -> None:
        problems = []
        if not (math.isfinite(self.fps) and self.fps > 0):
            problems.append(f"fps must be above 0, got {self.fps}")
        if self.window < 2:
            problems.append(f"window must be at least 2 samples, got {self.window}")
        if self.stride < 1:
            problems.append(f"stride must be at least 1 sample, got {self.stride}")
        elif self.stride > self.window:
            problems.append(f"stride ({self.stride}) must not be larger than window ({self.window}): the samples "
                            "between two windows would never be looked at")
        if self.normalize not in NORMALIZE:
            problems.append(f"normalize must be one of {', '.join(NORMALIZE)}, got '{self.normalize}'")
        if not 0 <= self.min_point_score <= 1:
            problems.append(f"min_point_score must be in [0, 1], got {self.min_point_score}")
        if not (math.isfinite(self.max_gap) and self.max_gap >= 0):
            problems.append(f"max_gap must be 0 or more seconds, got {self.max_gap}")
        if not 0 < self.min_valid <= 1:
            problems.append(f"min_valid must be in (0, 1], got {self.min_valid}")
        if problems:
            raise SequenceConfigError("recipe sequence: " + "; ".join(problems))

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> SequenceConfig:
        d = dict(d or {})
        types = {f.name: type(f.default) for f in fields(cls)}
        unknown = [k for k in d if k not in types]
        if unknown:
            raise SequenceConfigError(f"recipe sequence: unknown setting {', '.join(unknown)} "
                                      f"(settings: {', '.join(types)})")
        out: dict[str, Any] = {}
        for k, v in d.items():
            want = types[k]
            number = isinstance(v, (int, float)) and not isinstance(v, bool)
            fits = isinstance(v, str) if want is str else number and (want is float or float(v).is_integer())
            if not fits:
                names = {int: "whole number", float: "number", str: "text"}
                raise SequenceConfigError(f"recipe sequence: {k} must be a {names[want]}, got {v!r}")
            out[k] = want(v)
        return cls(**out)

    @classmethod
    def from_recipe(cls, recipe: dict[str, Any]) -> SequenceConfig:
        return cls.from_dict(recipe.get("sequence"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_sequences(expected: SequenceConfig, actual: SequenceConfig, expected_what: str = "the checkpoint",
                      actual_what: str = "the recipe") -> list[str]:
    """Settings that change what the model sees and differ (``stride`` only says how often it looks)."""
    a, b = expected.to_dict(), actual.to_dict()

    def show(v: Any) -> str:
        return f"{v:g}" if isinstance(v, float) else str(v)

    return [f"sequence.{k} is {show(a[k])} in {expected_what} but {show(b[k])} in {actual_what}"
            for k in a if k != "stride" and a[k] != b[k]]


def check_sequence(expected: SequenceConfig | dict[str, Any], actual: SequenceConfig | dict[str, Any],
                   expected_what: str = "the checkpoint", actual_what: str = "the recipe") -> None:
    e = expected if isinstance(expected, SequenceConfig) else SequenceConfig.from_dict(expected)
    a = actual if isinstance(actual, SequenceConfig) else SequenceConfig.from_dict(actual)
    diff = compare_sequences(e, a, expected_what, actual_what)
    if diff:
        raise SequenceConfigError("the sequence preprocessing differs: " + "; ".join(diff))


# ---------------------------------------------------------------------------- one track -> runs -> windows


@dataclass
class Run:
    """A stretch of one track without a gap longer than ``max_gap``, sampled at the configured rate."""

    first: int  # first and last frame with a valid point
    last: int
    pos: np.ndarray  # [n] position of each sample, in (fractional) source frames
    xy: np.ndarray  # [n, K, 2] pixels, NaN where missing
    valid: np.ndarray  # [n, K] bool
    box: np.ndarray  # [n, 4] x, y, w, h, NaN where unknown


@dataclass
class Window:
    start_frame: int  # both ends belong to the window
    end_frame: int
    run: int  # index of the run it was cut from
    valid_ratio: float  # valid points / (window * K); padding counts as missing
    x: np.ndarray  # [3, window, K] float32


def _resample(values: np.ndarray, ok: np.ndarray, lo: np.ndarray, hi: np.ndarray, frac: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray]:
    """``values [F, ..., D]`` with validity ``ok [F, ...]`` at positions between frames ``lo`` and ``hi``."""
    w = frac.reshape(-1, *([1] * (ok.ndim - 1)))
    a, b = ok[lo], ok[hi]
    near = np.where(w < 0.5, a, b)
    va, vb = np.where(a[..., None], values[lo], 0.0), np.where(b[..., None], values[hi], 0.0)
    both = a & b
    out = np.where(both[..., None], va * (1 - w[..., None]) + vb * w[..., None],
                   np.where(w[..., None] < 0.5, va, vb))
    valid = both | near
    out[~valid] = np.nan
    return out, valid


def track_runs(series: dict[str, Any], num_keypoints: int, fps: float, cfg: SequenceConfig, step: int = 1,
               first: int | None = None, last: int | None = None) -> list[Run]:
    """The runs of one track (an entry of :func:`~cvlib.pipeline.pose.read_pose_series`) between frames ``first``
    and ``last`` (both included; default: the whole track). ``step``: the pipeline read every ``step``-th frame."""
    from cvlib.pipeline.pose import series_array

    if not (math.isfinite(fps) and fps > 0):
        raise ValueError(f"the video's frame rate is unknown ({fps}): windows are cut in seconds of video time")
    frames, arr = series_array(series, num_keypoints, first, last)
    if not len(frames):
        return []
    ok = np.isfinite(arr).all(2)
    ok &= np.where(ok, arr[..., 2], -1.0) >= cfg.min_point_score
    lo0 = int(frames[0])
    box = np.full((len(frames), 4), np.nan)
    for f, b in zip(series["frames"], series["box"]):
        if b is not None and lo0 <= f <= frames[-1]:
            box[f - lo0] = b
    box_ok = np.isfinite(box).all(1)
    seen = np.flatnonzero(ok.any(1))
    if not len(seen):
        return []
    missing = (np.diff(seen) - step) / fps  # seconds of processed frames without a valid point
    cuts = np.flatnonzero(missing > cfg.max_gap + 1e-9)
    starts, ends = [0, *(cuts + 1)], [*cuts, len(seen) - 1]
    grid = series["frames"][0]  # a processed frame: the others are `step` apart
    runs = []
    for s, e in zip(starts, ends):
        a, b = int(seen[s]), int(seen[e])
        n = int(math.floor((b - a) * cfg.fps / fps + 1e-6)) + 1
        pos = a + np.arange(n) * fps / cfg.fps  # relative to lo0
        phase = (grid - lo0) % step
        k = np.floor((pos - phase) / step + 1e-6)
        lo = np.clip((k * step + phase).astype(int), a, b)
        frac = np.clip((pos - lo) / step, 0.0, 1.0)
        frac[frac < 1e-6] = 0.0
        hi = np.where(frac > 0, np.minimum(lo + step, b), lo)
        xy, valid = _resample(arr[..., :2], ok, lo, hi, frac)
        bx, _ = _resample(box, box_ok, lo, hi, frac)
        runs.append(Run(a + lo0, b + lo0, pos + lo0, xy, valid, bx))
    return runs


def window_starts(n: int, window: int, stride: int) -> list[int]:
    """First sample of each window over ``n`` samples; the last window ends at sample ``n - 1``."""
    if n <= window:
        return [0]
    starts = list(range(0, n - window + 1, stride))
    if starts[-1] != n - window:
        starts.append(n - window)
    return starts


def window_input(run: Run, start: int, cfg: SequenceConfig) -> np.ndarray:
    """``[3, window, K]`` input of the window that starts at sample ``start`` of ``run``."""
    xy, valid, box = (v[start:start + cfg.window] for v in (run.xy, run.valid, run.box))
    out = np.zeros((CHANNELS, cfg.window, xy.shape[1]), np.float32)
    if not valid.any():
        return out
    known = np.isfinite(box).all(1)
    centres = np.full((len(xy), 2), np.nan)
    centres[known] = box[known, :2] + box[known, 2:] / 2
    for i in np.flatnonzero(~known & valid.any(1)):  # no box recorded: the middle of the valid points
        centres[i] = xy[i][valid[i]].mean(0)
    has = np.isfinite(centres).all(1)
    pts = xy[valid]
    scale = float(np.median(box[known, 2:].max(1))) if known.any() else float((pts.max(0) - pts.min(0)).max())
    scale = scale if scale > 1e-3 else 1.0
    centre = np.where(has[:, None], centres, 0.0) if cfg.normalize == "frame" else centres[has].mean(0)[None]
    rel = (xy - centre[:, None]) / scale
    n = len(xy)
    out[:2, :n] = np.where(valid[..., None], rel, 0.0).transpose(2, 0, 1)
    out[2, :n] = valid
    return out


def track_windows(series: dict[str, Any], num_keypoints: int, fps: float, cfg: SequenceConfig, step: int = 1,
                  first: int | None = None, last: int | None = None, stride: int | None = None) -> list[Window]:
    """Every window of one track, in time order, including those with too little data (see ``valid_ratio``).

    Windows that only touch (``stride`` = ``window``) share no sample; the first then also holds the video frames
    between its last sample and the next window, so that a run has no frame without a window."""
    out: list[Window] = []
    for r, run in enumerate(track_runs(series, num_keypoints, fps, cfg, step, first, last)):
        n = len(run.pos)
        for s in window_starts(n, cfg.window, stride or cfg.stride):
            e = min(s + cfg.window, n) - 1
            ratio = float(run.valid[s:s + cfg.window].sum()) / (cfg.window * num_keypoints)
            start = int(round(run.pos[s]))
            if s and out[-1].end_frame < start - 1:
                out[-1].end_frame = start - 1
            out.append(Window(start, run.last if e == n - 1 else int(round(run.pos[e])), r, ratio,
                              window_input(run, s, cfg)))
    return out


# ---------------------------------------------------------------------------- dataset


class ActionDataset:
    """Windows of the labelled segments of an action snapshot (``train.json`` / ``val.json``; see
    ``docs/features/action-recognition.md``). Items: ``(x [3, window, K], label index, meta)``.

    ``skipped`` counts the segments that give no window: ``no_keypoints`` (no valid point in the segment) and
    ``too_little_data`` (every window is below ``min_valid``); ``dropped_windows`` counts the windows below
    ``min_valid`` of the segments that are used."""

    def __init__(self, ann_file: str | Path, cfg: SequenceConfig, transform: Any = None) -> None:
        self.cfg, self.transform = cfg, transform
        path = Path(ann_file)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("task") != "action":
            raise ValueError(f"{path} is not an action dataset (its task is '{data.get('task')}'); an action model "
                             "needs a snapshot of labelled track segments")
        self.classes = class_map(data["categories"])
        self.skeleton = Skeleton.from_dict(data["skeleton"])
        self.sources = {s["id"]: s for s in data["sources"]}
        index = {c["id"]: i for i, c in enumerate(self.classes)}
        k = self.skeleton.num_keypoints
        self.x: list[np.ndarray] = []
        self.labels: list[int] = []
        self.metas: list[dict[str, Any]] = []
        self.skipped = {"no_keypoints": 0, "too_little_data": 0}
        self.dropped_windows = 0
        self.segments: Counter[int] = Counter()
        self.groups = sorted({str(s["group"]) for s in data["sources"]})
        series: dict[Any, dict[str, Any]] = {}
        for seg in data["segments"]:
            src = self.sources[seg["source"]]
            if src["id"] not in series:
                series[src["id"]] = json.loads((path.parent / src["poses"]).read_text(encoding="utf-8"))["tracks"]
            track = series[src["id"]][str(seg["track_id"])]
            wins = track_windows(track, k, float(src["fps"]), cfg, int(src.get("step", 1)), seg["start_frame"],
                                 seg["end_frame"])
            good = [w for w in wins if w.valid_ratio >= cfg.min_valid]
            if not good:
                self.skipped["too_little_data" if wins else "no_keypoints"] += 1
                continue
            self.dropped_windows += len(wins) - len(good)
            label = index[seg["category_id"]]
            self.segments[label] += 1
            for w in good:
                self.x.append(w.x)
                self.labels.append(label)
                self.metas.append({
                    "image_id": len(self.metas), "file": src["video"], "job": src.get("job"),
                    "node": src.get("node"), "sequence": src["sequence"], "track_id": seg["track_id"],
                    "segment": seg["id"], "start_frame": w.start_frame, "end_frame": w.end_frame,
                    "start_time": round(w.start_frame / src["fps"], 3),
                    "end_time": round((w.end_frame + 1) / src["fps"], 3),
                    "segment_start": seg["start_frame"], "segment_end": seg["end_frame"],
                    "valid_ratio": round(w.valid_ratio, 3)})

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int) -> tuple[np.ndarray, int, dict[str, Any]]:
        x = self.x[i]
        return (self.transform(x) if self.transform is not None else x), self.labels[i], self.metas[i]

    def counts(self) -> list[int]:
        """Windows per class, in class order."""
        c = Counter(self.labels)
        return [c.get(i, 0) for i in range(len(self.classes))]

    def segment_counts(self) -> list[int]:
        """Segments per class that give at least one window."""
        return [self.segments.get(i, 0) for i in range(len(self.classes))]


def collate(batch: list[tuple[np.ndarray, int, dict[str, Any]]]):
    return (torch.from_numpy(np.stack([b[0] for b in batch])),
            [{"labels": torch.tensor([b[1]], dtype=torch.long)} for b in batch], [b[2] for b in batch])


class ActionTransform:
    """Training augmentation of a normalised window. Time order is never changed.

    ``scale``: a random size factor; ``noise``: jitter of the valid points (standard deviation in object sizes);
    ``drop``: share of points hidden at random (their mask becomes 0); ``hflip``: probability of mirroring (points
    of a flip pair swap). ``hflip`` is off unless asked for: it turns "to the left" into "to the right"."""

    def __init__(self, skeleton: Skeleton, scale: tuple[float, float] = (0.9, 1.1), noise: float = 0.02,
                 drop: float = 0.05, hflip: float = 0.0) -> None:
        self.scale, self.noise, self.drop, self.hflip = (float(scale[0]), float(scale[1])), noise, drop, hflip
        if not 0 < self.scale[0] <= self.scale[1]:
            raise ValueError(f"augment.scale must be [low, high] with 0 < low <= high, got {list(scale)}")
        if noise < 0 or not 0 <= drop < 1 or not 0 <= hflip <= 1:
            raise ValueError("augment: noise must be 0 or more, drop in [0, 1) and hflip in [0, 1]")
        self.perm = np.array(skeleton.flip_index())

    @classmethod
    def from_cfg(cls, skeleton: Skeleton, cfg: dict[str, Any] | None) -> ActionTransform:
        cfg = {k: v for k, v in (cfg or {}).items() if k != "pipeline"}
        unknown = [k for k in cfg if k not in ("scale", "noise", "drop", "hflip")]
        if unknown:
            raise ValueError(f"augment: unknown setting {', '.join(unknown)} for action recognition (settings: "
                             "scale, noise, drop, hflip)")
        return cls(skeleton, **cfg)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        if self.hflip and np.random.rand() < self.hflip:
            x = x[:, :, self.perm]
            x[0] = -x[0]
        x[:2] *= np.random.uniform(*self.scale)
        if self.noise:
            x[:2] += np.random.normal(0, self.noise, x[:2].shape)
        if self.drop:
            x[2] *= np.random.rand(*x[2].shape) >= self.drop
        x[:2] *= x[2]  # missing points stay at 0
        return x.astype(np.float32)


# ---------------------------------------------------------------------------- dataset files

SERIES_KEYS = ("frames", "state", "box", "score", "keypoints")  # what a dataset file keeps of a track


def write_tracks(path: Path, tracks: dict[int, dict[str, Any]]) -> None:
    """A dataset's own copy of the tracks of one source (entries of ``read_pose_series``), so training does not
    depend on the pose-tracking job still being there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"tracks": {str(t): {k: s[k] for k in SERIES_KEYS if k in s} for t, s in tracks.items()}}
    path.write_text(json.dumps(data), encoding="utf-8")


def dataset_json(skeleton: dict[str, Any], categories: list[dict[str, Any]], sources: list[dict[str, Any]],
                 segments: list[dict[str, Any]], description: str) -> dict[str, Any]:
    """The contents of ``train.json`` / ``val.json``. ``task`` stays first: checks read only the head of the file."""
    return {"task": "action", "info": {"description": description,
                                       "frames": "0-based; start_frame and end_frame both belong to the segment"},
            "skeleton": skeleton, "categories": categories, "sources": sources, "segments": segments}

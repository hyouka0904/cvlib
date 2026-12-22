"""Synthetic action videos: kites (skeleton ``kite5``) whose action can only be told from the order of the frames.

Four actions in two pairs; both of a pair show the same poses in the opposite order:

* ``left_to_right`` / ``right_to_left``: the kite crosses the image, start and end points swapped;
* ``grow`` / ``shrink``: the kite changes size in place, start and end sizes swapped.

A video lasts 6 seconds at 10, 15 or 30 frames per second (by seed). Three kites move in separate lanes at the
same time, each with its own track ID and two actions one after the other (2.4 s each, 0.3 s still in between), so
different tracks show different actions on the same frame. By construction every kite is missing for a short moment
(0.2 to 0.3 s) in one of its actions, and in every third video one kite is missing for 1 second. Everything follows
from the seed.

Written as a real video with its ground truth (:meth:`SyntheticActionSequence.write`), or without any model as pose
tracks with noise, low-confidence points and lost frames (:meth:`SyntheticActionSequence.series`), which
:func:`write_action_dataset` turns into a training set. For tests and controlled comparisons only: results on these
sequences are *synthetic*.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cvlib.data.synthetic_kpt import category, kite_points
from cvlib.tracking.synthetic_pose import SyntheticPoseSequence

ACTIONS = ["left_to_right", "right_to_left", "grow", "shrink"]
FPS = (10.0, 15.0, 30.0)
SECONDS, START, ACT, PAUSE = 6.0, 0.3, 2.4, 0.3
SMALL, LARGE = 13.0, 23.0


@dataclass
class Phase:
    action: int
    f0: int  # first and last frame of the action
    f1: int
    x0: float
    x1: float
    s0: float
    s1: float


@dataclass
class ActionObject:
    gid: int
    y: float
    angle: float
    first: int  # first and last frame the kite is in the video
    last: int
    phases: list[Phase] = field(default_factory=list)
    hidden: list[tuple[int, int]] = field(default_factory=list)  # frames [a, b) it is not drawn

    def state(self, f: int) -> tuple[float, float]:
        """``(x, size)`` on frame ``f``: moving inside a phase, still between phases."""
        x, s = self.phases[0].x0, self.phases[0].s0
        for p in self.phases:
            if f >= p.f0:
                t = min(1.0, (f - p.f0) / (p.f1 - p.f0))
                x, s = p.x0 + (p.x1 - p.x0) * t, p.s0 + (p.s1 - p.s0) * t
        return x, s


class SyntheticActionSequence(SyntheticPoseSequence):
    objects: list[ActionObject]  # type: ignore[assignment]

    def __init__(self, seed: int = 0, fps: float | None = None, width: int = 320, height: int = 192,
                 name: str | None = None, noise: float = 3.0) -> None:
        fps = float(fps or FPS[seed % len(FPS)])
        super().__init__(seed, int(round(SECONDS * fps)), width, height, fps, name or f"action-{seed:03d}", noise)

    def _plan(self, rng: np.random.Generator) -> list[ActionObject]:  # type: ignore[override]
        self.occluder = (0, 0, 0, 0)
        self.empty_frames = list(range(int(round(START * self.fps))))
        self.long_gap = (0, 0)

        def frame(t: float) -> int:
            return int(round(t * self.fps))

        first_actions = rng.permutation(4)[:3]
        objs = []
        for lane, a in enumerate(int(v) for v in first_actions):
            left, right = self.w * rng.uniform(0.14, 0.24), self.w * rng.uniform(0.76, 0.86)
            at_left = a == 0 or (a != 1 and bool(rng.integers(2)))
            small = a == 2 or (a != 3 and bool(rng.integers(2)))
            o = ActionObject(lane + 1, self.h * (0.18 + 0.32 * lane), float(rng.uniform(-0.3, 0.3)), frame(START),
                             self.n - 1)
            t = START
            for _ in range(2):
                x = left if at_left else right
                s = SMALL if small else LARGE
                if a < 2:
                    at_left = not at_left
                else:
                    small = not small
                o.phases.append(Phase(a, frame(t), frame(t + ACT) - 1, x, left if at_left else right, s,
                                      SMALL if small else LARGE))
                t += ACT + PAUSE
                # next: the other kind of action, or back again
                a = (0 if at_left else 1) if rng.integers(2) else (2 if small else 3)
            p = o.phases[int(rng.integers(2))]
            h0 = p.f0 + frame(rng.uniform(0.6, 1.4))
            o.hidden.append((h0, h0 + max(2, frame(rng.uniform(0.2, 0.3)))))
            if self.seed % 3 == 0 and lane == 1:  # the last action of the middle lane, for a second
                h0 = o.phases[1].f0 + frame(0.8)
                o.hidden = [(h0, h0 + frame(1.0))]
                self.long_gap = o.hidden[0]
            objs.append(o)
        return objs

    def _points(self, o: ActionObject, f: int) -> np.ndarray | None:  # type: ignore[override]
        if not o.first <= f <= o.last or any(a <= f < b for a, b in o.hidden):
            return None
        x, s = o.state(f)
        return kite_points(x, o.y, s, o.angle)

    def segments(self) -> list[dict[str, Any]]:
        """Ground truth: ``{track_id, action, start_frame, end_frame}``, both frames included."""
        return [{"track_id": o.gid, "action": ACTIONS[p.action], "start_frame": p.f0, "end_frame": p.f1}
                for o in self.objects for p in o.phases]

    def series(self, jitter: float = 0.6, low: float = 0.04) -> dict[int, dict[str, Any]]:
        """The tracks as ``read_pose_series`` would return them for a good tracker and keypoint model: points
        ``jitter`` pixels off, a share ``low`` of them misplaced with a low confidence, lost while hidden."""
        rng = np.random.default_rng((self.seed, 77))
        out: dict[int, dict[str, Any]] = {}
        for o in self.objects:
            s: dict[str, Any] = {"track_id": o.gid, "class": 0, "name": "kite", "frames": [], "time": [],
                                 "state": [], "track_box": [], "box": [], "score": [], "keypoints": [],
                                 "skip_reason": []}
            for f in range(o.first, o.last + 1):
                gt = next((g for g in self.gt(f) if g.gid == o.gid), None)
                s["frames"].append(f)
                s["time"].append(round(f / self.fps, 4))
                s["state"].append("lost" if gt is None else "tracked")
                s["skip_reason"].append("no_detection" if gt is None else None)
                if gt is None:
                    for k in ("track_box", "box", "score", "keypoints"):
                        s[k].append(None)
                    continue
                x0, y0, x1, y1 = gt.box
                pts = gt.keypoints[:, :2] + rng.normal(0, jitter, (5, 2))
                score = rng.uniform(0.6, 0.95, 5)
                bad = rng.random(5) < low
                pts[bad] += rng.normal(0, 25, (int(bad.sum()), 2))
                score[bad] = rng.uniform(0.01, 0.1, int(bad.sum()))
                s["track_box"].append([x0, y0, x1, y1])
                s["box"].append([x0, y0, round(x1 - x0, 2), round(y1 - y0, 2)])
                s["score"].append(0.9)
                s["keypoints"].append([[round(float(x), 2), round(float(y), 2), round(float(c), 3)]
                                       for (x, y), c in zip(pts, score)])
            out[o.gid] = s
        return out

    def write(self, out: str | Path) -> Path:
        """As :meth:`SyntheticPoseSequence.write`, plus ``<name>/actions.json`` with the ground-truth segments."""
        video = super().write(out)
        (video.parent / self.name / "actions.json").write_text(json.dumps(
            {"sequence": self.name, "fps": self.fps, "frames_total": self.n, "classes": ACTIONS,
             "segments": self.segments()}, indent=1), encoding="utf-8")
        return video


def write_action_dataset(out: str | Path, splits: dict[str, list[int]]) -> dict[str, dict[str, Any]]:
    """``out/<split>.json`` and ``out/poses/*.json`` from the noisy ground-truth tracks of the given seeds: the
    training set of ``pose_tcn_action_synthetic_smoke.yaml``. A seed is one source video and may be used once."""
    from cvlib.data.action import dataset_json, write_tracks
    from cvlib.data.keypoints import Skeleton

    used = [s for v in splits.values() for s in v]
    if len(set(used)) != len(used):
        raise ValueError("a seed is a source video: it can only be in one split")
    out = Path(out)
    skeleton = Skeleton.from_category(category()).to_dict()
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(ACTIONS)]
    done = {}
    for split, seeds in splits.items():
        sources, segments = [], []
        for seed in seeds:
            seq = SyntheticActionSequence(seed)
            rel = f"poses/{seq.name}.json"
            write_tracks(out / rel, seq.series())
            sources.append({"id": len(sources) + 1, "video": f"{seq.name}.mp4", "sequence": seq.name, "job": None,
                            "node": None, "group": f"seed:{seed}", "fps": seq.fps, "frames": seq.n, "step": 1,
                            "poses": rel})
            for g in seq.segments():
                segments.append({"id": len(segments) + 1, "source": len(sources), "track_id": g["track_id"],
                                 "start_frame": g["start_frame"], "end_frame": g["end_frame"],
                                 "category_id": ACTIONS.index(g["action"]) + 1})
        done[split] = dataset_json(skeleton, cats, sources, segments, "cvlib synthetic actions")
        (out / f"{split}.json").write_text(json.dumps(done[split]), encoding="utf-8")
    return done

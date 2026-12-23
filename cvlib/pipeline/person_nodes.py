"""Action models that need more than one track's keypoints: ``clip_action_model`` looks at the pixels of each tracked
person (task ``video``), ``interaction_model`` at the keypoints of two people (task ``interaction``).

Both read a ``pose_input`` and give the same ``Actions`` as ``action_model``, joined by the same rule
(:func:`cvlib.pipeline.action_nodes.merge_windows`).
"""

from __future__ import annotations

from itertools import groupby
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from pydantic import Field

from cvlib.pipeline.action_nodes import REASONS, ActionParams, PoseInput, merge_windows
from cvlib.pipeline.nodes import Port, RecipeNode, RunContext, _err, register, resolve_model
from cvlib.pipeline.spec import CheckContext, Issue
from cvlib.pipeline.types import ActionResult, PoseTrack
from cvlib.tasks import TASKS


class KitActionNode(RecipeNode):
    inputs = {"poses": Port("PoseTrack", description="pose tracks, from a Pose Tracks input")}
    outputs = {"actions": "Actions"}
    timing = "action"
    task: ClassVar[str]

    @classmethod
    def check(cls, node_id: str, p: Any, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        from cvlib.core.config import load_recipe
        from cvlib.engine.predictor import weights_spec
        from cvlib.kits.run import checkpoint_dict
        from cvlib.tasks import check_compatibility, recipe_task

        try:
            path, weights, overrides = resolve_model(p)
        except (FileNotFoundError, ValueError) as e:
            return [_err(node_id, str(e), "job" if p.job else "recipe")]
        try:
            recipe = load_recipe(path, overrides, weights)
            task = recipe_task(recipe)
        except Exception as e:  # noqa: BLE001
            return [_err(node_id, f"cannot read recipe: {e}", "recipe")]
        if task.name != cls.task:
            return [_err(node_id, f"'{path.stem}' is a {task.label} model; this node needs a "
                                  f"{TASKS[cls.task].label.lower()} model", "recipe")]
        bad = check_compatibility(task, recipe)
        if bad:
            return [_err(node_id, "; ".join(bad), "recipe")]
        if not weights:
            return [_err(node_id, "no weights: choose a checkpoint or a training job", "weights")]
        spec = weights_spec(weights)
        if "path" in spec and not Path(spec["path"]).is_file():
            return [_err(node_id, f"checkpoint '{spec['path']}' does not exist", "weights")]
        if not ctx.deep or "path" not in spec:
            return []
        ckpt = checkpoint_dict(spec["path"])
        if ckpt.get("task") != cls.task:
            return [_err(node_id, f"'{weights}' is not a checkpoint of a {TASKS[cls.task].label.lower()} model",
                         "job" if p.job else "weights")]
        src = ctx.upstream(node_id, "poses")
        try:
            run = PoseInput.open(ctx.params[src.id]) if src is not None and src.id in ctx.params else None
        except (ValueError, FileNotFoundError):
            return []  # the input node says so
        return cls._check_run(node_id, p, ckpt, run) if run is not None else []

    @classmethod
    def _check_run(cls, node_id: str, p: Any, ckpt: dict[str, Any], run: Any) -> list[Issue]:
        return []

    def __init__(self, node_id: str, params: Any, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self.counts = {"tracks": 0, "windows": 0, "windows_judged": 0, "segments": 0, "unknown_segments": 0}
        self._skeleton: dict[str, Any] = {}

    def _load(self, device: str | None) -> Any:
        from cvlib.core.config import load_recipe
        from cvlib.kits.run import KitModel

        return KitModel(load_recipe(self.recipe_path, self.overrides, self.weights), self.weights, device)

    @property
    def names(self) -> list[str]:
        return self._predictor().kit.names()

    def _rows(self, windows: list[tuple[int, int, float]], probs: list[np.ndarray | None], reason: str
              ) -> list[dict[str, Any]]:
        """Window records as in ``actions.jsonl``; ``reason`` for those that were not judged."""
        rows = []
        for (a, b, ratio), q in zip(windows, probs):
            c = int(q.argmax()) if q is not None else None
            low = q is not None and q[c] < self.p.threshold
            rows.append({"start_frame": a, "end_frame": b, "valid_ratio": round(ratio, 3), "class": c,
                         "action": self.names[c] if c is not None and not low else None,
                         "score": round(float(q[c]), 4) if q is not None else None,
                         "reason": "low_score" if low else None if q is not None else reason, "probs": q})
        return rows

    def _result(self, track: PoseTrack, rows: list[dict[str, Any]], segments: list[dict[str, Any]]
                ) -> dict[str, Any]:
        for r in rows:
            r["probs"] = [round(float(v), 4) for v in r["probs"]] if r["probs"] is not None else None
        self._skeleton = track.skeleton
        for k, v in (("tracks", 1), ("windows", len(rows)),
                     ("windows_judged", sum(r["probs"] is not None for r in rows)), ("segments", len(segments)),
                     ("unknown_segments", sum(s["action"] is None for s in segments))):
            self.counts[k] += v
        return {"actions": ActionResult(track, rows, segments)}

    def _sequence(self) -> dict[str, Any]:
        raise NotImplementedError

    def close(self) -> dict[str, Any]:
        p = self.p
        return {**self.counts, "classes": self.names, "skeleton": self._skeleton, "sequence": self._sequence(),
                "rules": {"threshold": p.threshold, "min_duration": p.min_duration, **self._rules(),
                          "merge": "per frame, average the class probabilities of the judged windows covering it; the "
                                   "best class if it reaches the threshold, else unknown; consecutive frames with the "
                                   "same result form a segment",
                          "unknown": {**REASONS, **self.reasons}}}

    reasons: ClassVar[dict[str, str]] = {}

    def _rules(self) -> dict[str, Any]:
        return {}


# ---------------------------------------------------------------------- pixels


class ClipActionParams(ActionParams):
    weights: str = Field("", description="a checkpoint of a video classification model")
    stride: float | None = Field(None, gt=0, description="seconds between clips (default: half a clip)")  # type: ignore
    batch: int = Field(8, ge=1, le=256, description="clips per forward pass")


@register
class ClipActionModel(KitActionNode):
    type, label, task = "clip_action_model", "Clip Action Model", "video"
    description = ("Classifies clips cut out of the video around each tracked person and joins them into action "
                   "segments. The source video is read once per track.")
    Params = ClipActionParams

    @classmethod
    def _check_run(cls, node_id: str, p: Any, ckpt: dict[str, Any], run: Any) -> list[Issue]:
        gone = [s["path"] for s in run.sequences if not Path(s["path"]).is_file()]
        return [_err(node_id, f"the source video {gone[0]} is gone: this model reads the pixels", None)] if gone else []

    def _sequence(self) -> dict[str, Any]:
        c = self._predictor().kit.clip
        return {"frames": c.frames, "stride": c.stride, "fps": c.fps or None, "margin": c.margin}

    def process(self, frame: Any, inputs: dict[str, Any]) -> dict[str, Any]:
        from cvlib.kits.base import read_video
        from cvlib.kits.video import ClipTransform, person_crop, track_boxes

        track: PoseTrack = inputs["poses"]
        pred = self._predictor()
        kit, clip = pred.kit, pred.kit.clip
        frames = track.series["frames"]
        first, last = frames[0], frames[-1]
        boxes = track_boxes(track.series)
        span = clip.span(track.fps)
        hop = max(1, round(self.p.stride * track.fps) if self.p.stride else span // 2)
        starts = list(range(first, max(last - span + 1, first) + 1, hop))
        if starts[-1] + span - 1 < last:
            starts.append(last - span + 1)
        windows, jobs = [], []
        for s in starts:
            e = min(s + span - 1, last)
            seen = int(((boxes[0] >= s) & (boxes[0] <= e)).sum()) * track.step / (e - s + 1)
            windows.append((s, e, min(seen, 1.0)))
            jobs.append(clip.positions(s, last, track.fps) if seen >= 0.5 else None)
        need: dict[int, list[int]] = {}
        for i, pos in enumerate(jobs):
            for f in pos or ():
                need.setdefault(f, []).append(i)
        crops: dict[int, dict[int, np.ndarray]] = {i: {} for i, pos in enumerate(jobs) if pos}
        rects: dict[int, tuple[int, int, int, int]] = {}
        end = max(need, default=-1)
        for i, _, image in read_video(track.video):
            for w in need.get(i, ()):
                if w not in rects:
                    rects[w] = person_crop(boxes, jobs[w], clip.margin, image.shape)  # type: ignore[assignment,arg-type]
                x0, y0, x1, y1 = rects[w]
                crops[w][i] = image[y0:y1, x0:x1].copy()
            if i >= end:
                break
        transform = ClipTransform(kit.size, kit.recipe.get("augment"), False)
        ready = [w for w, got in crops.items() if len(got) == len(set(jobs[w]))]
        probs: list[np.ndarray | None] = [None] * len(windows)
        for k in range(0, len(ready), self.p.batch):
            import torch

            part = ready[k:k + self.p.batch]
            x = torch.stack([transform([crops[w][f] for f in jobs[w]], True) for w in part])
            with torch.inference_mode():
                for w, q in zip(part, kit.probs(pred.det, x, pred.device)):
                    probs[w] = q.astype(np.float64)
        rows = self._rows(windows, probs, "not_enough_data")
        segments = merge_windows(first, last, rows, self.names, self.p.threshold, track.fps, self.p.min_duration,
                                 track.step)
        return self._result(track, rows, segments)


# ---------------------------------------------------------------------- two people


class InteractionParams(ActionParams):
    weights: str = Field("", description="a checkpoint of a two-person interaction model")
    max_distance: float = Field(2.0, gt=0, description="people farther apart than this are not judged together, in "
                                                       "lengths of the larger person")


@register
class InteractionModel(KitActionNode):
    type, label, task = "interaction_model", "Interaction Model", "interaction"
    description = ("Classifies what two people do together from the keypoints of both; every pair of tracks that come "
                   "near each other is judged, and a person's segments name the partner.")
    Params = InteractionParams
    reasons = {"alone": "no other person is near"}

    @classmethod
    def _check_run(cls, node_id: str, p: Any, ckpt: dict[str, Any], run: Any) -> list[Issue]:
        from cvlib.data.keypoints import compare_skeletons

        errors, _ = compare_skeletons(ckpt.get("skeleton"), run.skeleton, "the interaction model", "the pose tracks")
        return [_err(node_id, e, "job" if p.job else "weights") for e in errors]

    def __init__(self, node_id: str, params: Any, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self._pairs: dict[tuple[str, int, int], list[dict[str, Any]]] = {}

    def _sequence(self) -> dict[str, Any]:
        return self._predictor().kit.sequence.to_dict()

    def _rules(self) -> dict[str, Any]:
        return {"max_distance": self.p.max_distance,
                "partner": "per frame the pair with the highest score of an action"}

    def _pair(self, track: PoseTrack, other: int) -> list[dict[str, Any]]:
        """Window records of two tracks, kept until the partner's turn."""
        from cvlib.kits.interaction import pair_windows

        a, b = sorted((track.track_id, other))
        key = (track.sequence, a, b)
        if key in self._pairs:
            return self._pairs.pop(key)
        import torch

        pred = self._predictor()
        cfg = pred.kit.sequence
        wins = [w for w in pair_windows(track.group[a], track.group[b], len(track.skeleton["keypoints"]), track.fps,
                                        cfg, track.step, stride=self.p.stride) if w.distance <= self.p.max_distance]
        good = [i for i, w in enumerate(wins) if w.valid_ratio >= cfg.min_valid]
        probs: list[np.ndarray | None] = [None] * len(wins)
        for k in range(0, len(good), self.p.batch):
            part = good[k:k + self.p.batch]
            x = torch.from_numpy(np.stack([wins[i].x for i in part])).to(pred.device)
            with torch.inference_mode():
                for i, q in zip(part, pred.det(x).float().softmax(1).cpu().numpy()):
                    probs[i] = q.astype(np.float64)
        rows = self._rows([(w.start_frame, w.end_frame, w.valid_ratio) for w in wins], probs, "not_enough_data")
        self._pairs[key] = rows
        return rows

    def process(self, frame: Any, inputs: dict[str, Any]) -> dict[str, Any]:
        track: PoseTrack = inputs["poses"]
        first, last = track.series["frames"][0], track.series["frames"][-1]
        n = last - first + 1
        best: list[tuple[int, int] | None] = [None] * n  # per frame (partner, index of its segment)
        rank = np.full(n, -1.0)
        kept: dict[int, list[dict[str, Any]]] = {}
        rows = []
        for other in sorted(track.group):
            if other == track.track_id:
                continue
            wins = self._pair(track, other)
            if not wins:
                continue
            segs = kept[other] = merge_windows(first, last, wins, self.names, self.p.threshold, track.fps,
                                               self.p.min_duration, track.step)
            rows += [{**w, "partner": other} for w in wins]
            for i, s in enumerate(segs):
                if s["reason"] == "no_data":
                    continue
                value = 1 + s["score"] if s["action"] else s["candidate_score"] or 0.0
                a, b = s["start_frame"] - first, s["end_frame"] - first + 1
                for f in np.flatnonzero(rank[a:b] < value) + a:
                    best[f], rank[f] = (other, i), value
        segments = []
        for pick, run in groupby(range(n), key=lambda f: best[f]):
            at = list(run)
            a, b = first + at[0], first + at[-1]
            base = kept[pick[0]][pick[1]] if pick else {"class": None, "action": None, "score": None,
                                                        "reason": "alone", "candidate": None, "candidate_score": None}
            segments.append({**base, "start_frame": a, "end_frame": b, "start_time": round(a / track.fps, 3),
                             "end_time": round((b + 1) / track.fps, 3), "partner": pick[0] if pick else None})
        return self._result(track, sorted(rows, key=lambda r: r["start_frame"]), segments)

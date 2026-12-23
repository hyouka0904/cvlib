"""Pipeline nodes for skeleton action recognition on a finished pose-tracking run.

``pose_input`` streams the tracks of a ``track-keypoints`` run (one item per track, no video is decoded),
``action_model`` classifies sliding windows of each track on its own and joins them into time segments, and
``action_output`` writes them.

**Windows** are cut by :func:`cvlib.data.action.track_windows` with the settings stored in the checkpoint.

**Segments** (:func:`merge_windows`). For every video frame from the track's first to its last:

1. average the class probabilities of all judged windows that cover the frame;
2. the best class wins when its average is at least ``threshold``; otherwise the frame is unknown (``low_score``);
3. a frame that only windows with too little data cover is unknown (``not_enough_data``); a frame no window covers
   lies in a gap longer than ``max_gap`` and is unknown (``no_data``).

Consecutive frames with the same result form one segment, so every frame of a track is in exactly one segment. A
segment of an action shorter than ``min_duration`` seconds becomes unknown (``too_short``). Its score is the mean over
its frames. ``start_frame`` and ``end_frame`` both belong to the segment; ``end_time`` is ``(end_frame + 1) / fps``.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field

from cvlib.core.schema import Args
from cvlib.pipeline.nodes import (
    ModelParams,
    Node,
    Port,
    RecipeNode,
    RunContext,
    _err,
    _safe_name,
    register,
    resolve_model,
)
from cvlib.pipeline.spec import CheckContext, Issue
from cvlib.pipeline.types import ActionResult, PoseTrack, SequenceInfo

ACTION_FORMAT = "cvlib-actions/1"
REASONS = {
    "low_score": "the best class is below the threshold",
    "not_enough_data": "the windows here have fewer valid points than min_valid",
    "no_data": "the track has no keypoints here for longer than max_gap",
    "too_short": "an action shorter than min_duration",
}
CSV_COLUMNS = ["video", "sequence", "track_id", "start_frame", "end_frame", "start_time", "end_time", "action", "score",
               "reason", "candidate", "candidate_score", "partner"]


def merge_windows(first: int, last: int, windows: list[dict[str, Any]], names: list[str], threshold: float, fps: float,
                  min_duration: float = 0.0, step: int = 1) -> list[dict[str, Any]]:
    """The segments of frames ``first`` to ``last``. ``windows``: ``{"start_frame", "end_frame", "probs"}``, with
    ``probs`` ``None`` for a window with too little data. ``step``: the video was read every
    ``step``-th frame; the frames in between take the result of the read frame before them, so that a segment always
    holds one that can be shown. The rule is in the module's documentation."""
    n = last - first + 1
    total, hits, seen = np.zeros((n, len(names))), np.zeros(n), np.zeros(n, bool)
    for w in windows:
        a, b = max(w["start_frame"], first) - first, min(w["end_frame"], last) - first + 1
        seen[a:b] = True
        if w["probs"] is not None:
            total[a:b] += w["probs"]
            hits[a:b] += 1
    read = np.arange(n) // step * step
    total, hits, seen = total[read], hits[read], seen[read]
    mean = total / np.maximum(hits, 1)[:, None]
    best = mean.argmax(1)
    state: list[int | str] = []
    for i in range(n):
        if hits[i]:
            state.append(int(best[i]) if mean[i, best[i]] >= threshold else "low_score")
        else:
            state.append("not_enough_data" if seen[i] else "no_data")
    out: list[dict[str, Any]] = []
    for value, run in groupby(range(n), key=lambda i: state[i]):
        rows = list(run)
        a, b = rows[0], rows[-1]
        seg: dict[str, Any] = {"start_frame": first + a, "end_frame": first + b,
                               "start_time": round((first + a) / fps, 3), "end_time": round((first + b + 1) / fps, 3),
                               "class": None, "action": None, "score": None, "reason": None, "candidate": None,
                               "candidate_score": None}
        p = mean[a:b + 1].mean(0)
        if isinstance(value, int) and len(rows) / fps >= min_duration - 1e-9:
            seg.update({"class": value, "action": names[value], "score": round(float(p[value]), 4)})
        else:
            seg["reason"] = "too_short" if isinstance(value, int) else value
            if hits[a]:  # the class it would have been
                c = int(p.argmax())
                seg.update(candidate=names[c], candidate_score=round(float(p[c]), 4))
        out.append(seg)
    return out


# ---------------------------------------------------------------------- input


class PoseInputParams(Args):
    job: int | None = Field(None, ge=1, description="a finished pose-tracking job (track-keypoints pipeline)")
    path: str = Field("", description="or its keypoint file (.jsonl, with the .meta.json beside it)")
    node: str | None = Field(None, description="with a job: which JSON output, when it wrote several")
    sequence: str | None = Field(None, description="only this video of the run (default: every video)")


@register
class PoseInput(Node):
    type, category, label = "pose_input", "input", "Pose Tracks"
    description = ("Reads the keypoint tracks of a finished pose-tracking run, one track at a time; the video is not "
                   "read.")
    Params = PoseInputParams
    outputs = {"poses": "PoseTrack"}
    unit = "track"
    timing = "input"

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self.source = self.open(self.p)  # type: ignore[arg-type]
        self.sha256 = self.source.sha256

    @staticmethod
    def open(p: PoseInputParams) -> Any:
        from cvlib.pipeline.pose import job_poses, open_poses

        if p.job is not None:
            return job_poses(p.job, p.node)
        if not p.path:
            raise ValueError("choose a finished pose-tracking job (or a poses.jsonl file)")
        return open_poses(p.path)

    @classmethod
    def check(cls, node_id: str, p: PoseInputParams, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        try:
            run = cls.open(p)
            if p.sequence is not None:
                run.sequence(p.sequence)
            rates = [s["name"] for s in run.sequences if not s.get("fps") and p.sequence in (None, s["name"])]
        except (ValueError, FileNotFoundError) as e:
            return [_err(node_id, str(e), "job" if p.job is not None or not p.path else "path")]
        if rates:
            return [_err(node_id, f"the frame rate of {', '.join(rates)} is unknown: windows are cut in seconds of "
                                  "video time", "sequence")]
        return []

    def sequences(self) -> list[SequenceInfo]:
        from cvlib.pipeline.pose import read_pose_series

        want = self.p.sequence  # type: ignore[attr-defined]
        self._series = read_pose_series(self.source.path, want)
        out = []
        for s in self.source.sequences:
            if want is None or s["name"] == want:
                n = len(self._series.get(s["name"], {}))
                out.append(SequenceInfo(s["name"], s["path"], float(s["fps"]), n, s.get("width", 0), s.get("height", 0),
                                        bool(s.get("is_video")), s.get("start", 0), s.get("stride", 1),
                                        {"frames": s["frames"]} | ({"end": s["end"]} if "end" in s else {})))
        return out

    def frames(self, seq: SequenceInfo) -> Iterator[PoseTrack]:
        group = self._series.get(seq.name, {})
        for tid, series in sorted(group.items()):
            yield PoseTrack(seq.path, seq.name, tid, series, self.source.skeleton, seq.fps, seq.stride, group)

    def provenance(self) -> dict[str, Any]:
        return {"job": self.source.job, "node": self.source.node, "file": str(self.source.path),
                "sha256": self.sha256}


# ---------------------------------------------------------------------- model


class ActionParams(Args):
    recipe: str = ModelParams.model_fields["recipe"]
    weights: str = Field("", description="an action checkpoint from cvlib training (it holds the skeleton, the "
                                         "classes and the sequence preprocessing)")
    job: int | None = ModelParams.model_fields["job"]
    checkpoint: str = ModelParams.model_fields["checkpoint"]
    overrides: list[str] = Field(default_factory=list, description="recipe overrides (key=value)")
    threshold: float = Field(0.6, ge=0.0, le=1.0, description="below this averaged score a frame is unknown")
    stride: int | None = Field(None, ge=1, description="samples between windows (default: the model's own setting)")
    min_duration: float = Field(0.3, ge=0.0, description="seconds: a shorter action segment becomes unknown")
    batch: int = Field(64, ge=1, le=4096, description="windows per forward pass")
    device: str = ModelParams.model_fields["device"]


@register
class ActionModel(RecipeNode):
    type, label, task = "action_model", "Action Model", "action"
    description = ("Classifies sliding windows of each track's keypoints on its own and joins them into action "
                   "segments; too little data or a low score gives an unknown segment with the reason.")
    Params = ActionParams
    inputs = {"poses": Port("PoseTrack", description="pose tracks, from a Pose Tracks input")}
    outputs = {"actions": "Actions"}
    timing = "action"

    @classmethod
    def check(cls, node_id: str, p: ActionParams, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        from cvlib.pipeline.classify_nodes import check_trained_model

        issues = check_trained_model(node_id, p, ctx, "action", "an action model")
        src = ctx.upstream(node_id, "poses")
        if issues or not ctx.deep:
            return issues
        from cvlib.data.action import SequenceConfig
        from cvlib.data.keypoints import compare_skeletons
        from cvlib.engine.predictor import read_checkpoint

        ckpt = read_checkpoint(resolve_model(p)[1])
        problem = cls._stride_problem(p, SequenceConfig.from_dict(ckpt["sequence"]).window) if ckpt.get("sequence") \
            else None
        if problem:
            issues = [_err(node_id, problem, "stride")]
        if src is None or src.id not in ctx.params:
            return issues
        try:
            run = PoseInput.open(ctx.params[src.id])
        except (ValueError, FileNotFoundError):
            return issues  # the input node says so
        errors, warnings = compare_skeletons(ckpt.get("skeleton"), run.skeleton, "the action model", "the pose tracks")
        return issues + [_err(node_id, e, "job" if p.job else "weights") for e in errors] + \
            [Issue("warning", w, node_id) for w in warnings if "sigmas" not in w]

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self.counts = {"tracks": 0, "windows": 0, "windows_judged": 0, "segments": 0, "unknown_segments": 0}

    def _load(self, device: str | None) -> Any:
        from cvlib.engine.predictor import ActionPredictor

        pred = ActionPredictor(self.recipe_path, self.weights, self.overrides, device)
        problem = self._stride_problem(self.p, pred.sequence.window)  # type: ignore[arg-type]
        if problem:
            raise ValueError(problem)
        return pred

    @staticmethod
    def _stride_problem(p: ActionParams, window: int) -> str | None:
        if p.stride is None or p.stride <= window:
            return None
        return (f"stride {p.stride} is larger than the model's window of {window} samples: the frames between two "
                "windows would not be looked at")

    def _about(self) -> dict[str, Any]:
        return {"skeleton": self._pred.skeleton.to_dict(), "sequence": self._pred.sequence.to_dict()}

    def rules(self) -> dict[str, Any]:
        p: ActionParams = self.p  # type: ignore[assignment]
        cfg = self._predictor().sequence
        return {"threshold": p.threshold, "window_stride": p.stride or cfg.stride, "min_duration": p.min_duration,
                "min_valid": cfg.min_valid, "max_gap": cfg.max_gap,
                "merge": "per frame, average the class probabilities of the judged windows covering it; the best "
                         "class if it reaches the threshold, else unknown; a frame the pipeline did not read takes "
                         "the result of the read frame before it; consecutive frames with the same result form a "
                         "segment",
                "score": "mean over the segment's frames of the averaged class probability",
                "frames": "0-based video frames; start_frame and end_frame both belong to the segment; start_time = "
                          "start_frame / fps, end_time = (end_frame + 1) / fps",
                "unknown": REASONS}

    def process(self, track: PoseTrack, inputs: dict[str, Any]) -> dict[str, Any]:  # type: ignore[override]
        from cvlib.data.action import track_windows

        p: ActionParams = self.p  # type: ignore[assignment]
        pred = self._predictor()
        track = inputs["poses"]
        cfg = pred.sequence
        wins = track_windows(track.series, pred.skeleton.num_keypoints, track.fps, cfg, track.step, stride=p.stride)
        good = [w.valid_ratio >= cfg.min_valid for w in wins]
        probs = iter(pred.classify([w.x for w, ok in zip(wins, good) if ok], p.batch))
        rows = []
        for w, ok in zip(wins, good):
            q = next(probs) if ok else None
            c = int(q.argmax()) if q is not None else None
            low = q is not None and q[c] < p.threshold
            rows.append({"start_frame": w.start_frame, "end_frame": w.end_frame, "valid_ratio": round(w.valid_ratio, 3),
                         "class": c, "action": pred.names[c] if c is not None and not low else None,
                         "score": round(float(q[c]), 4) if q is not None else None,
                         "reason": "low_score" if low else None if ok else "not_enough_data", "probs": q})
        frames = track.series["frames"]
        segments = merge_windows(frames[0], frames[-1], rows, pred.names, p.threshold, track.fps, p.min_duration,
                                 track.step)
        for r in rows:
            r["probs"] = [round(float(v), 4) for v in r["probs"]] if r["probs"] is not None else None
        for k, v in (("tracks", 1), ("windows", len(rows)), ("windows_judged", sum(good)), ("segments", len(segments)),
                     ("unknown_segments", sum(s["action"] is None for s in segments))):
            self.counts[k] += v
        return {"actions": ActionResult(track, rows, segments)}

    def close(self) -> dict[str, Any]:
        pred = self._predictor()
        return {**self.counts, "classes": pred.names, "skeleton": pred.skeleton.to_dict(),
                "sequence": pred.sequence.to_dict(), "rules": self.rules()}


# ---------------------------------------------------------------------- output


class ActionOutputParams(Args):
    filename: str = Field("actions.jsonl", description="JSON Lines file, one line per track; <stem>.csv (one row per "
                                                       "segment) and <stem>.meta.json are written beside it")


@register
class ActionOutput(Node):
    type, category, label = "action_output", "output", "Action Output"
    description = ("Writes the action segments of every track: JSON Lines (with the windows), CSV and a meta file with "
                   "the decision rules and where everything came from.")
    Params = ActionOutputParams
    inputs = {"actions": Port("Actions")}
    timing = "output"

    @classmethod
    def check(cls, node_id: str, p: ActionOutputParams, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        return _safe_name(p.filename, node_id, "filename", (".jsonl",))

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self.rel = str(Path(self.p.filename).as_posix())  # type: ignore[attr-defined]
        self.csv_rel = str(Path(self.rel).with_suffix(".csv").as_posix())
        self._json = run.path(self.rel).open("w", encoding="utf-8")
        self._csv_file = run.path(self.csv_rel).open("w", encoding="utf-8", newline="")
        self._csv = csv.DictWriter(self._csv_file, CSV_COLUMNS, extrasaction="ignore")
        self._csv.writeheader()
        self.lines = 0

    def process(self, frame: Any, inputs: dict[str, Any]) -> dict[str, Any]:
        r: ActionResult = inputs["actions"]
        t = r.track
        head = {"video": t.video, "sequence": t.sequence, "track_id": t.track_id}
        frames = t.series["frames"]
        self._json.write(json.dumps({**head, "name": t.series.get("name"), "fps": t.fps, "first_frame": frames[0],
                                     "last_frame": frames[-1], "segments": r.segments, "windows": r.windows}) + "\n")
        for s in r.segments:
            self._csv.writerow({**head, **{k: "" if v is None else v for k, v in s.items()},
                                "action": s["action"] or "unknown"})
        self.lines += 1
        return {}

    def end_sequence(self, seq: SequenceInfo, complete: bool) -> None:
        self._json.flush()
        self._csv_file.flush()
        if not complete:
            self._json.close()
            self._csv_file.close()

    def close(self) -> dict[str, Any]:
        self._json.close()
        self._csv_file.close()
        return {"file": self.rel, "csv": self.csv_rel, "tracks": self.lines, "format": ACTION_FORMAT}

    def finish(self, result: dict[str, Any], outputs: Path) -> None:
        nodes = result["pipeline"]["nodes"]
        model = nodes[self.id]["inputs"]["actions"].rpartition(".")[0]
        source = nodes[model]["inputs"]["poses"].rpartition(".")[0]
        prov = result["provenance"]["nodes"]
        summary = result["nodes"][model]
        meta = {"format": ACTION_FORMAT, "file": self.rel, "csv": self.csv_rel, "source": prov[source],
                **{k: summary[k] for k in ("classes", "skeleton", "sequence", "rules")},
                "sequences": result["sequences"], "model": prov[model], "pipeline": result["pipeline"].get("name"),
                "pipeline_sha256": result.get("pipeline_sha256"), "environment": result["provenance"].get("env")}
        rel = str(Path(self.rel).with_suffix(".meta.json").as_posix())
        (outputs / rel).write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
        result["nodes"][self.id].update(meta=rel, source=prov[source])


def read_actions(path: str | Path, sequence: str | None = None) -> list[dict[str, Any]]:
    """The lines of an ``actions.jsonl``: one dict per track (only ``sequence``'s when given)."""
    with Path(path).open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if sequence is None or r["sequence"] == sequence]


# registers clip_action_model and interaction_model, which build on this module
from cvlib.pipeline import person_nodes  # noqa: E402,F401

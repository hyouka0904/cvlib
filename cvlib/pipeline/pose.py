"""Pose tracks: reading the keypoints a pipeline wrote per frame back as one time series per track.

A ``track-keypoints`` pipeline writes one JSON line per frame (``json_output`` fed by a tracker and a keypoint
model) and ``<file>.meta.json`` beside it. Conventions (also written into the meta file):

* ``frame`` is the 0-based index of the frame in its video (the first frame of the file is 0, also when the
  pipeline starts later or reads every n-th frame); ``time`` is ``frame / fps`` in seconds. MOTChallenge files
  count from 1 (``frame + 1``).
* Coordinates are continuous original-image pixels: ``(0, 0)`` is the top-left corner of the top-left pixel, so
  the centre of pixel ``(i, j)`` is ``(i + 0.5, j + 0.5)``. Boxes are ``[x1, y1, x2, y2]`` (``track_box``,
  ``det_box``) or ``[x, y, w, h]`` (``box``, the region the keypoints were estimated in: the detection's box,
  unclipped, so it may reach past the image border).
* Every frame has a line, also frames without any track (``keypoints: []``).
* A track's entry on a frame either has keypoints (``state: tracked``, matched to a detection on that frame) or
  ``keypoints: null`` with a ``skip_reason``: ``no_detection`` (``state: lost``: the tracker still keeps the track
  but no detection matched; its ``track_box`` is the motion model's prediction), or a crop reason (``outside``,
  ``empty``, ``small``, ``limit``, ``class``, ``invalid``). Keypoints are never filled in from other frames.
* With a ``keypoint_smoothing`` node ``keypoints`` are the smoothed points and ``keypoints_raw`` the estimated ones.
* Every keypoint keeps its confidence ``score``, also below the drawing threshold.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

POSE_FORMAT = "cvlib-pose-tracks/1"

CONVENTIONS = {
    "frame": "0-based index of the frame in its video file (MOTChallenge files use frame + 1)",
    "time": "frame / fps, seconds",
    "coordinates": "continuous original-image pixels; (0, 0) is the top-left corner of the image, the centre of "
                   "pixel (i, j) is (i + 0.5, j + 0.5)",
    "track_box": "[x1, y1, x2, y2] of the tracker on this frame (a prediction when state is lost)",
    "det_box": "[x1, y1, x2, y2] the keypoints were cropped at (the matched detection, or the track box)",
    "box": "[x, y, w, h] the keypoints were estimated in (unclipped; null when there are no keypoints)",
    "keypoints": "[{name, x, y, score}] in skeleton order, or null when the track has no keypoints on this frame",
    "keypoints_raw": "only with smoothing: the points as estimated on this frame, before smoothing",
    "skip_reason": "why a track has no keypoints on a frame: no_detection (lost), or a crop reason "
                   "(outside, empty, small, limit, class, invalid)",
    "empty_frames": "a frame without tracks has keypoints: []",
}


def _upstream(nodes: dict[str, Any], start: str) -> list[str]:
    seen: list[str] = []
    todo = [start]
    while todo:
        n = todo.pop()
        for ref in (nodes.get(n, {}).get("inputs") or {}).values():
            up = str(ref).rpartition(".")[0]
            if up and up not in seen:
                seen.append(up)
                todo.append(up)
    return seen


def pose_meta(result: dict[str, Any], node_id: str, skeleton: dict[str, Any], by_track: bool) -> dict[str, Any]:
    """The meta file of a keypoint JSON Lines output: skeleton, conventions, sequences, and the parameters and
    provenance of every node it depends on (input, detector, tracker, crop, keypoint model)."""
    spec_nodes = (result.get("pipeline") or {}).get("nodes") or {}
    prov = (result.get("provenance") or {}).get("nodes") or {}
    ups = _upstream(spec_nodes, node_id)
    return {
        "format": POSE_FORMAT, "by_track": by_track, "skeleton": skeleton, "conventions": CONVENTIONS,
        "file": (result.get("nodes") or {}).get(node_id, {}).get("file"),
        "sequences": result.get("sequences"),
        "pipeline": result.get("pipeline", {}).get("name"), "pipeline_sha256": result.get("pipeline_sha256"),
        "nodes": {n: {"type": spec_nodes[n].get("type"), "params": spec_nodes[n].get("params") or {},
                      "provenance": prov.get(n, {})} for n in reversed(ups) if n in spec_nodes},
        "environment": (result.get("provenance") or {}).get("env"),
    }


def iter_frames(path: str | Path, sequence: str | None = None):
    """The JSON lines of a keypoint output, one dict per frame (only ``sequence``'s when given)."""
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if sequence is None or rec.get("sequence") == sequence:
                yield rec


def read_pose_series(path: str | Path, sequence: str | None = None,
                     track_ids: set[int] | list[int] | None = None,
                     raw: bool = False) -> dict[str, dict[int, dict[str, Any]]]:
    """One time series per track: ``{sequence: {track_id: {"frames", "time", "state", "class", "name",
    "track_box", "box", "score", "keypoints"}}}``. The lists are aligned: entry ``n`` is the track on
    ``frames[n]``; ``keypoints[n]`` is ``[[x, y, score], ...]`` in skeleton order, or ``None`` (lost, or not
    cropped: see ``skip_reason``). Frames where the tracker did not report the track at all are not listed;
    :func:`series_array` fills them with NaN. ``raw``: the points before smoothing, where the run smoothed them."""
    want = {int(t) for t in track_ids} if track_ids is not None else None
    out: dict[str, dict[int, dict[str, Any]]] = {}
    for rec in iter_frames(path, sequence):
        seq = out.setdefault(str(rec.get("sequence", "")), {})
        for o in rec.get("keypoints") or []:
            if "track_id" not in o:
                raise ValueError(f"{Path(path).name} holds keypoints of detections, not of tracks (no track_id); "
                                 "run a pipeline with a tracker before the Crop node")
            tid = int(o["track_id"])
            if want is not None and tid not in want:
                continue
            s = seq.get(tid)
            if s is None:
                s = seq[tid] = {"track_id": tid, "class": o.get("class"), "name": o.get("name"), "frames": [],
                                "time": [], "state": [], "track_box": [], "box": [], "score": [], "keypoints": [],
                                "skip_reason": []}
            s["frames"].append(int(rec["frame"]))
            s["time"].append(rec.get("time"))
            s["state"].append(o.get("state"))
            s["track_box"].append(o.get("track_box"))
            s["box"].append(o.get("box"))
            s["score"].append(o.get("score"))
            kps = o.get("keypoints_raw") if raw and o.get("keypoints_raw") else o.get("keypoints")
            s["keypoints"].append([[q["x"], q["y"], q["score"]] for q in kps] if kps is not None else None)
            s["skip_reason"].append(o.get("skip_reason"))
    return out


def series_array(series: dict[str, Any], num_keypoints: int, first: int | None = None,
                 last: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A track's series as arrays for a downstream model: ``(frames [T], keypoints [T, K, 3])`` covering every
    frame from ``first`` to ``last`` (default: the track's first and last frame). Frames without keypoints are
    NaN; the third value is the confidence."""
    frames = series["frames"]
    if not frames:
        return np.zeros(0, np.int64), np.zeros((0, num_keypoints, 3))
    lo = frames[0] if first is None else int(first)
    hi = frames[-1] if last is None else int(last)
    idx = np.arange(lo, hi + 1)
    arr = np.full((len(idx), num_keypoints, 3), np.nan)
    for f, k in zip(frames, series["keypoints"]):
        if k is not None and lo <= f <= hi:
            arr[f - lo] = np.asarray(k, np.float64)
    return idx, arr


def series_csv(series: dict[str, Any], names: list[str]) -> str:
    """A track's series as CSV text: one row per listed frame; empty cells where there are no keypoints."""
    head = ["frame", "time", "state", "x1", "y1", "x2", "y2", "score"]
    for n in names:
        head += [f"{n}_x", f"{n}_y", f"{n}_score"]
    rows = [",".join(head)]

    def num(v: Any) -> str:
        return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:g}" \
            if isinstance(v, (int, float)) else str(v)

    for n in range(len(series["frames"])):
        tb = series["track_box"][n] or [None] * 4
        cells = [str(series["frames"][n]), num(series["time"][n]), str(series["state"][n] or ""),
                 *(num(v) for v in tb), num(series["score"][n])]
        k = series["keypoints"][n]
        for j in range(len(names)):
            cells += [num(v) for v in k[j]] if k is not None and j < len(k) else ["", "", ""]
        rows.append(",".join(cells))
    return "\n".join(rows) + "\n"


def evaluate_pose(poses: str | Path, ground_truth: str | Path | dict[str, Any], sequence: str | None = None,
                  thr: float = 0.1, iou: float = 0.5) -> dict[str, Any]:
    """Keypoints of tracks against ground truth (``keypoints.json`` of :mod:`cvlib.tracking.synthetic_pose`).

    On each frame the tracks that have keypoints are matched one-to-one to the ground-truth objects by the IoU of
    the box they were cropped at (``det_box``) with the ground-truth box (Hungarian, IoU >= ``iou``). Reported:

    * ``coverage``: matched ground-truth instances / ground-truth instances (with at least one labelled point);
    * ``PCK`` over the matched instances: a labelled point (``v > 0``) is correct when it lies within ``thr`` ×
      ``max(w, h)`` of the ground-truth box; ``PCK_visible`` counts ``v = 2`` only;
    * ``id_switches``: per ground-truth object, how often the matched track ID changes between matched frames;
      ``ids`` lists the track IDs each object was matched to.

    Tracking metrics (IDF1, ID switches of all tracks, HOTA) come from the MOT output's evaluation."""
    from scipy.optimize import linear_sum_assignment

    from cvlib.data.keypoints import box_norm, keypoint_errors, pck_summary
    from cvlib.tracking.matching import iou_matrix

    gt = ground_truth if isinstance(ground_truth, dict) else json.loads(Path(ground_truth).read_text(encoding="utf-8"))
    by_frame = {int(fr["frame"]): fr["objects"] for fr in gt["frames"]}
    k = len(gt["category"]["keypoints"])
    errs, vis_errs, norms = [], [], []
    n_gt = n_matched = n_pred = 0
    last_id: dict[int, int] = {}
    switches: dict[int, int] = {}
    ids: dict[int, list[int]] = {}
    seen_frames = set()
    for rec in iter_frames(poses, sequence or gt.get("sequence")):
        f = int(rec["frame"])
        seen_frames.add(f)
        objs = [o for o in by_frame.get(f, []) if any(v > 0 for v in o["keypoints"][2::3])]
        preds = [o for o in rec.get("keypoints") or [] if o.get("keypoints") is not None and o.get("det_box")]
        n_gt += len(objs)
        n_pred += len(preds)
        if not objs or not preds:
            continue
        g_boxes = np.array([o["box"] for o in objs], np.float64)
        p_boxes = np.array([o["det_box"] for o in preds], np.float64)
        m = iou_matrix(g_boxes, p_boxes)
        rows, cols = linear_sum_assignment(-m)
        for r, c in zip(rows, cols):
            if m[r, c] < iou:
                continue
            n_matched += 1
            g = np.asarray(objs[r]["keypoints"], np.float64).reshape(k, 3)
            p = np.array([[q["x"], q["y"], q["score"]] for q in preds[c]["keypoints"]], np.float64)
            errs.append(keypoint_errors(p, g, use_occluded=True))
            vis_errs.append(keypoint_errors(p, g, use_occluded=False))
            b = objs[r]["box"]
            norms.append(box_norm([b[0], b[1], b[2] - b[0], b[3] - b[1]]))
            gid, tid = int(objs[r]["id"]), int(preds[c]["track_id"])
            if gid in last_id and last_id[gid] != tid:
                switches[gid] = switches.get(gid, 0) + 1
            last_id[gid] = tid
            if tid not in ids.setdefault(gid, []):
                ids[gid].append(tid)
    e = np.array(errs).reshape(-1, k)
    ve = np.array(vis_errs).reshape(-1, k)
    nr = np.array(norms)
    pck, per, counted = pck_summary(e, nr, thr) if len(e) else (0.0, [None] * k, [0] * k)
    finite = np.isfinite(e)
    return {"sequence": sequence or gt.get("sequence"), "frames": len(seen_frames), "gt_instances": n_gt,
            "predicted_instances": n_pred, "matched": n_matched,
            "coverage": round(n_matched / n_gt, 4) if n_gt else 0.0,
            "PCK": round(pck, 4), "PCK_visible": round(pck_summary(ve, nr, thr)[0], 4) if len(ve) else 0.0,
            "per_keypoint": dict(zip(gt["category"]["keypoints"], [None if v is None else round(v, 4) for v in per])),
            "counted_points": int(sum(counted)),
            "mean_error_px": round(float(e[finite].mean()), 3) if finite.any() else None,
            "threshold": thr, "normalised_by": "max(w, h) of the ground-truth box", "match_iou": iou,
            "boxes": "det_box (where the keypoints were cropped)",
            "id_switches": int(sum(switches.values())), "ids": {str(g): v for g, v in sorted(ids.items())}}


# ---------------------------------------------------------------------------- finding the poses of a finished run


def _inside(outputs: Path, rel: str) -> Path | None:
    p = (outputs / rel).resolve()
    return p if p.is_relative_to(outputs.resolve()) and p.is_file() else None


def pose_outputs(result: dict[str, Any], outputs: Path) -> dict[str, dict[str, Any]]:
    """The JSON outputs of a run record that hold keypoints of tracks, by node ID: file, meta file, tracker,
    keypoint node, skeleton, drawing threshold and the contents of the meta file (``meta_data``)."""
    out: dict[str, dict[str, Any]] = {}
    nodes = result["pipeline"]["nodes"]
    for nid, node in nodes.items():
        s = result["nodes"].get(nid) or {}
        if s.get("keypoints") != "tracks" or not s.get("meta") or not s.get("file"):
            continue
        meta_file = _inside(outputs, s["meta"])
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file else None
        except (OSError, ValueError):
            meta = None
        if meta is None:
            continue
        ins = node.get("inputs") or {}
        kp = str(ins.get("keypoints", "")).split(".")[0]
        tracker = str(ins.get("tracks", "")).split(".")[0] or None
        if tracker is None:  # the tracker the keypoints' crops came from
            tracker = next((n for n, m in meta.get("nodes", {}).items()
                            if m.get("provenance", {}).get("tracker")), None)
        model = next((n for n, m in meta.get("nodes", {}).items() if m.get("type") == "keypoint_model"), kp)
        out[nid] = {"file": s["file"], "meta": s["meta"], "tracker": tracker, "keypoint_node": kp,
                    "skeleton": meta.get("skeleton"),
                    "min_score": (nodes.get(model, {}).get("params") or {}).get("min_score", 0.0),
                    "smoothed": any(m.get("type") == "keypoint_smoothing" for m in meta.get("nodes", {}).values()),
                    "meta_data": meta}
    return out


@dataclass
class PoseRun:
    """The pose tracks one run wrote: the JSON Lines file, its meta file and, when known, the job and node."""

    path: Path
    meta: dict[str, Any]
    job: int | None = None
    node: str | None = None

    @property
    def skeleton(self) -> dict[str, Any]:
        return self.meta["skeleton"]

    @property
    def sequences(self) -> list[dict[str, Any]]:
        return self.meta.get("sequences") or []

    def sequence(self, name: str) -> dict[str, Any]:
        for s in self.sequences:
            if s["name"] == name:
                return s
        raise ValueError(f"no sequence '{name}' in {self.path.name} (sequences: "
                         f"{', '.join(s['name'] for s in self.sequences) or 'none'})")

    @property
    def sha256(self) -> str:
        from cvlib.engine.predictor import file_sha256

        return file_sha256(self.path)


def open_poses(path: str | Path, job: int | None = None, node: str | None = None) -> PoseRun:
    """A pose-track JSON Lines file with its ``<stem>.meta.json`` beside it (skeleton, sequences, frame rates)."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"'{p}' does not exist")
    meta_file = p.with_suffix(".meta.json")
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(f"'{p.name}' has no readable {meta_file.name} beside it (skeleton and frame rates); use the "
                         "files of a track-keypoints run") from None
    if meta.get("format") != POSE_FORMAT:
        raise ValueError(f"{meta_file.name} has format '{meta.get('format')}', expected {POSE_FORMAT}")
    if not meta.get("by_track"):
        raise ValueError(f"'{p.name}' holds keypoints of detections, not of tracks: run a pipeline with a tracker")
    return PoseRun(p.resolve(), meta, job, node)


def run_poses(work_dir: str | Path, node: str | None = None, job: int | None = None) -> PoseRun:
    """The pose tracks of a finished pipeline run (``node``: which JSON output, when it has several)."""
    wd = Path(work_dir)
    what = f"job {job}" if job is not None else f"'{wd}'"
    try:
        result = json.loads((wd / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(f"{what} is not a finished pipeline run") from None
    found = pose_outputs(result, wd / "outputs")
    if not found:
        raise ValueError(f"{what} wrote no keypoints of tracks (use a track-keypoints pipeline)")
    nid = node or next(iter(found))
    if nid not in found:
        raise ValueError(f"{what} has no keypoint output '{nid}' (outputs: {', '.join(found)})")
    return open_poses(wd / "outputs" / found[nid]["file"], job, nid)


def job_poses(job_id: int, node: str | None = None) -> PoseRun:
    """:func:`run_poses` of a pipeline job in the scheduler's database."""
    from cvlib.scheduler.db import Job, open_db

    with open_db()() as s:
        job = s.get(Job, job_id)
        if job is None:
            raise ValueError(f"no job {job_id}")
        if job.kind != "pipeline":
            raise ValueError(f"job {job_id} is a {job.kind} job, not a pipeline")
        return run_poses(job.work_dir, node, job_id)

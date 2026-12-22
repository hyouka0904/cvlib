"""End-to-end score of action recognition against labels that do not depend on the tracker.

Truth (JSON) lists persons (or any tracked objects) by box, with their labelled time segments::

    {"classes": ["walking", "standing"],
     "videos": [{"sequence": "clip", "persons": [
        {"id": "A", "boxes": [[0, x1, y1, x2, y2], [30, ...]],          # key frames; linear in between
         "segments": [{"start_frame": 0, "end_frame": 90, "action": "walking"},
                      {"start_frame": 91, "end_frame": 100, "excluded": "transition"}]}]}]}

Unit: one person on one *processed* frame (a line of ``poses.jsonl``) inside a labelled segment. On every frame all
persons of the truth, excluded segments too, are matched one to one to the tracks by box IoU (Hungarian). Each
unit gets exactly one outcome:

- ``correct`` / ``wrong``: the track has a known action there;
- ``unknown``: the track's frame is unknown (with the recogniser's reason);
- ``no_track``: no track lies on the person, so nothing was recognised.

All four stay in the denominators: a person the detector missed lowers recall and F1. Frames outside labelled segments
and ``excluded`` segments are never scored.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from cvlib.pipeline.action_nodes import read_actions
from cvlib.pipeline.pose import iter_frames

OUTCOMES = ("correct", "wrong", "unknown", "no_track")


def check_truth(truth: dict[str, Any]) -> None:
    names = truth.get("classes") or []
    if not names or len(set(names)) != len(names):
        raise ValueError("the truth needs a list of distinct classes")
    seen: set[str] = set()
    for v in truth.get("videos") or []:
        if v["sequence"] in seen:
            raise ValueError(f"the truth lists {v['sequence']} twice")
        seen.add(v["sequence"])
        for p in v["persons"]:
            who = f"{v['sequence']} person {p['id']}"
            frames = [b[0] for b in p["boxes"]]
            if not frames or frames != sorted(set(frames)):
                raise ValueError(f"{who}: the key frames of the boxes must increase")
            last = -1
            for s in sorted(p["segments"], key=lambda s: s["start_frame"]):
                a, b = s["start_frame"], s["end_frame"]
                if a <= last or b < a:
                    raise ValueError(f"{who}: segment {a}-{b} overlaps another one or is empty")
                last = b
                if ("action" in s) == ("excluded" in s):
                    raise ValueError(f"{who}: segment {a}-{b} needs either an action or a reason for its exclusion")
                if "action" in s and s["action"] not in names:
                    raise ValueError(f"{who}: '{s['action']}' is not one of the classes {', '.join(names)}")
                if a < frames[0] or b > frames[-1]:
                    raise ValueError(f"{who}: segment {a}-{b} reaches outside the boxes ({frames[0]}-{frames[-1]})")
    if not seen:
        raise ValueError("the truth has no videos")


def box_at(boxes: list[list[float]], frame: int) -> np.ndarray | None:
    """The box on ``frame``, linear between key frames; ``None`` outside them."""
    b = np.asarray(boxes, np.float64)
    if not b[0, 0] <= frame <= b[-1, 0]:
        return None
    return np.array([np.interp(frame, b[:, 0], b[:, k]) for k in range(1, 5)])


def _match(truth: list[np.ndarray], tracks: list[list[float]], thr: float) -> dict[int, int]:
    from scipy.optimize import linear_sum_assignment

    if not truth or not tracks:
        return {}
    a, b = np.stack(truth), np.asarray(tracks, np.float64)
    wh = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None)
    inter = wh.prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(-1)  # noqa: E731
    iou = inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)
    # a pair under the threshold must not cost another pair its match
    rows, cols = linear_sum_assignment(-np.where(iou >= thr, iou, 0.0))
    return {int(r): int(c) for r, c in zip(rows, cols) if iou[r, c] >= thr}


def _check_source(poses: Path, actions: Path) -> set[str] | None:
    """Refuse actions of another pose file; returns the videos that were recognised (``None``: not recorded)."""
    file = actions.with_suffix(".meta.json")
    meta = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
    want = (meta.get("source") or {}).get("sha256")
    if want and want != hashlib.sha256(poses.read_bytes()).hexdigest():
        raise ValueError(f"{actions} was made from another pose file than {poses}: the track IDs do not match")
    return {s["name"] for s in meta["sequences"]} if meta.get("sequences") else None


def evaluate_action_runs(runs: list[tuple[str | Path, str | Path]], truth: dict[str, Any], iou: float = 0.3,
                         min_point_score: float = 0.2) -> dict[str, Any]:
    """``runs``: ``(poses.jsonl, actions.jsonl)`` pairs that together hold every video of ``truth``."""
    check_truth(truth)
    names = list(truth["classes"])
    where: dict[str, tuple[Path, Path]] = {}
    videos = {v["sequence"]: v for v in truth["videos"]}
    for poses, actions in ((Path(p), Path(a)) for p, a in runs):
        done = _check_source(poses, actions)
        for name in sorted({f["sequence"] for f in iter_frames(poses)} & set(videos)):
            if done is not None and name not in done:  # its people would all count as unknown
                raise ValueError(f"{actions} does not cover the video {name}: it was not recognised in that run")
            if name in where:
                raise ValueError(f"two runs hold the video {name}")
            where[name] = (poses, actions)
    missing = sorted(set(videos) - set(where))
    if missing:  # leaving them out would raise the score
        raise ValueError(f"no run holds the video(s) {', '.join(missing)}")

    segments = [s for name, v in videos.items() for s in _video(v, *where[name], names, iou, min_point_score)]
    confusion = {t: Counter() for t in names}
    for s in segments:
        confusion[s["action"]].update(s["columns"])
    columns = [*names, "unknown", "no_track"]
    per_class = {}
    for c in names:
        tp, n = confusion[c][c], sum(confusion[c].values())
        said = sum(confusion[t][c] for t in names)
        per_class[c] = {"frames": n, "segments": sum(s["action"] == c for s in segments),
                        "precision": tp / said if said else 0.0, "recall": tp / n if n else 0.0,
                        "f1": 2 * tp / (n + said) if n + said else 0.0}
    present = [c for c in names if per_class[c]["frames"]]
    totals = Counter({k: 0 for k in OUTCOMES})
    for s in segments:
        totals.update(s["frames"])
    n = sum(totals.values())
    known = totals["correct"] + totals["wrong"]
    return {
        "classes": names, "iou": iou, "columns": columns,
        "confusion": [[confusion[t][c] for c in columns] for t in names],
        "per_class": per_class,
        "macro_f1": float(np.mean([per_class[c]["f1"] for c in present])) if present else 0.0,
        "frames": {"total": n, **totals},
        "segments": {"total": len(segments), **{k: sum(s["outcome"] == k for s in segments) for k in OUTCOMES}},
        "known_coverage": known / n if n else 0.0,
        "accuracy": totals["correct"] / n if n else 0.0,
        "accuracy_when_known": totals["correct"] / known if known else 0.0,
        "excluded": dict(Counter(s["excluded"] for v in videos.values() for p in v["persons"] for s in p["segments"]
                                 if "excluded" in s)),
        "details": segments,
    }


def _video(v: dict[str, Any], poses: Path, actions: Path, names: list[str], iou: float,
           min_point_score: float) -> list[dict[str, Any]]:
    name, persons = v["sequence"], v["persons"]
    recognised = {t["track_id"]: t["segments"] for t in read_actions(actions, name)}
    rows = [[{**s, "columns": Counter(), "reasons": Counter(), "tracks": [], "seen": 0, "lost": 0, "valid": []}
             for s in p["segments"]] for p in persons]
    for frame in iter_frames(poses, name):
        f = frame["frame"]
        at = [(i, b) for i, p in enumerate(persons) if (b := box_at(p["boxes"], f)) is not None]
        tracks = frame["keypoints"]
        found = _match([b for _, b in at], [t["track_box"] for t in tracks], iou)
        for k, (i, _) in enumerate(at):
            row = next((s for s in rows[i] if s["start_frame"] <= f <= s["end_frame"]), None)
            if row is None or "excluded" in row:
                continue
            row["seen"] += 1
            if k not in found:
                row["columns"]["no_track"] += 1
                continue
            t = tracks[found[k]]
            tid = t["track_id"]
            if not row["tracks"] or row["tracks"][-1] != tid:
                row["tracks"].append(tid)
            row["lost"] += t["keypoints"] is None
            if t["keypoints"]:
                row["valid"].append(np.mean([p["score"] >= min_point_score for p in t["keypoints"]]))
            seg = next((s for s in recognised.get(tid, []) if s["start_frame"] <= f <= s["end_frame"]), None)
            if seg is not None and seg["action"] is not None:
                if seg["action"] not in names:
                    raise ValueError(f"the recogniser's class '{seg['action']}' is not in the truth's classes")
                row["columns"][seg["action"]] += 1
            else:
                row["columns"]["unknown"] += 1
                row["reasons"][seg["reason"] if seg else "not_recognised"] += 1
    out = []
    for p, segs in zip(persons, rows):
        for s in segs:
            if "excluded" in s:
                continue
            if not s["seen"]:
                raise ValueError(f"{name} person {p['id']}: the run has no frame in "
                                 f"{s['start_frame']}-{s['end_frame']}")
            c = s["columns"]
            counts = {"correct": c[s["action"]], "wrong": sum(c[n] for n in names if n != s["action"]),
                      "unknown": c["unknown"], "no_track": c["no_track"]}
            # the most frequent outcome of its frames; a tie goes to the worse one
            outcome = max(reversed(OUTCOMES), key=lambda k: counts[k])
            out.append({"sequence": name, "person": p["id"], "start_frame": s["start_frame"],
                        "end_frame": s["end_frame"], "action": s["action"], "outcome": outcome, "frames": counts,
                        "columns": dict(c), "reasons": dict(s["reasons"]), "track_ids": s["tracks"],
                        "frames_without_detection": s["lost"],
                        "valid_points": round(float(np.mean(s["valid"])), 3) if s["valid"] else None})
    return out


def format_scores(r: dict[str, Any]) -> str:
    """The report as text, with the denominators."""
    f, s = r["frames"], r["segments"]
    w = max(12, *(len(c) + 2 for c in r["columns"]))
    lines = [f"labelled person-frames: {f['total']} (processed frames inside labelled segments; every rate below "
             "without another denominator is over these)",
             f"  correct {f['correct']}, wrong {f['wrong']}, unknown {f['unknown']}, no track {f['no_track']}",
             f"  accuracy {r['accuracy']:.3f}; known coverage {r['known_coverage']:.3f}; "
             f"accuracy where known {r['accuracy_when_known']:.3f} (over {f['correct'] + f['wrong']})",
             f"labelled segments: {s['total']} (by the most frequent outcome of their frames)",
             f"  correct {s['correct']}, wrong {s['wrong']}, unknown {s['unknown']}, no track {s['no_track']}",
             f"macro F1 {r['macro_f1']:.3f} (unknown and no track count as misses)",
             "truth \\ predicted".ljust(20) + "".join(c.rjust(w) for c in r["columns"])]
    lines += [t.ljust(20) + "".join(str(x).rjust(w) for x in row) for t, row in zip(r["classes"], r["confusion"])]
    lines += [f"{c}: {p['frames']} frames, {p['segments']} segments, precision {p['precision']:.3f}, recall "
              f"{p['recall']:.3f}, F1 {p['f1']:.3f}" for c, p in r["per_class"].items()]
    if r["excluded"]:
        lines.append("excluded segments: " + ", ".join(f"{k} {v}" for k, v in sorted(r["excluded"].items())))
    for d in r["details"]:
        lines.append(f"{d['sequence']} {d['person']} {d['start_frame']}-{d['end_frame']} {d['action']}: {d['outcome']} "
                     f"{d['frames']} tracks {d['track_ids']} reasons {d['reasons']} "
                     f"no detection {d['frames_without_detection']} valid points {d['valid_points']}")
    return "\n".join(lines)

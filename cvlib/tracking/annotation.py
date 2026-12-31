"""Tracking results as keyframe tracks of the annotation tool (see ``cvlib.annotate.video``).

A tracker gives a box per track and processed frame; the annotation tool stores only keyframes and moves
boxes linearly between them. ``keyframe_tracks`` keeps a keyframe wherever linear interpolation from the
previous keyframe would be off by more than ``tol`` pixels, and puts an outside marker on the first
processed frame a track is missing from, so the stored track reproduces the tracker output (within
``tol``) on every processed frame and shows nothing where the tracker had nothing.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cvlib.annotate.video import OUTSIDE

if TYPE_CHECKING:
    from cvlib.annotate import AnnotationStore

TRACKER_SOURCE = "tracker"

# one observation: frame, [x, y, w, h], score, class index
Point = tuple[int, list[float], float, int]


def read_track_rows(path: str | Path, states: Sequence[str] = ("t",)) -> tuple[list[int], dict[int, list[Point]]]:
    """A tracker node's ``tracks/<node>/<video>.jsonl``: the processed frames and the points of each track.
    ``states``: first letters of the track states to keep (``t`` matched on the frame, ``l`` lost: a
    predicted box without a detection)."""
    frames: list[int] = []
    out: dict[int, list[Point]] = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            frames.append(int(row["f"]))
            for tid, x1, y1, x2, y2, score, cls, state, *_ in row["t"]:
                if state in states and x2 > x1 and y2 > y1:
                    out.setdefault(int(tid), []).append((int(row["f"]), [x1, y1, x2 - x1, y2 - y1], float(score),
                                                         int(cls)))
    return frames, out


def _fits(points: list[Point], i: int, j: int, tol: float) -> bool:
    (fa, a, _, _), (fb, b, _, _) = points[i], points[j]
    for k in range(i + 1, j):
        t = (points[k][0] - fa) / (fb - fa)
        if any(abs(a[n] + (b[n] - a[n]) * t - points[k][1][n]) > tol for n in range(4)):
            return False
    return True


def _keys(points: list[Point], tol: float, lookahead: int = 300) -> list[int]:
    """Indices of the keyframes of one unbroken run of points."""
    keys, i = [0], 0
    while i < len(points) - 1:
        j = i + 1
        while j + 1 < len(points) and j + 1 - i <= lookahead and _fits(points, i, j + 1, tol):
            j += 1
        keys.append(j)
        i = j
    return keys


def keyframe_tracks(frames: Sequence[int], points: dict[int, list[Point]], label_of: Callable[[int], int],
                    first_id: int | None = 1, tol: float = 1.0, source: str = TRACKER_SOURCE, status: str = "pending",
                    attributes: Callable[[int], dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Keyframe annotations for tracks; track ids are renumbered from ``first_id`` in id order (kept
    as they are with ``first_id=None``).
    ``frames``: every processed frame in order (a track missing from one has a gap there)."""
    frames = sorted(set(frames))
    nxt = {f: frames[i + 1] if i + 1 < len(frames) else None for i, f in enumerate(frames)}
    out: list[dict[str, Any]] = []
    for n, tid in enumerate(sorted(points)):
        new_id = tid if first_id is None else first_id + n
        # one box per frame: a file that repeats an id on a frame keeps its best-scored box there
        best: dict[int, Point] = {}
        for p in points[tid]:
            if p[0] not in best or p[2] > best[p[0]][2]:
                best[p[0]] = p
        pts = [best[f] for f in sorted(best)]
        label = label_of(pts[0][3])
        conf = round(sum(p[2] for p in pts) / len(pts), 4)
        attrs = attributes(tid) if attributes else {}
        runs, cur = [], [pts[0]]
        for p in pts[1:]:
            if nxt.get(cur[-1][0]) == p[0]:
                cur.append(p)
            else:
                runs.append(cur)
                cur = [p]
        runs.append(cur)
        for run in runs:
            for k in _keys(run, tol):
                f, box, score, _ = run[k]
                out.append({"frame": f, "shape_type": "bbox", "geometry": [round(v, 2) for v in box],
                            "label_id": label, "track_id": new_id, "source": source, "status": status,
                            "confidence": conf, "attributes": dict(attrs)})
            end = nxt.get(run[-1][0])
            if end is not None:
                last = out[-1]
                out.append(dict(last, frame=end, attributes={**attrs, OUTSIDE: True}))
    return out


def merge_tracks(existing: Iterable[dict[str, Any]], new: list[dict[str, Any]],
                 source: str = TRACKER_SOURCE) -> tuple[list[dict[str, Any]], int]:
    """Replace earlier pending tracker results with ``new`` and keep everything else (manual tracks,
    accepted results). New track ids are moved past the highest kept id so nothing is overwritten.
    Returns the annotations to save and the id offset used."""
    kept = [a for a in existing if not (a.get("status") == "pending" and a.get("source") == source)]
    top = max((int(a["track_id"]) for a in kept if a.get("track_id") is not None), default=0)
    low = min((int(a["track_id"]) for a in new if a.get("track_id") is not None), default=1)
    offset = max(0, top + 1 - low)
    moved = [dict(a, track_id=a["track_id"] + offset) if a.get("track_id") is not None else a for a in new]
    return kept + moved, offset


def add_tracks(store: AnnotationStore, dataset_id: int, video: str | Path, tracks: str | Path, class_names: list[str],
               tolerance: float = 1.0, include_lost: bool = False, job: int | None = None) -> dict[str, Any]:
    """The tracks of a video (a file of :func:`read_track_rows`) as pending keyframe tracks of its item in a dataset;
    the video and missing labels are added. Earlier pending results of a tracker are replaced, manual and accepted
    annotations stay. Predictions to review, as those of a model: nobody signs them."""
    from cvlib.annotate.formats import labels_by_name

    project = store.get_dataset(dataset_id)["project"]
    if project.get("task") == "action":
        raise ValueError("an action project holds action segments, not boxes: label the tracks on this page")
    frames, points = read_track_rows(tracks, ("t", "l") if include_lost else ("t",))
    classes = {c: class_names[c] if c < len(class_names) else f"class{c}"
               for c in sorted({p[3] for track in points.values() for p in track})}
    labels = labels_by_name(store, dataset_id, list(classes.values())) if classes else {}
    path = str(Path(video).resolve())
    item = store.find_item(dataset_id, path)
    if item is None:
        store.add_files(dataset_id, [path])
        item = store.find_item(dataset_id, path)
    if item is None:
        raise ValueError(f"'{path}' cannot be added to the dataset")
    new = keyframe_tracks(frames, points, lambda c: labels[classes[c]], tol=tolerance,
                          attributes=lambda tid: {"tracker_id": tid, "tracker_job": job})
    merged, offset = merge_tracks(store.get_annotations(item["id"]), new)
    saved = store.save_annotations(item["id"], merged)
    return {"item_id": item["id"], "dataset_id": dataset_id, "project_id": project["id"], "tracks": len(points),
            "keyframes": len(new), "id_offset": offset, "annotations": len(saved["annotations"]), "time": time.time()}

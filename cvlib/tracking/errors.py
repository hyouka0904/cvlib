"""Tracking error analysis: what went wrong, where, so the GUI can jump to it.

Built on the CLEAR MOT matching of :mod:`cvlib.tracking.metrics` (IoU >= 0.5, same class). Each
event covers a run of consecutive frames:

* ``id_switch``: a ground-truth object is matched to a different track than the last time;
* ``lost_track``: an object that was matched before is not matched (the track was lost);
* ``fragmentation``: the frame where such an object is matched again after the gap;
* ``false_negative``: an object not matched yet since it appeared (missed from the start);
* ``false_positive``: a track with no object to match;
* ``localization``: matched, but with IoU below ``loc_thresh`` (0.7).

Every event needs ground truth; without it there is nothing to compare against.

Counts are not the summary metrics. ``fragmentation`` here follows a ``lost_track`` run, so it needs the
object to be in the ground truth during the gap; TrackEval's ``Frag`` also counts a match that resumes after
frames where the object was absent from the ground truth (left the view, fully occluded), so it can be
higher. ``id_switch`` matches TrackEval's ``IDSW`` (both compare with the last matched track, however far back).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cvlib.tracking.metrics import _prepare, clear_matches
from cvlib.tracking.mot import SequenceTracks

TYPES = ("id_switch", "lost_track", "fragmentation", "false_negative", "false_positive", "localization")


def _box(b: np.ndarray) -> list[float]:
    return [round(float(v), 1) for v in b]


def analyze(gt: SequenceTracks, pred: SequenceTracks, loc_thresh: float = 0.7,
            class_names: list[str] | None = None) -> dict[str, Any]:
    d = _prepare(gt, pred, None)
    matches = clear_matches(d)
    events: list[dict[str, Any]] = []
    open_runs: dict[tuple, dict[str, Any]] = {}  # (type, gt id, pred id) -> event being extended
    last_pred: dict[int, int] = {}  # gt id -> pred id it was last matched to
    ever: set[int] = set()

    def name(c: Any) -> str:
        c = int(c)
        return class_names[c - 1] if class_names and 0 < c <= len(class_names) else str(c)

    def extend(key: tuple, f: int, make) -> None:
        ev = open_runs.get(key)
        if ev is not None and ev["end"] == f - 1:
            ev["end"] = f
            ev["frames"] += 1
        else:
            ev = make()
            ev.update(frame=f, end=f, frames=1)
            events.append(ev)
            open_runs[key] = ev

    for f, ((r, c), graw, traw, sim) in enumerate(zip(matches, d.gt_raw, d.tr_raw, d.sim)):
        gb, tb, gc, tc = d.gt_boxes[f], d.tr_boxes[f], d.gt_cls[f], d.tr_cls[f]
        matched_g = dict(zip(r.tolist(), c.tolist()))
        for gi in range(len(graw)):
            gid = int(graw[gi])
            if gi in matched_g:
                ti = matched_g[gi]
                pid = int(traw[ti])
                iou = float(sim[gi, ti])
                if gid in last_pred and last_pred[gid] != pid:
                    events.append({"type": "id_switch", "frame": f, "end": f, "frames": 1, "gt_id": gid,
                                   "pred_id": pid, "prev_pred_id": last_pred[gid], "class": name(gc[gi]),
                                   "iou": round(iou, 3), "gt_box": _box(gb[gi]), "pred_box": _box(tb[ti])})
                lost = open_runs.get(("lost_track", gid, None))
                if lost is not None and lost["end"] == f - 1:
                    events.append({"type": "fragmentation", "frame": f, "end": f, "frames": 1, "gt_id": gid,
                                   "pred_id": pid, "gap": lost["frames"], "class": name(gc[gi]),
                                   "gt_box": _box(gb[gi]), "pred_box": _box(tb[ti])})
                if iou < loc_thresh:
                    extend(("localization", gid, pid), f,
                           lambda gid=gid, pid=pid, gi=gi, ti=ti, iou=iou, gb=gb, tb=tb, gc=gc: {
                        "type": "localization", "gt_id": gid, "pred_id": pid, "class": name(gc[gi]),
                        "iou": round(iou, 3), "gt_box": _box(gb[gi]), "pred_box": _box(tb[ti])})
                last_pred[gid] = pid
                ever.add(gid)
            else:
                kind = "lost_track" if gid in ever else "false_negative"
                extend((kind, gid, None), f, lambda gid=gid, gi=gi, kind=kind, gb=gb, gc=gc: {
                    "type": kind, "gt_id": gid, "pred_id": last_pred.get(gid), "class": name(gc[gi]),
                    "gt_box": _box(gb[gi])})
        matched_t = set(c.tolist())
        for ti in range(len(traw)):
            if ti not in matched_t:
                pid = int(traw[ti])
                extend(("false_positive", None, pid), f, lambda pid=pid, ti=ti, tb=tb, tc=tc: {
                    "type": "false_positive", "gt_id": None, "pred_id": pid, "class": name(tc[ti]),
                    "pred_box": _box(tb[ti])})
    events.sort(key=lambda e: (e["frame"], TYPES.index(e["type"])))
    counts = {t: sum(1 for e in events if e["type"] == t) for t in TYPES}
    return {"events": events, "counts": counts, "loc_thresh": loc_thresh}

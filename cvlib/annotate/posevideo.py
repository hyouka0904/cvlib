"""Keypoints of tracked objects in videos: labels per frame and Track ID, pose tracks in and out.

A video of a keypoint project holds one instance per object and frame (its ``frame`` and ``track_id``; the rest is
described in :mod:`cvlib.annotate.keypoints`). Nothing is interpolated: a frame without an instance is not labelled.

**Importing pose tracks** (the result of a ``track-keypoints`` pipeline) fills the video with *pending* points.
Importing again, for example after the pipeline ran with another model, matches the new instances to the present ones on
every frame by the IoU of their boxes and then

* writes only points that are unlabelled and not rejected, or still pending: confirmed, corrected and rejected points
  stay;
* keeps the Track IDs of the present instances, and carries them over to new instances of the same track;
* keeps a box a person drew or changed (``source`` ``manual``) and an instance a person worked on, also when nothing
  matches it;
* does not bring back an instance that a person deleted: a deleted prediction leaves a marker (``_deleted``) that no
  export, count or snapshot sees.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cvlib.annotate.keypoints import blank_instance, confirmed_keypoints, normalise_instance, project_skeleton
from cvlib.annotate.video import DELETED, is_outside

if TYPE_CHECKING:
    from cvlib.pipeline.pose import PoseRun

MATCH_IOU = 0.5


def touched(a: dict[str, Any]) -> bool:
    """Whether a person worked on the instance: a box or point of their own, an accepted, corrected or rejected
    prediction, or the marker of a deleted one."""
    attrs = a.get("attributes") or {}
    if a.get("source") != "model" or attrs.get(DELETED):
        return True
    vals, state = attrs.get("keypoints") or [], attrs.get("kp_state") or []
    return any(st in ("manual", "rejected") or (st == "" and vals[3 * i + 2] > 0) for i, st in enumerate(state))


def fill_points(attrs: dict[str, Any], points: Any, conf: float) -> dict[str, int]:
    """Write a model's points ``[[x, y, score], ...]`` into an instance as pending ones, leaving every point that is
    confirmed, corrected or rejected as it is. A point under ``conf`` becomes unlabelled. Returns what happened."""
    vals, state, confs = attrs["keypoints"], attrs["kp_state"], attrs["kp_conf"]
    done = {"predicted_points": 0, "kept_points": 0, "rejected_points": 0, "low_confidence_points": 0}
    for i in range(len(state)):
        if state[i] == "rejected":
            done["rejected_points"] += 1
        elif vals[3 * i + 2] > 0 and state[i] != "pending":
            done["kept_points"] += 1
        elif not float(points[i][2]) >= conf:
            done["low_confidence_points"] += 1
            vals[3 * i:3 * i + 3], state[i], confs[i] = [0.0, 0.0, 0], "", None
        else:
            vals[3 * i:3 * i + 3] = [round(float(points[i][0]), 3), round(float(points[i][1]), 3), 2]
            state[i], confs[i] = "pending", round(float(points[i][2]), 4)
            done["predicted_points"] += 1
    return done


def _clip(box: Any, w: int, h: int) -> list[float] | None:
    """An ``xyxy`` box as ``[x, y, w, h]`` inside the image (None when nothing of it is)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    if w and h:
        x1, x2, y1, y2 = max(x1, 0.0), min(x2, float(w)), max(y1, 0.0), min(y2, float(h))
    g = [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]
    return g if g[2] > 0 and g[3] > 0 else None


def _merge_frame(old: list[dict[str, Any]], new: list[dict[str, Any]], conf: float,
                 totals: Counter[str]) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """The instances of one frame after an import: ``(kept or updated ones, [(new instance, matched old one)])``. New
    instances without a match carry ``_track`` (the ID in the pose file) and get their Track ID later."""
    from scipy.optimize import linear_sum_assignment

    from cvlib.annotate.shapes import box_iou

    pairs: dict[int, int] = {}
    if old and new:
        iou = np.array([[box_iou(o["geometry"], n["geometry"]) for n in new] for o in old])
        pairs = {int(r): int(c) for r, c in zip(*linear_sum_assignment(-iou)) if iou[r, c] >= MATCH_IOU}
    out, matched = [], []
    for i, o in enumerate(old):
        if i not in pairs:
            if touched(o):
                out.append(o)
            else:
                totals["removed_instances"] += 1
            continue
        n = new[pairs[i]]
        matched.append((n, o))
        if not o["attributes"].get(DELETED):
            attrs = normalise_instance(o["attributes"], len(n["points"]))
            totals.update(fill_points(attrs, n["points"], conf))
            o = dict(o, attributes=attrs)
            if o.get("source") == "model":
                o.update(geometry=n["geometry"], confidence=n["score"])
            totals["updated_instances"] += 1
        out.append(o)
    used = set(pairs.values())
    for j, n in enumerate(new):
        if j in used:
            continue
        attrs = blank_instance(len(n["points"]))
        totals.update(fill_points(attrs, n["points"], conf))
        out.append({"shape_type": "keypoints", "geometry": n["geometry"], "attributes": attrs, "source": "model",
                    "status": "accepted", "confidence": n["score"], "flag": "", "_track": n["track"]})
        totals["new_instances"] += 1
    return out, matched


class PoseVideoStore:
    """Mixin of :class:`cvlib.annotate.store.AnnotationStore`."""

    def _pose_video(self, item_id: int) -> dict[str, Any]:
        it = self.get_item(item_id)  # type: ignore[attr-defined]
        if it["kind"] != "video":
            raise ValueError(f"{it['name']} is not a video")
        if self.get_dataset(it["dataset_id"])["project"].get("task") != "keypoint":  # type: ignore[attr-defined]
            raise ValueError("only videos of a keypoint project hold keypoints per frame")
        return it

    def keypoint_frames(self, item_id: int) -> dict[str, Any]:
        """What a video holds: ``frames`` (one entry per labelled frame: instances, usable ones, pending points) and
        ``tracks`` (first and last frame, instances, pending points)."""
        self._pose_video(item_id)
        frames: dict[int, dict[str, int]] = {}
        tracks: dict[int, dict[str, int]] = {}
        for a in self.get_annotations(item_id):  # type: ignore[attr-defined]
            if a["shape_type"] != "keypoints" or is_outside(a):
                continue
            f, state = int(a["frame"]), a["attributes"].get("kp_state") or []
            k, pend = len(state), state.count("pending")
            fr = frames.setdefault(f, {"frame": f, "instances": 0, "usable": 0, "pending": 0})
            fr["instances"] += 1
            fr["usable"] += any(confirmed_keypoints(a["attributes"], k)[2::3])
            fr["pending"] += pend
            if a["track_id"] is not None:
                t = tracks.setdefault(int(a["track_id"]), {"track_id": int(a["track_id"]), "first": f, "last": f,
                                                           "instances": 0, "pending": 0})
                t["first"], t["last"] = min(t["first"], f), max(t["last"], f)
                t["instances"] += 1
                t["pending"] += pend
        return {"frames": [frames[f] for f in sorted(frames)], "tracks": [tracks[t] for t in sorted(tracks)]}

    def swap_track(self, item_id: int, track_id: int, to: int, start: int = 0, end: int | None = None) -> int:
        """Give track ``track_id`` the ID ``to`` on the frames ``start`` to ``end`` (both included; default: to the end
        of the video), and the track that is ``to`` there the ID ``track_id``: this repairs an ID switch, and joins a
        track to an earlier one when both never share a frame. Returns the number of instances changed."""
        from sqlalchemy import select

        from cvlib.annotate.db import Annotation

        self._pose_video(item_id)
        if to < 0 or track_id == to:
            raise ValueError("the new Track ID must be another number, 0 or more")
        if start < 0 or (end is not None and end < start):
            raise ValueError("the frame range is empty")
        with self.Session.begin() as s:  # type: ignore[attr-defined]
            q = select(Annotation).where(Annotation.item_id == item_id, Annotation.track_id.in_([track_id, to]),
                                         Annotation.frame >= start)
            rows = list(s.scalars(q if end is None else q.where(Annotation.frame <= end)))
            if not any(r.track_id == track_id for r in rows):
                raise ValueError(f"track {track_id} has no instance on these frames")
            for r in rows:
                r.track_id = to if r.track_id == track_id else track_id
            return len(rows)

    # ------------------------------------------------------------------ pose tracks in
    def import_poses(self, dataset_id: int, run: PoseRun, conf: float = 0.2,
                     sequences: list[str] | None = None) -> dict[str, Any]:
        """Add the videos of a pose-tracking run to a keypoint dataset with its points as pending ones; a video that is
        there already is merged (see the module's text). Finished videos (done, reviewed) are left alone."""
        from cvlib.data.keypoints import check_skeleton
        from cvlib.pipeline.pose import iter_frames

        if not 0.0 <= conf <= 1.0:
            raise ValueError("conf must be in [0, 1]")
        project = self.get_dataset(dataset_id)["project"]  # type: ignore[attr-defined]
        if project.get("task") != "keypoint":
            raise ValueError("pose tracks are imported into a keypoint project")
        sk = project_skeleton(project)
        check_skeleton(run.skeleton, sk, "the pose tracks", "the project")
        label = project["labels"][0]["id"]
        wanted = [run.sequence(n) for n in sequences] if sequences else run.sequences
        totals: Counter[str] = Counter()
        videos, skipped = [], []
        for seq in wanted:
            path = Path(seq["path"])
            if not seq.get("is_video") or not path.is_file():
                skipped.append({"sequence": seq["name"], "reason": "its video file is missing" if seq.get("is_video")
                                else "it is an image folder, not a video"})
                continue
            it = self.find_item(dataset_id, path)  # type: ignore[attr-defined]
            if it is None:
                self.add_files(dataset_id, [path])  # type: ignore[attr-defined]
                it = self.find_item(dataset_id, path)  # type: ignore[attr-defined]
            if it is None or it["kind"] != "video" or not it["frames"]:
                skipped.append({"sequence": seq["name"], "reason": "its video cannot be read"})
                continue
            if it["status"] in ("done", "reviewed"):
                skipped.append({"sequence": seq["name"], "reason": f"the video is marked {it['status']}"})
                continue
            before = self.get_annotations(it["id"])  # type: ignore[attr-defined]
            old: dict[int, list[dict[str, Any]]] = {}
            rest = []
            for a in before:
                if a["shape_type"] == "keypoints":
                    old.setdefault(int(a["frame"]), []).append(a)
                else:
                    rest.append(a)
            new: dict[int, list[dict[str, Any]]] = {}
            for rec in iter_frames(run.path, seq["name"]):
                f = int(rec["frame"])
                if f >= it["frames"]:
                    raise ValueError(f"'{seq['name']}' has poses on frame {f}, but {path.name} has {it['frames']} "
                                     "frames: it is not the video the poses were made from")
                for o in rec.get("keypoints") or []:
                    box = o.get("det_box") or o.get("track_box")
                    g = _clip(box, it["width"], it["height"]) if box else None
                    if o.get("keypoints") is None or g is None:
                        continue
                    new.setdefault(f, []).append({"track": int(o["track_id"]), "geometry": g, "score": o.get("score"),
                                                  "points": [[q["x"], q["y"], q["score"]] for q in o["keypoints"]]})
            rows: dict[int, list[dict[str, Any]]] = {}
            votes: dict[int, Counter[int]] = {}
            for f in sorted(set(old) | set(new)):
                rows[f], matched = _merge_frame(old.get(f, []), new.get(f, []), conf, totals)
                for n, o in matched:
                    if o["track_id"] is not None:
                        votes.setdefault(n["track"], Counter())[int(o["track_id"])] += 1
            self._assign_tracks(rows, votes, {int(a["track_id"]) for a in before if a["track_id"] is not None})
            anns = [{**a, "frame": f, "label_id": a.get("label_id", label)} for f, frame in rows.items() for a in frame]
            if self.get_annotations(it["id"]) != before:  # type: ignore[attr-defined]
                raise ValueError(f"{it['name']} was edited during the import; import again")
            self.save_annotations(it["id"], rest + anns)  # type: ignore[attr-defined]
            videos.append({"item_id": it["id"], "name": it["name"], "frames": len(new)})
        if not videos:
            raise ValueError("no video was imported: " + "; ".join(f"{s['sequence']}: {s['reason']}" for s in skipped))
        return {"videos": videos, "skipped": skipped, "conf": conf, **totals}

    @staticmethod
    def _assign_tracks(rows: dict[int, list[dict[str, Any]]], votes: dict[int, Counter[int]], taken: set[int]) -> None:
        """Track IDs of the new instances: the ID its track has on the matched frames, else the pose file's own when no
        other track uses it, else a new one. Never the same ID twice on a frame."""
        mapping = {t: c.most_common(1)[0][0] for t, c in votes.items()}
        used = set(taken) | set(mapping.values())

        def free(prefer: int | None = None) -> int:
            t = prefer if prefer is not None and prefer not in used else max(used, default=0) + 1
            used.add(t)
            return t

        spare: dict[int, int] = {}
        for frame in rows.values():
            here = {int(a["track_id"]) for a in frame if a.get("track_id") is not None}
            for a in frame:
                if "_track" not in a:
                    continue
                src = a.pop("_track")
                if src not in mapping:
                    mapping[src] = free(src)
                tid = mapping[src]
                if tid in here:  # another object carries this ID here (a person changed IDs)
                    if src not in spare or spare[src] in here:
                        spare[src] = free()
                    tid = spare[src]
                a["track_id"] = tid
                here.add(tid)

    # ------------------------------------------------------------------ pose tracks out
    def pose_tracks(self, dataset_id: int, statuses: tuple[str, ...] | None = ("done", "reviewed"),
                    include_pending: bool = False) -> tuple[Iterator[str], dict[str, Any]]:
        """The videos of a keypoint dataset as pose tracks (``cvlib-pose-tracks/1``, see :mod:`cvlib.pipeline.pose`):
        ``(JSON lines, contents of the meta file)``. A confirmed point has score 1, a pending one (only with
        ``include_pending``) the model's score, an unlabelled one 0. Instances without a Track ID get new ones."""
        from cvlib.pipeline.pose import CONVENTIONS, POSE_FORMAT

        project = self.get_dataset(dataset_id)["project"]  # type: ignore[attr-defined]
        sk = project_skeleton(project)
        k, label = sk.num_keypoints, project["labels"][0]
        videos = []
        for it, anns in self.iter_annotations(dataset_id, statuses, include_pending=True):  # type: ignore[attr-defined]
            inst = [a for a in anns if a["shape_type"] == "keypoints" and not is_outside(a)
                    and any(confirmed_keypoints(a["attributes"], k, include_pending)[2::3])]
            if it["kind"] == "video" and inst:
                videos.append((it, inst))
        if not videos:
            raise ValueError("pose tracks need finished videos with confirmed keypoints; this dataset has none")
        names: Counter[str] = Counter()
        seqs = []
        for it, inst in videos:
            stem = Path(it["name"]).stem
            names[stem] += 1
            # a video labelled on every n-th frame (poses of a pipeline with a stride) is a series with that step
            step = math.gcd(*(int(a["frame"]) for a in inst)) or 1
            seqs.append({"name": stem if names[stem] == 1 else f"{stem}-{names[stem]}", "path": it["path"],
                         "frames": len(range(0, it["frames"], step)), "fps": it["fps"], "width": it["width"],
                         "height": it["height"], "is_video": True, "start": 0, "stride": step, "end": it["frames"]})

        def lines() -> Iterator[str]:
            for (it, inst), seq in zip(videos, seqs):
                by_frame: dict[int, list[dict[str, Any]]] = {}
                extra = max((int(a["track_id"]) for a in inst if a["track_id"] is not None), default=0)
                for a in inst:
                    tid = a["track_id"]
                    if tid is None:
                        extra += 1
                        tid = extra
                    kps = confirmed_keypoints(a["attributes"], k, include_pending)
                    state, conf = a["attributes"]["kp_state"], a["attributes"]["kp_conf"]
                    x, y, w, h = a["geometry"]
                    box = [x, y, round(x + w, 3), round(y + h, 3)]
                    points = [{"name": n, "x": kps[3 * i], "y": kps[3 * i + 1], "score": 0.0 if not kps[3 * i + 2] else
                               conf[i] if state[i] == "pending" and conf[i] is not None else 1.0}
                              for i, n in enumerate(sk.keypoints)]
                    by_frame.setdefault(int(a["frame"]), []).append(
                        {"track_id": int(tid), "class": 0, "name": label["name"], "state": "tracked", "track_box": box,
                         "det_box": box, "box": a["geometry"], "score": a["confidence"] if a["confidence"] is not None
                         else 1.0, "keypoints": points})
                for f in range(0, it["frames"], seq["stride"]):
                    yield json.dumps({"sequence": seq["name"], "frame": f,
                                      "time": round(f / it["fps"], 3) if it["fps"] else None, "source": it["path"],
                                      "width": it["width"], "height": it["height"], "keypoints": by_frame.get(f, [])},
                                     separators=(",", ":"))

        meta = {"format": POSE_FORMAT, "by_track": True, "skeleton": sk.to_dict(), "conventions": CONVENTIONS,
                "file": "poses.jsonl", "sequences": seqs, "pipeline": None,
                "labels": {"project": project["name"], "dataset_id": dataset_id, "include_pending": include_pending,
                           "score": "1 confirmed by a person, the model's confidence when pending, 0 not labelled"}}
        return lines(), meta


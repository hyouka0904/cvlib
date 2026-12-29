"""Action projects in the annotation store: time segments of pose tracks, readiness and snapshots.

An action project (task ``action``) uses its ``labels`` as the classes. It has no images: a *source* is one video of
a finished pose-tracking job (its keypoint file, pinned by hash), and a *segment* is a frame range of one of its
tracks with one class.

* Frames are 0-based video frames, as in the pose file. ``start_frame`` and ``end_frame`` **both belong** to the
  segment: frames 10 to 19 are 10 frames, and in seconds the segment is ``[10 / fps, 20 / fps)``.
* Segments of the same track may touch (one ends at 19, the next starts at 20) but **not overlap**: a frame of a
  track has at most one action. An overlapping segment is refused, naming the one in the way. Different tracks are
  independent.
* A segment lies within the track's first and last frame.

When the pose file changes (the job ran again), its track IDs may mean other objects: the source is *changed*, it
takes no new segments and no snapshot is taken until its labels were checked and the new result accepted
(:meth:`ActionStore.accept_source`) or the source is removed.

**Split.** Sources are grouped by recording: the same video content (hash), the same video path, or the same
``group`` text set by hand (for a re-encoded or cut copy of a video). A group is entirely in training or entirely in
validation, so all tracks, windows and repeated runs of a video stay on one side.
"""

from __future__ import annotations

import json
import random
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from cvlib.annotate.db import ActionSegment, Dataset, PoseSource, Project
from cvlib.annotate.label_task import Labels, LabelTask
from cvlib.annotate.snapshot import Division, SplitPlan, write_snapshot

if TYPE_CHECKING:
    from cvlib.annotate.store import AnnotationStore
    from cvlib.pipeline.pose import PoseRun

_LOCK = threading.Lock()  # "no overlap" is checked and written in one step


def recordings(sources: list[dict[str, Any]]) -> dict[int, int]:
    """``{source id: recording number}``: sources that share the video content, the video path or a group text."""
    parent = {s["id"]: s["id"] for s in sources}

    def find(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    first: dict[tuple[str, str], int] = {}
    for s in sources:
        for key in (("sha", s["video_sha256"]), ("path", s["video_path"]), ("group", s["group"].strip())):
            if key[1]:
                a, b = find(first.setdefault(key, s["id"])), find(s["id"])
                parent[max(a, b)] = min(a, b)
    roots = sorted({find(i) for i in parent})
    return {i: roots.index(find(i)) + 1 for i in parent}


def choose_validation(classes_of: dict[int, Counter[int]], val_fraction: float, seed: int,
                      tries: int = 300) -> set[int]:
    """The recordings to hold out: ``val_fraction`` of them (at least one, never all). Of ``tries`` random choices
    the one is taken that leaves most classes in training, then has most classes in validation, then holds out the
    share of segments closest to ``val_fraction``."""
    ids = sorted(classes_of)
    n = min(len(ids) - 1, max(1, round(len(ids) * val_fraction)))
    rng = random.Random(seed)
    total = sum(sum(c.values()) for c in classes_of.values())
    best: tuple[Any, set[int]] | None = None
    for _ in range(tries):
        val = set(rng.sample(ids, n))
        train = {c for i in ids if i not in val for c in classes_of[i]}
        held = {c for i in val for c in classes_of[i]}
        share = sum(sum(classes_of[i].values()) for i in val) / max(total, 1)
        key = (len(train), len(held), -round(abs(share - val_fraction), 6))
        if best is None or key > best[0]:
            best = (key, val)
    assert best is not None
    return best[1]

WINDOW_SECONDS = 1.6  # what the built-in skeleton models look at; from a shorter segment they may learn nothing


class ActionStore:
    """The action part of :class:`~cvlib.annotate.store.AnnotationStore`."""

    Session: sessionmaker
    files_dir: Path
    get_dataset: Callable[[int], dict[str, Any]]

    @staticmethod
    def _max_action_label(s: Session, project_id: int) -> int:
        """The largest label id that segments of the project use (ids are never given out twice)."""
        return int(s.scalar(select(func.max(ActionSegment.label_id))
                            .join(PoseSource, PoseSource.id == ActionSegment.source_id)
                            .join(Dataset, Dataset.id == PoseSource.dataset_id)
                            .where(Dataset.project_id == project_id)) or 0)

    @staticmethod
    def _count_sources(s: Session, project_id: int) -> int:
        return int(s.scalar(select(func.count(PoseSource.id)).join(Dataset, Dataset.id == PoseSource.dataset_id)
                            .where(Dataset.project_id == project_id)) or 0)

    def _action_dataset(self, dataset_id: int) -> dict[str, Any]:
        ds = self.get_dataset(dataset_id)
        if ds["project"].get("task") != "action":
            raise ValueError(f"'{ds['project']['name']}' is not an action project (its task is "
                             f"'{ds['project'].get('task')}')")
        return ds

    @staticmethod
    def _source(s: Session, source_id: int) -> PoseSource:
        src = s.get(PoseSource, source_id)
        if src is None:
            raise KeyError(f"no pose source {source_id}")
        return src

    @staticmethod
    def _state(src: PoseSource) -> str:
        """``ok``, ``changed`` (the pose file is not the one that was labelled) or ``missing``."""
        from cvlib.engine.predictor import file_sha256

        try:
            return "ok" if file_sha256(src.poses_path) == src.poses_sha256 else "changed"
        except OSError:
            return "missing"

    def _usable(self, src: PoseSource) -> None:
        state = self._state(src)
        if state != "ok":
            what = ("its pose file has changed since it was labelled (the job ran again), so track IDs may mean other "
                    "objects: check its labels and accept the new result, or remove the source" if state == "changed"
                    else f"its pose file {src.poses_path} is gone")
            raise ValueError(f"job {src.job_id}, '{src.sequence}': {what}")

    # ------------------------------------------------------------------ sources
    def find_source(self, dataset_id: int, job_id: int, node: str, sequence: str) -> dict[str, Any] | None:
        self._action_dataset(dataset_id)
        with self.Session() as s:
            src = s.scalar(select(PoseSource).where(PoseSource.dataset_id == dataset_id, PoseSource.job_id == job_id,
                                                    PoseSource.node == node, PoseSource.sequence == sequence))
            return {**src.to_dict(), "state": self._state(src)} if src is not None else None

    def add_source(self, dataset_id: int, run: PoseRun, sequence: str) -> dict[str, Any]:
        """Register one video of a finished pose-tracking job (the existing entry when it is there already)."""
        from cvlib.data.keypoints import check_skeleton
        from cvlib.engine.predictor import file_sha256

        self._action_dataset(dataset_id)
        assert run.job is not None and run.node is not None
        with _LOCK:
            known = self.find_source(dataset_id, run.job, run.node, sequence)
            if known is not None:
                return known
            rec = run.sequence(sequence)
            if not rec.get("fps"):
                raise ValueError(f"the frame rate of '{sequence}' is unknown: actions need time")
            try:
                video_sha = file_sha256(rec["path"])
            except OSError:
                video_sha = ""
            with self.Session.begin() as s:
                other = s.scalar(select(PoseSource).where(PoseSource.dataset_id == dataset_id).limit(1))
                if other is not None:
                    check_skeleton(other.skeleton, run.skeleton, "this dataset", f"job {run.job}")
                src = PoseSource(dataset_id=dataset_id, job_id=run.job, node=run.node, sequence=sequence,
                                 poses_path=str(run.path), poses_sha256=run.sha256, video_path=str(rec["path"]),
                                 video_sha256=video_sha, skeleton=run.skeleton, fps=float(rec["fps"]),
                                 frames=int(rec["frames"]), step=int(rec.get("stride", 1)))
                s.add(src)
                s.flush()
                return {**src.to_dict(), "state": "ok"}

    def set_source_group(self, source_id: int, group: str) -> dict[str, Any]:
        with self.Session.begin() as s:
            src = self._source(s, source_id)
            src.group = group.strip()[:200]
            return {**src.to_dict(), "state": self._state(src)}

    def accept_source(self, source_id: int) -> dict[str, Any]:
        """Keep the labels of a changed source on the job's present result, and take over what else changed (the
        video's content and frame rate, the frames read). Refused when a labelled track is gone or too short there,
        or when the skeleton is another one."""
        from cvlib.data.keypoints import check_skeleton
        from cvlib.engine.predictor import file_sha256
        from cvlib.pipeline.pose import open_poses

        with _LOCK, self.Session.begin() as s:
            src = self._source(s, source_id)
            sha = file_sha256(src.poses_path)
            run = open_poses(src.poses_path)
            rec = run.sequence(src.sequence)
            check_skeleton(src.skeleton, run.skeleton, "this dataset", f"job {src.job_id}")
            if not rec.get("fps"):
                raise ValueError(f"the frame rate of '{src.sequence}' is unknown: actions need time")
            ranges = self._track_ranges(src)
            bad = [f"track {g.track_id}, frames {g.start_frame}-{g.end_frame}" for g in s.scalars(
                select(ActionSegment).where(ActionSegment.source_id == source_id))
                if g.track_id not in ranges or not (ranges[g.track_id][0] <= g.start_frame
                                                    and g.end_frame <= ranges[g.track_id][1])]
            if bad:
                raise ValueError(f"the new result does not hold these labelled segments: {'; '.join(bad[:5])}"
                                 f"{f' and {len(bad) - 5} more' if len(bad) > 5 else ''}; delete them first")
            src.poses_sha256, src.video_path = sha, str(rec["path"])
            src.fps, src.frames, src.step = float(rec["fps"]), int(rec["frames"]), int(rec.get("stride", 1))
            try:
                src.video_sha256 = file_sha256(src.video_path)
            except OSError:
                src.video_sha256 = ""
            return {**src.to_dict(), "state": "ok"}

    def drop_empty_source(self, source_id: int) -> None:
        """Remove a source that has no segment (its first one was refused); one saved meanwhile keeps it."""
        with _LOCK, self.Session.begin() as s:
            src = s.get(PoseSource, source_id)
            if src is not None and s.scalar(select(ActionSegment.id).where(
                    ActionSegment.source_id == source_id).limit(1)) is None:
                s.delete(src)

    def delete_source(self, source_id: int) -> None:
        with self.Session.begin() as s:
            s.delete(self._source(s, source_id))

    # ------------------------------------------------------------------ segments
    @staticmethod
    def _track_ranges(src: PoseSource) -> dict[int, tuple[int, int]]:
        from cvlib.pipeline.pose import read_pose_series

        series = read_pose_series(src.poses_path, src.sequence).get(src.sequence, {})
        return {t: (v["frames"][0], v["frames"][-1]) for t, v in series.items()}

    def get_segments(self, source_id: int) -> list[dict[str, Any]]:
        with self.Session() as s:
            self._source(s, source_id)
            return [g.to_dict() for g in s.scalars(
                select(ActionSegment).where(ActionSegment.source_id == source_id)
                .order_by(ActionSegment.track_id, ActionSegment.start_frame))]

    def save_segment(self, source_id: int, track_id: int, start_frame: int, end_frame: int, label_id: int,
                     segment_id: int | None = None) -> dict[str, Any]:
        """Add a segment, or change ``segment_id``. Both frames belong to it; overlaps on a track are refused."""
        with _LOCK, self.Session.begin() as s:
            src = self._source(s, source_id)
            labels = {lb["id"]: lb["name"] for lb in self.get_dataset(src.dataset_id)["project"]["labels"]}
            if label_id not in labels:
                raise ValueError(f"the project has no class {label_id}")
            if end_frame < start_frame:
                raise ValueError(f"the segment ends (frame {end_frame}) before it starts (frame {start_frame})")
            self._usable(src)
            span = self._track_ranges(src).get(track_id)
            if span is None:
                raise ValueError(f"no track {track_id} in '{src.sequence}'")
            if start_frame < span[0] or end_frame > span[1]:
                raise ValueError(f"frames {start_frame}-{end_frame} reach outside track {track_id}, which is there "
                                 f"from frame {span[0]} to {span[1]}")
            other = s.scalar(select(ActionSegment).where(
                ActionSegment.source_id == source_id, ActionSegment.track_id == track_id,
                ActionSegment.start_frame <= end_frame, ActionSegment.end_frame >= start_frame,
                ActionSegment.id != (segment_id if segment_id is not None else -1)).limit(1))
            if other is not None:
                raise ValueError(f"track {track_id} is already '{labels.get(other.label_id, other.label_id)}' on "
                                 f"frames {other.start_frame}-{other.end_frame} (both ends included); segments of a "
                                 "track cannot overlap")
            if segment_id is None:
                seg = ActionSegment(source_id=source_id)
                s.add(seg)
            else:
                found = s.get(ActionSegment, segment_id)
                if found is None or found.source_id != source_id:
                    raise KeyError(f"no segment {segment_id} in this source")
                seg = found
            seg.track_id, seg.start_frame, seg.end_frame, seg.label_id = track_id, start_frame, end_frame, label_id
            seg.updated_at = time.time()
            s.flush()
            return seg.to_dict()

    def segment_source(self, segment_id: int) -> int:
        with self.Session() as s:
            seg = s.get(ActionSegment, segment_id)
            if seg is None:
                raise KeyError(f"no segment {segment_id}")
            return seg.source_id

    def delete_segment(self, segment_id: int) -> None:
        with self.Session.begin() as s:
            seg = s.get(ActionSegment, segment_id)
            if seg is None:
                raise KeyError(f"no segment {segment_id}")
            s.delete(seg)

    # ------------------------------------------------------------------ readiness and snapshots
    def action_overview(self, dataset_id: int) -> dict[str, Any]:
        """The sources with their state, recording and segment counts, the segments and seconds per class, and what
        stands in the way of a good snapshot (``warnings``: ``{kind, ...}``)."""
        ds = self._action_dataset(dataset_id)
        labels = {lb["id"]: lb["name"] for lb in ds["project"]["labels"]}
        with self.Session() as s:
            rows = list(s.scalars(select(PoseSource).where(PoseSource.dataset_id == dataset_id)
                                  .order_by(PoseSource.id)))
            sources = [{**r.to_dict(), "state": self._state(r)} for r in rows]
            segs = [g.to_dict() for g in s.scalars(
                select(ActionSegment).join(PoseSource, PoseSource.id == ActionSegment.source_id)
                .where(PoseSource.dataset_id == dataset_id).order_by(ActionSegment.id))]
        rec = recordings(sources)
        fps = {x["id"]: x["fps"] for x in sources}
        n_seg, seconds, videos = Counter(), Counter(), {k: set() for k in labels}  # type: ignore[var-annotated]
        for g in segs:
            n_seg[g["label_id"]] += 1
            seconds[g["label_id"]] += (g["end_frame"] - g["start_frame"] + 1) / fps[g["source_id"]]
            if g["label_id"] in videos:
                videos[g["label_id"]].add(rec[g["source_id"]])
        per_source = Counter(g["source_id"] for g in segs)
        for x in sources:
            x.update(recording=rec[x["id"]], segments=per_source.get(x["id"], 0))
        warnings: list[dict[str, Any]] = [
            {"kind": x["state"], "source": x["id"], "job": x["job_id"], "sequence": x["sequence"]}
            for x in sources if x["state"] != "ok"]
        used = {rec[g["source_id"]] for g in segs if g["label_id"] in labels}
        if len(used) < 2:
            warnings.append({"kind": "recordings", "count": len(used)})
        warnings += [{"kind": "class_videos", "name": n, "count": len(videos[k])} for k, n in labels.items()
                     if len(videos[k]) < 2]
        unknown = sum(v for k, v in n_seg.items() if k not in labels)
        if unknown:
            warnings.append({"kind": "unknown_label", "count": unknown})
        short = sum(1 for g in segs if (g["end_frame"] - g["start_frame"] + 1) / fps[g["source_id"]] < WINDOW_SECONDS)
        if short:
            warnings.append({"kind": "short", "count": short, "seconds": WINDOW_SECONDS})
        by_name: dict[str, set[int]] = {}
        for x in sources:
            by_name.setdefault(Path(x["video_path"]).stem, set()).add(x["recording"])
        warnings += [{"kind": "same_name", "name": n} for n, r in by_name.items() if len(r) > 1]
        return {"sources": sources, "recordings": len(set(rec.values())), "segments": len(segs),
                "classes": [{"label_id": k, "name": n, "segments": n_seg.get(k, 0),
                             "seconds": round(seconds.get(k, 0.0), 2), "recordings": len(videos[k])}
                            for k, n in labels.items()], "warnings": warnings}

    def _sources_of(self, s: Any, dataset_id: int) -> dict[int, PoseSource]:
        """``{id: source}`` of a dataset, or of those put together (``AnnotationStore.across``): of tracks that several
        of them have, the finished ones, then those of the first dataset with segments."""
        ids = self._together.get(dataset_id, [dataset_id])  # type: ignore[attr-defined]
        rows = {r.id: r for r in s.scalars(select(PoseSource).where(PoseSource.dataset_id.in_(ids))
                                           .order_by(PoseSource.id))}
        if len(ids) == 1:
            return rows
        from cvlib.data.keypoints import check_skeleton

        labelled = set(s.scalars(select(ActionSegment.source_id).where(ActionSegment.source_id.in_(list(rows)))))
        best: dict[Any, PoseSource] = {}
        for r in sorted(rows.values(), key=lambda r: (not (r.finished and r.id in labelled), r.id not in labelled,
                                                      ids.index(r.dataset_id))):
            best.setdefault((r.job_id, r.node, r.sequence), r)
        first = next(iter(best.values()), None)
        for r in best.values():
            check_skeleton(first.skeleton, r.skeleton, f"dataset {first.dataset_id}", f"dataset {r.dataset_id}")
        return {i: r for i, r in rows.items() if best[r.job_id, r.node, r.sequence] is r}


class Actions(LabelTask):
    no_files = ("an action project labels the tracks of finished pose-tracking jobs, not files: open the job's "
                "tracking page and label its tracks there")

    def edited(self, store: AnnotationStore, s: Session, project: Project, labels: Labels, floor: int) -> Labels:
        return self.labels(labels, max(floor, store._max_action_label(s, project.id)))

    def count(self, store: AnnotationStore, s: Session, project_id: int, items: int) -> int:
        return store._count_sources(s, project_id)

    def overrides(self, folder: Path, classes: int) -> list[str]:
        data = json.loads((folder / "train.json").read_text(encoding="utf-8"))
        return [f"data.train.ann_file={(folder / 'train.json').as_posix()}",
                f"data.val.ann_file={(folder / 'val.json').as_posix()}",
                f"num_keypoints={len(data['skeleton']['keypoints'])}", f"num_classes={len(data['categories'])}"]

    def snapshot(self, store: AnnotationStore, dataset_id: int, name: str | None, plan: SplitPlan,
                 **_: Any) -> dict[str, Any]:
        """``train.json`` / ``val.json`` plus the labelled tracks themselves (``poses/<source>.json``)."""
        from cvlib.data.action import dataset_json, write_tracks
        from cvlib.pipeline.pose import read_pose_series

        ds = store._action_dataset(dataset_id)
        labels = {lb["id"]: lb["name"] for lb in ds["project"]["labels"]}
        if len(labels) < 2:
            raise ValueError("an action classifier needs at least two classes")
        with store.Session() as s:
            rows = store._sources_of(s, dataset_id)
            segs = [g for g in s.scalars(select(ActionSegment).where(ActionSegment.source_id.in_(list(rows)))
                                         .order_by(ActionSegment.source_id, ActionSegment.track_id,
                                                   ActionSegment.start_frame)) if g.label_id in labels]
        used = sorted({g.source_id for g in segs})
        if not segs:
            raise ValueError("no labelled segment: open a pose-tracking job and label its tracks first")
        for i in used:
            store._usable(rows[i])
        # every source of the dataset counts for the grouping, so a chain a - b - c holds without labels on b
        rec = recordings([r.to_dict() for r in rows.values()])
        # what a recording is called in the files: its video's hash (or path), so that the files of two snapshots can
        # be compared
        group = {n: min(r.video_sha256 or r.video_path for r in rows.values() if rec[r.id] == n) for n in rec.values()}
        per_rec: dict[int, Counter[int]] = {}
        for g in segs:
            per_rec.setdefault(rec[g.source_id], Counter())[g.label_id] += 1
        if plan.val <= 0:
            raise ValueError("an action model is validated on other videos than it is trained on: hold out "
                             "more than 0 %")
        if len(per_rec) < 2:
            raise ValueError("the labelled segments come from one source video; training and validation need different "
                             "videos: label at least one more")
        if plan.test and len(per_rec) < 3:
            raise ValueError("a separate test part needs segments from at least three source videos")
        test = choose_validation(per_rec, plan.test, plan.seed) if plan.test else set()
        rest = {i: c for i, c in per_rec.items() if i not in test}
        # one test video more or less must not take the last ones from training
        while len(rest) < 2:
            back = max(test)
            test.remove(back)
            rest[back] = per_rec[back]
        val = choose_validation(rest, min(plan.val / (1 - plan.test), 1.0), plan.seed)
        held = Division({i for i in used if rec[i] in val}, {i for i in used if rec[i] in test})
        tracks: dict[int, dict[int, Any]] = {}
        for i in used:
            want = {g.track_id for g in segs if g.source_id == i}
            tracks[i] = read_pose_series(rows[i].poses_path, rows[i].sequence, want).get(rows[i].sequence, {})
        cats = [{"id": k, "name": n} for k, n in labels.items()]

        def build(keep: Callable[[int], bool], out: Path, _: str) -> tuple[dict[str, Any], dict[str, Any]]:
            ids = [i for i in used if keep(i)]
            sources = []
            for i in ids:
                r = rows[i]
                rel = f"poses/{i:05d}.json"
                write_tracks(out / rel, tracks[i])
                sources.append({"id": i, "job": r.job_id, "node": r.node, "sequence": r.sequence, "video": r.video_path,
                                "video_sha256": r.video_sha256, "poses_sha256": r.poses_sha256,
                                "group": group[rec[i]], "fps": r.fps, "frames": r.frames, "step": r.step,
                                "poses": rel})
            part = [g for g in segs if g.source_id in ids]
            per = Counter(g.label_id for g in part)
            segments = [{"id": g.id, "source": g.source_id, "track_id": g.track_id, "start_frame": g.start_frame,
                         "end_frame": g.end_frame, "category_id": g.label_id} for g in part]
            data = dataset_json(rows[used[0]].skeleton, cats, sources, segments, ds["project"]["name"])
            return data, {"sources": len(ids), "recordings": len({rec[i] for i in ids}), "segments": len(part),
                          "per_class": {n: per.get(k, 0) for k, n in labels.items()}}

        train_classes = {c for i, cs in per_rec.items() if i not in val | test for c in cs}
        val_classes = {c for i in val for c in per_rec[i]}
        missing = {"train": [n for k, n in labels.items() if k not in train_classes],
                   "val": [n for k, n in labels.items() if k not in val_classes]}
        if test:
            missing["test"] = [n for k, n in labels.items() if k not in {c for i in test for c in per_rec[i]}]
        return write_snapshot(store.Session, store.files_dir, dataset_id, name, plan, held, build,
                              {"task": "action", "missing_classes": missing})

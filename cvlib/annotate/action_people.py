"""Several people labelling an action project: the same as for files (:mod:`cvlib.annotate.people` and
:mod:`cvlib.annotate.settle`), with the video of a pose-tracking job as the unit of work.

A video is *finished* when somebody says so, as a track without a segment may be right. Snapshots use the segments of
unfinished videos too. A second opinion needs the same tracks: when the pose job ran again in between, a video is not
compared.
"""

from __future__ import annotations

import random
import time
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, select

from cvlib.annotate.actions import _LOCK
from cvlib.annotate.db import ActionSegment, PoseSource

if TYPE_CHECKING:
    from cvlib.pipeline.pose import PoseRun

COPIED = ("job_id", "node", "sequence", "poses_path", "poses_sha256", "video_path", "video_sha256", "group", "skeleton",
          "fps", "frames", "step")


def as_shape(seg: dict[str, Any]) -> dict[str, Any]:
    """A segment in the form of a labelled stretch of a video, which the comparison reads."""
    return {"id": seg["id"], "shape_type": "tag", "geometry": [seg["start_frame"], seg["end_frame"]],
            "label_id": seg["label_id"], "track_id": seg["track_id"], "attributes": {}}


class ActionPeople:
    """Mixin of :class:`cvlib.annotate.store.AnnotationStore`."""

    Session: Any
    _original: bool

    def add_sources(self, dataset_id: int, run: PoseRun,
                    sequences: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Take videos of a pose-tracking job into the dataset before anything is labelled (``None``: all of them), so
        that they can be shared out."""
        names = [x["name"] for x in run.sequences] if sequences is None else list(sequences)
        return [self.add_source(dataset_id, run, n) for n in names]  # type: ignore[attr-defined]

    def finish_source(self, source_id: int, finished: bool = True) -> dict[str, Any]:
        with self.Session.begin() as s:
            src = self._source(s, source_id)  # type: ignore[attr-defined]
            src.finished = finished
            if not finished:
                src.reviewed_by = ""
            return {**src.to_dict(), "state": self._state(src)}  # type: ignore[attr-defined]

    def sign_source(self, source_id: int, name: str) -> None:
        """Write down who labelled a video; whoever changes a finished one does not take it over."""
        if not name:
            return
        with self.Session.begin() as s:
            src = s.get(PoseSource, source_id)
            if src is not None and not src.finished:
                src.labeled_by = name

    # what the functions for files do in an action project
    def _assign_sources(self, dataset_id: int, people: list[str], q: str | None, status: str | None,
                        ids: Sequence[int] | None, only_free: bool) -> dict[str, int]:
        states = set((status or "").split(",")) - {""}
        out = {}
        with self.Session.begin() as s:
            rows = [r for r in self._rows(s, dataset_id)
                    if (not q or q.lower() in r.sequence.lower()) and (ids is None or r.id in ids)
                    and (not only_free or not r.assignee)
                    and (not states or states & ({"done", "reviewed"} if r.finished else {"unlabeled", "in_progress"}))]
            for i, name in enumerate(people):
                part = rows[len(rows) * i // len(people):len(rows) * (i + 1) // len(people)]
                out[name] = len(part)
                for r in part:
                    r.assignee = name
        return out

    def _people_of_sources(self, dataset_id: int) -> list[tuple[str, str, bool, str]]:
        with self.Session() as s:
            return [(r.assignee, r.labeled_by, r.finished, r.reviewed_by) for r in self._rows(s, dataset_id)]

    @staticmethod
    def _rows(s: Any, dataset_id: int) -> list[PoseSource]:
        return list(s.scalars(select(PoseSource).where(PoseSource.dataset_id == dataset_id).order_by(PoseSource.id)))

    def _copy_sources(self, dataset_id: int, new: int, share: float, assignee: str, seed: int) -> None:
        with self.Session.begin() as s:
            rows = self._rows(s, dataset_id)
            picked = random.Random(seed).sample(rows, max(1, round(len(rows) * share)))
            s.add_all(PoseSource(dataset_id=new, assignee=assignee, **{k: getattr(r, k) for k in COPIED})
                      for r in sorted(picked, key=lambda r: r.id))

    # ------------------------------------------------------------------ comparing and settling
    def shared_sources(self, first: int, second: int) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """The videos that are in both datasets."""
        with self.Session() as s:
            a, b = ({(r.job_id, r.node, r.sequence): r.to_dict() for r in self._rows(s, d)} for d in (first, second))
        return [(a[k], b[k]) for k in a if k in b]

    def answers_of_source(self, source_id: int) -> list[dict[str, Any]]:
        """The segments in the form of :func:`as_shape`; in the view :meth:`original` those before it was settled."""
        with self.Session() as s:
            src = self._source(s, source_id)  # type: ignore[attr-defined]
            if self._original and src.settled_with is not None:
                return list((src.before or {}).get("segments", []))
            return [as_shape(g.to_dict()) for g in s.scalars(
                select(ActionSegment).where(ActionSegment.source_id == source_id)
                .order_by(ActionSegment.track_id, ActionSegment.start_frame))]

    def source_differences(self, first: int, second: int, iou: float = 0.5) -> dict[str, Any]:
        """:meth:`~cvlib.annotate.settle.SettleStore.differences` for a video; segments of one track are compared."""
        from cvlib.annotate.agreement import pair_up, same_answer

        with self.Session() as s:
            a, b = (self._source(s, i).to_dict() for i in (first, second))  # type: ignore[attr-defined]
        da, db = (self.get_dataset(x["dataset_id"]) for x in (a, b))  # type: ignore[attr-defined]
        same = all(a[k] == b[k] for k in ("job_id", "node", "sequence"))
        if da["id"] == db["id"] or da["project_id"] != db["project_id"] or not same:
            raise ValueError("only the same video in two datasets of one project can be settled")
        if a["poses_sha256"] != b["poses_sha256"]:
            raise ValueError("the two labelled different results of the pose job, so their tracks cannot be compared")
        for x, ds in ((a, da), (b, db)):
            if not x["finished"]:
                raise ValueError(f"{x['sequence']} is not finished in '{ds['name']}'")
        view = self.original()  # type: ignore[attr-defined]
        xs, ys = view.answers_of_source(first), view.answers_of_source(second)
        rows: list[dict[str, Any]] = []
        for t in sorted({x["track_id"] for x in (*xs, *ys)}):
            tx, ty = ([x for x in side if x["track_id"] == t] for side in (xs, ys))
            pairs = pair_up(tx, ty, iou)
            left, right = {p[0] for p in pairs}, {p[1] for p in pairs}
            rows += [{"first": tx[i]["id"], "second": ty[j]["id"], "iou": v,
                      "differs": not same_answer(tx[i], ty[j], v)} for i, j, v in pairs]
            rows += [{"first": x["id"], "second": None, "iou": 0.0, "differs": True}
                     for i, x in enumerate(tx) if i not in left]
            rows += [{"first": None, "second": y["id"], "iou": 0.0, "differs": True}
                     for j, y in enumerate(ty) if j not in right]
        return {"task": "action", "whole": False, "rows": rows, "settled": a["settled_with"] == b["dataset_id"],
                "first": {"item": {**a, "name": a["sequence"]}, "annotations": xs},
                "second": {"item": {**b, "name": b["sequence"]}, "annotations": ys}}

    def settle_source(self, first: int, second: int, take: str | dict[str, Iterable[int]],
                      name: str = "") -> dict[str, Any]:
        """:meth:`~cvlib.annotate.settle.SettleStore.settle` for a video. ``name``: who decided."""
        from cvlib.annotate.settle import choose

        two = self.source_differences(first, second)
        chosen = choose(two, take)
        last: dict[int, dict[str, Any]] = {}
        for x in sorted(chosen, key=lambda x: (x["track_id"], x["geometry"][0])):
            before = last.get(x["track_id"])
            if before and before["geometry"][1] >= x["geometry"][0]:
                raise ValueError(f"track {x['track_id']}: the segments {before['geometry']} and {x['geometry']} "
                                 "overlap; a frame of a track has at most one action")
            last[x["track_id"]] = x
        original = two["first"]["annotations"]
        with _LOCK, self.Session.begin() as s:
            src = self._source(s, first)  # type: ignore[attr-defined]
            if src.settled_with is None:
                src.before = {"segments": original, "reviewed_by": src.reviewed_by}
            src.settled_with, src.reviewed_by = two["second"]["item"]["dataset_id"], name
            self._put_segments(s, first, chosen)
            s.flush()
            return src.to_dict()

    def unsettle_source(self, source_id: int) -> dict[str, Any]:
        with _LOCK, self.Session.begin() as s:
            src = self._source(s, source_id)  # type: ignore[attr-defined]
            if src.settled_with is None:
                raise ValueError(f"{src.sequence} was not settled")
            self._put_segments(s, source_id, src.before["segments"])
            src.reviewed_by, src.settled_with, src.before = src.before["reviewed_by"], None, None
            s.flush()
            return src.to_dict()

    @staticmethod
    def _put_segments(s: Any, source_id: int, shapes: list[dict[str, Any]]) -> None:
        s.execute(delete(ActionSegment).where(ActionSegment.source_id == source_id))
        s.add_all(ActionSegment(source_id=source_id, track_id=x["track_id"], start_frame=int(x["geometry"][0]),
                                end_frame=int(x["geometry"][1]), label_id=x["label_id"], updated_at=time.time())
                  for x in shapes)

"""The four first steps, from data to a comparison, and which of them are done: one answer for every interface."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from sqlalchemy import select, update

from cvlib.annotate import AnnotationStore
from cvlib.scheduler import Job, Scheduler

_FINISHED = (Job.kind == "train", Job.status == "done")


def state(sch: Scheduler, store: AnnotationStore) -> dict[str, Any]:
    """``data``: a project holds something; ``dataset``: the first one of the newest such project. ``trained`` and
    ``finished``: the newest training, and the newest that is done. ``compared``: a comparison showed a finished one."""
    project = next((p for p in store.list_projects() if p["items"]), None)
    with sch.Session() as s:
        newest = select(Job.id).order_by(Job.id.desc()).limit(1)
        return {"data": project is not None,
                "dataset": project["datasets"][0]["id"] if project and project["datasets"] else None,
                "trained": s.scalar(newest.where(Job.kind == "train")),
                "finished": s.scalar(newest.where(*_FINISHED)),
                "compared": s.scalar(newest.where(*_FINISHED, Job.compared)) is not None}


def mark_compared(sch: Scheduler, ids: Iterable[int]) -> None:
    """A comparison showed these jobs. Only finished trainings count."""
    new = (Job.id.in_(list(ids)), *_FINISHED, ~Job.compared)
    with sch.Session() as s:
        if s.scalar(select(Job.id).where(*new).limit(1)) is None:  # most often: a live page asks again and again
            return
    with sch.Session.begin() as s:
        s.execute(update(Job).where(*new).values(compared=True))

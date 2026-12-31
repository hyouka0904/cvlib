"""The model a job is about: what an interface needs to evaluate, use or look into the result of job 7."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from cvlib import run_folder
from cvlib.job_kinds import KINDS, argument

if TYPE_CHECKING:
    from cvlib.scheduler.db import Job


@dataclass(frozen=True)
class JobModel:
    recipe: Path
    overrides: list[str]
    weights: str
    name: str


def model_of_job(job: Job, checkpoint: Literal["best", "last"] | None = None) -> JobModel:
    """The model a training made, or the one that another job was given. ``checkpoint`` asks for that one of a training;
    without it the weights to use are taken (:func:`cvlib.run_folder.checkpoint`).

    ``ValueError`` when there is none. The weights a training *started* from are never its model."""
    extra, kind = list(job.extra_args or []), KINDS.get(job.kind)
    if kind is None or not kind.model:
        raise ValueError(f"job {job.id} ({job.kind}) has no model that can run here; choose a training or an "
                         "evaluation of a cvlib model")
    if kind.trains:
        folder = Path(job.work_dir or "")
        found = folder / f"{checkpoint}.pt" if checkpoint else run_folder.checkpoint(folder)
        if found is None or not found.is_file():
            raise ValueError(f"job {job.id} has no {f'{checkpoint}.pt' if checkpoint else 'trained model'} yet")
        weights = str(found)
    else:
        weights = argument(extra, "--weights") or ""
        if not weights:
            raise ValueError(f"job {job.id} names no weights")
    return JobModel(Path(job.recipe), list(job.overrides or []), weights, job.name)

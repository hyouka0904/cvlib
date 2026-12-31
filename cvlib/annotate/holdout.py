"""Scoring a trained model on the test part of its snapshot, which neither the training nor the choice of ``best.pt``
has seen."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cvlib.job_model import model_of_job


def holdout_overrides(overrides: Sequence[str]) -> list[str] | None:
    """The overrides of a training on a snapshot with ``data.val`` pointing to the test part; None when the snapshot
    has none, or the job did not train on one."""
    out, found = [], False
    for o in overrides:
        key, _, value = o.partition("=")
        file = Path(value)
        if key.startswith("data.val.") and file.name in ("val.json", "val.txt") and "snapshots" in file.parts:
            test = file.with_name("test" + file.suffix)
            if not test.is_file():
                return None
            o, found = f"{key}={test.as_posix()}", True
        out.append(o)
    return out if found else None


def queue_test(scheduler: Any, job: Any, gpus: int | None = None) -> Any:
    """Queue the evaluation of a finished training on the test part of its snapshot."""
    over = holdout_overrides(job.overrides or []) if job.kind == "train" else None
    if over is None:
        raise ValueError(f"job {job.id} has no test part to score on: take a snapshot with a share for the test (or "
                         "fix images for it) and train on that")
    if job.status != "done":
        raise ValueError(f"job {job.id} has no finished model yet")
    model = model_of_job(job, "best")
    return scheduler.add(model.recipe, kind="eval", name=f"{job.name} test"[:200], gpus=gpus, overrides=over,
                         extra_args=["--weights", model.weights])

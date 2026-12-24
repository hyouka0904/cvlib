"""Early stopping in a study: the rule by which the scheduler ends a training that is clearly worse than the others.

At each evaluation, from the share ``after`` of its training on, the best value a training has reached so far is
compared with the *median* of the best values the other trainings of the study had reached at the same share of theirs.
It ends when it is worse by more than ``margin`` times that median and at least ``others`` trainings have come as far.
The trainings of the baseline never end early: without them there is nothing to compare with. One that the user
resumes afterwards is left alone.
"""

from __future__ import annotations

import functools
import statistics
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from cvlib.scheduler.db import Job, Metric, Sweep


def _curve(s: Session, job: Job, metric: str) -> list[tuple[float, float]]:
    """``(share of the training, value)`` of every evaluation."""
    values = {step: v for step, v in s.execute(select(Metric.step, Metric.value).where(
        Metric.job_id == job.id, Metric.name == metric, Metric.phase == "val").order_by(Metric.id))}
    if not values:
        return []
    done = sorted((step, v) for step, v in s.execute(select(Metric.step, Metric.value).where(
        Metric.job_id == job.id, Metric.name == "progress")))
    out = []
    for step, value in sorted(values.items()):
        # the share is logged every few steps: scaled from the closest one
        near = min((d for d in done if d[0] > 0), key=lambda d: abs(d[0] - step), default=None)
        if near and near[1] > 0:
            out.append((min(near[1] * step / near[0], 1.0), value))
    return out


def _best(curve: list[tuple[float, float]], at: float, sign: int) -> float | None:
    """Best value up to a share of the training; ``None`` for one that has not come as far."""
    if not curve or curve[-1][0] < at - 0.02:
        return None
    seen = [v for p, v in curve if p <= at + 0.02]
    return sign * max(sign * v for v in seen) if seen else None


def verdict(s: Session, job: Job) -> str:
    """Why ``job`` is to end now; empty when it goes on."""
    sweep = s.get(Sweep, job.sweep_id) if job.sweep_id else None
    plan = (sweep.plan if sweep else None) or {}
    rule = plan.get("stop")
    if not rule or job.variant == plan.get("baseline"):
        return ""
    metric, better = main_metric(job)
    if not metric:
        return ""
    curve, sign = _curve(s, job, metric), -1 if better == "lower" else 1
    if not curve or not rule["after"] <= curve[-1][0] < 0.98:
        return ""
    at = curve[-1][0]
    mine = _best(curve, at, sign)
    others = [v for j in s.scalars(select(Job).where(Job.sweep_id == job.sweep_id, Job.id != job.id))
              if (v := _best(_curve(s, j, metric), at, sign)) is not None]
    if mine is None or len(others) < rule["others"]:
        return ""
    middle = statistics.median(others)
    if sign * (middle - mine) <= rule["margin"] * abs(middle):
        return ""
    return (f"{metric} {mine:.4g} after {at:.0%} of the training; the median of {len(others)} others was {middle:.4g} "
            f"by then")


@functools.cache
def _results() -> Any:
    from cvlib.compare import Results

    return Results(None)  # only what the recipes say is asked; it remembers them


def main_metric(job: Job) -> tuple[str, str]:
    """``(name, higher | lower)`` of the metric that chooses the best checkpoint."""
    info = _results().recipe(job)
    return info.get("metric") or "", info.get("better", "higher")

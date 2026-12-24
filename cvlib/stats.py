"""Mean, spread and confidence intervals: whether a difference is more than chance.

Two questions, two samples:

* between *trainings* (:func:`difference`): would the change help again with other random seeds? Welch's t-test on the
  results of the seeds;
* between *test samples* (:func:`sample_difference`): are these two trained models different, or was it the choice of
  test images? A paired t-test on the scores of the samples.

Several comparisons with one baseline are corrected with Holm's method (:func:`holm`): of twenty changes that do
nothing one would otherwise look like a gain.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

LEVEL = 0.95  # of the intervals
MIN_RUNS = 3  # per side; with two the interval is too wide to say anything
MIN_SAMPLES = 20

TOO_FEW, NO_SPREAD, SAME, UNCLEAR, BETTER, WORSE = "too_few", "no_spread", "same", "unclear", "better", "worse"


@dataclass
class Summary:
    n: int
    mean: float
    std: float | None  # of the sample (n - 1); None for one value
    low: float | None = None  # confidence interval of the mean, from MIN_RUNS values on
    high: float | None = None


@dataclass
class Difference:
    """``mean`` is ``a - b``."""

    mean: float
    low: float | None
    high: float | None
    p: float | None
    n: tuple[int, int]
    verdict: str = UNCLEAR


def _t(level: float, df: float) -> float:
    from scipy.stats import t

    return float(t.ppf(0.5 + level / 2, df))


def _p(value: float, df: float) -> float:
    from scipy.stats import t

    return float(2 * t.sf(abs(value), df))


def _tiny(x: float, *near: float) -> bool:
    """Zero but for rounding."""
    return abs(x) <= 1e-12 * max([1.0, *(abs(v) for v in near)])


def summary(values: Sequence[float]) -> Summary | None:
    v = np.asarray(values, float)
    if not len(v):
        return None
    mean = float(v.mean())
    if len(v) == 1:
        return Summary(1, mean, None)
    std = float(v.std(ddof=1))
    if _tiny(std, mean):
        std = 0.0
    out = Summary(len(v), mean, std)
    if len(v) >= MIN_RUNS:
        half = _t(LEVEL, len(v) - 1) * std / math.sqrt(len(v))
        out.low, out.high = mean - half, mean + half
    return out


def difference(a: Sequence[float], b: Sequence[float], better: str = "higher") -> Difference | None:
    """Of two independent groups, which may vary differently (Welch)."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    if not len(x) or not len(y):
        return None
    mean, n = float(x.mean() - y.mean()), (len(x), len(y))
    if min(n) < MIN_RUNS:
        return Difference(mean, None, None, None, n, TOO_FEW)
    vx, vy = float(x.var(ddof=1)) / len(x), float(y.var(ddof=1)) / len(y)
    if _tiny(math.sqrt(vx + vy), float(x.mean()), float(y.mean())):  # the seed changed nothing
        return Difference(mean, None, None, None, n, SAME if _tiny(mean, float(x.mean())) else NO_SPREAD)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    return _judged(mean, math.sqrt(vx + vy), df, n, better)


def sample_difference(a: Sequence[float], b: Sequence[float], better: str = "higher") -> Difference | None:
    """Of the scores of the same samples under two models."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    if len(x) != len(y):
        raise ValueError("the scores must belong to the same samples")
    if not len(x):
        return None
    d, n = x - y, (len(x), len(y))
    mean = float(d.mean())
    if len(d) < MIN_SAMPLES:
        return Difference(mean, None, None, None, n, TOO_FEW)
    error = float(d.std(ddof=1)) / math.sqrt(len(d))
    if _tiny(error, mean):  # every sample changed by the same amount
        return Difference(mean, mean, mean, None, n, SAME if _tiny(mean) else NO_SPREAD)
    return _judged(mean, error, len(d) - 1, n, better)


def _judged(mean: float, error: float, df: float, n: tuple[int, int], better: str) -> Difference:
    half = _t(LEVEL, df) * error
    out = Difference(mean, mean - half, mean + half, _p(mean / error, df), n)
    judge([out], better)
    return out


def judge(differences: Sequence[Difference], better: str = "higher") -> None:
    """Set the verdicts of comparisons that are made together: the p values are corrected with Holm's method."""
    tested = [d for d in differences if d.p is not None]
    for d, p in zip(tested, holm([d.p for d in tested if d.p is not None]), strict=True):
        d.p = p
        gain = d.mean if better == "higher" else -d.mean
        d.verdict = UNCLEAR if p >= 1 - LEVEL else BETTER if gain > 0 else WORSE


def holm(p: Sequence[float]) -> list[float]:
    """Adjusted p values: the smallest times their number, the next times one less, ..., never falling."""
    out, top = [0.0] * len(p), 0.0
    for rank, i in enumerate(sorted(range(len(p)), key=lambda i: p[i])):
        top = max(top, min(1.0, (len(p) - rank) * p[i]))
        out[i] = top
    return out

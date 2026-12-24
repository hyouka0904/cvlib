"""Two models sample by sample: where the second one is better, where it is worse."""

from __future__ import annotations

import csv
import io
from typing import Any

import numpy as np

from cvlib.analysis import AnalysisError
from cvlib.engine import scores


def compare(a: dict[str, Any] | None, b: dict[str, Any] | None, names: tuple[str, str]) -> dict[str, Any]:
    """From the scores of two evaluations (:mod:`cvlib.engine.scores`), the largest change first:
    ``{"name", "better", "exact", "metric", "better_count", "worse_count", "same_count", "mean", "rows": [{"key", "a",
    "b", "change"}]}``. ``change`` is positive where ``b`` is better. :class:`AnalysisError` when they cannot be
    compared."""
    for s, n in zip((a, b), names):
        if not s:
            raise AnalysisError(f"{n} has no score for each sample: it was measured before cvlib kept them, or its "
                                "evaluation gives none. Evaluate it again")
    assert a and b
    if (a["name"], a["better"]) != (b["name"], b["better"]):
        raise AnalysisError(f"{names[0]} was measured by {a['name']}, {names[1]} by {b['name']}")
    pair = scores.pair([a, b])
    if pair is None:
        x, y = set(a["keys"]), set(b["keys"])
        raise AnalysisError(f"the two were not evaluated on the same data: {len(x & y)} samples are common, "
                            f"{len(x - y)} are only in {names[0]} and {len(y - x)} only in {names[1]}")
    keys, v = pair
    change = v[0] - v[1] if a["better"] == "lower" else v[1] - v[0]
    order = np.argsort(-np.abs(change), kind="stable")
    return {"name": a["name"], "better": a["better"], "exact": a["exact"], "metric": a["metric"],
            "better_count": int((change > 0).sum()), "worse_count": int((change < 0).sum()),
            "same_count": int((change == 0).sum()), "mean": float(change.mean()),
            "rows": [{"key": keys[i], "a": float(v[0, i]), "b": float(v[1, i]), "change": float(change[i])}
                     for i in order]}


def to_csv(d: dict[str, Any], names: tuple[str, str]) -> bytes:
    """All samples of :func:`compare`; a spreadsheet reads the letters right."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["sample", *names, "change"])
    w.writerows([r["key"], r["a"], r["b"], r["change"]] for r in d["rows"])
    return out.getvalue().encode("utf-8-sig")


def choose(runs: list[dict[str, Any] | None], names: list[str], count: int) -> list[str]:
    """Samples worth looking at: half where the last model gained most over the first, half where it lost most; of one
    model its worst."""
    if len(runs) >= 2:
        rows = compare(runs[0], runs[-1], (names[0], names[-1]))["rows"]
        up, down = ([r["key"] for r in rows if r["change"] * s > 0] for s in (1, -1))
        half = count // 2
        n_up = min(len(up), max(count - half, count - len(down)))
        out = up[:n_up] + down[:count - n_up]
        return out + [r["key"] for r in rows if r["change"] == 0][:count - len(out)]
    s = runs[0]
    if not s:
        raise AnalysisError(f"{names[0]} gives no score for each sample; name the samples to show")
    v = np.array(s["values"]) * (-1 if s["better"] == "lower" else 1)
    return [s["keys"][i] for i in np.argsort(v, kind="stable")[:count]]

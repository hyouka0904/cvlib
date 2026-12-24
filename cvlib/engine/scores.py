"""One number per sample of an evaluation, kept as ``scores.json`` beside its report.

Two models that were evaluated on the same samples can then be compared sample by sample: whether the difference of
their scores is more than the choice of samples (:mod:`cvlib.stats`), and which samples became better or worse.

Not every metric is an average over samples (mAP, mIoU and AUROC are not). The number of a sample is then the closest
thing that one sample has, under a name of its own; ``exact`` says whether the average is the task's metric.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

FILE = "scores.json"
KEY = "sample_scores"  # in a report, until it is saved


def make(name: str, better: str, keys: Iterable[Any], values: Iterable[Any], metric: str, value: float | None
         ) -> dict[str, Any] | None:
    """``name``: what the values are; the ``metric`` itself when that is their average. ``metric`` and ``value``: the
    main metric of the evaluation. ``None`` without samples."""
    rows, seen = [], {}
    for k, v in zip(keys, values, strict=True):
        if v is None or not math.isfinite(float(v)):
            continue
        n = seen[str(k)] = seen.get(str(k), 0) + 1
        rows.append((f"{k}#{n}" if n > 1 else str(k), round(float(v), 6)))  # files of one name in several folders
    if not rows:
        return None
    mean = float(np.mean([v for _, v in rows]))
    exact = name == metric and value is not None and abs(mean - value) <= 1e-4 * max(1.0, abs(value))
    return {"name": name, "better": better, "metric": metric, "exact": exact,
            "keys": [k for k, _ in rows], "values": [v for _, v in rows]}


def of_report(report: dict[str, Any]) -> dict[str, Any] | None:
    """The scores of a report of any task."""
    if KEY in report:
        return report[KEY]
    task, metric = report.get("task"), report.get("best_metric") or ""
    value = report["metrics"].get(metric)
    if task in ("classify", "action"):
        rows = report.get("predictions") or []
        return make("top1", "higher", [_key(r) for r in rows], [r["true"] == r["pred"] for r in rows], metric, value)
    if task in ("semantic_seg", "keypoint"):
        rows = report.get("samples") or []
        k, name = ("mIoU", "mIoU of the image") if task == "semantic_seg" else ("pck", "PCK of the image")
        return make(name, "higher", [_key(r) for r in rows], [r.get(k) for r in rows], metric, value)
    return None


def take(report: dict[str, Any]) -> dict[str, Any] | None:
    """:func:`of_report`, taken out of the report before that is written."""
    out = of_report(report)
    report.pop(KEY, None)
    return out


def key(image_id: Any, file: Any) -> str:
    """How an image is called, whoever evaluates it from wherever: its file's name and its id."""
    name = str(file).replace("\\", "/").rsplit("/", 1)[-1] if file is not None else ""
    return " ".join(x for x in (name, f"[{image_id}]" if image_id is not None else "") if x)


def _key(row: dict[str, Any]) -> str:
    return key(row.get("image_id", row.get("index")), row.get("file"))


def save(scores: dict[str, Any] | None, folder: str | Path) -> None:
    from cvlib.engine.report import write_json_atomic

    if scores:
        write_json_atomic(Path(folder) / FILE, scores)


def load(folder: str | Path) -> dict[str, Any] | None:
    """The scores in ``folder``; ``None`` when there are none that can be read."""
    try:
        d = json.loads((Path(folder) / FILE).read_text(encoding="utf-8"))
        keys, values = [str(k) for k in d["keys"]], [float(v) for v in d["values"]]
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if len(keys) != len(values) or not keys or not all(math.isfinite(v) for v in values):
        return None
    return {"name": str(d.get("name")), "better": "lower" if d.get("better") == "lower" else "higher",
            "metric": str(d.get("metric")), "exact": bool(d.get("exact")), "keys": keys, "values": values}


def pair(runs: Sequence[dict[str, Any]]) -> tuple[list[str], np.ndarray] | None:
    """``(keys, values [runs, samples])`` of evaluations of the same samples by the same measure; else ``None``."""
    if not runs or any(set(r["keys"]) != set(runs[0]["keys"]) or (r["name"], r["better"]) != (
            runs[0]["name"], runs[0]["better"]) for r in runs):
        return None
    keys = runs[0]["keys"]
    return keys, np.array([[dict(zip(r["keys"], r["values"]))[k] for k in keys] if r["keys"] != keys else r["values"]
                           for r in runs], dtype=float)


# ---------------------------------------------------------------------------- boxes
def image_ap(ev: Any) -> tuple[list[Any], list[float | None]]:
    """AP of every image of an evaluated ``COCOeval``: all detections of the image in one ranking, a hit when it
    matches a box of its class; the mean over the IoU thresholds. ``None`` for an image without a box to find."""
    p = ev.params
    n_cat, n_area, n_img = len(p.catIds) if p.useCats else 1, len(p.areaRng), len(p.imgIds)
    recalls = np.asarray(p.recThrs)
    values: list[float | None] = []
    for i in range(n_img):
        rows = [r for c in range(n_cat) if (r := ev.evalImgs[c * n_area * n_img + i])]  # area "all" is the first
        boxes = int(sum((np.asarray(r["gtIgnore"]) == 0).sum() for r in rows))
        scores = np.concatenate([r["dtScores"] for r in rows]) if rows else np.zeros(0)
        if not boxes:
            values.append(None)
            continue
        if not len(scores):
            values.append(0.0)
            continue
        order = np.argsort(-scores, kind="stable")
        hit = np.concatenate([np.asarray(r["dtMatches"]) for r in rows], 1)[:, order] > 0
        ignored = np.concatenate([np.asarray(r["dtIgnore"]) for r in rows], 1)[:, order].astype(bool)
        tp, fp = np.cumsum(hit & ~ignored, 1), np.cumsum(~hit & ~ignored, 1)
        aps = []
        for t, f in zip(tp, fp):
            precision = np.maximum.accumulate((t / np.maximum(t + f, 1))[::-1])[::-1]
            at = np.searchsorted(t / boxes, recalls, side="left")
            aps.append(np.where(at < len(precision), precision[np.minimum(at, len(precision) - 1)], 0).mean())
        values.append(float(np.mean(aps)))
    images = ev.cocoGt.imgs
    return [key(i, images.get(i, {}).get("file_name")) for i in p.imgIds], values

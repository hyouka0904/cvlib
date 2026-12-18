"""Where the AP goes: a breakdown of detection errors in the spirit of TIDE (Bolya et al., ECCV 2020).

Our own implementation of the idea, not TIDE's code. At AP50, every false positive gets one type:

* ``cls``: overlaps (IoU >= 0.5) a ground-truth box of another class,
* ``dupe``: overlaps a ground-truth box of its class that a higher-scored detection already took,
* ``loc``: its class, but 0.1 <= IoU < 0.5,
* ``both``: another class and 0.1 <= IoU < 0.5,
* ``bkg``: IoU < 0.1 with every ground-truth box,

and ground-truth boxes no detection found are ``miss``. Each type's dAP is how much AP50 rises when an
oracle fixes only that type: a ``cls`` or ``loc`` error becomes a true positive when its box is still
free (otherwise it is dropped), ``both`` / ``dupe`` / ``bkg`` errors are dropped, and missed boxes are
taken out of the ground truth. ``fp`` drops every false positive, ``fn`` takes out every missed box.

As in COCO evaluation, only the ``max_dets`` best detections of each class in an image count, and a detection that
matches no box but lies on a crowd region of its class (half of it or more) is ignored.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

ERROR_TYPES = ("cls", "loc", "both", "dupe", "bkg", "miss")
FG, BG = 0.5, 0.1


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix of ``[x, y, w, h]`` boxes, shapes (n, 4) and (m, 4)."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def _best(row: np.ndarray, mask: np.ndarray) -> tuple[int | None, float]:
    """Index and IoU of the best-overlapping box among ``mask``."""
    if not mask.any():
        return None, 0.0
    k = int(np.argmax(np.where(mask, row, -1)))
    return k, float(row[k])


def _ap(scores: Sequence[float], tp: Sequence[bool], npos: int) -> float | None:
    """COCO-style 101-point interpolated AP of one class (None when it has no ground truth)."""
    if npos <= 0:
        return None
    if not len(scores):
        return 0.0
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    hits = np.asarray(tp, dtype=float)[order]
    ctp, cfp = np.cumsum(hits), np.cumsum(1 - hits)
    recall = ctp / npos
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    precision = np.maximum.accumulate(precision[::-1])[::-1]  # make it monotone
    idx = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))


def _mean_ap(dets: Iterable[tuple[int, float, bool]], npos: dict[int, int]) -> float:
    """Mean AP over the classes in ``npos`` (those with ground truth before any fix). A class whose boxes
    were all taken out by the miss fix scores 1 without detections left, else 0."""
    by_cls: dict[int, tuple[list[float], list[bool]]] = defaultdict(lambda: ([], []))
    for c, s, t in dets:
        by_cls[c][0].append(s)
        by_cls[c][1].append(t)
    aps = []
    for c, n in npos.items():
        ap = _ap(by_cls[c][0], by_cls[c][1], n)
        aps.append(ap if ap is not None else float(not by_cls[c][0]))
    return float(np.mean(aps)) if aps else 0.0


def _top(dets: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """The ``k`` best detections of each class (COCO cuts per image and category), best first."""
    per: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in sorted(dets, key=lambda r: -r["score"]):
        if len(per[r["category_id"]]) < k:
            per[r["category_id"]].append(r)
    return sorted((r for rs in per.values() for r in rs), key=lambda r: -r["score"])


def _on_crowd(det: np.ndarray, crowd: np.ndarray) -> bool:
    """Whether a ``[x, y, w, h]`` box lies on a crowd box: intersection over its own area >= FG (COCO's rule)."""
    if not len(crowd):
        return False
    iw = np.clip(np.minimum(det[0] + det[2], crowd[:, 0] + crowd[:, 2]) - np.maximum(det[0], crowd[:, 0]), 0, None)
    ih = np.clip(np.minimum(det[1] + det[3], crowd[:, 1] + crowd[:, 3]) - np.maximum(det[1], crowd[:, 1]), 0, None)
    return bool(((iw * ih) / max(det[2] * det[3], 1e-12) >= FG).any())


def analyze(gt: dict[str, Any], results: Sequence[dict[str, Any]],
            image_ids: Sequence[int] | None = None, max_dets: int = 100) -> dict[str, Any]:
    """Break the AP50 of COCO-format ``results`` against a COCO ground-truth dict into error types.

    Returns ``{"ap50", "dap": {type: dAP}, "special": {"fp", "fn"}, "counts": {type: n}}``, APs in [0, 1]."""
    keep = set(image_ids) if image_ids is not None else {im["id"] for im in gt["images"]}
    gts: dict[int, list[dict[str, Any]]] = defaultdict(list)
    crowds: dict[tuple[int, int], list[list[float]]] = defaultdict(list)  # (image, class) -> crowd boxes
    for a in gt["annotations"]:
        if a["image_id"] in keep:
            if a.get("iscrowd"):
                crowds[(a["image_id"], a["category_id"])].append(a["bbox"])
            else:
                gts[a["image_id"]].append(a)
    dts: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        if r["image_id"] in keep:
            dts[r["image_id"]].append(r)
    npos: dict[int, int] = defaultdict(int)
    for anns in gts.values():
        for a in anns:
            npos[a["category_id"]] += 1

    # one record per detection: (class, score, kind, target gt key); kind "tp" or an error type
    records: list[tuple[int, float, str, tuple[int, int] | None]] = []
    found: set[tuple[int, int]] = set()
    for img in keep:
        g, d = gts.get(img, []), _top(dts.get(img, []), max_dets)
        if not d:
            continue
        gb = np.array([a["bbox"] for a in g], dtype=float).reshape(-1, 4)
        gc = np.array([a["category_id"] for a in g])
        iou = _iou(np.array([r["bbox"] for r in d], dtype=float).reshape(-1, 4), gb)
        taken = np.zeros(len(g), bool)
        for i, r in enumerate(d):
            c = r["category_id"]
            same, other = gc == c, gc != c
            cand = np.where(same & ~taken & (iou[i] >= FG))[0]
            if len(cand):
                j = cand[np.argmax(iou[i, cand])]
                taken[j] = True
                found.add((img, j))
                records.append((c, r["score"], "tp", (img, j)))
                continue
            crowd = crowds.get((img, c))
            if crowd and _on_crowd(np.asarray(r["bbox"], dtype=float), np.asarray(crowd, dtype=float)):
                continue  # ignored, as COCO does
            js, vs = _best(iou[i], same)
            jo, vo = _best(iou[i], other)
            if vs >= FG:
                records.append((c, r["score"], "dupe", None))
            elif vo >= FG:
                records.append((c, r["score"], "cls", (img, jo)))
            elif vs >= BG:
                records.append((c, r["score"], "loc", (img, js)))
            elif vo >= BG:
                records.append((c, r["score"], "both", None))
            else:
                records.append((c, r["score"], "bkg", None))
    missed = [(img, j) for img, anns in gts.items() for j in range(len(anns)) if (img, j) not in found]
    gt_class = {(img, j): a["category_id"] for img, anns in gts.items() for j, a in enumerate(anns)}

    def fixed(types: set[str], fix_miss: bool, drop_fp: bool = False) -> float:
        claimed = set(found)
        out: list[tuple[int, float, bool]] = []
        for c, s, kind, target in sorted(records, key=lambda x: -x[1]):
            if kind == "tp":
                out.append((c, s, True))
            elif drop_fp:
                continue
            elif kind not in types:
                out.append((c, s, False))
            elif kind in ("cls", "loc") and target is not None and target not in claimed:
                claimed.add(target)
                out.append((gt_class[target], s, True))
            # other fixed errors are dropped
        n = dict(npos)
        if fix_miss:
            for key in missed:
                if key not in claimed:
                    n[gt_class[key]] -= 1
        return _mean_ap(out, n)

    base = fixed(set(), False)
    dap = {t: fixed({t}, False) - base for t in ERROR_TYPES if t != "miss"}
    dap["miss"] = fixed(set(), True) - base
    counts = {t: sum(1 for r in records if r[2] == t) for t in ERROR_TYPES if t != "miss"}
    counts["miss"] = len(missed)
    counts["tp"] = sum(1 for r in records if r[2] == "tp")
    special = {"fp": fixed(set(), False, drop_fp=True) - base,
               "fn": fixed(set(), True) - base}
    return {"ap50": base, "dap": dap, "special": special, "counts": counts}


def format_table(res: dict[str, Any]) -> str:
    """The breakdown as a small text table (dAP in AP points)."""
    head = "  ".join(f"{t:>6}" for t in ERROR_TYPES)
    vals = "  ".join(f"{res['dap'][t] * 100:6.2f}" for t in ERROR_TYPES)
    cnt = "  ".join(f"{res['counts'][t]:6d}" for t in ERROR_TYPES)
    return (f"AP50 {res['ap50'] * 100:.2f}   errors (dAP: AP50 gained by fixing only that type)\n"
            f"type   {head}\ndAP    {vals}\ncount  {cnt}\n"
            f"fixing every false positive: +{res['special']['fp'] * 100:.2f}, every miss: "
            f"+{res['special']['fn'] * 100:.2f}")

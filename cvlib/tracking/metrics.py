"""Tracking metrics: HOTA, CLEAR MOT and Identity, following TrackEval's definitions.

Definitions (Luiten et al., "HOTA", IJCV 2021; Bernardin & Stiefelhagen, "CLEAR MOT", 2008; Ristani
et al., "IDF1", 2016) as implemented by TrackEval (https://github.com/JonathonLuiten/TrackEval, MIT),
which this module is cross-checked against (``tests/test_tracking_metrics.py``, ``scripts/
check_trackeval.py``):

* similarity is box IoU;
* **CLEAR**: per frame, a Hungarian matching at IoU >= 0.5 that prefers the pair matched on the
  previous frame. MOTA = (TP - FP - IDSW) / #GT, MOTP = mean IoU of matches, IDSW = a GT matched to a
  different track than the last time it was matched, Frag = times a GT track resumes after being
  unmatched, MT / PT / ML = GT tracks matched > 80 % / otherwise / < 20 % of their frames;
* **Identity**: one global matching of GT IDs to predicted IDs (IoU >= 0.5) maximising matched
  detections; IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN);
* **HOTA**: for alpha = 0.05, 0.10, …, 0.95 a per-frame matching weighted by global alignment;
  DetA = TP / (TP + FN + FP), AssA = mean over TPs of the association IoU of their pair,
  HOTA = sqrt(DetA · AssA), each averaged over alpha. LocA is the mean IoU of matches.

Classes: ``evaluate`` reports each class separately (exactly the single-class evaluation) and
``all``, their detection-averaged combination (boxes of different classes never match).
Ground-truth rows flagged 0 are left out (TrackEval's MOTChallenge loader does the same; cvlib has
no distractor classes). Several sequences combine like TrackEval: counts add up and the
association scores are weighted by true positives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from cvlib.tracking.matching import iou_matrix
from cvlib.tracking.mot import FrameBoxes, SequenceTracks

ALPHAS = np.arange(0.05, 0.99, 0.05)
EPS = np.finfo(float).eps


@dataclass
class _Frames:
    """A sequence with contiguous ids: per frame gt ids, tracker ids and their similarity."""

    gt_ids: list[np.ndarray] = field(default_factory=list)
    tr_ids: list[np.ndarray] = field(default_factory=list)
    sim: list[np.ndarray] = field(default_factory=list)
    gt_raw: list[np.ndarray] = field(default_factory=list)  # original ids, for error reports
    tr_raw: list[np.ndarray] = field(default_factory=list)
    gt_boxes: list[np.ndarray] = field(default_factory=list)
    tr_boxes: list[np.ndarray] = field(default_factory=list)
    gt_cls: list[np.ndarray] = field(default_factory=list)
    tr_cls: list[np.ndarray] = field(default_factory=list)
    n_gt: int = 0
    n_tr: int = 0


def _similarity(g: FrameBoxes, t: FrameBoxes, class_aware: bool) -> np.ndarray:
    sim = iou_matrix(g.boxes, t.boxes)
    if class_aware and sim.size:
        sim = np.where(g.classes[:, None] == t.classes[None, :], sim, 0.0)
    return sim


def _prepare(gt: SequenceTracks, pred: SequenceTracks, cls: int | None) -> _Frames:
    frames = max(gt.frames, pred.frames)
    gmap: dict[int, int] = {}
    tmap: dict[int, int] = {}
    out = _Frames()
    for f in range(frames):
        g, t = gt.at(f), pred.at(f)
        if len(g):  # ground truth flagged 0 is left out (predictions on it stay, as in TrackEval)
            g = g.select(g.scores > 0)
        if cls is not None:
            g = g.select(g.classes == cls)
            t = t.select(t.classes == cls)
        gi = np.array([gmap.setdefault(int(i), len(gmap)) for i in g.ids], np.int64)
        ti = np.array([tmap.setdefault(int(i), len(tmap)) for i in t.ids], np.int64)
        if len(set(g.ids.tolist())) != len(g) or len(set(t.ids.tolist())) != len(t):
            raise ValueError(f"frame {f + 1}: the same id appears twice")
        out.gt_ids.append(gi)
        out.tr_ids.append(ti)
        out.sim.append(_similarity(g, t, True))
        out.gt_raw.append(g.ids)
        out.tr_raw.append(t.ids)
        out.gt_boxes.append(g.boxes)
        out.tr_boxes.append(t.boxes)
        out.gt_cls.append(g.classes)
        out.tr_cls.append(t.classes)
    out.n_gt, out.n_tr = len(gmap), len(tmap)
    return out


# ---------------------------------------------------------------------- CLEAR
def clear_matches(d: _Frames, threshold: float = 0.5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per frame, the CLEAR matching: (row indices into gt, column indices into tracker)."""
    prev_step = np.full(d.n_gt, np.nan)
    out = []
    for gi, ti, sim in zip(d.gt_ids, d.tr_ids, d.sim):
        if len(gi) == 0 or len(ti) == 0:  # TrackEval keeps the previous frame's matches across such frames
            out.append((np.zeros(0, np.int64), np.zeros(0, np.int64)))
            continue
        score = 1000.0 * (ti[None, :] == prev_step[gi][:, None]) + sim
        score[sim < threshold - EPS] = 0
        r, c = linear_sum_assignment(-score)
        ok = score[r, c] > 0 + EPS
        r, c = r[ok], c[ok]
        prev_step[:] = np.nan
        prev_step[gi[r]] = ti[c]
        out.append((r, c))
    return out


def clear(d: _Frames, threshold: float = 0.5) -> dict[str, float]:
    tp = fn = fp = idsw = 0
    motp_sum = 0.0
    prev_id = np.full(d.n_gt, np.nan)  # last tracker matched to each gt (ever)
    prev_step = np.full(d.n_gt, np.nan)
    gt_count = np.zeros(d.n_gt)
    matched_count = np.zeros(d.n_gt)
    frag_count = np.zeros(d.n_gt)
    for (r, c), gi, ti, sim in zip(clear_matches(d, threshold), d.gt_ids, d.tr_ids, d.sim):
        gt_count[gi] += 1
        if len(gi) == 0 or len(ti) == 0:
            fn += len(gi)
            fp += len(ti)
            continue
        mg, mt = gi[r], ti[c]
        last = prev_id[mg]
        idsw += int(np.sum(~np.isnan(last) & (mt != last)))
        tp += len(r)
        fn += len(gi) - len(r)
        fp += len(ti) - len(r)
        motp_sum += float(sim[r, c].sum()) if len(r) else 0.0
        matched_count[mg] += 1
        not_prev = np.isnan(prev_step)
        prev_id[mg] = mt
        prev_step[:] = np.nan
        prev_step[mg] = mt
        frag_count += not_prev & ~np.isnan(prev_step)
    ratio = matched_count[gt_count > 0] / gt_count[gt_count > 0]
    return {"CLR_TP": tp, "CLR_FN": fn, "CLR_FP": fp, "IDSW": idsw, "MOTP_sum": motp_sum,
            "MT": int(np.sum(ratio > 0.8)), "ML": int(np.sum(ratio < 0.2)),
            "PT": int(np.sum((ratio >= 0.2) & (ratio <= 0.8))),
            "Frag": int(np.sum(frag_count[frag_count > 0] - 1)), "GT_IDs": int(np.sum(gt_count > 0))}


def _clear_final(r: dict[str, float]) -> dict[str, float]:
    n = r["CLR_TP"] + r["CLR_FN"]
    r["MOTA"] = (r["CLR_TP"] - r["CLR_FP"] - r["IDSW"]) / max(1.0, n)
    r["MOTP"] = r["MOTP_sum"] / max(1.0, r["CLR_TP"])
    r["CLR_Re"] = r["CLR_TP"] / max(1.0, n)
    r["CLR_Pr"] = r["CLR_TP"] / max(1.0, r["CLR_TP"] + r["CLR_FP"])
    return r


# ---------------------------------------------------------------------- Identity
def identity(d: _Frames, threshold: float = 0.5) -> dict[str, float]:
    ng, nt = d.n_gt, d.n_tr
    potential = np.zeros((ng, nt))
    gt_count = np.zeros(ng)
    tr_count = np.zeros(nt)
    for gi, ti, sim in zip(d.gt_ids, d.tr_ids, d.sim):
        if len(gi) and len(ti):
            r, c = np.nonzero(sim >= threshold - EPS)
            np.add.at(potential, (gi[r], ti[c]), 1)
        gt_count[gi] += 1
        tr_count[ti] += 1
    total_gt, total_tr = gt_count.sum(), tr_count.sum()
    if ng == 0 or nt == 0:
        return {"IDTP": 0, "IDFN": total_gt, "IDFP": total_tr}
    fp = np.zeros((ng + nt, nt + ng))
    fn = np.zeros((ng + nt, nt + ng))
    fp[ng:, :nt] = 1e10
    fn[:ng, nt:] = 1e10
    for g in range(ng):
        fn[g, :nt] = gt_count[g]
        fn[g, nt + g] = gt_count[g]
    for t in range(nt):
        fp[:ng, t] = tr_count[t]
        fp[ng + t, t] = tr_count[t]
    fn[:ng, :nt] -= potential
    fp[:ng, :nt] -= potential
    r, c = linear_sum_assignment(fn + fp)
    idfn = float(fn[r, c].sum())
    idfp = float(fp[r, c].sum())
    return {"IDTP": total_gt - idfn, "IDFN": idfn, "IDFP": idfp}


def _identity_final(r: dict[str, float]) -> dict[str, float]:
    r["IDR"] = r["IDTP"] / max(1.0, r["IDTP"] + r["IDFN"])
    r["IDP"] = r["IDTP"] / max(1.0, r["IDTP"] + r["IDFP"])
    r["IDF1"] = r["IDTP"] / max(1.0, r["IDTP"] + 0.5 * r["IDFP"] + 0.5 * r["IDFN"])
    return r


# ---------------------------------------------------------------------- HOTA
def hota(d: _Frames) -> dict[str, Any]:
    ng, nt, na = d.n_gt, d.n_tr, len(ALPHAS)
    tp, fn, fp = np.zeros(na), np.zeros(na), np.zeros(na)
    loca = np.zeros(na)
    potential = np.zeros((ng, nt))
    gt_count = np.zeros((ng, 1))
    tr_count = np.zeros((1, nt))
    for gi, ti, sim in zip(d.gt_ids, d.tr_ids, d.sim):
        if len(gi) and len(ti):
            denom = sim.sum(0)[None, :] + sim.sum(1)[:, None] - sim
            sim_iou = np.zeros_like(sim)
            ok = denom > EPS
            sim_iou[ok] = sim[ok] / denom[ok]
            potential[gi[:, None], ti[None, :]] += sim_iou
        gt_count[gi] += 1
        tr_count[0, ti] += 1
    align = potential / np.maximum(gt_count + tr_count - potential, EPS) if ng and nt else potential
    matches = np.zeros((na, ng, nt))
    for gi, ti, sim in zip(d.gt_ids, d.tr_ids, d.sim):
        if len(gi) == 0:
            fp += len(ti)
            continue
        if len(ti) == 0:
            fn += len(gi)
            continue
        score = align[gi[:, None], ti[None, :]] * sim
        r, c = linear_sum_assignment(-score)
        for a, alpha in enumerate(ALPHAS):
            ok = sim[r, c] >= alpha - EPS
            ar, ac = r[ok], c[ok]
            n = len(ar)
            tp[a] += n
            fn[a] += len(gi) - n
            fp[a] += len(ti) - n
            if n:
                loca[a] += sim[ar, ac].sum()
                matches[a, gi[ar], ti[ac]] += 1
    assa, assre, asspr = np.zeros(na), np.zeros(na), np.zeros(na)
    for a in range(na):
        m = matches[a]
        if m.size:
            assa[a] = np.sum(m * (m / np.maximum(1, gt_count + tr_count - m))) / max(1, tp[a])
            assre[a] = np.sum(m * (m / np.maximum(1, gt_count))) / max(1, tp[a])
            asspr[a] = np.sum(m * (m / np.maximum(1, tr_count))) / max(1, tp[a])
    return {"HOTA_TP": tp, "HOTA_FN": fn, "HOTA_FP": fp, "AssA": assa, "AssRe": assre, "AssPr": asspr,
            "LocA_sum": loca}


def _hota_final(r: dict[str, Any]) -> dict[str, Any]:
    tp, fn, fp = r["HOTA_TP"], r["HOTA_FN"], r["HOTA_FP"]
    r["DetRe"] = tp / np.maximum(1, tp + fn)
    r["DetPr"] = tp / np.maximum(1, tp + fp)
    r["DetA"] = tp / np.maximum(1, tp + fn + fp)
    r["HOTA"] = np.sqrt(r["DetA"] * r["AssA"])
    r["LocA"] = np.maximum(1e-10, r["LocA_sum"]) / np.maximum(1e-10, tp)
    return r


# ---------------------------------------------------------------------- public API
SUMMARY = ("HOTA", "DetA", "AssA", "LocA", "DetRe", "DetPr", "AssRe", "AssPr", "MOTA", "MOTP", "IDF1", "IDP", "IDR",
           "IDSW", "Frag", "CLR_TP", "CLR_FP", "CLR_FN", "MT", "PT", "ML", "GT_IDs", "IDTP", "IDFP", "IDFN")


def _raw(gt: SequenceTracks, pred: SequenceTracks, cls: int | None) -> dict[str, Any]:
    d = _prepare(gt, pred, cls)
    r: dict[str, Any] = {}
    r.update(clear(d))
    r.update(identity(d))
    r.update(hota(d))
    return r


def _combine(raws: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in raws[0]:
        if k in ("AssA", "AssRe", "AssPr"):
            continue
        out[k] = sum(r[k] for r in raws)
    tp = out["HOTA_TP"]
    for k in ("AssA", "AssRe", "AssPr"):
        out[k] = sum(r[k] * r["HOTA_TP"] for r in raws) / np.maximum(1e-10, tp)
    return out


def _final(r: dict[str, Any]) -> dict[str, float]:
    r = _hota_final(_identity_final(_clear_final(dict(r))))
    out: dict[str, float] = {}
    for k in SUMMARY:
        v = r[k]
        out[k] = float(np.mean(v)) if isinstance(v, np.ndarray) else float(v)
    out["HOTA(0)"] = float(r["HOTA"][0])
    out["LocA(0)"] = float(r["LocA"][0])
    out["HOTA_alpha"] = [round(float(x), 6) for x in r["HOTA"]]
    return out


def evaluate(gts: list[SequenceTracks] | SequenceTracks, preds: list[SequenceTracks] | SequenceTracks,
             class_names: list[str] | None = None) -> dict[str, Any]:
    """Metrics of one or several sequences: ``{"all": {...}, "per_class": {name: {...}},
    "per_sequence": [{...}]}``.

    Classes in the files are numbered from 1; ``class_names[i - 1]`` names class ``i``. ``all``
    combines every class and sequence like TrackEval's detection-averaged class combination (counts
    add up, association scores are weighted by true positives); since boxes of different classes
    never match, that is the same as evaluating all classes together with class-aware matching."""
    if isinstance(gts, SequenceTracks):
        gts, preds = [gts], [preds]  # type: ignore[list-item]
    if len(gts) != len(preds):
        raise ValueError("need one prediction per ground-truth sequence")
    classes = sorted({c for s in (*gts, *preds) for c in s.classes()})
    if not classes:
        classes = [1]
    raws = {c: [_raw(g, p, c) for g, p in zip(gts, preds)] for c in classes}

    def name(c: int) -> str:
        return class_names[c - 1] if class_names and 0 < c <= len(class_names) else str(c)

    return {"all": _final(_combine([r for rs in raws.values() for r in rs])),
            "per_class": {name(c): _final(_combine(rs)) for c, rs in raws.items()},
            "per_sequence": [_final(_combine([raws[c][i] for c in classes])) for i in range(len(gts))]}

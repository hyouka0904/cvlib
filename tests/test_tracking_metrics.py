"""Tracking metrics against TrackEval's numbers (fixture written by scripts/check_trackeval.py) and
small cases worked out by hand."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cvlib.tracking.metrics import evaluate
from cvlib.tracking.mot import FrameBoxes, SequenceTracks, parse_mot

FIXTURE = Path(__file__).parent / "data" / "trackeval"


def _load():
    ref = json.loads((FIXTURE / "trackeval.json").read_text())
    seqs = {}
    for name, frames in ref["frames"].items():
        seqs[name] = (parse_mot((FIXTURE / f"{name}.gt.txt").read_text(), frames),
                      parse_mot((FIXTURE / f"{name}.pred.txt").read_text(), frames))
    return seqs, ref["metrics"]


def _close(ours, theirs, label):
    for k, v in theirs.items():
        assert ours[k] == pytest.approx(v, rel=1e-4, abs=1e-6), f"{label} {k}"


def test_every_sequence_matches_trackeval():
    seqs, ref = _load()
    assert len(seqs) >= 6
    for name, (g, p) in seqs.items():
        _close(evaluate(g, p)["all"], ref[name], name)


def test_combining_sequences_matches_trackeval():
    seqs, ref = _load()
    out = evaluate([g for g, _ in seqs.values()], [p for _, p in seqs.values()])
    _close(out["all"], ref["COMBINED"], "COMBINED")
    assert len(out["per_sequence"]) == len(seqs)


def test_all_classes_is_trackevals_detection_averaged_combination():
    """Rebuild the multi-class cases from the single-class files: ``all`` over them must equal
    TrackEval's combination of every single-class sequence."""
    seqs, ref = _load()
    cases: dict[str, list[tuple[int, SequenceTracks, SequenceTracks]]] = {}
    for name, (g, p) in seqs.items():
        case, c = name.rsplit("-c", 1)
        cases.setdefault(case, []).append((int(c), g, p))
    merged_g, merged_p = [], []
    for parts in cases.values():
        frames = parts[0][1].frames
        mg, mp = SequenceTracks(frames), SequenceTracks(frames)
        for c, g, p in parts:
            for src, dst in ((g, mg), (p, mp)):
                for f, fb in src.data.items():
                    fb = FrameBoxes(fb.ids + 1000 * c, fb.boxes, np.full(len(fb), c), fb.scores, fb.visibility)
                    old = dst.data.get(f)
                    dst.data[f] = fb if old is None else FrameBoxes(
                        np.concatenate([old.ids, fb.ids]), np.vstack([old.boxes, fb.boxes]),
                        np.concatenate([old.classes, fb.classes]), np.concatenate([old.scores, fb.scores]),
                        np.concatenate([old.visibility, fb.visibility]))
        merged_g.append(mg)
        merged_p.append(mp)
    out = evaluate(merged_g, merged_p, ["square", "circle", "triangle"])
    _close(out["all"], ref["COMBINED"], "all classes")
    assert set(out["per_class"]) == {"square", "circle", "triangle"}


def seq(rows, frames):
    """rows: (frame0, id, x, y, cls)"""
    s = SequenceTracks(frames)
    for f, i, x, y, c in rows:
        old = s.data.get(f)
        fb = FrameBoxes(np.array([i]), np.array([[x, y, x + 10, y + 10]], float), np.array([c]), np.ones(1))
        s.data[f] = fb if old is None else FrameBoxes(np.concatenate([old.ids, fb.ids]),
                                                     np.vstack([old.boxes, fb.boxes]),
                                                     np.concatenate([old.classes, fb.classes]),
                                                     np.concatenate([old.scores, fb.scores]))
    return s


def test_perfect_and_empty_predictions():
    gt = seq([(f, 1, f, 0, 1) for f in range(10)], 10)
    m = evaluate(gt, gt)["all"]
    assert m["HOTA"] == pytest.approx(1) and m["MOTA"] == 1 and m["IDF1"] == 1 and m["IDSW"] == 0
    m = evaluate(gt, SequenceTracks(10))["all"]
    assert m["MOTA"] == 0 and m["HOTA"] == 0 and m["CLR_FN"] == 10 and m["IDF1"] == 0


def test_one_identity_switch():
    gt = seq([(f, 1, f, 0, 1) for f in range(10)], 10)
    pred = seq([(f, 1 if f < 5 else 2, f, 0, 1) for f in range(10)], 10)
    m = evaluate(gt, pred)["all"]
    assert m["IDSW"] == 1 and m["MOTA"] == pytest.approx(0.9)
    assert m["IDTP"] == 5 and m["IDF1"] == pytest.approx(0.5)
    assert m["DetA"] == pytest.approx(1) and m["AssA"] == pytest.approx(0.5)
    assert m["HOTA"] == pytest.approx(np.sqrt(0.5))


def test_fragmentation_and_mostly_tracked():
    gt = seq([(f, 1, f, 0, 1) for f in range(10)] + [(f, 2, 50, 50, 1) for f in range(10)], 10)
    pred = seq([(f, 1, f, 0, 1) for f in range(10) if not 4 <= f < 6] + [(f, 2, 50, 50, 1) for f in range(10)], 10)
    m = evaluate(gt, pred)["all"]
    assert m["Frag"] == 1 and m["IDSW"] == 0 and m["CLR_FN"] == 2 and m["MT"] == 1 and m["PT"] == 1
    # like TrackEval, a frame without any prediction does not break a match (no fragmentation)
    gt1 = seq([(f, 1, f, 0, 1) for f in range(10)], 10)
    m = evaluate(gt1, seq([(f, 1, f, 0, 1) for f in range(10) if not 4 <= f < 6], 10))["all"]
    assert m["Frag"] == 0 and m["CLR_FN"] == 2


def test_wrong_class_is_a_miss_and_a_false_positive():
    gt = seq([(0, 1, 0, 0, 1)], 1)
    pred = seq([(0, 1, 0, 0, 2)], 1)
    m = evaluate(gt, pred, ["a", "b"])
    assert m["all"]["CLR_FP"] == 1 and m["all"]["CLR_FN"] == 1
    assert m["per_class"]["b"]["CLR_FP"] == 1


def test_ignored_ground_truth_and_duplicate_ids():
    gt = parse_mot("1,1,0,0,10,10,0,1,1\n1,2,50,50,10,10,1,1,1\n")
    pred = parse_mot("1,7,50,50,10,10,1,1,-1\n")
    m = evaluate(gt, pred)["all"]
    assert m["CLR_FN"] == 0 and m["MOTA"] == 1
    with pytest.raises(ValueError, match="same id"):
        evaluate(gt, parse_mot("1,7,50,50,10,10,1\n1,7,0,0,10,10,1\n"))


def test_sequence_length_with_spaces(tmp_path):
    from cvlib.tracking.mot import read_mot

    (tmp_path / "gt").mkdir()
    (tmp_path / "gt" / "gt.txt").write_text("1,1,0,0,5,5,1,1,1\n")
    (tmp_path / "seqinfo.ini").write_text("[Sequence]\nseqLength = 40\n")
    assert read_mot(tmp_path / "gt" / "gt.txt").frames == 40

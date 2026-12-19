"""Cross-check cvlib's tracking metrics against TrackEval.

TrackEval (https://github.com/JonathonLuiten/TrackEval, MIT) is run as a separate program with its own
Python (it needs numpy < 1.24), on MOTChallenge files written from fixed cases: synthetic sequences
tracked by SORT and ByteTrack from simulated detections, and edited ground truth (ID swaps, dropped
and shifted boxes, extra tracks, ignored rows). Each class becomes one single-class sequence, which
is how TrackEval's MOTChallenge evaluation works.

    python scripts/check_trackeval.py --trackeval ~/src/TrackEval --python ~/te_venv/bin/python
    python scripts/check_trackeval.py ... --write-fixture tests/data/trackeval
    python scripts/check_trackeval.py ... --files synth-000=gt/gt.txt,runs/x/outputs/mot/synth-000.txt

``--files`` checks your own results (``name=ground_truth,predictions``, MOTChallenge text) in place of the
fixed cases.

``--write-fixture`` stores the files and TrackEval's numbers, so ``tests/test_tracking_metrics.py``
checks cvlib against them without TrackEval installed.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from cvlib.tracking import build_tracker
from cvlib.tracking.metrics import evaluate
from cvlib.tracking.mot import FrameBoxes, SequenceTracks, format_mot, from_outputs, from_synthetic, parse_mot, read_mot
from cvlib.tracking.synthetic import SyntheticSequence, simulate_detections

KEYS = ("HOTA", "DetA", "AssA", "LocA", "DetRe", "DetPr", "AssRe", "AssPr", "HOTA(0)", "MOTA", "MOTP", "IDF1", "IDP",
        "IDR", "IDSW", "Frag", "CLR_TP", "CLR_FP", "CLR_FN", "MT", "PT", "ML", "IDTP", "IDFP", "IDFN")


def _tracked(seq: SyntheticSequence, tracker: str, **sim) -> SequenceTracks:
    t = build_tracker(tracker)
    t.reset(seq.fps)
    outs = [t.update(d, f) for f, d in enumerate(simulate_detections(seq, **sim))]
    return from_outputs(outs, len(seq))


def _edited(gt: SequenceTracks, seed: int) -> tuple[SequenceTracks, SequenceTracks]:
    """(ground truth with some rows flagged 0, a prediction made by editing the ground truth)."""
    rng = np.random.default_rng(seed)
    ids = gt.ids()
    a, b = ids[0], ids[1]
    g2, p = SequenceTracks(gt.frames), SequenceTracks(gt.frames)
    for f, fb in gt.data.items():
        flags = np.where(rng.random(len(fb)) < 0.05, 0.0, 1.0)
        g2.data[f] = FrameBoxes(fb.ids.copy(), fb.boxes.copy(), fb.classes.copy(), flags, fb.visibility)
        keep = rng.random(len(fb)) > 0.15
        pid = fb.ids.copy()
        if f > gt.frames // 2:  # an identity swap half way
            pid = np.where(fb.ids == a, b, np.where(fb.ids == b, a, pid))
        pid = pid + 100 * (f > gt.frames * 3 // 4) * (fb.ids % 3 == 0)  # a fragmented id
        boxes = fb.boxes + rng.normal(0, 2.5, fb.boxes.shape)
        boxes[::4] += 6  # some poorly localised boxes
        pb = boxes[keep]
        if f % 7 == 0:  # an extra false track
            pb = np.vstack([pb, [[5, 5, 25, 25]]])
            pid = np.concatenate([pid[keep], [999]])
            cls = np.concatenate([fb.classes[keep], [1]])
        else:
            pid, cls = pid[keep], fb.classes[keep]
        p.data[f] = FrameBoxes(pid, pb, cls, np.ones(len(pid)))
    return g2, p


def cases() -> list[tuple[str, SequenceTracks, SequenceTracks]]:
    out = []
    s = SyntheticSequence(3, frames=120)
    out.append(("bytetrack", from_synthetic(s), _tracked(s, "bytetrack", seed=3)))
    s = SyntheticSequence(4, frames=120)
    out.append(("sort-noisy", from_synthetic(s), _tracked(s, "sort", seed=4, wrong_class=0.1, false_pos=1.0)))
    s = SyntheticSequence(5, frames=120)
    g, p = _edited(from_synthetic(s), 5)
    out.append(("edited", g, p))
    return out


def single_class(cases_: list[tuple[str, SequenceTracks, SequenceTracks]]) -> dict[str, tuple[SequenceTracks, ...]]:
    """One sequence per (case, class), with the class set to 1 (TrackEval's pedestrian)."""
    out = {}
    for name, g, p in cases_:
        for c in sorted(set(g.classes()) | set(p.classes())):
            gs, ps = SequenceTracks(g.frames), SequenceTracks(p.frames)
            for src, dst in ((g, gs), (p, ps)):
                for f, fb in src.data.items():
                    sel = fb.select(fb.classes == c)
                    if len(sel):
                        sel.classes = np.ones(len(sel), np.int64)
                        dst.data[f] = sel
            if gs.data:
                out[f"{name}-c{c}"] = (gs, ps)
    return out


def write_mot_layout(seqs: dict[str, tuple[SequenceTracks, ...]], root: Path) -> None:
    gt_root = root / "gt" / "MOT17-train"
    tr_root = root / "trackers" / "MOT17-train" / "cvlib" / "data"
    tr_root.mkdir(parents=True, exist_ok=True)
    (root / "gt" / "seqmaps").mkdir(parents=True, exist_ok=True)  # TrackEval's default seqmap folder
    for name, (g, p) in seqs.items():
        (gt_root / name / "gt").mkdir(parents=True, exist_ok=True)
        (gt_root / name / "gt" / "gt.txt").write_text(format_mot(g, gt=True), encoding="utf-8")
        (gt_root / name / "seqinfo.ini").write_text(
            f"[Sequence]\nname={name}\nimDir=img1\nframeRate=25\nseqLength={g.frames}\nimWidth=320\n"
            "imHeight=240\nimExt=.jpg\n", encoding="utf-8")
        (tr_root / f"{name}.txt").write_text(format_mot(p), encoding="utf-8")
    (root / "gt" / "seqmaps" / "MOT17-train.txt").write_text("name\n" + "\n".join(seqs) + "\n", encoding="utf-8")


def run_trackeval(trackeval: Path, python: str, root: Path) -> dict[str, dict[str, float]]:
    cmd = [python, "-I", str(trackeval / "scripts" / "run_mot_challenge.py"),
           "--GT_FOLDER", str(root / "gt"), "--TRACKERS_FOLDER", str(root / "trackers"),
           "--TRACKERS_TO_EVAL", "cvlib", "--BENCHMARK", "MOT17", "--SPLIT_TO_EVAL", "train",
           "--METRICS", "HOTA", "CLEAR", "Identity",
           "--USE_PARALLEL", "False", "--PRINT_RESULTS", "False", "--PLOT_CURVES", "False"]
    subprocess.run(cmd, check=True, cwd=root, stdout=subprocess.DEVNULL)
    rows = {}
    with open(root / "trackers" / "MOT17-train" / "cvlib" / "pedestrian_detailed.csv", newline="") as f:
        for r in csv.DictReader(f):
            rows[r["seq"]] = {k: float(v) for k, v in r.items() if k != "seq"}
    return rows


def te_value(row: dict[str, float], key: str) -> float:
    """A value of TrackEval's detailed CSV: HOTA-family fields averaged over alpha are ``<name>___AUC``."""
    return row.get(f"{key}___AUC", row.get(key))  # type: ignore[return-value]


def compare(ours: dict[str, float], theirs: dict[str, float], label: str, tol: float = 1e-4) -> list[str]:
    bad = []
    for k in KEYS:
        a, b = ours[k], te_value(theirs, k)
        if abs(a - b) > tol * max(1.0, abs(b)):
            bad.append(f"{label} {k}: cvlib {a:.6f} vs TrackEval {b:.6f}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--trackeval", type=Path, required=True, help="a TrackEval checkout")
    ap.add_argument("--python", default=sys.executable, help="the Python that runs TrackEval")
    ap.add_argument("--write-fixture", type=Path)
    ap.add_argument("--files", nargs="+", metavar="NAME=GT,PRED", help="check these results in place of the cases")
    a = ap.parse_args()
    if a.files:
        given = []
        for item in a.files:
            name, _, pair = item.partition("=")
            gt_path, _, pred_path = pair.partition(",")
            if not (name and gt_path and pred_path):
                ap.error(f"--files expects NAME=GT,PRED, got '{item}'")
            g = read_mot(gt_path)
            given.append((name, g, parse_mot(Path(pred_path).read_text(encoding="utf-8"), g.frames)))
        source = given
    else:
        source = cases()
    # through text, so cvlib reads exactly the rounded numbers TrackEval reads
    seqs = {n: (parse_mot(format_mot(g, gt=True), g.frames), parse_mot(format_mot(p), g.frames))
            for n, (g, p) in single_class(source).items()}
    root = Path(tempfile.mkdtemp(prefix="cvlib-trackeval-"))
    try:
        write_mot_layout(seqs, root)
        te = run_trackeval(a.trackeval, a.python, root)
        bad = []
        for name, (g, p) in seqs.items():
            bad += compare(evaluate(g, p)["all"], te[name], name)
        combined = evaluate([s[0] for s in seqs.values()], [s[1] for s in seqs.values()])["all"]
        bad += compare(combined, te["COMBINED"], "COMBINED")
        print(f"{len(seqs)} sequences + combined, {len(KEYS)} metrics each")
        if a.write_fixture:
            out = a.write_fixture
            out.mkdir(parents=True, exist_ok=True)
            for name, (g, p) in seqs.items():
                (out / f"{name}.gt.txt").write_text(format_mot(g, gt=True), encoding="utf-8")
                (out / f"{name}.pred.txt").write_text(format_mot(p), encoding="utf-8")
            ref = {name: {k: te_value(te[name], k) for k in KEYS} for name in [*seqs, "COMBINED"]}
            (out / "trackeval.json").write_text(json.dumps({"frames": {n: s[0].frames for n, s in seqs.items()},
                                                            "metrics": ref}, indent=1), encoding="utf-8")
            # the stored files must give the same numbers as the in-memory sequences
            for name in seqs:
                g = parse_mot((out / f"{name}.gt.txt").read_text(), seqs[name][0].frames)
                p = parse_mot((out / f"{name}.pred.txt").read_text(), seqs[name][0].frames)
                bad += compare(evaluate(g, p)["all"], te[name], f"{name} (from files)")
        if bad:
            print("\n".join(bad))
            return 1
        print("cvlib matches TrackEval")
        return 0
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())

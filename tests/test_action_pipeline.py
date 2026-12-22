"""Action recognition on finished pose tracks: the merge rule, the recognize-actions pipeline, its files, and the
checks that a model and the tracks fit together."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
from conftest import ACTION_SMOKE, write_pose_run

from cvlib.pipeline.action_nodes import merge_windows, read_actions
from cvlib.pipeline.runner import run_pipeline
from cvlib.pipeline.spec import PipelineSpec, validate
from cvlib.pipeline.templates import template
from cvlib.tracking.synthetic_action import ACTIONS, SyntheticActionSequence


def win(a, b, probs):
    return {"start_frame": a, "end_frame": b, "probs": None if probs is None else np.array(probs)}


def brief(segs):
    return [(s["start_frame"], s["end_frame"], s["action"] or s["reason"]) for s in segs]


def test_merge_rule_on_a_worked_example():
    """Frames 100-129: A, then overlapping A / B windows, a window with too little data, and a stretch without any."""
    ws = [win(100, 109, [0.9, 0.1]), win(105, 114, [0.7, 0.3]), win(110, 119, [0.1, 0.9]), win(118, 122, None)]
    segs = merge_windows(100, 129, ws, ["A", "B"], 0.6, 10.0)
    # 110-114: mean of (.7, .3) and (.1, .9) = (.4, .6): B
    assert brief(segs) == [(100, 109, "A"), (110, 119, "B"), (120, 122, "not_enough_data"), (123, 129, "no_data")]
    assert segs[0]["score"] == pytest.approx((5 * 0.9 + 5 * 0.8) / 10)
    assert (segs[0]["start_time"], segs[0]["end_time"]) == (10.0, 11.0)  # the last frame lasts until 11.0 s
    # every frame is in exactly one segment
    assert sum(s["end_frame"] - s["start_frame"] + 1 for s in segs) == 30
    high = merge_windows(100, 129, ws, ["A", "B"], 0.7, 10.0)
    assert brief(high)[:3] == [(100, 109, "A"), (110, 114, "low_score"), (115, 119, "B")]
    assert high[1]["candidate"] == "B" and high[1]["candidate_score"] == pytest.approx(0.6)
    short = merge_windows(100, 129, ws, ["A", "B"], 0.7, 10.0, min_duration=0.6)
    assert brief(short)[2] == (115, 119, "too_short") and short[2]["candidate"] == "B"


@pytest.fixture
def pose_run(tmp_path):
    """Two videos the model never saw, at 15 and 30 fps, one with a one-second gap."""
    seqs = [SyntheticActionSequence(301), SyntheticActionSequence(302), SyntheticActionSequence(303)]
    return seqs, write_pose_run(tmp_path / "poses", seqs, tmp_path)


def spec_for(poses, weights, **kw) -> PipelineSpec:
    return template("recognize-actions", pose_path=str(poses), action_recipe=str(ACTION_SMOKE),
                    action_weights=str(weights), action_device="cpu", **kw)


def test_segments_hold_a_read_frame():
    """With a frame step, windows end between two read frames: a segment of the frames in between could not be shown."""
    ws = [{"start_frame": 0, "end_frame": 16, "probs": np.array([0.8, 0.2])},
          {"start_frame": 13, "end_frame": 30, "probs": np.array([0.1, 0.9])}]
    segs = merge_windows(0, 30, ws, ["A", "B"], 0.6, 30.0, step=3)
    # read frames 15 (both windows: 0.45 / 0.55) and 18 (the second only)
    assert [(x["start_frame"], x["end_frame"], x["action"]) for x in segs] == [
        (0, 14, "A"), (15, 17, None), (18, 30, "B")]
    ws[0]["end_frame"], ws[1]["start_frame"] = 17, 16  # both windows on 16 and 17 only, which nobody read
    segs = merge_windows(0, 30, ws, ["A", "B"], 0.6, 30.0, step=3)
    assert [(x["start_frame"], x["end_frame"], x["action"]) for x in segs] == [(0, 17, "A"), (18, 30, "B")]


def test_recognises_each_track_on_its_own(action_trained, pose_run, tmp_path):
    work, _ = action_trained
    seqs, poses = pose_run
    res = run_pipeline(spec_for(poses, work / "best.pt"), tmp_path / "run", device="cpu", log=lambda *_: None,
                       progress=tmp_path / "p.jsonl")
    out = tmp_path / "run" / "outputs"
    rows = read_actions(out / "actions.jsonl")
    assert res["tracks"] == 9 == len(rows) and res["frames"] == sum(s.n for s in seqs)
    assert json.loads((tmp_path / "p.jsonl").read_text().splitlines()[-1])["tracks"] == 9
    hit = total = 0
    differing = 0
    for q in seqs:
        mine = {r["track_id"]: r for r in rows if r["sequence"] == q.name}
        assert set(mine) == {o.gid for o in q.objects} and all(r["fps"] == q.fps for r in mine.values())
        per_frame = {}
        for t, r in mine.items():
            frames = [f for s in r["segments"] for f in range(s["start_frame"], s["end_frame"] + 1)]
            assert frames == list(range(r["first_frame"], r["last_frame"] + 1))  # a partition of the track
            per_frame[t] = {f: s["action"] for s in r["segments"] for f in range(s["start_frame"], s["end_frame"] + 1)}
        for g in q.segments():
            gap = [o.hidden for o in q.objects if o.gid == g["track_id"]][0]
            for f in range(g["start_frame"], g["end_frame"] + 1):
                if not any(a <= f < b for a, b in gap):
                    total += 1
                    hit += per_frame[g["track_id"]][f] == g["action"]
        mid = q.objects[0].phases[0].f0 + int(q.fps)
        differing += len({per_frame[t][mid] for t in per_frame} - {None}) > 1
    assert hit / total > 0.75  # frame by frame, transitions included
    assert differing == 3  # different tracks show different actions on the same frame
    # a gap of one second is unknown (no_data) and cuts the segment
    q = seqs[2]
    r = next(r for r in rows if r["sequence"] == q.name and r["track_id"] == 2)
    gaps = [s for s in r["segments"] if s["reason"] == "no_data"]
    assert [(s["start_frame"], s["end_frame"] + 1) for s in gaps] == [q.long_gap]
    # CSV, JSON Lines and meta file agree
    table = list(csv.DictReader((out / "actions.csv").open()))
    flat = [(r["sequence"], r["track_id"], s["start_frame"], s["end_frame"], s["action"] or "unknown")
            for r in rows for s in r["segments"]]
    assert [(t["sequence"], int(t["track_id"]), int(t["start_frame"]), int(t["end_frame"]), t["action"])
            for t in table] == flat
    meta = json.loads((out / "actions.meta.json").read_text())
    assert meta["classes"] == ACTIONS and meta["sequence"]["window"] == 12 and meta["rules"]["threshold"] == 0.6
    from cvlib.engine.predictor import file_sha256

    assert meta["source"]["sha256"] == file_sha256(poses) and meta["model"]["weights"]


def test_little_data_and_low_scores_are_unknown(action_trained, pose_run, tmp_path):
    work, _ = action_trained
    seqs, _ = pose_run
    q = seqs[0]
    for o in q.objects:
        o.last = o.first + 3  # a track of four frames: 0.27 s of 1.2 s
    q._gt = [q._frame_gt(f) for f in range(q.n)]
    poses = write_pose_run(tmp_path / "short", [q], tmp_path)
    run_pipeline(spec_for(poses, work / "best.pt"), tmp_path / "a", device="cpu", log=lambda *_: None)
    rows = read_actions(tmp_path / "a" / "outputs" / "actions.jsonl")
    assert len(rows) == 3 and {s["reason"] for r in rows for s in r["segments"]} == {"not_enough_data"}
    poses = write_pose_run(tmp_path / "full", [seqs[1]], tmp_path)
    run_pipeline(spec_for(poses, work / "best.pt", threshold=1.0), tmp_path / "b", device="cpu", log=lambda *_: None)
    segs = [s for r in read_actions(tmp_path / "b" / "outputs" / "actions.jsonl") for s in r["segments"]]
    low = [s for s in segs if s["reason"] == "low_score"]
    assert low and all(s["action"] is None and s["candidate"] in ACTIONS for s in low)


def test_validation_names_what_does_not_fit(action_trained, cls_trained, pose_run, tmp_path):
    work, _ = action_trained
    _, poses = pose_run

    def errors(spec):
        return [str(i) for i in validate(spec) if i.level == "error"]

    assert errors(spec_for(poses, work / "best.pt")) == []
    # the tracks of another skeleton
    meta_file = poses.with_suffix(".meta.json")
    meta = json.loads(meta_file.read_text())
    good = meta_file.read_text()
    meta["skeleton"]["keypoints"] = ["top", "right", "left", "bottom", "centre"]
    meta_file.write_text(json.dumps(meta))
    assert any("left is #1 vs #2" in e and "the action model" in e for e in errors(spec_for(poses, work / "best.pt")))
    meta["skeleton"]["keypoints"] = ["top", "left", "right", "bottom", "tail"]
    meta_file.write_text(json.dumps(meta))
    assert any("the pose tracks lacks centre" in e for e in errors(spec_for(poses, work / "best.pt")))
    meta_file.write_text(good)
    # settings that differ from the checkpoint, a model of another task, a missing file
    s = spec_for(poses, work / "best.pt").to_dict()
    s["nodes"]["action"]["params"]["overrides"] = ["sequence.fps=20"]
    assert any("sequence.fps is 10 in the checkpoint but 20" in e for e in errors(PipelineSpec.from_dict(s)))
    s = spec_for(poses, work / "best.pt").to_dict()
    s["nodes"]["action"]["params"].update(recipe="resnet18_cls_synthetic_smoke",
                                          weights=str(cls_trained[0] / "best.pt"))
    assert any("use the Classification Model node" in e for e in errors(PipelineSpec.from_dict(s)))
    assert any("does not exist" in e for e in errors(spec_for(tmp_path / "no.jsonl", work / "best.pt")))
    s = spec_for(poses, work / "best.pt", pose_sequence="nope")
    assert any("no sequence 'nope'" in e for e in errors(s))
    # an action model does not take frames
    s = template("detect-classify").to_dict()
    s["nodes"]["action"] = {"type": "action_model", "inputs": {"poses": "crop.crops"}}
    assert any("takes PoseTrack" in e for e in errors(PipelineSpec.from_dict(s)))


def test_a_wide_stride_is_checked_and_touching_windows_join(action_trained, pose_run, tmp_path):
    work, _ = action_trained
    _, poses = pose_run
    s = spec_for(poses, work / "best.pt").to_dict()
    s["nodes"]["action"]["params"]["stride"] = 50
    spec = PipelineSpec.from_dict(s)
    assert any("stride 50 is larger than the model's window" in str(i) for i in validate(spec) if i.level == "error")
    s["nodes"]["action"]["params"]["stride"] = 12  # the model's window
    run_pipeline(PipelineSpec.from_dict(s), tmp_path / "run", device="cpu", log=lambda *_: None)
    segs = [g for r in read_actions(tmp_path / "run" / "outputs" / "actions.jsonl") for g in r["segments"]]
    # only the one-second gap is without data, not the single frames between two windows
    assert all(g["end_time"] - g["start_time"] > 0.4 for g in segs if g["reason"] == "no_data")

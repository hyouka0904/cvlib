"""The end-to-end action score, by hand: matching by box, the four outcomes, their denominators."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from cvlib.pipeline.action_eval import OUTCOMES, box_at, check_truth, evaluate_action_runs, format_scores

ROOT = Path(__file__).resolve().parents[1]


def _run(tmp_path, tracks, segments, name="clip", frames=20, step=2):
    """``tracks``: ``{track_id: (first, last, x)}``; ``segments``: ``{track_id: [(a, b, action, reason)]}``."""
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in range(0, frames, step):
        rows.append({"sequence": name, "frame": f, "keypoints": [
            {"track_id": t, "track_box": [x, 0, x + 10, 20], "keypoints": [{"score": 0.9}, {"score": 0.1}]}
            for t, (a, b, x) in tracks.items() if a <= f <= b]})
    (d / "poses.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (d / "actions.jsonl").write_text("\n".join(json.dumps(
        {"sequence": name, "track_id": t, "segments": [
            {"start_frame": a, "end_frame": b, "action": c, "reason": r} for a, b, c, r in segs]})
        for t, segs in segments.items()))
    return d / "poses.jsonl", d / "actions.jsonl"


def _truth(name="clip"):
    return {"classes": ["walk", "stand"], "videos": [{"sequence": name, "persons": [
        {"id": "A", "boxes": [[0, 0, 0, 10, 20], [19, 0, 0, 10, 20]], "segments": [
            {"start_frame": 0, "end_frame": 9, "action": "walk"},
            {"start_frame": 10, "end_frame": 13, "excluded": "transition"},
            {"start_frame": 14, "end_frame": 19, "action": "stand"}]},
        {"id": "B", "boxes": [[0, 100, 0, 110, 20], [19, 100, 0, 110, 20]], "segments": [
            {"start_frame": 0, "end_frame": 19, "action": "stand"}]}]}]}


def test_outcomes_and_denominators(tmp_path):
    # A: track 1 until frame 5, then track 2 (an ID switch); B: a track only from frame 12 on
    run = _run(tmp_path, {1: (0, 5, 0), 2: (6, 19, 0), 3: (12, 19, 100)},
               {1: [(0, 5, "walk", None)], 2: [(6, 13, "stand", None), (14, 19, None, "low_score")],
                3: [(12, 19, "stand", None)]})
    r = evaluate_action_runs([run], _truth())
    # processed frames 0, 2, .., 18. A walk: 0 2 4 right, 6 8 wrong; A stand: 14 16 18 unknown; B: 6 missed, 4 right
    assert r["frames"] == {"total": 18, "correct": 7, "wrong": 2, "unknown": 3, "no_track": 6}
    assert r["columns"] == ["walk", "stand", "unknown", "no_track"]
    assert r["confusion"] == [[3, 2, 0, 0], [0, 4, 3, 6]]
    assert r["known_coverage"] == pytest.approx(9 / 18) and r["accuracy"] == pytest.approx(7 / 18)
    assert r["accuracy_when_known"] == pytest.approx(7 / 9)
    walk, stand = r["per_class"]["walk"], r["per_class"]["stand"]
    assert walk["f1"] == pytest.approx(2 * 3 / (5 + 3)) and stand["f1"] == pytest.approx(2 * 4 / (13 + 6))
    assert r["macro_f1"] == pytest.approx((walk["f1"] + stand["f1"]) / 2)
    assert r["segments"] == {"total": 3, "correct": 1, "wrong": 0, "unknown": 1, "no_track": 1}
    assert r["excluded"] == {"transition": 1}
    first = r["details"][0]
    assert first["track_ids"] == [1, 2] and first["valid_points"] == 0.5
    assert r["details"][1]["reasons"] == {"low_score": 3}
    assert "labelled person-frames: 18" in format_scores(r)


def test_an_undetected_person_lowers_the_score(tmp_path):
    seg = {1: [(0, 13, "walk", None), (14, 19, "stand", None)], 3: [(0, 19, "stand", None)]}
    both = evaluate_action_runs([_run(tmp_path / "x", {1: (0, 19, 0), 3: (0, 19, 100)}, seg)], _truth())
    one = evaluate_action_runs([_run(tmp_path / "y", {1: (0, 19, 0)}, seg)], _truth())
    assert both["macro_f1"] == 1.0 and one["frames"]["no_track"] == 10
    assert one["macro_f1"] < 0.8 and one["accuracy_when_known"] == 1.0
    assert set(OUTCOMES) < set(one["frames"])


def test_one_track_is_not_used_for_two_people(tmp_path):
    truth = _truth()
    truth["videos"][0]["persons"][1]["boxes"] = [[0, 3, 0, 13, 20], [19, 3, 0, 13, 20]]
    r = evaluate_action_runs([_run(tmp_path, {1: (0, 19, 0)}, {1: [(0, 19, "stand", None)]})], truth)
    assert r["frames"]["no_track"] == 10  # person B, whose box is a little further from the track


def test_runs_must_belong_to_the_truth(tmp_path):
    poses, actions = _run(tmp_path, {1: (0, 19, 0)}, {1: [(0, 19, "walk", None)]})
    with pytest.raises(ValueError, match="no run holds the video"):
        evaluate_action_runs([(poses, actions)], _truth("other"))
    with pytest.raises(ValueError, match="two runs hold"):
        evaluate_action_runs([(poses, actions)] * 2, _truth())
    meta = actions.with_suffix(".meta.json")
    meta.write_text(json.dumps({"source": {"sha256": hashlib.sha256(poses.read_bytes()).hexdigest()}}))
    evaluate_action_runs([(poses, actions)], _truth())
    meta.write_text(json.dumps({"source": {"sha256": "0" * 64}}))
    with pytest.raises(ValueError, match="another pose file"):
        evaluate_action_runs([(poses, actions)], _truth())


def test_truth_is_checked():
    assert box_at([[0, 0, 0, 10, 10], [10, 10, 0, 20, 10]], 5).tolist() == [5, 0, 15, 10]
    assert box_at([[2, 0, 0, 1, 1]], 1) is None
    for change, msg in ((lambda p: p["segments"][0].update(end_frame=10), "overlaps"),
                        (lambda p: p["segments"][0].update(action="run"), "not one of the classes"),
                        (lambda p: p["segments"][2].update(end_frame=25), "outside the boxes"),
                        (lambda p: p["segments"][1].update(action="walk"), "either an action or a reason")):
        t = copy.deepcopy(_truth())
        change(t["videos"][0]["persons"][0])
        with pytest.raises(ValueError, match=msg):
            check_truth(t)


def test_real_footage_files_agree():
    """The manifest and the truth of docs/en/guides/real-action-check.md: test groups appear in no other split."""
    import yaml

    vids = yaml.safe_load((ROOT / "benchmarks/real_action/videos.yaml").read_text(encoding="utf-8"))["videos"]
    groups = {s: {v["group"] for v in vids if v["split"] == s} for s in ("dev", "test")}
    assert groups["dev"] and groups["test"] and not groups["dev"] & groups["test"]
    assert all(len(v["sha256"]) == 64 for v in vids)
    truth = json.loads((ROOT / "benchmarks/real_action/test_truth.json").read_text(encoding="utf-8"))
    check_truth(truth)
    assert {v["sequence"] for v in truth["videos"]} == {v["name"] for v in vids if v["split"] == "test"}


def test_a_video_the_recognition_left_out_is_refused(tmp_path):
    """Recognition can run on one video of a pose job; the others would count as unknown."""
    poses, actions = _run(tmp_path, {1: (0, 19, 0)}, {1: [(0, 19, "walk", None)]})
    meta = {"source": {"sha256": hashlib.sha256(poses.read_bytes()).hexdigest()}, "sequences": [{"name": "other"}]}
    actions.with_suffix(".meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="does not cover the video clip"):
        evaluate_action_runs([(poses, actions)], _truth())
    meta["sequences"].append({"name": "clip"})
    actions.with_suffix(".meta.json").write_text(json.dumps(meta))
    assert evaluate_action_runs([(poses, actions)], _truth())["frames"]["no_track"] == 10

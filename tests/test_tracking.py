"""Trackers (SORT, ByteTrack), the tracker interface, synthetic MOT videos and MOTChallenge files."""

from __future__ import annotations

import numpy as np
import pytest

from cvlib.core.registry import TRACKERS
from cvlib.tracking import DEFAULT_TRACKER, FrameDetections, TrackState, build_tracker, tracker_schema
from cvlib.tracking.metrics import evaluate
from cvlib.tracking.mot import format_mot, from_outputs, from_synthetic, parse_mot, read_mot
from cvlib.tracking.synthetic import CLASSES, SyntheticSequence, simulate_detections

TRACKERS_ = ["sort", "bytetrack"]


def det(*rows):
    """rows of (x1, y1, x2, y2, score, label)"""
    a = np.array(rows, float).reshape(-1, 6)
    return FrameDetections(a[:, :4], a[:, 4], a[:, 5].astype(int))


def moving(f, x0=10.0, y=50.0, v=4.0, s=30.0, score=0.9, label=0):
    x = x0 + v * f
    return (x, y, x + s, y + s, score, label)


def run(tracker, frames):
    """frames: list of (frame index, FrameDetections)"""
    return [tracker.update(d, f) for f, d in frames]


def ids_of(out):
    return [int(i) for i in out.active().ids]


def test_registry_and_default():
    assert DEFAULT_TRACKER == "bytetrack"
    assert {"sort", "bytetrack"} <= set(TRACKERS.names())
    assert TRACKERS.entry("bytetrack").meta.get("default")
    for name in TRACKERS_:
        schema = tracker_schema(name)
        assert schema["properties"] and "class_aware" in schema["properties"]
    with pytest.raises(ValueError):
        build_tracker("bytetrack", {"no_such_param": 1})
    with pytest.raises(ValueError):
        build_tracker("bytetrack", {"track_thresh": 0.3, "track_low_thresh": 0.5})


@pytest.mark.parametrize("name", TRACKERS_)
def test_single_object_keeps_its_id_and_reset_isolates_videos(name):
    t = build_tracker(name)
    outs = run(t, [(f, det(moving(f))) for f in range(20)])
    assert all(ids_of(o) == [1] for o in outs[3:])
    assert outs[-1].det_index.tolist() == [0]
    t.reset(25.0)
    outs = run(t, [(f, det(moving(f, x0=200, v=-3))) for f in range(10)])
    assert ids_of(outs[-1]) == [1], "a new video starts again at id 1 with nothing carried over"
    with pytest.raises(ValueError):
        t.update(FrameDetections.empty(), 5)  # frames must increase within a video


@pytest.mark.parametrize("name", TRACKERS_)
def test_empty_frames_lose_then_remove_tracks_and_ids_are_not_reused(name):
    t = build_tracker(name, {"max_age": 5} if name == "sort" else {"track_buffer": 5})
    run(t, [(f, det(moving(f))) for f in range(10)])
    out = t.update(FrameDetections.empty(), 10)
    assert [s for s in out.states] == [TrackState.LOST] and len(out.active()) == 0
    for f in range(11, 30):
        out = t.update(FrameDetections.empty(), f)
    assert len(out) == 0 and not t.tracks
    outs = run(t, [(f, det(moving(f, x0=200))) for f in range(30, 40)])
    assert ids_of(outs[-1]) == [2]


@pytest.mark.parametrize("name", TRACKERS_)
def test_skipped_frames_advance_the_motion_model(name):
    """After a 10-frame gap the object is 40 px further; only a filter that predicts over the whole
    gap (not one step) still overlaps it."""
    t = build_tracker(name, {"max_age": 15} if name == "sort" else {})
    run(t, [(f, det(moving(f))) for f in range(10)])
    assert ids_of(t.update(det(moving(20)), 20)) == [1]
    outs = run(t, [(f, det(moving(f))) for f in range(22, 40, 2)])  # then every other frame
    assert all(ids_of(o) == [1] for o in outs)


def test_frame_rate_scales_the_lost_buffer():
    t = build_tracker("bytetrack", {"track_buffer": 10})
    t.reset(60.0)  # 10 frames at 30 fps = 20 frames at 60 fps
    run(t, [(f, det(moving(f, v=0))) for f in range(5)])
    for f in range(5, 25):
        out = t.update(FrameDetections.empty(), f)
    assert [s.value for s in out.states] == ["lost"]
    out = t.update(FrameDetections.empty(), 26)
    assert len(out) == 0


@pytest.mark.parametrize("name", TRACKERS_)
def test_different_classes_never_match(name):
    t = build_tracker(name, {"min_hits": 1} if name == "sort" else {})
    run(t, [(f, det(moving(f, v=0, label=0))) for f in range(5)])
    out = t.update(det(moving(5, v=0, label=1)), 5)
    tracked = out.active()
    assert tracked.labels.tolist() in ([1], []) and 1 not in tracked.ids.tolist()
    t2 = build_tracker(name, {"min_hits": 1, "class_aware": False} if name == "sort" else {"class_aware": False})
    run(t2, [(f, det(moving(f, v=0, label=0))) for f in range(5)])
    assert ids_of(t2.update(det(moving(5, v=0, label=1)), 5)) == [1]


def test_bytetrack_keeps_occluded_objects_through_low_scores_and_sort_does_not():
    frames = [(f, det(moving(f, score=0.3 if 10 <= f < 20 else 0.9))) for f in range(30)]
    bt = run(build_tracker("bytetrack"), frames)
    assert all(ids_of(o) == [1] for o in bt[1:])
    assert bt[15].det_index.tolist() == [0]  # the low-score box was used and is linked
    so = run(build_tracker("sort"), frames)
    assert ids_of(so[25]) == [2], "SORT drops detections under det_thresh, so the object comes back as id 2"


def test_bytetrack_low_scores_never_start_tracks():
    out = run(build_tracker("bytetrack"), [(f, det(moving(f, score=0.3))) for f in range(10)])
    assert all(len(o) == 0 for o in out)


@pytest.mark.parametrize("name", TRACKERS_)
def test_crossing_objects_keep_their_ids(name):
    frames = [(f, det(moving(f, x0=0, y=50, v=5), moving(f, x0=200, y=55, v=-5))) for f in range(40)]
    outs = run(build_tracker(name), frames)
    first = {int(i): b[0] for i, b in zip(outs[5].ids, outs[5].boxes)}
    last = {int(i): b[0] for i, b in zip(outs[-1].ids, outs[-1].boxes)}
    assert set(first) == set(last) == {1, 2}
    left_mover = min(first, key=first.get)
    assert last[left_mover] > last[3 - left_mover], "ids follow their objects through the crossing"


def test_bytetrack_recovers_an_object_after_a_short_disappearance():
    frames = [(f, det(moving(f)) if not 10 <= f < 18 else FrameDetections.empty()) for f in range(30)]
    outs = run(build_tracker("bytetrack"), frames)
    assert ids_of(outs[25]) == [1]


def test_ids_are_contiguous_despite_one_frame_false_positives():
    frames = []
    for f in range(20):
        rows = [moving(f)]
        if f % 4 == 2:
            rows.append((250, 200, 270, 220, 0.9, 0))  # a one-off detection: tentative, then dropped
        frames.append((f, det(*rows)))
    outs = run(build_tracker("bytetrack"), frames)
    assert sorted({i for o in outs for i in ids_of(o)}) == [1]


# ---------------------------------------------------------------------- synthetic sequences
def test_synthetic_sequence_is_deterministic_and_has_the_scenario():
    a, b = SyntheticSequence(7, frames=150), SyntheticSequence(7, frames=150)
    assert a.gt_lines() == b.gt_lines()
    assert np.array_equal(a.frame(40), b.frame(40))
    assert SyntheticSequence(8, frames=150).gt_lines() != a.gt_lines()
    assert a.empty_frames and all(not a.gt(f) for f in a.empty_frames)
    classes = {g.cls for f in range(len(a)) for g in a.gt(f)}
    assert classes == {0, 1, 2}
    per_frame_same_class = max(sum(1 for g in a.gt(f) if g.cls == 0) for f in range(len(a)))
    assert per_frame_same_class >= 2
    present = {}
    for f in range(len(a)):
        for g in a.gt(f):
            present.setdefault(g.gid, []).append(f)
    gaps = [gid for gid, fs in present.items() if fs[-1] - fs[0] + 1 > len(fs)]
    assert len(gaps) >= 2, "occlusion and the object that leaves and comes back leave gaps"
    assert any(g.visibility < 0.5 for f in range(len(a)) for g in a.gt(f))
    starts = sorted(fs[0] for fs in present.values())
    assert starts[-1] > len(a) // 2, "new objects enter in the second half"


def test_synthetic_write_and_mot_round_trip(tmp_path):
    import cv2

    seq = SyntheticSequence(1, frames=60)
    video = seq.write(tmp_path)
    cap = cv2.VideoCapture(str(video))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 60
    cap.release()
    gt = read_mot(tmp_path / seq.name / "gt" / "gt.txt")
    assert gt.frames == 60  # from seqinfo.ini, trailing empty frames included
    assert (tmp_path / "labels.txt").read_text().split() == CLASSES
    ref = from_synthetic(seq)
    m = evaluate(gt, ref)["all"]
    assert m["HOTA"] == pytest.approx(1.0) and m["MOTA"] == 1.0 and m["IDF1"] == 1.0
    again = parse_mot(format_mot(gt, gt=True), 60)
    assert format_mot(again, gt=True) == format_mot(gt, gt=True)


def test_mot_parser_accepts_short_rows_and_rejects_bad_ones():
    s = parse_mot("1,1,10,10,5,5\n2,1,11,10,5,5,0.5\n3,2,0,0,1,1,1,3,0.25,-1\n")
    assert s.frames == 3 and s.at(0).classes.tolist() == [1] and s.at(2).classes.tolist() == [3]
    assert s.at(1).scores.tolist() == [0.5] and s.at(0).boxes.tolist() == [[10, 10, 15, 15]]
    with pytest.raises(ValueError):
        parse_mot("0,1,1,1,1,1\n")
    with pytest.raises(ValueError):
        parse_mot("1,1,1,1\n")


def test_known_detections_separate_tracking_errors_from_detection_errors():
    """With perfect detections every remaining error is the tracker's own."""
    seq = SyntheticSequence(2, frames=150)
    perfect = simulate_detections(seq, miss=0, false_pos=0, jitter=0, occluded_vis=0)
    gt = from_synthetic(seq)
    for name in TRACKERS_:
        t = build_tracker(name)
        t.reset(seq.fps)
        m = evaluate(gt, from_outputs([t.update(d, f) for f, d in enumerate(perfect)], len(seq)))["all"]
        # every miss / false box comes from the tracker; ByteTrack's filter adapts the aspect ratio slowly
        # (as in the paper's code), so boxes of objects entering through the border lag behind
        assert m["CLR_FP"] <= (0.01 if name == "sort" else 0.1) * m["CLR_TP"], name
        assert m["IDSW"] <= 3 and m["MOTA"] > 0.8 and m["DetA"] > 0.7, (name, m["MOTA"], m["DetA"])


def test_bytetrack_beats_sort_on_simulated_detections():
    for seed in (0, 1):
        seq = SyntheticSequence(seed)
        dets = simulate_detections(seq, seed=seed)
        gt = from_synthetic(seq)
        res = {}
        for name in TRACKERS_:
            t = build_tracker(name)
            t.reset(seq.fps)
            res[name] = evaluate(gt, from_outputs([t.update(d, f) for f, d in enumerate(dets)], len(seq)))["all"]
        assert res["bytetrack"]["IDF1"] > res["sort"]["IDF1"]
        assert res["bytetrack"]["HOTA"] > res["sort"]["HOTA"]

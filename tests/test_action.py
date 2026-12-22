"""Skeleton action recognition: preprocessing, windows, dataset, model, training and the class / skeleton / settings
checks. Sequences are written by hand or come from the synthetic action set."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from conftest import ACTION_SMOKE as SMOKE
from conftest import action_sets

from cvlib.data.action import (
    ActionDataset,
    ActionTransform,
    SequenceConfig,
    SequenceConfigError,
    check_sequence,
    track_runs,
    track_windows,
    window_starts,
)
from cvlib.data.keypoints import Skeleton
from cvlib.tracking.synthetic_action import ACTIONS, SyntheticActionSequence, write_action_dataset


def track(frames, points, scores=None, boxes=True):
    """A series of one track: ``points[n]`` is ``[K, 2]`` or None (lost)."""
    kps, box = [], []
    for n, p in enumerate(points):
        if p is None:
            kps.append(None)
            box.append(None)
            continue
        p = np.asarray(p, float)
        s = np.full(len(p), 0.9) if scores is None else np.asarray(scores[n], float)
        kps.append([[float(x), float(y), float(c)] for (x, y), c in zip(p, s)])
        lo, hi = p.min(0), p.max(0)
        box.append([*lo.tolist(), *(hi - lo).tolist()] if boxes else None)
    return {"track_id": 1, "frames": list(frames), "keypoints": kps, "box": box,
            "state": ["lost" if p is None else "tracked" for p in points]}


def moving(n, speed=1.0, start=100.0):
    """Two points 10 px apart moving right by ``speed`` px per frame."""
    return [[[start + speed * f, 50.0], [start + 10 + speed * f, 60.0]] for f in range(n)]


CFG = SequenceConfig(fps=10, window=4, stride=2, max_gap=0.3, min_valid=0.5)


def test_window_starts_cover_the_tail():
    assert window_starts(4, 4, 2) == [0]
    assert window_starts(3, 4, 2) == [0]  # one padded window
    assert window_starts(8, 4, 2) == [0, 2, 4]
    assert window_starts(9, 4, 2) == [0, 2, 4, 5]  # the last one is moved back to end at the last sample
    assert window_starts(9, 4, 4) == [0, 4, 5]


@pytest.mark.parametrize("fps", [10.0, 15.0, 30.0, 25.0])
def test_resampling_gives_the_same_motion_at_every_frame_rate(fps):
    """An object moving 60 px per second looks the same whatever the video's frame rate."""
    n = int(3 * fps)
    s = track(range(n), moving(n, 60.0 / fps))
    runs = track_runs(s, 2, fps, CFG)
    assert len(runs) == 1 and runs[0].valid.all()
    assert np.allclose(np.diff(runs[0].xy[:, 0, 0]), 6.0, atol=1e-6)  # 60 px/s at 10 samples/s
    assert np.allclose(runs[0].pos / fps, np.arange(len(runs[0].pos)) / 10)
    w = track_windows(s, 2, fps, CFG)
    assert w[0].start_frame == 0 and w[-1].end_frame == n - 1  # the tail is covered
    ref = track_windows(track(range(30), moving(30, 6.0)), 2, 10.0, CFG)
    assert np.allclose(w[0].x, ref[0].x, atol=1e-5)


def test_pipeline_stride_is_not_a_gap():
    """A run that read every third frame of a 30 fps video has neighbours three frames apart."""
    s = track(range(0, 60, 3), moving(60, 2.0)[::3])
    runs = track_runs(s, 2, 30.0, SequenceConfig(fps=15, window=4, stride=2, max_gap=0.0), step=3)
    assert len(runs) == 1 and runs[0].valid.all()
    assert np.allclose(runs[0].xy[:, 0, 0], 100 + 2.0 * runs[0].pos)


def test_missing_points_are_masked_not_zero():
    pts = moving(10, 0.0)
    scores = [[0.9, 0.9]] * 10
    scores[2] = [0.9, 0.05]  # low confidence
    pts[5] = None  # lost for one frame: shorter than max_gap
    w = track_windows(track(range(10), pts, scores), 2, 10.0, CFG)
    assert len({x.run for x in w}) == 1
    first = w[0]  # frames 0-3
    assert first.x[2].tolist() == [[1, 1], [1, 1], [1, 0], [1, 1]]
    assert first.x[0, 2, 1] == 0 and first.x[1, 2, 1] == 0 and first.x[0, 1, 1] != 0
    assert first.valid_ratio == 7 / 8
    second = w[1]  # frames 2-5: the lost frame stays inside as a masked sample
    assert (second.start_frame, second.end_frame) == (2, 5) and second.x[2, 3].tolist() == [0, 0]
    # a real point at the window's centre is (0, 0) with mask 1
    centred = track_windows(track(range(4), [[[95.0, 50], [105, 50], [100, 50]]] * 4), 3, 10.0, CFG)[0]
    assert np.allclose(centred.x[:, 0, 2], [0, 0, 1])


def test_long_gaps_cut_the_track_and_windows_never_cross():
    for lost, runs in ((3, 1), (4, 2)):  # 0.3 s is allowed, 0.4 s is not
        pts = moving(20, 1.0)
        pts[8:8 + lost] = [None] * lost
        w = track_windows(track(range(20), pts), 2, 10.0, CFG)
        assert len({x.run for x in w}) == runs, lost
        if runs == 2:
            assert all(x.end_frame <= 7 or x.start_frame >= 12 for x in w)
    # frames the tracker did not report at all count the same
    keep = [f for f in range(20) if not 8 <= f < 12]
    pts = moving(20, 1.0)
    assert len(track_runs(track(keep, [pts[f] for f in keep]), 2, 10.0, CFG)) == 2


def test_short_clips_are_padded_and_flagged():
    w = track_windows(track(range(3), moving(3)), 2, 10.0, CFG)
    assert len(w) == 1 and w[0].valid_ratio == 0.75 and w[0].x[2, 3].tolist() == [0, 0]
    assert (w[0].start_frame, w[0].end_frame) == (0, 2)
    one = track_windows(track(range(1), moving(1)), 2, 10.0, CFG)
    assert one[0].valid_ratio == 0.25  # below min_valid: unknown, not a prediction
    assert track_windows(track(range(5), [None] * 5), 2, 10.0, CFG) == []


def test_segment_range_is_inclusive():
    s = track(range(30), moving(30))
    w = track_windows(s, 2, 10.0, CFG, first=10, last=15)
    assert w[0].start_frame == 10 and w[-1].end_frame == 15
    assert len(track_runs(s, 2, 10.0, CFG, first=10, last=15)[0].pos) == 6
    assert len(track_runs(s, 2, 10.0, CFG, first=10, last=10)[0].pos) == 1


def test_normalisation_keeps_or_drops_movement():
    s = track(range(4), moving(4, 5.0))
    x = track_windows(s, 2, 10.0, CFG)[0].x
    assert np.allclose(np.diff(x[0, :, 0]), 0.5)  # 5 px in units of the 10 px box
    scaled = [[[3 * a + 40, 3 * b] for a, b in p] for p in moving(4, 5.0)]
    far = track_windows(track(range(4), scaled), 2, 10.0, CFG)[0].x
    assert np.allclose(x, far, atol=1e-6)  # position and size of the object do not matter
    still = track_windows(s, 2, 10.0, SequenceConfig(fps=10, window=4, stride=2, normalize="frame"))[0].x
    assert np.allclose(np.diff(still[0, :, 0]), 0, atol=1e-6)


def test_config_is_checked_and_compared():
    with pytest.raises(SequenceConfigError, match="window must be at least 2.*normalize must be one of"):
        SequenceConfig(window=1, normalize="image")
    with pytest.raises(SequenceConfigError, match="unknown setting windows"):
        SequenceConfig.from_dict({"windows": 3})
    for bad in ({"window": 3.5}, {"window": True}, {"fps": "10"}, {"normalize": 1}):
        with pytest.raises(SequenceConfigError, match="must be a|must be text"):
            SequenceConfig.from_dict(bad)
    assert SequenceConfig.from_dict({"fps": 15, "window": 8.0}).window == 8
    with pytest.raises(SequenceConfigError, match=r"sequence.fps is 10 in the checkpoint but 15 in the recipe"):
        check_sequence(SequenceConfig(), SequenceConfig(fps=15))
    check_sequence(SequenceConfig(), SequenceConfig(stride=2))  # how often, not what


def test_augmentation_keeps_time_and_masks():
    sk = Skeleton(["a", "l", "r"], flip_pairs=[[1, 2]])
    x = np.random.default_rng(0).normal(size=(3, 6, 3)).astype(np.float32)
    x[2] = 1
    x[:, 2, 1] = 0
    y = ActionTransform(sk, noise=0.1, drop=0.3)(x)
    assert (y[:2][:, y[2] == 0] == 0).all() and y[2, 2, 1] == 0
    flipped = ActionTransform(sk, scale=(1, 1), noise=0, drop=0, hflip=1.0)(x)
    assert np.allclose(flipped[0], -x[0][:, [0, 2, 1]]) and np.allclose(flipped[1], x[1][:, [0, 2, 1]])
    with pytest.raises(ValueError, match="unknown setting rotate"):
        ActionTransform.from_cfg(sk, {"pipeline": "action", "rotate": 3})


# ---------------------------------------------------------------------------- model


def test_model_uses_the_order_of_the_samples():
    from cvlib.api import detector_from_recipe
    from cvlib.core.config import load_recipe

    det = detector_from_recipe(load_recipe(SMOKE, ["num_keypoints=5", "num_classes=4"]), with_criterion=False).eval()
    x = torch.randn(2, 3, 12, 5)
    x[:, 2] = 1
    a, b = det.predict(x), det.predict(x.flip(2))
    assert not torch.allclose(a[0].probs, b[0].probs)
    with pytest.raises(ValueError, match="expects 5 keypoints, the input has 17"):
        det.model(torch.zeros(1, 3, 12, 17))


# ---------------------------------------------------------------------------- dataset and training


def test_synthetic_set_has_the_promised_cases(action_data):
    seqs = [SyntheticActionSequence(s) for s in range(100, 112)]
    assert {s.fps for s in seqs} == {10.0, 15.0, 30.0}
    for s in seqs:
        assert len(s.objects) == 3 and all(o.hidden for o in s.objects)
        at_once = {o.phases[0].action for o in s.objects}
        assert len(at_once) == 3  # different tracks, different actions on the same frame
    long = SyntheticActionSequence(102)
    assert (long.long_gap[1] - long.long_gap[0]) / long.fps == pytest.approx(1.0, abs=0.07)
    # start and end points swapped: the two directions visit the same places
    xs = {0: [], 1: []}
    for s in seqs:
        for o in s.objects:
            for p in o.phases:
                if p.action < 2:
                    xs[p.action].append((p.x0, p.x1))
    assert all(a < b for a, b in xs[0]) and all(a > b for a, b in xs[1])


def test_dataset_windows_stay_inside_their_segment(action_data):
    cfg = SequenceConfig(fps=10, window=12, stride=4, max_gap=0.4)
    ds = ActionDataset(action_data / "train.json", cfg)
    assert [c["name"] for c in ds.classes] == ACTIONS and sum(ds.counts()) == len(ds)
    assert sum(ds.segment_counts()) + sum(ds.skipped.values()) == 72
    for m in ds.metas:
        assert m["segment_start"] <= m["start_frame"] <= m["end_frame"] <= m["segment_end"]
    strict = ActionDataset(action_data / "train.json", SequenceConfig(fps=10, window=12, max_gap=0.4, min_valid=1.0))
    assert strict.skipped["too_little_data"] > 0 and strict.dropped_windows >= 0


def test_training_learns_directions_on_unseen_videos(action_trained, action_data):
    work, metrics = action_trained
    assert metrics["macro_f1"] > 0.9 and metrics["segment_top1"] > 0.9
    rep = json.loads((work / "classification.json").read_text())
    assert rep["task"] == "action" and rep["unit"] == "window" and rep["best_metric"] == "macro_f1"
    assert sum(rep["val_counts"]) == rep["num_samples"] and rep["num_segments"] == sum(rep["val_segments"])
    assert (rep["train_groups"], rep["val_groups"]) == (12, 6)
    p = rep["predictions"][0]
    assert {"file", "sequence", "track_id", "start_frame", "end_frame", "segment", "true", "pred"} <= set(p)
    # the same windows played backwards are the opposite action: the model reads the order, not the poses
    from cvlib.engine.predictor import ActionPredictor

    pred = ActionPredictor(SMOKE, str(work / "best.pt"), device="cpu")
    ds = ActionDataset(action_data / "val.json", pred.sequence)
    forward = pred.classify(ds.x).argmax(1)
    full = [i for i, x in enumerate(ds.x) if x[2].all(1).all()]
    backward = pred.classify([ds.x[i][:, ::-1].copy() for i in full]).argmax(1)
    opposite = {0: 1, 1: 0, 2: 3, 3: 2}
    assert np.mean(forward == np.array(ds.labels)) > 0.9
    assert np.mean(backward == np.array([opposite[ds.labels[i]] for i in full])) > 0.8


def test_checkpoint_refuses_other_settings_and_skeletons(action_trained, action_data, tmp_path):
    from cvlib.core.config import load_recipe
    from cvlib.engine.action import ActionTrainer
    from cvlib.engine.predictor import ActionPredictor

    work, _ = action_trained
    best = str(work / "best.pt")
    ckpt = torch.load(best, weights_only=True)
    assert ckpt["skeleton"]["keypoints"][0] == "top" and ckpt["sequence"]["window"] == 12
    assert [c["name"] for c in ckpt["classes"]] == ACTIONS
    with pytest.raises(ValueError, match="sequence.window is 12 in the checkpoint but 16 in the recipe"):
        ActionPredictor(SMOKE, best, ["sequence.window=16"], "cpu")
    assert ActionPredictor(SMOKE, best, ["sequence.stride=1"], "cpu").sequence.window == 12
    with pytest.raises(ValueError, match="not an action checkpoint"):
        torch.save({"model": {}}, tmp_path / "x.pt")
        ActionPredictor(SMOKE, str(tmp_path / "x.pt"), device="cpu")

    # the same training data with the keypoints in another order
    other = tmp_path / "other"
    other.mkdir()
    for f in ("train.json", "val.json"):
        d = json.loads((action_data / f).read_text())
        d["skeleton"]["keypoints"][:2] = ["left", "top"]
        d["sources"] = [{**s, "poses": str(action_data / s["poses"])} for s in d["sources"]]
        (other / f).write_text(json.dumps(d))
    t = ActionTrainer(load_recipe(SMOKE, [*action_sets(other), "schedule.epochs=1"]), tmp_path / "run", device="cpu")
    with pytest.raises(ValueError, match=r"another order \(top is #0 vs #1; left is #1 vs #0\)"):
        t.load_checkpoint(work / "last.pt")


def test_shared_videos_and_other_datasets_are_refused(action_data, tmp_path):
    from cvlib.core.config import load_recipe
    from cvlib.engine.action import ActionTrainer
    from cvlib.tasks import check_recipe

    same = [f"data.train.ann_file={action_data / 'val.json'}", f"data.val.ann_file={action_data / 'val.json'}"]
    errors, _ = check_recipe(load_recipe(SMOKE, same))
    assert any("share 6 source video(s)" in e for e in errors)
    with pytest.raises(ValueError, match="share 6 source video"):
        ActionTrainer(load_recipe(SMOKE, same), tmp_path / "r", device="cpu")
    errors, _ = check_recipe(load_recipe(SMOKE, action_sets(action_data)))
    assert errors == []
    errors, _ = check_recipe(load_recipe(SMOKE, [*action_sets(action_data), "sequence.window=1"]))
    assert any("window must be at least 2" in e for e in errors)
    with pytest.raises(ValueError, match="one split"):
        write_action_dataset(tmp_path, {"train": [1, 2], "val": [2]})


def test_eval_command_matches_training(action_trained, action_data, tmp_path, capsys):
    from cvlib.cli.main import main

    work, metrics = action_trained
    args = ["eval", str(SMOKE), "--weights", str(work / "last.pt"), "--device", "cpu", "--save",
            str(tmp_path / "rec.json"), "--set", *action_sets(action_data)]
    assert main(args) == 0
    rec = json.loads((tmp_path / "rec.json").read_text())
    assert rec["metrics"]["macro_f1"] == pytest.approx(metrics["macro_f1"], abs=1e-6)
    assert main(["predict", str(SMOKE), "x.png", "--weights", str(work / "best.pt")]) == 2
    assert "recognize-actions" in capsys.readouterr().err


@pytest.mark.parametrize("fps", [10.0, 29.97, 60.0])
def test_touching_windows_leave_no_frame_out(fps):
    """With stride = window the frames between two samples of neighbouring windows belong to the first."""
    s = track(range(200), moving(200))
    ws = track_windows(s, 2, fps, SequenceConfig(fps=10, window=4, stride=4))
    assert len(ws) > 2 and ws[0].start_frame == 0 and ws[-1].end_frame == 199
    assert all(b.start_frame <= a.end_frame + 1 for a, b in zip(ws, ws[1:]))
    with pytest.raises(SequenceConfigError, match=r"stride \(5\) must not be larger than window \(4\)"):
        SequenceConfig(window=4, stride=5)


def test_eval_without_validation_data_is_an_error_message(capsys):
    from cvlib.cli.main import main

    assert main(["eval", str(SMOKE), "--weights", "x.pt", "--set", "data.val=null"]) == 2
    assert "no data.val" in capsys.readouterr().err

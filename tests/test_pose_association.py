"""Skeleton-assisted association (``bytetrack_pose``) and keypoint smoothing."""

from __future__ import annotations

import json
import math

import numpy as np
from test_pose_tracking import KPT_SMOKE, _videos, stub_keypoints  # noqa: F401

from cvlib.core.registry import TRACKERS
from cvlib.pipeline.kpt_nodes import OneEuro, SmoothingParams
from cvlib.pipeline.pose import iter_frames, pose_outputs, read_pose_series
from cvlib.pipeline.spec import PipelineSpec, validate
from cvlib.pipeline.templates import template
from cvlib.tracking.base import FrameDetections


def _tracker(name: str, **params):
    cls = TRACKERS.get(name)
    t = cls(cls.Params(**params))
    t.reset(30.0)
    return t


def _dets(boxes, poses=None):
    n = len(boxes)
    return FrameDetections(np.array(boxes, float), np.full(n, 0.9), np.zeros(n, int),
                           keypoints=None if poses is None else np.array(poses, float), sigmas=[0.05] * 4)


def _pose(box, flip: bool, score: float = 0.9):
    """Four points of a box: on one diagonal, or on the other."""
    x1, y1, x2, y2 = box
    return [[x1 + (x2 - x1) * f, y1 + (y2 - y1) * (1 - f if flip else f), score] for f in (0.1, 0.35, 0.65, 0.9)]


def _crossing(name: str, score: float = 0.9, **params) -> list[int]:
    """Two objects stand almost on top of each other and change sides between two frames; their poses differ.
    Returns the IDs of object A (first frame, last frame)."""
    t = _tracker(name, **params)
    left, right = [100, 100, 150, 200], [106, 100, 156, 200]
    first = t.update(_dets([left, right], [_pose(left, False, score), _pose(right, True, score)]), 0)
    a = {int(d): int(i) for i, d in zip(first.ids, first.det_index)}[0]
    last = t.update(_dets([left, right], [_pose(left, True, score), _pose(right, False, score)]), 1)
    return [a, {int(d): int(i) for i, d in zip(last.ids, last.det_index)}[1]]


def test_the_pose_keeps_ids_where_boxes_cannot():
    a0, a1 = _crossing("bytetrack")
    assert a0 != a1  # boxes only: the IDs stay with the places
    a0, a1 = _crossing("bytetrack_pose")
    assert a0 == a1


def test_without_usable_points_it_is_bytetrack():
    for kw in ({"score": 0.1}, {"pose_weight": 0.0}, {"min_keypoints": 5}):
        a0, a1 = _crossing("bytetrack_pose", **kw)
        assert a0 != a1, kw
    rng = np.random.default_rng(0)
    plain, pose = _tracker("bytetrack"), _tracker("bytetrack_pose")
    for f in range(20):
        xy = np.array([[20 + 5 * f, 30], [200 - 5 * f, 60], [90, 100 + f]]) + rng.normal(0, 1, (3, 2))
        boxes = np.concatenate([xy, xy + [30, 60]], 1)
        nan = np.full((3, 4, 3), np.nan)
        a, b = plain.update(_dets(boxes), f), pose.update(_dets(boxes, nan if f % 2 else None), f)
        assert a.ids.tolist() == b.ids.tolist() and np.allclose(a.boxes, b.boxes)


def test_one_euro_removes_jitter_and_follows_motion():
    rng = np.random.default_rng(1)
    still, f = [], OneEuro(SmoothingParams())
    noise = rng.normal(0, 1, (300, 2))
    for i, n in enumerate(noise):
        still.append(f(i / 30, (50 + n[0], 50 + n[1]), 100.0))
    assert np.std(np.array(still)[30:]) < 0.5 * np.std(noise)
    f = OneEuro(SmoothingParams())
    out = [f(i / 30, (10.0 * i, 0.0), 100.0)[0] for i in range(60)]  # 300 px/s, object of 100 px
    assert abs(out[-1] - 590) < 20
    assert f(60 / 30 + 5, (0.0, 0.0), 100.0) == (0.0, 0.0)  # after a gap it starts again


def _spec(video, weights, seeds) -> dict:
    d = template("track-keypoints-pose", video=str(video), keypoint_recipe=str(KPT_SMOKE),
                 keypoint_weights=str(weights)).to_dict()
    d["nodes"]["detector"] = {"type": "test_pose_gt_detections", "params": {"seeds": seeds, "off_image": True},
                              "inputs": {"image": "video.frame"}}
    d["nodes"]["keypoints"]["params"]["device"] = "cpu"
    return d


def test_pipeline_keeps_original_points(kpt_trained, stub_keypoints, tmp_path):  # noqa: F811
    from cvlib.pipeline.runner import run_pipeline

    videos = _videos(tmp_path, [0])
    spec = PipelineSpec.from_dict(_spec(videos / "pose-000.mp4", kpt_trained[0] / "best.pt", {"pose-000": 0}))
    assert not [i for i in validate(spec) if i.level == "error"]
    res = run_pipeline(spec, tmp_path / "run", device="cpu", log=lambda *_: None)
    out = tmp_path / "run" / "outputs"
    seen = moved = lost = 0
    for rec in iter_frames(out / "poses.jsonl"):
        assert [o["track_id"] for o in rec["keypoints"]] == [t["id"] for t in rec["tracks"]]
        for o in rec["keypoints"]:
            if o["keypoints"] is None:
                assert o["skip_reason"] and "keypoints_raw" not in o
                lost += o["skip_reason"] == "no_detection"
                continue
            seen += 1
            x, y, w, h = o["box"]
            assert o["det_box"][:2] == [x, y]
            for j, (q, r) in enumerate(zip(o["keypoints"], o["keypoints_raw"])):  # raw: what the model gave this box
                assert math.isclose(r["x"], x + w * (j + 1) / 6, abs_tol=0.02) and q["score"] == r["score"]
                moved += abs(q["x"] - r["x"]) > 0.05
    assert seen > 100 and moved > 100 and lost > 0
    p = pose_outputs(json.loads((tmp_path / "run" / "result.json").read_text()), out)["json"]
    assert p["tracker"] == "tracker" and p["smoothed"] and p["min_score"] == 0.3
    a, b = (read_pose_series(out / "poses.jsonl", raw=r)["pose-000"][1]["keypoints"] for r in (False, True))
    assert a[0] == b[0] and a != b
    assert res["nodes"]["tracker"]["tracks"] >= 5


def test_checks_name_the_wrong_source(tmp_path):
    base = _spec(tmp_path / "v.mp4", tmp_path / "k.pt", {})

    def errors(change) -> dict[str, str]:
        d = json.loads(json.dumps(base))
        change(d["nodes"])
        return {i.node: i.message for i in validate(PipelineSpec.from_dict(d), deep=False) if i.level == "error"
                and i.node not in ("video", "keypoints")}

    assert not errors(lambda n: None)

    def smooth_detections(n):
        n["smoothing"]["inputs"]["keypoints"] = "keypoints.keypoints"
    assert "track IDs" in errors(smooth_detections)["smoothing"]

    def tracked_twice(n):
        n["t2"] = {"type": "bytetrack_pose", "inputs": {"keypoints": "tracker.keypoints"}}
    assert "already belong" in errors(tracked_twice)["t2"]

    def other_tracker(n):
        n["t2"] = {"type": "sort", "inputs": {"detections": "detector.detections"}}
        n["json"]["inputs"]["tracks"] = "t2.tracks"
    assert "same tracker" in errors(other_tracker)["json"]

    def box_tracker(n):  # changing the type alone leaves the input unconnected
        n["tracker"]["type"] = "sort"
    assert "tracker" in errors(box_tracker)

    def loop(n):
        n["smoothing"]["inputs"]["keypoints"] = "smoothing.keypoints"
    assert errors(loop)

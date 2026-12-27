"""Video pose tracking: track-keypoints pipeline with known boxes, IDs and keypoints.

Detections come from the synthetic video's ground truth (plus an off-image box); the keypoint model is a real
checkpoint whose ``predict`` is replaced by a known function of the box, so every coordinate can be checked
exactly. The tracker is the real ByteTrack / SORT."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import Field

from cvlib.core.schema import Args
from cvlib.pipeline.nodes import Node, Port, register
from cvlib.pipeline.pose import evaluate_pose, read_pose_series, series_array, series_csv
from cvlib.pipeline.spec import PipelineSpec, validate
from cvlib.pipeline.templates import template
from cvlib.pipeline.types import DetectionResult
from cvlib.tracking.base import FrameDetections
from cvlib.tracking.synthetic_pose import SyntheticPoseSequence

KPT_SMOKE = Path(__file__).resolve().parents[1] / "configs" / "recipes" / "resnet18_kpt_synthetic_smoke.yaml"
OFF_IMAGE = [400.0, 10.0, 430.0, 40.0]  # right of a 320-wide frame


class PoseGTParams(Args):
    seeds: dict[str, int] = Field(default_factory=dict)  # video stem -> seed of its synthetic sequence
    off_image: bool = False  # add a box past the right border on frames 10-29


@register
class PoseGTDetections(Node):
    """Test node: the ground-truth boxes of a synthetic pose video as detections (score 0.9), in reverse id order
    so detection order and track order differ."""

    type, category, label = "test_pose_gt_detections", "model", "GT detections"
    Params = PoseGTParams
    inputs = {"image": Port("Image")}
    outputs = {"detections": "Detections"}
    _seqs: dict[int, SyntheticPoseSequence] = {}

    def process(self, frame, inputs):
        seed = self.p.seeds[Path(frame.source).stem]
        seq = self._seqs.get(seed) or self._seqs.setdefault(seed, SyntheticPoseSequence(seed))
        rows = [list(g.box) for g in reversed(seq.gt(frame.index))]
        if self.p.off_image and 10 <= frame.index < 30:
            rows.append(OFF_IMAGE)
        b = np.array(rows, float).reshape(-1, 4)
        return {"detections": DetectionResult(FrameDetections(b, np.full(len(rows), 0.9), np.zeros(len(rows), int)),
                                              ["kite"])}


def fake_points(box: list[float]) -> np.ndarray:
    """The keypoints the stub model 'finds' in an [x, y, w, h] box: point j at (j + 1) / 6 of the box, score
    (j + 1) / 10 (so points 0-1 fall under a 0.3 threshold)."""
    x, y, w, h = box
    return np.array([[x + w * (j + 1) / 6, y + h * (j + 1) / 6, (j + 1) / 10] for j in range(5)])


@pytest.fixture
def stub_keypoints(monkeypatch):
    from cvlib.engine.predictor import KeypointPredictor

    calls: list[int] = []

    def predict(self, image, boxes, batch=32):
        calls.append((len(boxes), batch))
        return [fake_points(b) for b in boxes]

    monkeypatch.setattr(KeypointPredictor, "predict", predict)
    return calls


def _videos(tmp_path: Path, seeds: list[int]) -> Path:
    folder = tmp_path / "videos"
    folder.mkdir()
    for s in seeds:
        SyntheticPoseSequence(s, name=f"pose-{s:03d}").write(folder)
    return folder


def _spec(video: Path, kpt_weights: Path, seeds: dict[str, int], tracker: str = "bytetrack", **gt) -> dict:
    spec = template("track-keypoints", video=str(video), keypoint_recipe=str(KPT_SMOKE),
                    keypoint_weights=str(kpt_weights), tracker=tracker).to_dict()
    spec["nodes"]["detector"] = {"type": "test_pose_gt_detections", "params": {"seeds": seeds, **gt},
                                 "inputs": {"image": "video.frame"}}
    spec["nodes"]["keypoints"]["params"]["batch"] = 2  # three kites on a frame: two forward passes
    spec["nodes"]["keypoints"]["params"]["device"] = "cpu"
    return spec


def test_template_validates_and_fills_both_models(tmp_path):
    spec = template("track-keypoints", video=str(tmp_path / "v.mp4"), recipe="det.yaml", weights="det.pt",
                    keypoint_recipe="kpt.yaml", keypoint_weights="kpt.pt", tracker="sort")
    d = spec.to_dict()["nodes"]
    assert d["detector"]["params"]["recipe"] == "det.yaml" and d["keypoints"]["params"]["weights"] == "kpt.pt"
    assert d["tracker"]["type"] == "sort"
    assert d["crop"]["inputs"] == {"image": "video.frame", "tracks": "tracker.tracks"}
    assert d["keypoints"]["params"]["min_score"] == 0.3
    errors = [i for i in validate(spec, deep=False) if i.level == "error"]
    assert {i.node for i in errors} <= {"video", "detector", "keypoints"}  # only the files that do not exist


def test_validation_names_mismatched_sources(tmp_path):
    base = template("track-keypoints", video=str(tmp_path / "v.mp4")).to_dict()
    # keypoints of one tracker's tracks drawn with another tracker's tracks
    d = json.loads(json.dumps(base))
    d["nodes"]["tracker2"] = {"type": "sort", "inputs": {"detections": "detector.detections"}}
    d["nodes"]["viz"]["inputs"]["tracks"] = "tracker2.tracks"
    d["nodes"]["json"]["inputs"]["tracks"] = "tracker2.tracks"
    issues = [i for i in validate(PipelineSpec.from_dict(d), deep=False) if i.node in ("viz", "json")]
    assert len([i for i in issues if i.level == "error" and "same tracker" in i.message]) == 2
    # the crop node takes detections or tracks, not both
    d = json.loads(json.dumps(base))
    d["nodes"]["crop"]["inputs"]["detections"] = "detector.detections"
    assert any("only one of" in i.message for i in validate(PipelineSpec.from_dict(d), deep=False) if i.node == "crop")


def test_poses_per_frame_follow_tracks(kpt_trained, stub_keypoints, tmp_path):
    from cvlib.pipeline.runner import run_pipeline

    work, _ = kpt_trained
    seq = SyntheticPoseSequence(0)
    videos = _videos(tmp_path, [0])
    res = run_pipeline(PipelineSpec.from_dict(_spec(videos / "pose-000.mp4", work / "best.pt", {"pose-000": 0},
                                                    off_image=True)),
                       tmp_path / "run", device="cpu", log=lambda *_: None)
    out = tmp_path / "run" / "outputs"
    lines = [json.loads(x) for x in (out / "poses.jsonl").read_text().splitlines()]
    assert [r["frame"] for r in lines] == list(range(seq.n))  # one line per frame, also blank ones
    assert all(abs(r["time"] - r["frame"] / seq.fps) < 1e-3 for r in lines)
    # frame by frame: never more boxes than tracks on one frame, in batches of the node's size
    assert max(n for n, _ in stub_keypoints) <= 4 and {b for _, b in stub_keypoints} == {2}
    for f in range(4):  # blank frames at the start
        assert lines[f]["keypoints"] == [] and lines[f]["tracks"] == []
    gid_of: dict[int, set[int]] = {}
    n_with_kpts = 0
    for r in lines:
        gts = {tuple(g.box): g.gid for g in seq.gt(r["frame"])}
        track_rows = {t["id"]: t for t in r["tracks"]}
        assert [o["track_id"] for o in r["keypoints"]] == sorted(track_rows)  # every track listed once, in order
        for o in r["keypoints"]:
            t = track_rows[o["track_id"]]
            assert o["state"] == t["state"] and o["track_box"] == t["box"]
            if o["keypoints"] is None:
                assert o["box"] is None and o["score"] is None and o["skip_reason"] in ("no_detection", "outside")
                assert (o["skip_reason"] == "no_detection") == (o["state"] == "lost")
                assert (o["det_box"] is None) == (o["state"] == "lost")  # nothing cropped for a lost track
                continue
            # cropped at the detection the track matched, keypoints in original pixels from that box
            assert o["state"] == "tracked" and o["det_index"] >= 0
            x1, y1, x2, y2 = o["det_box"]
            assert o["box"] == [round(v, 2) for v in (x1, y1, x2 - x1, y2 - y1)]
            want = fake_points(o["box"])
            got = np.array([[q["x"], q["y"], q["score"]] for q in o["keypoints"]])
            assert np.allclose(got, want, atol=0.02) and [q["name"] for q in o["keypoints"]] == \
                ["top", "left", "right", "bottom", "centre"]
            gid = gts.get(tuple(round(v, 2) for v in o["det_box"]))
            assert gid is not None, f"frame {r['frame']}: keypoints cropped at a box that is no kite"
            gid_of.setdefault(gid, set()).add(o["track_id"])
            n_with_kpts += 1
    # the off-image box became a track without keypoints
    off = [o for r in lines[10:30] for o in r["keypoints"] if o.get("skip_reason") == "outside"]
    assert off and all(o["det_box"] == OFF_IMAGE and o["keypoints"] is None for o in off)
    # IDs: crossing kites keep theirs; 3 hidden frames keep the ID; the kite leaving through the border keeps its
    # ID; 16 missing frames (> the 10-frame buffer) give a new one. The kite entering through the top edge starts
    # as a thin strip: ByteTrack's Kalman filter (aspect ratio + height) overshoots its width as it grows and it
    # gets a second ID (a tracker limitation, recorded in docs/en/features/video-pose-tracking.md)
    assert all(len(gid_of[g]) == 1 for g in (1, 2, 3, 4)), {g: sorted(v) for g, v in gid_of.items()}
    assert len(gid_of[6]) == 2 and len(gid_of[5]) <= 2
    ids_used = set().union(*gid_of.values())
    assert all(not (a & b) for g1, a in gid_of.items() for g2, b in gid_of.items() if g1 != g2)  # no ID shared
    # the hidden frames of kite 3 are lost (null keypoints), not filled in
    t3 = next(iter(gid_of[3]))
    hidden = [o for r in lines[26:29] for o in r["keypoints"] if o["track_id"] == t3]
    assert len(hidden) == 3 and all(o["state"] == "lost" and o["keypoints"] is None for o in hidden)
    # the meta file: skeleton, conventions, where the models and parameters came from
    meta = json.loads((out / "poses.meta.json").read_text())
    assert meta["by_track"] and meta["skeleton"]["keypoints"][0] == "top" and "frame" in meta["conventions"]
    assert meta["nodes"]["keypoints"]["provenance"]["weights"]["sha256"]
    assert meta["nodes"]["tracker"]["provenance"]["tracker"] == "bytetrack" and "crop" in meta["nodes"]
    assert res["nodes"]["json"]["meta"] == "poses.meta.json"
    # time series per track, aligned with the frames; missing frames NaN
    series = read_pose_series(out / "poses.jsonl")["pose-000"]
    s3 = series[t3]
    assert s3["frames"] == sorted(s3["frames"]) and s3["keypoints"][s3["frames"].index(26)] is None
    frames, arr = series_array(s3, 5)
    assert frames[0] == s3["frames"][0] and np.isnan(arr[frames.tolist().index(27)]).all()
    assert np.isfinite(arr[frames.tolist().index(20)]).all()
    csv = series_csv(s3, meta["skeleton"]["keypoints"]).splitlines()
    assert csv[0].startswith("frame,time,state,x1") and len(csv) == len(s3["frames"]) + 1
    # evaluation against the ground truth: every instance matched, the stub's points are not the kites'
    ev = evaluate_pose(out / "poses.jsonl", seq.keypoints_json())
    # a new object gets an ID (and keypoints) once its track is confirmed: not on the frame it first appears
    assert ev["matched"] == n_with_kpts and 0.95 < ev["coverage"] < 1.0
    assert ev["id_switches"] == sum(len(v) - 1 for v in gid_of.values())
    assert ev["ids"]["6"] == sorted(gid_of[6]) and set().union(*map(set, ev["ids"].values())) == ids_used


def test_batched_keypoints_equal_one_by_one(kpt_trained):
    """Crops are estimated in bounded batches; the batch size must not change any result."""
    from cvlib.engine.predictor import KeypointPredictor

    work, _ = kpt_trained
    seq = SyntheticPoseSequence(0)
    img = seq.frame(20)
    boxes = [[g.box[0], g.box[1], g.box[2] - g.box[0], g.box[3] - g.box[1]] for g in seq.gt(20)]
    boxes += [[300.0, 20.0, 40.0, 50.0], [-15.0, 100.0, 30.0, 40.0]]  # over the right and left border
    pred = KeypointPredictor(KPT_SMOKE, str(work / "best.pt"), device="cpu")
    one = pred.predict(img, boxes, batch=1)
    two = pred.predict(img, boxes, batch=2)
    assert len(one) == len(boxes) and all(np.allclose(a, b, atol=1e-3) for a, b in zip(one, two))


def test_each_video_starts_its_own_tracks(kpt_trained, stub_keypoints, tmp_path):
    from cvlib.pipeline.runner import run_pipeline

    work, _ = kpt_trained
    videos = _videos(tmp_path, [0, 1])
    run_pipeline(PipelineSpec.from_dict(_spec(videos, work / "best.pt", {"pose-000": 0, "pose-001": 1},
                                              tracker="sort")),
                 tmp_path / "run", device="cpu", log=lambda *_: None)
    lines = [json.loads(x) for x in (tmp_path / "run" / "outputs" / "poses.jsonl").read_text().splitlines()]
    by_seq: dict[str, list] = {}
    for r in lines:
        by_seq.setdefault(r["sequence"], []).append(r)
    assert sorted(by_seq) == ["pose-000", "pose-001"]
    for rows in by_seq.values():
        assert [r["frame"] for r in rows] == list(range(90))
        ids = [o["track_id"] for r in rows for o in r["keypoints"]]
        assert min(ids) == 1  # IDs start again from 1
    series = read_pose_series(tmp_path / "run" / "outputs" / "poses.jsonl")
    assert set(series) == {"pose-000", "pose-001"} and 1 in series["pose-001"]


def test_visualization_draws_skeletons_in_track_colours_above_threshold():
    from cvlib.pipeline.nodes import RunContext, Visualization, track_color
    from cvlib.pipeline.types import Frame, KeypointResult, SequenceInfo, TrackResult
    from cvlib.tracking.base import TrackOutput, TrackState

    img = np.zeros((100, 160, 3), np.uint8)
    t = TrackOutput(0, np.array([7]), np.array([[20.0, 20.0, 80.0, 80.0]]), np.array([0.9]), np.array([0]),
                    [TrackState.TRACKED], np.array([0]))
    tr = TrackResult(t, ["kite"])
    kps = [{"name": "a", "x": 30.5, "y": 30.5, "score": 0.9}, {"name": "b", "x": 60.5, "y": 70.5, "score": 0.1}]
    det = DetectionResult(FrameDetections(t.boxes, t.scores, t.labels), ["kite"])
    kp = KeypointResult([{"index": 0, "box": [20, 20, 60, 60], "keypoints": kps, "score": 0.5}],
                        {"keypoints": ["a", "b"], "edges": [[0, 1]]}, det, [], tr, 0.3)
    viz = Visualization("viz", Visualization.Params(show_boxes=False, show_ids=False, show_trails=False),
                        RunContext(Path(".")))
    viz.start_sequence(SequenceInfo("s", "", 10, 1, 160, 100, True))
    out = viz.process(Frame(img, 0, 0.0, ""), {"tracks": tr, "keypoints": kp})["rendered"]
    assert out[30, 30].any()  # the 0.9 point
    assert not out[70, 60].any() and not out[50, 45].any()  # the 0.1 point and its edge are not drawn
    kps[1]["score"] = 0.8  # now the edge is drawn, in the track's colour
    out = viz.process(Frame(img, 1, 0.1, ""), {"tracks": tr, "keypoints": kp})["rendered"]
    assert np.abs(out[50, 45].astype(int) - track_color(7)).max() <= 8  # anti-aliased line
    viz2 = Visualization("viz", Visualization.Params(show_keypoints=False, show_boxes=False, show_ids=False,
                                                     show_trails=False), RunContext(Path(".")))
    viz2.start_sequence(SequenceInfo("s", "", 10, 1, 160, 100, True))
    assert not viz2.process(Frame(img, 0, 0.0, ""), {"tracks": tr, "keypoints": kp})["rendered"].any()


def test_track_crops_use_the_matched_detection_and_skip_lost_tracks():
    from cvlib.pipeline.classify_nodes import CropParams, track_crops
    from cvlib.pipeline.types import TrackResult
    from cvlib.tracking.base import TrackOutput, TrackState

    img = np.zeros((100, 200, 3), np.uint8)
    dets = DetectionResult(FrameDetections(np.array([[0, 0, 10, 10], [50, 20, 90, 70], [120, 10, 160, 60]], float),
                                           np.array([0.9, 0.8, 0.7]), np.array([0, 0, 1])), ["kite", "bird"])
    t = TrackOutput(5, np.array([3, 4, 9]), np.array([[52, 22, 92, 72], [10, 10, 30, 30], [118, 8, 158, 58]], float),
                    np.array([0.8, 0.5, 0.7]), np.array([0, 0, 1]),
                    [TrackState.TRACKED, TrackState.LOST, TrackState.TRACKED], np.array([1, -1, 2]))
    tr = TrackResult(t, ["kite", "bird"], None, dets)
    res = track_crops(img, tr, CropParams())
    assert [c.index for c in res.crops] == [0, 2] and res.skipped == [{"index": 1, "reason": "no_detection"}]
    assert res.crops[0].box == (50.0, 20.0, 90.0, 70.0)  # the matched detection, not the smoothed track box
    assert res.tracks is tr and res.source.dets.boxes[1].tolist() == [10, 10, 30, 30]  # lost: its prediction
    res = track_crops(img, tr, CropParams(track_box="track", classes=[0]))
    assert [c.index for c in res.crops] == [0] and res.crops[0].box == (52.0, 22.0, 92.0, 72.0)
    assert {s["index"]: s["reason"] for s in res.skipped} == {1: "no_detection", 2: "class"}


def test_api_serves_poses_series_and_export(kpt_trained, stub_keypoints, tmp_path, monkeypatch):
    import io
    import zipfile

    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from cvlib.pipeline.runner import run_pipeline
    from cvlib.scheduler.scheduler import SchedulerConfig
    from cvlib.server import ServerConfig, create_app

    work, _ = kpt_trained
    videos = _videos(tmp_path, [0])
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    cfg = ServerConfig(db=str(tmp_path / "s.db"), scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"),
                       run_scheduler=False, static_dir=tmp_path / "no-gui", annotate_dir=tmp_path / "ann")
    with TestClient(create_app(cfg)) as client:
        r = client.post("/api/pipeline/templates/track-keypoints",
                        json={"video": str(videos / "pose-000.mp4"), "keypoint_recipe": str(KPT_SMOKE),
                              "keypoint_weights": str(work / "best.pt")})
        assert r.status_code == 200, r.text
        assert r.json()["spec"]["nodes"]["keypoints"]["params"]["weights"] == str(work / "best.pt")
        spec = _spec(videos / "pose-000.mp4", work / "best.pt", {"pose-000": 0})
        r = client.post("/api/pipeline/run", json={"spec": spec})
        assert r.status_code == 201, r.text
        job = r.json()["jobs"][0]
        assert client.get(f"/api/jobs/{job['id']}/tracking/poses", params={"sequence": "pose-000"}).status_code == 404
        run_pipeline(PipelineSpec.load(job["recipe"], job["overrides"]), Path(job["work_dir"]), device="cpu",
                     log=lambda m: None)
        jid = job["id"]
        info = client.get(f"/api/jobs/{jid}/tracking").json()
        assert info["poses"]["json"]["tracker"] == "tracker" and info["poses"]["json"]["min_score"] == 0.3
        assert info["poses"]["json"]["skeleton"]["keypoints"][-1] == "centre"
        poses = client.get(f"/api/jobs/{jid}/tracking/poses", params={"sequence": "pose-000"}).json()
        assert len(poses["frames"]) == 90 and poses["frames"]["0"] == []
        lines = {json.loads(x)["frame"]: json.loads(x) for x in
                 (Path(job["work_dir"]) / "outputs" / "poses.jsonl").read_text().splitlines()}
        row = next(r for r in poses["frames"]["20"] if r[2] is not None)
        src = next(o for o in lines[20]["keypoints"] if o["track_id"] == row[0])
        assert row[2] == [v for q in src["keypoints"] for v in (q["x"], q["y"], q["score"])]  # the file's values
        part = client.get(f"/api/jobs/{jid}/tracking/poses", params={"sequence": "pose-000", "start": 10, "end": 15})
        assert sorted(map(int, part.json()["frames"])) == list(range(10, 15))
        tid = row[0]
        s = client.get(f"/api/jobs/{jid}/tracking/poses/series", params={"sequence": "pose-000", "track": tid}).json()
        n = s["frames"].index(20)
        assert s["track_id"] == tid and s["keypoints"][n] == [[q["x"], q["y"], q["score"]] for q in src["keypoints"]]
        csv = client.get(f"/api/jobs/{jid}/tracking/poses/series",
                         params={"sequence": "pose-000", "track": tid, "format": "csv"})
        assert csv.headers["content-type"].startswith("text/csv") and csv.text.startswith("frame,time,state")
        assert client.get(f"/api/jobs/{jid}/tracking/poses/series",
                          params={"sequence": "pose-000", "track": 999}).status_code == 404
        z = zipfile.ZipFile(io.BytesIO(client.get(f"/api/jobs/{jid}/tracking/poses/export").content))
        names = set(z.namelist())
        assert {"poses.jsonl", "poses.meta.json", "series/pose-000.json", f"series/pose-000/track-{tid}.csv"} <= names
        assert str(tid) in json.loads(z.read("series/pose-000.json"))["tracks"]

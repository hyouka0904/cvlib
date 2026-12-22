"""Pipelines: YAML round trip, validation (each problem points at its node), streaming runs with real
model code, the detection cache, video isolation, restarts and the scheduler kinds."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
import torch

from cvlib.pipeline.runner import Cancelled, run_pipeline
from cvlib.pipeline.spec import PipelineError, PipelineSpec, validate
from cvlib.pipeline.templates import template
from cvlib.tracking.mot import read_mot
from cvlib.tracking.synthetic import SyntheticSequence

ROOT = Path(__file__).resolve().parents[1]
DET_RECIPE = ROOT / "configs" / "recipes" / "yolox_tiny_mot_synthetic.yaml"
SEG_RECIPE = ROOT / "configs" / "recipes" / "yolox_seg_synthetic_smoke.yaml"


def _checkpoint(recipe: Path, path: Path, **set_) -> Path:
    from cvlib.api import detector_from_recipe
    from cvlib.core.config import load_recipe

    r = load_recipe(recipe)
    r.update(set_)
    r.setdefault("num_classes", 3)
    torch.manual_seed(0)
    det = detector_from_recipe(r, with_criterion=False)
    torch.save({"model": det.model.state_dict()}, path)
    return path


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    d = tmp_path_factory.mktemp("pipe")
    seq = SyntheticSequence(3, frames=60)
    video = seq.write(d / "videos")
    SyntheticSequence(4, frames=60, name="second").write(d / "videos")
    return {"dir": d, "video": video, "videos": d / "videos", "gt": d / "videos" / seq.name / "gt" / "gt.txt",
            "ckpt": _checkpoint(DET_RECIPE, d / "det.pt"),
            "seg_ckpt": _checkpoint(SEG_RECIPE, d / "seg.pt")}


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))


def _track_spec(assets, **kw) -> PipelineSpec:
    args = {"video": assets["video"], "recipe": str(DET_RECIPE), "weights": str(assets["ckpt"]), "conf": 0.05,
            "ground_truth": assets["gt"]}
    args.update(kw)
    return template("track-video", **args)


def test_yaml_round_trip_and_overrides(assets, tmp_path):
    spec = _track_spec(assets)
    path = spec.save(tmp_path / "p.yaml")
    again = PipelineSpec.load(path)
    assert again.to_dict() == spec.to_dict() and again.digest() == spec.digest()
    s2 = PipelineSpec.load(path, ["nodes.tracker.params.track_thresh=0.7"])
    assert s2.nodes["tracker"].params["track_thresh"] == 0.7
    s3 = s2.with_overrides(["nodes.tracker.type=sort"])
    assert s3.nodes["tracker"].type == "sort" and s3.nodes["tracker"].params == {}, "bytetrack params dropped"
    with pytest.raises(PipelineError):
        spec.with_overrides(["nodes.nope.params.x=1"])


def test_run_streams_a_video_and_writes_every_output(assets, tmp_path):
    out = tmp_path / "run"
    res = run_pipeline(_track_spec(assets), out, device="cpu", progress=out / "metrics.jsonl", log=lambda m: None)
    o = out / "outputs"
    assert res["frames"] == 60 and not (out / ".partial").exists()
    prog = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert prog[-1]["progress"] == 1.0 and prog[-1].get("preview") == 1 and (out / "preview.jpg").exists()
    import cv2

    cap = cv2.VideoCapture(str(o / "tracked.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 60
    cap.release()
    mot = read_mot(o / "mot" / "synth-003.txt", 60)
    lines = (o / "tracks" / "tracker" / "synth-003.jsonl").read_text().splitlines()
    assert len(lines) == 60 and json.loads(lines[0])["f"] == 0
    js = (o / "tracks.jsonl").read_text().splitlines()
    assert len(js) == 60 and "tracks" in json.loads(js[0])
    assert all(i > 0 for fb in mot.data.values() for i in fb.ids)
    ev = res["nodes"]["mot"]["evaluation"]
    assert set(ev["all"]) >= {"HOTA", "MOTA", "IDF1", "IDSW"} and (o / "mot" / "evaluation.json").is_file()
    assert (o / "mot" / "synth-003.errors.json").is_file()
    groups = res["timing"]["groups"]
    assert {"input", "detector", "tracker", "visualization", "output"} <= set(groups)
    assert groups["detector"]["frames_run"] == 60 and res["fps"] > 0
    prov = res["provenance"]["nodes"]["detector"]
    from cvlib.engine.predictor import file_sha256

    assert prov["weights"]["sha256"] == file_sha256(assets["ckpt"]) and prov["recipe_sha256"]
    assert res["provenance"]["env"]["torch"]
    prog = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert prog[-1]["progress"] == 1.0


def test_detection_cache_is_reused_and_invalidated(assets, tmp_path):
    spec = _track_spec(assets)
    r1 = run_pipeline(spec, tmp_path / "a", device="cpu", log=lambda m: None)
    r2 = run_pipeline(spec.with_overrides(["nodes.tracker.type=sort"]), tmp_path / "b", device="cpu",
                      log=lambda m: None)
    assert r1["nodes"]["detector"]["frames_run"] == 60
    assert r2["nodes"]["detector"]["frames_cached"] == 60 and r2["nodes"]["detector"]["frames_run"] == 0
    r3 = run_pipeline(spec, tmp_path / "c", device="cpu", log=lambda m: None)
    a = (tmp_path / "a" / "outputs" / "mot" / "synth-003.txt").read_text()
    c = (tmp_path / "c" / "outputs" / "mot" / "synth-003.txt").read_text()
    assert c == a, "cached detections give the same tracks"
    assert r3["nodes"]["detector"]["frames_cached"] == 60
    r4 = run_pipeline(spec.with_overrides(["nodes.detector.params.conf=0.2"]), tmp_path / "d", device="cpu",
                      log=lambda m: None)
    assert r4["nodes"]["detector"]["frames_run"] == 60, "other detection settings: a new cache entry"
    other = _checkpoint(DET_RECIPE, tmp_path / "other.pt")
    torch.manual_seed(1)
    sd = torch.load(other, weights_only=True)
    k0 = next(k for k, v in sd["model"].items() if v.is_floating_point() and "weight" in k)
    sd["model"][k0] = sd["model"][k0] * 1.001
    torch.save(sd, other)
    r5 = run_pipeline(spec.with_overrides([f"nodes.detector.params.weights={other}"]), tmp_path / "e",
                      device="cpu", log=lambda m: None)
    assert r5["nodes"]["detector"]["frames_run"] == 60, "other weights: a new cache entry"


def test_video_change_invalidates_the_cache(assets, tmp_path):
    vids = tmp_path / "v"
    video = SyntheticSequence(5, frames=60, name="clip").write(vids)
    spec = _track_spec(assets, video=video, ground_truth=None)
    run_pipeline(spec, tmp_path / "a", device="cpu", log=lambda m: None)
    SyntheticSequence(6, frames=60, name="clip").write(vids)  # same path, other content
    r = run_pipeline(spec, tmp_path / "b", device="cpu", log=lambda m: None)
    assert r["nodes"]["detector"]["frames_run"] == 60


def test_each_video_of_a_folder_is_its_own_sequence(assets, tmp_path):
    spec = _track_spec(assets, video=assets["videos"], ground_truth=assets["videos"])
    spec.nodes["detector"].params["conf"] = 0.3
    res = run_pipeline(spec, tmp_path / "r", device="cpu", log=lambda m: None)
    assert [s["name"] for s in res["sequences"]] == ["second", "synth-003"]
    o = tmp_path / "r" / "outputs"
    for name in ("second", "synth-003"):
        ids = sorted({i for fb in read_mot(o / "mot" / f"{name}.txt").data.values() for i in fb.ids})
        if ids:
            assert ids[0] == 1, "track ids start at 1 in every video: nothing carries over"
    assert (o / "tracked.mp4").is_file() and (o / "tracked-synth-003.mp4").is_file()
    assert res["nodes"]["mot"]["evaluation"]["ground_truth"].keys() == {"second", "synth-003"}


def test_instance_segmentation_masks_follow_their_tracks(assets, tmp_path):
    spec = template("track-video-seg", video=assets["video"], recipe=str(SEG_RECIPE),
                    weights=str(assets["seg_ckpt"]), conf=0.0, num_classes=3,
                    tracker_params={"track_thresh": 0.0, "track_low_thresh": 0.0, "new_track_thresh": 0.0})
    spec.nodes["segmenter"].params["num_classes"] = 3
    run_pipeline(spec, tmp_path / "r", device="cpu", log=lambda m: None)
    recs = [json.loads(x) for x in (tmp_path / "r" / "outputs" / "tracks.jsonl").read_text().splitlines()]
    tracks = [t for r in recs for t in r["tracks"]]
    assert tracks and all("polygon" in t for t in tracks), "each track carries its mask on that frame"


def test_image_pipeline(assets, tmp_path):
    import cv2

    imgs = tmp_path / "imgs"
    imgs.mkdir()
    seq = SyntheticSequence(3, frames=60)
    for f in (10, 20, 30):
        cv2.imwrite(str(imgs / f"{f}.jpg"), seq.frame(f))
    spec = template("detect-images", images=imgs, recipe=str(DET_RECIPE), weights=str(assets["ckpt"]))
    res = run_pipeline(spec, tmp_path / "r", device="cpu", log=lambda m: None)
    lines = (tmp_path / "r" / "outputs" / "results.jsonl").read_text().splitlines()
    assert res["frames"] == 3 and len(lines) == 3 and "detections" in json.loads(lines[0])


def _errors(spec, deep=True):
    return [(i.node, i.field, i.message) for i in validate(spec, deep) if i.level == "error"]


def test_validation_points_at_the_faulty_node(assets, tmp_path):
    good = _track_spec(assets)
    assert _errors(good) == []

    s = PipelineSpec.from_dict(good.to_dict())
    s.nodes["tracker"].inputs["detections"] = "video.frame"
    assert any(n == "tracker" and "takes Detections" in m for n, _, m in _errors(s))

    s = PipelineSpec.from_dict(good.to_dict())
    del s.nodes["tracker"].inputs["detections"]
    assert any(n == "tracker" and "not connected" in m for n, _, m in _errors(s))

    s = PipelineSpec.from_dict(good.to_dict())
    s.nodes["detector"].inputs["image"] = "viz.rendered"
    s.nodes["viz"].inputs["image"] = "video.frame"
    errs = _errors(s)
    assert any("takes Image" in m or "cycle" in m for _, _, m in errs)
    s.nodes["detector"].inputs["image"] = "tracker.tracks"
    assert any(n == "detector" and "cycle" in m for n, _, m in _errors(s))

    s = PipelineSpec.from_dict(good.to_dict())
    s.nodes["x"] = s.nodes["tracker"].__class__("x", "no_such_node", {}, {})
    assert any(n == "x" and "unknown node type" in m for n, _, m in _errors(s))

    s = PipelineSpec.from_dict(good.to_dict())
    s.nodes["tracker"].params["bogus"] = 1
    s.nodes["tracker"].params["track_thresh"] = 2
    errs = _errors(s)
    assert ("tracker", "bogus", "unknown parameter") in errs and any(f == "track_thresh" for _, f, _ in errs)

    s = PipelineSpec.from_dict(good.to_dict())
    s.nodes["video"].params["path"] = ""
    assert ("video", "path", "choose a video") in _errors(s)

    s = PipelineSpec.from_dict(good.to_dict())
    s.nodes["video_out"].params = {"filename": "out.gif"}
    assert any(n == "video_out" and "unsupported format" in m for n, _, m in _errors(s))

    s = PipelineSpec.from_dict(good.to_dict())
    s.nodes["detector"].params["recipe"] = str(SEG_RECIPE)
    assert any(n == "detector" and "Instance segmentation" in m for n, _, m in _errors(s))

    s = PipelineSpec.from_dict(good.to_dict())
    s.nodes["detector"].params["num_classes"] = 80  # the checkpoint has 3 classes
    assert any(n == "detector" and f == "weights" and "does not match" in m for n, f, m in _errors(s))

    s = PipelineSpec.from_dict(good.to_dict())
    s.nodes["detector"].params["weights"] = str(tmp_path / "missing.pt")
    assert any(n == "detector" and "does not exist" in m for n, _, m in _errors(s))

    img = template("detect-images", images=assets["dir"], recipe=str(DET_RECIPE), weights=str(assets["ckpt"]))
    img.nodes["tracker"] = PipelineSpec.from_dict(good.to_dict()).nodes["tracker"]
    img.nodes["mot"] = PipelineSpec.from_dict(good.to_dict()).nodes["mot"]
    errs = _errors(img, deep=False)
    assert any(n == "tracker" and "needs a video" in m for n, _, m in errs)

    s = PipelineSpec.from_dict(good.to_dict())
    for k in ("video_out", "mot", "json"):
        del s.nodes[k]
    assert any("no output node" in m for _, _, m in _errors(s))


def test_bytetrack_warns_when_the_detector_drops_low_scores(assets):
    spec = _track_spec(assets, conf=0.3)
    warns = [i for i in validate(spec) if i.level == "warning"]
    assert any(i.node == "tracker" and "track_low_thresh" not in i.message and "0.1" in i.message for i in warns)


def test_an_interrupted_run_publishes_nothing_and_a_rerun_starts_over(assets, tmp_path):
    out = tmp_path / "r"
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 10

    with pytest.raises(Cancelled):
        run_pipeline(_track_spec(assets), out, device="cpu", should_stop=stop, log=lambda m: None)
    assert (out / ".partial").exists() and not (out / "outputs").exists() and not (out / "result.json").exists()
    logs = []
    res = run_pipeline(_track_spec(assets), out, device="cpu", log=logs.append)
    assert any("starts again from the first frame" in m for m in logs)
    assert res["frames"] == 60
    lines = (out / "outputs" / "tracks" / "tracker" / "synth-003.jsonl").read_text().splitlines()
    assert [json.loads(x)["f"] for x in lines] == list(range(60)), "no duplicated frames"


def test_cli_runs_a_saved_pipeline(assets, tmp_path, capsys):
    from cvlib.cli.main import main

    path = _track_spec(assets).save(tmp_path / "p.yaml")
    assert main(["pipeline", "validate", str(path)]) == 0
    assert main(["pipeline", "run", str(path), "--out", str(tmp_path / "r"), "--device", "cpu",
                 "--set", "nodes.tracker.type=sort"]) == 0
    res = json.loads((tmp_path / "r" / "result.json").read_text())
    assert res["pipeline"]["nodes"]["tracker"]["type"] == "sort"
    assert main(["track", "eval", str(assets["gt"]), str(tmp_path / "r" / "outputs" / "mot" / "synth-003.txt"),
                 "--save", str(tmp_path / "ev.json")]) == 0
    ev = json.loads((tmp_path / "ev.json").read_text())
    assert ev["all"]["MOTA"] == pytest.approx(res["nodes"]["mot"]["evaluation"]["all"]["MOTA"])
    assert main(["track", "eval", str(assets["gt"]), str(tmp_path / "nowhere.txt")]) == 1, "a typo is not all-missed"
    bad = tmp_path / "bad.yaml"
    bad.write_text(path.read_text().replace("detector.detections", "video.frame"))
    assert main(["pipeline", "validate", str(bad)]) == 1


def test_cli_compare_keeps_two_checkpoints_of_one_recipe_apart(assets, tmp_path):
    import shutil

    from cvlib.cli.main import main

    other = tmp_path / "other.pt"
    shutil.copy(assets["ckpt"], other)
    out = tmp_path / "cmp"
    assert main(["track", "compare", str(assets["video"]), "--model", f"{DET_RECIPE}={assets['ckpt']}",
                 f"{DET_RECIPE}={other}", "--tracker", "sort", "--gt", str(assets["gt"]), "--out", str(out),
                 "--device", "cpu", "--no-cache"]) == 0
    rows = json.loads((out / "comparison.json").read_text())
    assert len({r["model"] for r in rows}) == 2 and not any(r["cached"] for r in rows)
    assert len([p for p in out.iterdir() if p.is_dir()]) == 2


def test_scheduler_queues_pipelines_and_tracking_evaluations(assets, tmp_path, monkeypatch):
    from cvlib.scheduler.scheduler import Scheduler, SchedulerConfig

    sched = Scheduler(tmp_path / "db.sqlite", SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"))
    path = _track_spec(assets).save(tmp_path / "p.yaml")
    job = sched.add(path, kind="pipeline", overrides=["nodes.tracker.type=sort"])
    cmd = sched.command(job)
    assert cmd[cmd.index("cvlib") + 1:cmd.index("cvlib") + 4] == ["pipeline", "run", str(path.resolve())]
    assert "--device" in cmd and "--set" in cmd and job.gpus == 0
    bad = tmp_path / "bad.yaml"
    bad.write_text(path.read_text().replace("detector.detections", "video.frame"))
    with pytest.raises(ValueError, match="takes Detections"):
        sched.add(bad, kind="pipeline")
    ev = sched.add(assets["gt"], kind="track_eval", extra_args=[str(assets["gt"])])
    assert sched.command(ev)[-5:-2] == ["eval", str(Path(assets["gt"]).resolve()), str(assets["gt"])]
    with pytest.raises(ValueError):
        sched.add(assets["gt"], kind="track_eval", extra_args=[str(tmp_path / "missing.txt")])
    monkeypatch.chdir(Path(assets["gt"]).parent)  # (relpath cannot cross drives on Windows)
    rel = sched.add(assets["gt"], kind="track_eval", extra_args=[Path(assets["gt"]).name])
    assert sched.command(rel)[-3] == str(Path(assets["gt"]).resolve()), "the worker may run in another folder"


@pytest.mark.skipif(sys.platform == "win32", reason="signal semantics differ; the scheduler tests cover Windows")
def test_queued_pipeline_job_cancel_then_restart_runs_from_the_first_frame(assets, tmp_path):
    """Through the real scheduler and worker: a cancelled pipeline publishes nothing; restarted, it runs again
    from frame 0 and says so in its log; a broken pipeline fails with its log."""
    from cvlib.scheduler.scheduler import Scheduler, SchedulerConfig

    sched = Scheduler(tmp_path / "db.sqlite", SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs", kill_grace=5))
    try:
        long = SyntheticSequence(5, frames=300, name="long").write(tmp_path / "long")
        path = _track_spec(assets, video=long, ground_truth=None).save(tmp_path / "p.yaml")
        job = sched.add(path, kind="pipeline")
        wd = Path(job.work_dir)

        def wait(pred, timeout=600.0):
            end = time.time() + timeout
            while time.time() < end:
                sched.tick()
                if pred():
                    return
                time.sleep(0.1)
            raise AssertionError(f"job {job.id} is {sched.get(job.id).status}: {(wd / 'job.log').read_text()[-2000:]}")

        wait(lambda: (wd / "metrics.jsonl").exists() and (wd / "metrics.jsonl").stat().st_size > 0)
        assert sched.cancel(job.id).status == "cancelling"
        wait(lambda: sched.get(job.id).status == "cancelled")
        assert not (wd / "result.json").exists() and not (wd / "outputs").exists()

        # the restart reads the pipeline file again: 40 frames are enough to see it start over (and keep CI short)
        spec = PipelineSpec.load(path)
        spec.nodes["video"].params["end"] = 40
        spec.save(path)
        sched.resume(job.id)
        wait(lambda: sched.get(job.id).status in ("done", "failed"))
        log = (wd / "job.log").read_text()
        assert sched.get(job.id).status == "done", log[-2000:]
        assert "starts again from the first frame" in log
        assert json.loads((wd / "result.json").read_text())["frames"] == 40

        missing = _track_spec(assets, weights=str(tmp_path / "gone.pt")).save(tmp_path / "missing.yaml")
        with pytest.raises(ValueError, match="does not exist"):  # refused before it is queued
            sched.add(missing, kind="pipeline")
        gone = tmp_path / "gone-later.pt"
        gone.write_bytes(Path(assets["ckpt"]).read_bytes())
        bad = sched.add(_track_spec(assets, weights=str(gone)).save(tmp_path / "bad.yaml"), kind="pipeline")
        gone.unlink()  # removed after it was queued: only the run finds out
        job, wd = bad, Path(bad.work_dir)
        wait(lambda: sched.get(bad.id).status in ("done", "failed"))
        assert sched.get(bad.id).status == "failed" and sched.get(bad.id).exit_code not in (0, None)
    finally:  # never leave a worker behind when an assertion fails
        for j in sched.list():
            if j.status in ("running", "queued"):
                sched.cancel(j.id)
        end = time.time() + 30
        while any(j.status == "cancelling" for j in sched.list()) and time.time() < end:
            sched.tick()
            time.sleep(0.2)


def test_evaluation_covers_only_the_frames_that_were_read(assets, tmp_path):
    """With start / end / stride the tracks exist on those frames only: the rest of the ground truth must not
    count as missed."""
    spec = _track_spec(assets)
    spec.nodes["video"].params.update(start=4, end=40, stride=3)
    res = run_pipeline(spec, tmp_path / "r", device="cpu", log=lambda m: None)
    read = set(range(4, 40, 3))
    gt = read_mot(assets["gt"])
    want = sum(1 for f, fb in gt.data.items() if f in read for s in fb.scores if s > 0)
    ev = res["nodes"]["mot"]["evaluation"]["all"]
    assert ev["CLR_TP"] + ev["CLR_FN"] == want
    errs = json.loads((tmp_path / "r" / "outputs" / "mot" / "synth-003.errors.json").read_text())
    assert all(e["frame"] in read for e in errs["events"])

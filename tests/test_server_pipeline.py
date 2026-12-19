"""Pipeline endpoints: save / reopen / duplicate / import / export, validation that names the node, queueing
(single runs and sweeps), and the tracking results of a finished run, up to pending tracks in a dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from cvlib.scheduler.scheduler import SchedulerConfig  # noqa: E402
from cvlib.server import ServerConfig, create_app  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")
DET_RECIPE = Path(__file__).resolve().parents[1] / "configs" / "recipes" / "yolox_tiny_mot_synthetic.yaml"


def _checkpoint(recipe: Path, path: Path) -> Path:
    import torch

    from cvlib.api import detector_from_recipe
    from cvlib.core.config import load_recipe

    r = load_recipe(recipe)
    torch.manual_seed(0)
    torch.save({"model": detector_from_recipe(r, with_criterion=False).model.state_dict()}, path)
    return path


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    from cvlib.tracking.synthetic import SyntheticSequence

    d = tmp_path_factory.mktemp("srvpipe")
    seq = SyntheticSequence(5, frames=60)
    video = seq.write(d / "videos")
    return {"video": video, "gt": d / "videos" / seq.name / "gt" / "gt.txt", "name": seq.name,
            "ckpt": _checkpoint(DET_RECIPE, d / "det.pt")}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    cfg = ServerConfig(db=str(tmp_path / "s.db"), scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"),
                       run_scheduler=False, static_dir=tmp_path / "no-gui", annotate_dir=tmp_path / "ann")
    with TestClient(create_app(cfg)) as c:
        yield c


def _filled(client, assets) -> dict:
    r = client.post("/api/pipeline/templates/track-video",
                    json={"video": str(assets["video"]), "recipe": str(DET_RECIPE), "weights": str(assets["ckpt"]),
                          "ground_truth": str(assets["gt"])})
    assert r.status_code == 200, r.text
    spec = r.json()["spec"]
    spec["nodes"]["video"]["params"]["end"] = 24  # keep the run short
    spec["nodes"]["tracker"]["params"] = {"track_thresh": 0.0, "track_low_thresh": 0.0, "new_track_thresh": 0.0}
    spec["nodes"]["detector"]["params"]["conf"] = 0.0
    return spec


def test_catalog_and_crud(client, assets):
    nodes = client.get("/api/pipeline/nodes").json()
    types = {n["type"]: n for n in nodes["nodes"]}
    assert {"video_input", "image_input", "detection_model", "instance_seg_model", "sort", "bytetrack",
            "visualization", "video_output", "json_output", "mot_output"} <= set(types)
    assert nodes["default_tracker"] == "bytetrack"
    assert types["bytetrack"]["inputs"]["detections"]["type"] == "Detections"
    assert "track_thresh" in types["bytetrack"]["schema"]["properties"]
    assert {t["name"] for t in client.get("/api/pipeline/templates").json()} >= {"track-video", "track-video-seg"}
    assert client.post("/api/pipeline/templates/nope", json={}).status_code == 404

    spec = _filled(client, assets)
    assert client.get("/api/pipelines").json() == []
    r = client.put("/api/pipelines/demo", json={"spec": spec})
    assert r.status_code == 200 and r.json()["name"] == "demo"
    got = client.get("/api/pipelines/demo").json()
    assert got["spec"]["nodes"] == spec["nodes"] and got["spec"]["name"] == "demo"
    # a save over a file changed since it was opened is refused
    stale = got["modified"] - 10
    assert client.put("/api/pipelines/demo", json={"spec": spec, "modified": stale}).status_code == 409
    assert client.put("/api/pipelines/demo", json={"spec": spec, "overwrite": False}).status_code == 409
    assert client.put("/api/pipelines/..%2Fx", json={"spec": spec}).status_code in (404, 422)

    # export, import (as YAML), duplicate, delete
    text = client.get("/api/pipelines/demo", params={"raw": True}).text
    assert "bytetrack" in text and "attachment" in client.get("/api/pipelines/demo?raw=1").headers[
        "content-disposition"]
    assert client.put("/api/pipelines/imported", json={"yaml": text}).status_code == 200
    assert client.post("/api/pipelines/demo/duplicate", json={"name": "copy"}).status_code == 201
    assert client.post("/api/pipelines/demo/duplicate", json={"name": "copy"}).status_code == 409
    assert [p["name"] for p in client.get("/api/pipelines").json()] == ["copy", "demo", "imported"]
    assert client.delete("/api/pipelines/copy").status_code == 204
    assert client.get("/api/pipelines/copy").status_code == 404
    # a draft with errors is saved and its issues come back
    bad = json.loads(json.dumps(spec))
    del bad["nodes"]["detector"]
    r = client.put("/api/pipelines/draft", json={"spec": bad})
    assert r.status_code == 200 and any(i["node"] == "tracker" for i in r.json()["issues"])
    assert client.put("/api/pipelines/broken", json={"yaml": "nodes: [1, 2"}).status_code == 422


def test_broken_files_and_reserved_names_are_refused_cleanly(client, assets, tmp_path):
    spec = _filled(client, assets)
    for bad in ("con", "NUL", "com1.x", "lpt9", "aux", "name."):
        assert client.put(f"/api/pipelines/{bad}", json={"spec": spec}).status_code == 422, bad
    assert client.put("/api/pipelines/console", json={"spec": spec}).status_code == 200
    # a saved file someone broke by hand: duplicating copies it as it is, running it explains why not
    d = tmp_path / "home" / "pipelines"
    d.mkdir(parents=True, exist_ok=True)
    (d / "handmade.yaml").write_text("version: two\nnodes: {}\n", encoding="utf-8")
    assert client.post("/api/pipelines/handmade/duplicate", json={"name": "handmade2"}).status_code == 201
    assert (d / "handmade2.yaml").read_text(encoding="utf-8") == "version: two\nnodes: {}\n"
    r = client.post("/api/pipeline/run", json={"name": "handmade"})
    assert r.status_code == 422 and "version" in r.text



def test_queued_snapshots_stay_in_their_folder(client, assets, tmp_path):
    spec = _filled(client, assets)
    for name in ("../../escaped", "a b/c", "walkthrough"):
        r = client.post("/api/pipeline/run", json={"spec": {**spec, "name": name}})
        assert r.status_code == 201, r.text
    runs = tmp_path / "home" / "pipelines" / ".runs"
    snaps = sorted(p.name.rsplit("-", 1)[0] for p in runs.iterdir())
    assert snaps == ["a_b_c", "escaped", "walkthrough"]
    assert all(p.parent == runs for p in tmp_path.rglob("*escaped*.yaml"))


def test_validation_names_the_node(client, assets):
    spec = _filled(client, assets)
    assert client.post("/api/pipeline/validate", json={"spec": spec}).json()["valid"]
    wrong = json.loads(json.dumps(spec))
    wrong["nodes"]["tracker"]["inputs"]["detections"] = "video.frame"  # a frame is not detections
    r = client.post("/api/pipeline/validate", json={"spec": wrong}).json()
    assert not r["valid"] and any(i["node"] == "tracker" and "VideoFrame" in i["message"] for i in r["issues"])
    cyc = json.loads(json.dumps(spec))
    cyc["nodes"]["detector"]["inputs"]["image"] = "viz.rendered"
    r = client.post("/api/pipeline/validate", json={"spec": cyc}).json()
    assert any("cycle" in i["message"] for i in r["issues"])
    missing = json.loads(json.dumps(spec))
    missing["nodes"]["detector"]["params"]["weights"] = "/nope.pt"
    r = client.post("/api/pipeline/validate", json={"spec": missing}).json()
    assert any(i["node"] == "detector" for i in r["issues"])
    assert client.post("/api/pipeline/validate", json={"yaml": "nodes: {a: {}}"}).json()["valid"] is False


def test_queue_view_and_send_to_annotation(client, assets):
    from cvlib.pipeline.runner import run_pipeline
    from cvlib.pipeline.spec import PipelineSpec

    spec = _filled(client, assets)
    client.put("/api/pipelines/demo", json={"spec": spec})
    r = client.post("/api/pipeline/run", json={"name": "demo", "overrides": ["nodes.tracker.params.track_buffer=10"]})
    assert r.status_code == 201, r.text
    job = r.json()["jobs"][0]
    assert job["kind"] == "pipeline" and job["gpus"] == 0
    snap = Path(job["recipe"])
    assert snap.parent.name == ".runs" and snap.is_file()
    # editing the saved pipeline does not change the queued job
    client.put("/api/pipelines/demo", json={"spec": {**spec, "description": "edited"}})
    assert "edited" not in snap.read_text()
    assert client.get(f"/api/jobs/{job['id']}/tracking").status_code == 404  # not finished

    # a detector x tracker sweep
    r = client.post("/api/pipeline/run", json={"name": "demo", "grid": {"nodes.tracker.type": ["sort", "bytetrack"]}})
    assert r.status_code == 201 and len(r.json()["jobs"]) == 2
    bad = json.loads(json.dumps(spec))
    bad["nodes"]["tracker"]["inputs"]["detections"] = "video.frame"
    assert client.post("/api/pipeline/run", json={"spec": bad}).status_code == 422

    # run the job the way the worker does (the scheduler's process handling is tested elsewhere)
    wd = Path(job["work_dir"])
    run_pipeline(PipelineSpec.load(snap, job["overrides"]), wd, device="cpu", log=lambda m: None)
    info = client.get(f"/api/jobs/{job['id']}/tracking").json()
    name = assets["name"]
    assert info["frames"] == 24 and info["sequences"][0]["name"] == name
    assert info["trackers"]["tracker"]["type"] == "bytetrack"
    assert info["trackers"]["tracker"]["params"]["track_buffer"] == 10
    assert info["evaluation"]["all"]["HOTA"] >= 0 and name in info["errors"]
    assert set(info["timing"]["groups"]) >= {"detector", "tracker", "visualization"}
    tracks = client.get(f"/api/jobs/{job['id']}/tracking/tracks", params={"sequence": name}).json()
    assert len(tracks["frames"]) == 24 and tracks["node"] == "tracker"
    assert len(client.get(f"/api/jobs/{job['id']}/tracking/tracks",
                          params={"sequence": name, "start": 5, "end": 10}).json()["frames"]) == 5
    gt = client.get(f"/api/jobs/{job['id']}/tracking/gt", params={"sequence": name}).json()
    assert gt["frames"] and all(int(f) >= 0 for f in gt["frames"])
    moved = assets["gt"].with_name("gt.moved")
    assets["gt"].rename(moved)
    try:  # a ground truth moved since the run is a 404, not a crash
        assert client.get(f"/api/jobs/{job['id']}/tracking/gt", params={"sequence": name}).status_code == 404
    finally:
        moved.rename(assets["gt"])
    errs = client.get(f"/api/jobs/{job['id']}/tracking/errors", params={"sequence": name}).json()
    assert set(errs["counts"]) >= {"id_switch", "false_negative", "false_positive"}
    img = client.get(f"/api/jobs/{job['id']}/tracking/frame", params={"sequence": name, "f": 3})
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/jobs/{job['id']}/tracking/frame", params={"sequence": name, "f": 999}).status_code == 404
    assert client.get(f"/api/jobs/{job['id']}/tracking/frame", params={"sequence": name, "f": -1}).status_code == 422
    assert client.get(f"/api/jobs/{job['id']}/tracking/tracks", params={"sequence": "nope"}).status_code == 404

    # into a dataset: pending tracks next to a manual one, twice (the second replaces the first result)
    project = client.post("/api/annotate/projects", json={"name": "mot", "labels": ["square"]}).json()
    ds = project["datasets"][0]["id"] if "datasets" in project else client.get(
        f"/api/annotate/projects/{project['id']}").json()["datasets"][0]["id"]
    body = {"dataset_id": ds, "sequence": name}
    first = client.post(f"/api/jobs/{job['id']}/tracking/to-annotation", json=body)
    assert first.status_code == 200, first.text
    item = first.json()["item_id"]
    anns = client.get(f"/api/annotate/items/{item}").json()["annotations"]
    assert anns and all(a["status"] == "pending" and a["source"] == "tracker" for a in anns)
    manual = {"frame": 0, "shape_type": "bbox", "geometry": [1, 1, 5, 5], "label_id": anns[0]["label_id"],
              "track_id": 1, "source": "manual", "status": "accepted"}
    rest = [a for a in anns if a["track_id"] != 1]
    assert client.put(f"/api/annotate/items/{item}/annotations",
                      json={"annotations": [manual, *rest]}).status_code == 200
    again = client.post(f"/api/jobs/{job['id']}/tracking/to-annotation", json=body).json()
    assert again["item_id"] == item and again["id_offset"] >= 1
    anns = client.get(f"/api/annotate/items/{item}").json()["annotations"]
    kept = [a for a in anns if a["source"] == "manual"]
    assert len(kept) == 1 and kept[0]["geometry"] == [1, 1, 5, 5]
    pend = [a for a in anns if a["status"] == "pending"]
    assert len(pend) == again["keyframes"] and 1 not in {a["track_id"] for a in pend}
    assert client.post(f"/api/jobs/{job['id']}/tracking/to-annotation",
                       json={**body, "dataset_id": 999}).status_code == 404

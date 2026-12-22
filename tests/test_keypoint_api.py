"""Keypoint estimation through the server: skeleton templates, project, instances, readiness, snapshot, training
job, report and sample images, inference with boxes, pre-labelling, per-point accept / reject, export / import."""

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

KPT = "builtin/recipes/resnet18_kpt_synthetic_smoke.yaml"
SEG = "builtin/recipes/resnet18_seg_synthetic_smoke.yaml"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    cfg = ServerConfig(db=str(tmp_path / "s.db"), scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"),
                       run_scheduler=False, static_dir=tmp_path / "no-gui", annotate_dir=tmp_path / "ann")
    with TestClient(create_app(cfg)) as c:
        yield c


def run_job(client, job_id: int, timeout: float = 300) -> dict:
    import time

    sch = client.app.state.scheduler
    end = time.time() + timeout
    while time.time() < end and sch.get(job_id).status not in ("done", "failed"):
        sch.tick()
        time.sleep(0.2)
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "done", client.get(f"/api/jobs/{job_id}/log").json()
    return job


def test_label_train_report_prelabel_export(client, synthetic_kpt):
    tpl = client.get("/api/annotate/skeleton-templates").json()
    assert {"coco_person", "kite5"} <= set(tpl["templates"]) and "top-left corner" in tpl["coordinates"]
    assert client.post("/api/annotate/projects", json={"name": "x", "labels": ["kite"], "task": "keypoint"}
                       ).status_code == 422  # no skeleton
    p = client.post("/api/annotate/projects", json={"name": "kites", "labels": ["kite"], "task": "keypoint",
                                                    "skeleton": "kite5"}).json()
    assert p["task"] == "keypoint" and p["labels"][0]["skeleton"]["flip_pairs"] == [[1, 2]]
    ds = p["datasets"][0]["id"]
    client.post(f"/api/annotate/datasets/{ds}/folder", json={"path": str(synthetic_kpt / "images")})
    imp = client.post(f"/api/annotate/datasets/{ds}/import", data={"format": "coco"},
                      files={"file": ("train.json", (synthetic_kpt / "train.json").read_bytes(), "application/json")})
    assert imp.status_code == 200, imp.text
    imp = client.post(f"/api/annotate/datasets/{ds}/import", data={"format": "coco"},
                      files={"file": ("val.json", (synthetic_kpt / "val.json").read_bytes(), "application/json")})
    assert imp.status_code == 200, imp.text
    items = {it["name"]: it for it in client.get(f"/api/annotate/datasets/{ds}/items",
                                                 params={"limit": 500}).json()["items"]}
    it = items["train_0000.png"]
    lid = p["labels"][0]["id"]
    bad = {"annotations": [{"shape_type": "keypoints", "label_id": lid, "geometry": [0, 0, 5, 5],
                            "attributes": {"keypoints": [1, 1, 2] * 4}}]}
    r = client.put(f"/api/annotate/items/{it['id']}/annotations", json=bad)
    assert r.status_code == 422 and "skeleton has 5" in r.text
    # a box-only instance (to be pre-labelled) on an unfinished image
    box_only = items["train_0001.png"]
    anns = client.get(f"/api/annotate/items/{box_only['id']}").json()["annotations"]
    blank = {"shape_type": "keypoints", "label_id": lid, "geometry": anns[0]["geometry"],
             "attributes": {"keypoints": [0, 0, 0] * 5}}
    r = client.put(f"/api/annotate/items/{box_only['id']}/annotations",
                   json={"annotations": [blank], "status": "in_progress"})
    assert r.status_code == 200, r.text
    st = client.get(f"/api/annotate/datasets/{ds}/stats").json()["keypoints"]
    assert st["instances"]["usable"] > 50 and st["items"]["not_done"] == 1
    snap = client.post(f"/api/annotate/datasets/{ds}/snapshots", json={"name": "s1", "val_fraction": 0.2}).json()
    assert snap["counts"]["task"] == "keypoint" and snap["counts"]["skeleton"]["keypoints"][0] == "top"
    seg = client.post(f"/api/annotate/snapshots/{snap['id']}/train", json={"recipe": SEG})
    assert seg.status_code == 422
    job = client.post(f"/api/annotate/snapshots/{snap['id']}/train",
                      json={"recipe": KPT, "overrides": ["schedule.epochs=6"]})
    assert job.status_code == 201, job.text
    jid = job.json()["id"]
    run_job(client, jid)
    view = client.get(f"/api/jobs/{jid}").json()
    assert view["task"] == "keypoint" and "keypoints.json" in view["artifacts"]
    rep = client.get(f"/api/jobs/{jid}/keypoints").json()
    assert rep["box_source"] == "gt" and rep["pck_rule"]["thr"] == 0.1 and "OKS_AP" not in rep["metrics"]
    assert [k["name"] for k in rep["per_keypoint"]] == ["top", "left", "right", "bottom", "centre"]
    assert rep["num_samples"] == snap["counts"]["val"]["images"]
    r = client.get(f"/api/jobs/{jid}/keypoints/samples/0/image")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    assert client.get(f"/api/jobs/{jid}/keypoints/samples/999/image").status_code == 404
    assert "samples" not in client.get(f"/api/jobs/{jid}/keypoints", params={"include_samples": False}).json()

    # inference with boxes, and with the whole image as one box
    weights = str(Path(view["work_dir"]) / "best.pt")
    img = (synthetic_kpt / "images" / "val_0000.png").read_bytes()
    r = client.post("/api/predict", data={"recipe": KPT, "weights": weights, "boxes": json.dumps([[0, 0, 40, 40],
                                                                                                [50, 20, 30, 50]])},
                    files={"file": ("x.png", img, "image/png")})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["task"] == "keypoint" and len(out["keypoints"]) == 2 and not out["whole_image_box"]
    assert [k["name"] for k in out["keypoints"][1]["keypoints"]][-1] == "centre"
    r = client.post("/api/predict", data={"recipe": KPT, "weights": weights},
                    files={"file": ("x.png", img, "image/png")})
    assert r.json()["whole_image_box"] and len(r.json()["keypoints"]) == 1
    for bad in ("5", '[[null, 0, 10, 10]]', '[[0, 0, NaN, 10]]', '[[0, 0, Infinity, 10]]', '[[0, 0, 0, 10]]',
                '[[0, 0, 10]]', '{"a": 1}'):  # a clear 422, never a 500 or NaN points
        r = client.post("/api/predict", data={"recipe": KPT, "weights": weights, "boxes": bad},
                        files={"file": ("x.png", img, "image/png")})
        assert r.status_code == 422 and "boxes is a list" in r.text, (bad, r.status_code, r.text)

    # pre-labelling fills the box-only instance; refused up front for the wrong model or skeleton
    assert client.post(f"/api/annotate/datasets/{ds}/prelabel", json={"recipe": SEG}).status_code == 422
    assert client.post(f"/api/annotate/datasets/{ds}/prelabel", json={"job_id": jid, "mode": "analyze"}
                       ).status_code == 422
    people = client.post("/api/annotate/projects", json={"name": "people", "labels": ["person"], "task": "keypoint",
                                                         "skeleton": "coco_person"}).json()
    wrong = client.post(f"/api/annotate/datasets/{people['datasets'][0]['id']}/prelabel", json={"job_id": jid})
    assert wrong.status_code == 422 and "lacks" in wrong.text
    pre = client.post(f"/api/annotate/datasets/{ds}/prelabel", json={"job_id": jid, "mode": "all", "conf": 0.0})
    assert pre.status_code == 201, pre.text
    run_job(client, pre.json()["id"])
    got = client.get(f"/api/annotate/items/{box_only['id']}").json()
    assert got["item"]["n_pending"] == 1
    assert got["annotations"][0]["attributes"]["kp_state"] == ["pending"] * 5
    r = client.post(f"/api/annotate/datasets/{ds}/pending", json={"accept": True, "item_ids": [box_only["id"]],
                                                                 "min_confidence": 0.0})
    assert r.json()["changed"] == 5
    got = client.get(f"/api/annotate/items/{box_only['id']}").json()
    assert got["item"]["n_pending"] == 0 and got["annotations"][0]["attributes"]["kp_state"] == [""] * 5

    # export, then import into a new dataset of the same images
    r = client.get(f"/api/annotate/datasets/{ds}/export", params={"format": "coco", "all": True})
    assert r.status_code == 200
    data = json.loads(r.content)
    assert data["task"] == "keypoint" and data["categories"][0]["flip_pairs"] == [[2, 3]]
    assert client.get(f"/api/annotate/datasets/{ds}/export", params={"format": "yolo"}).status_code == 422
    ds2 = client.post(f"/api/annotate/projects/{p['id']}/datasets", json={"name": "copy"}).json()["id"]
    client.post(f"/api/annotate/datasets/{ds2}/folder", json={"path": str(synthetic_kpt / "images")})
    imp = client.post(f"/api/annotate/datasets/{ds2}/import", data={"format": "coco"},
                      files={"file": ("k.json", r.content, "application/json")})
    assert imp.status_code == 200 and imp.json()["annotations"] == len(data["annotations"])

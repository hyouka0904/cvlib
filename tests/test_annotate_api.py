"""Annotation API, including the P4 loop: label -> snapshot -> train -> pre-label with the trained model."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from cvlib.scheduler.scheduler import SchedulerConfig  # noqa: E402
from cvlib.server import ServerConfig, create_app  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

ROOT = Path(__file__).resolve().parents[1]
SMOKE = "builtin/recipes/yolox_synthetic_smoke.yaml"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    cfg = ServerConfig(db=str(tmp_path / "s.db"), scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"),
                       run_scheduler=False, static_dir=tmp_path / "no-gui", annotate_dir=tmp_path / "ann")
    with TestClient(create_app(cfg)) as c:
        yield c


def run_job(client, job_id: int, timeout: float = 240) -> dict:
    sch = client.app.state.scheduler
    end = time.time() + timeout
    while time.time() < end and sch.get(job_id).status not in ("done", "failed"):
        sch.tick()
        time.sleep(0.2)
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "done", client.get(f"/api/jobs/{job_id}/log").json()
    return job


def test_projects_items_and_editing(client, synthetic_dataset):
    p = client.post("/api/annotate/projects", json={"name": "shapes", "labels": ["square", "circle"],
                                                     "tags": ["night"]}).json()
    ds = p["datasets"][0]["id"]
    files = [("files", (f.name, f.read_bytes(), "image/jpeg")) for f in sorted((synthetic_dataset / "val").iterdir())]
    assert client.post(f"/api/annotate/datasets/{ds}/upload", files=files).json() == {"added": 4, "skipped": 0}
    names = {f.name for f in (synthetic_dataset / "val").iterdir()}  # label files find the pictures by their names
    assert {i["name"] for i in client.get(f"/api/annotate/datasets/{ds}/items").json()["items"]} == names
    assert client.post(f"/api/annotate/datasets/{ds}/folder", json={"path": "/no/such/dir"}).status_code == 422

    page = client.get(f"/api/annotate/datasets/{ds}/items", params={"limit": 3}).json()
    assert len(page["items"]) == 3 and page["next"]
    iid = page["items"][0]["id"]
    img = client.get(f"/api/annotate/items/{iid}/image")
    assert img.status_code == 200 and len(img.content) > 100
    th = client.get(f"/api/annotate/items/{iid}/image", params={"thumb": 128})
    assert th.status_code == 200 and th.headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/annotate/items/{iid}/image", params={"thumb": 100}).status_code == 422

    body = {"annotations": [{"geometry": [1, 2, 30, 40], "label_id": 1, "attributes": {"occluded": True}},
                            {"shape_type": "tag", "label_id": 1}], "status": "done"}
    saved = client.put(f"/api/annotate/items/{iid}/annotations", json=body).json()
    assert saved["item"]["status"] == "done" and saved["item"]["n_ann"] == 1
    bad = client.put(f"/api/annotate/items/{iid}/annotations", json={"annotations": [{"geometry": [0, 0, 1, 1],
                                                                                       "label_id": 7}]})
    assert bad.status_code == 422
    got = client.get(f"/api/annotate/items/{iid}").json()
    assert got["next"] == page["items"][1]["id"] and got["prev"] is None and len(got["annotations"]) == 2

    assert client.post("/api/annotate/items/status", json={"ids": [page["items"][1]["id"]],
                                                           "status": "done"}).json() == {"changed": 1}
    info = client.get(f"/api/annotate/datasets/{ds}").json()
    assert info["status_counts"]["done"] == 2 and info["items"] == 4
    stats = client.get(f"/api/annotate/datasets/{ds}/stats").json()
    assert stats["labels"][0]["count"] == 1 and stats["tags"][0]["count"] == 1
    assert client.get(f"/api/annotate/datasets/{ds}/checks").json()["totals"] == {}

    exp = client.get(f"/api/annotate/datasets/{ds}/export", params={"format": "coco"})
    assert exp.headers["content-disposition"].endswith('"annotations.json"')
    coco = exp.json()
    assert len(coco["images"]) == 2 and coco["annotations"][0]["attributes"] == {"occluded": True}
    assert client.get(f"/api/annotate/datasets/{ds}/export", params={"format": "yolo"}).content[:2] == b"PK"

    # projects can be renamed and relabelled; datasets and projects can be removed
    assert client.patch(f"/api/annotate/projects/{p['id']}", json={"name": "renamed"}).json()["name"] == "renamed"
    assert client.post(f"/api/annotate/projects/{p['id']}/datasets", json={"name": "b"}).status_code == 201
    assert client.post("/api/annotate/items/delete", json={"ids": [iid]}).json() == {"deleted": 1}
    assert client.get(f"/api/annotate/items/{iid}").status_code == 404
    assert client.delete(f"/api/annotate/projects/{p['id']}").status_code == 204
    assert client.get("/api/annotate/projects").json() == []


def test_label_train_prelabel_loop(client, synthetic_dataset):
    p = client.post("/api/annotate/projects", json={"name": "shapes", "labels": []}).json()
    ds = p["datasets"][0]["id"]
    for split in ("train", "val"):
        r = client.post(f"/api/annotate/datasets/{ds}/folder", json={"path": str(synthetic_dataset / split)})
        assert r.json()["added"] == (12 if split == "train" else 4)
    # "labelling": import the training labels; the val images stay unlabeled
    res = client.post(f"/api/annotate/datasets/{ds}/import", data={"format": "coco"},
                      files={"file": ("train.json", (synthetic_dataset / "train.json").read_bytes())}).json()
    assert res["items"] == 12
    labels = client.get(f"/api/annotate/projects/{p['id']}").json()["labels"]
    assert [lb["name"] for lb in labels] == ["square", "circle", "triangle"]

    snap = client.post(f"/api/annotate/datasets/{ds}/snapshots", json={"val_fraction": 0.25}).json()
    assert snap["counts"]["train"]["images"] == 9
    over = ["schedule.epochs=1", "schedule.warmup_epochs=0", "schedule.no_aug_epochs=0", "data.img_size=128",
            "train.batch=4", "train.eval_interval=1", "postprocess.score_thr=1.0e-6"]
    job = client.post(f"/api/annotate/snapshots/{snap['id']}/train",
                      json={"recipe": SMOKE, "overrides": over}).json()
    assert "num_classes=3" in job["overrides"]
    run_job(client, job["id"])

    pl = client.post(f"/api/annotate/datasets/{ds}/prelabel", json={"job_id": job["id"], "conf": 0.0}).json()
    assert pl["kind"] == "prelabel" and pl["overrides"] == job["overrides"]
    done = run_job(client, pl["id"])
    assert "--db" in done["command"]
    result = client.get(f"/api/jobs/{pl['id']}/result").json()
    assert result["items"] == 4 and result["predictions"] > 0
    page = client.get(f"/api/annotate/datasets/{ds}/items", params={"order": "pending"}).json()["items"]
    assert len(page) == 4 and all(it["status"] == "unlabeled" for it in page)
    # review: accept confident predictions, drop the rest
    client.post(f"/api/annotate/datasets/{ds}/pending", json={"accept": True, "min_confidence": 0.5})
    client.post(f"/api/annotate/datasets/{ds}/pending", json={"accept": False})
    assert client.get(f"/api/annotate/datasets/{ds}").json()["pending"] == 0

    # error analysis on the finished items
    an = client.post(f"/api/annotate/datasets/{ds}/prelabel",
                     json={"job_id": job["id"], "conf": 0.5, "mode": "analyze"}).json()
    run_job(client, an["id"])
    assert client.get(f"/api/jobs/{an['id']}/result").json()["items"] == 12
    assert client.post(f"/api/annotate/datasets/{ds}/prelabel", json={"mode": "x", "recipe": SMOKE}).status_code == 422
    assert client.post(f"/api/annotate/datasets/{ds}/prelabel", json={"job_id": 999}).status_code == 404


def test_finished_images_with_open_predictions_are_counted_and_detectors_need_weights(client, synthetic_dataset):
    p = client.post("/api/annotate/projects", json={"name": "Wild animals", "labels": ["square"]}).json()
    ds = p["datasets"][0]["id"]
    client.post(f"/api/annotate/datasets/{ds}/folder", json={"path": str(synthetic_dataset / "val")})
    ids = [i["id"] for i in client.get(f"/api/annotate/datasets/{ds}/items").json()["items"]]

    def put(item, **ann):
        body = {"annotations": [{"geometry": [1, 2, 30, 40], "label_id": 1, **ann}], "status": "done"}
        assert client.put(f"/api/annotate/items/{item}/annotations", json=body).status_code == 200

    put(ids[0], status="pending", source="model")
    put(ids[1])
    put(ids[2], status="pending", source="model", flag="fp")  # what an error analysis leaves is no open question
    info = client.get(f"/api/annotate/datasets/{ds}").json()
    assert info["pending_done"] == 1 and info["videos"] == 0

    r = client.post(f"/api/annotate/datasets/{ds}/prelabel", json={"recipe": SMOKE})
    assert r.status_code == 422 and "weights" in r.json()["detail"]
    snap = client.post(f"/api/annotate/datasets/{ds}/snapshots", json={"val_fraction": 0.3}).json()
    job = client.post(f"/api/annotate/snapshots/{snap['id']}/train", json={"recipe": SMOKE}).json()
    assert job["name"] == f"Wild animals {Path(SMOKE).stem}"
    assert client.get(f"/api/jobs/{job['id']}").json()["checkpoint"] is None
    best = Path(job["work_dir"]) / "best.pt"
    best.parent.mkdir(parents=True, exist_ok=True)
    best.write_bytes(b"x")
    assert client.get(f"/api/jobs/{job['id']}").json()["checkpoint"] == str(best)


def test_classification_project_snapshot_train_report_and_prelabel(client, synthetic_cls):
    """The GUI flow through the API: classify project, label images, snapshot, queue training on it, read
    the confusion matrix and a misclassified sample, then pre-label the rest from the training job."""
    p = client.post("/api/annotate/projects", json={"name": "colours", "tags": ["red", "green", "blue"],
                                                    "task": "classify"}).json()
    ds = p["datasets"][0]["id"]
    files = sorted((synthetic_cls / "images").glob("train_*.jpg"))
    added = client.post(f"/api/annotate/datasets/{ds}/folder", json={"path": str(synthetic_cls / "images")}).json()
    assert added["added"] == len(files) + 9
    items = {it["name"]: it for it in client.get(f"/api/annotate/datasets/{ds}/items",
                                                 params={"limit": 500}).json()["items"]}
    tag_ids = [t["id"] for t in p["tags"]]
    for k, f in enumerate(files):  # train_0000k has class k % 3
        r = client.put(f"/api/annotate/items/{items[f.name]['id']}/annotations",
                       json={"annotations": [{"shape_type": "tag", "geometry": [], "label_id": tag_ids[k % 3]}],
                             "status": "done"})
        assert r.status_code == 200, r.text
    st = client.get(f"/api/annotate/datasets/{ds}/stats").json()["classification"]
    assert st["counts"]["labeled"] == len(files) and st["counts"]["unlabeled"] == 9
    snap = client.post(f"/api/annotate/datasets/{ds}/snapshots", json={"name": "s1", "val_fraction": 0.25}).json()
    assert snap["counts"]["task"] == "classify"
    detector = client.post(f"/api/annotate/snapshots/{snap['id']}/train", json={"recipe": SMOKE})
    assert detector.status_code == 422 and "classification dataset" in detector.text  # a detector cannot train on it
    job = client.post(f"/api/annotate/snapshots/{snap['id']}/train",
                      json={"recipe": "builtin/recipes/resnet18_cls_synthetic_smoke.yaml",
                            "overrides": ["data.img_size=32", "schedule.epochs=2", "train.batch=8"]})
    assert job.status_code == 201, job.text
    run_job(client, job.json()["id"])
    jid = job.json()["id"]
    assert client.get(f"/api/jobs/{jid}").json()["task"] == "classify"
    rep = client.get(f"/api/jobs/{jid}/classification").json()
    assert [c["name"] for c in rep["classes"]] == ["red", "green", "blue"]
    assert [c["id"] for c in rep["classes"]] == tag_ids
    assert sum(map(sum, rep["confusion"])) == rep["num_samples"] == sum(c["support"] for c in rep["per_class"])
    assert client.get(f"/api/jobs/{jid}/classification/samples/0").status_code == 200
    assert client.get(f"/api/jobs/{jid}/classification/samples/999").status_code == 404
    assert "predictions" not in client.get(f"/api/jobs/{jid}/classification",
                                           params={"include_predictions": False}).json()
    assert {"top1", "macro_f1", "val_loss"} <= set(client.get(f"/api/jobs/{jid}/metrics").json()["names"])
    bad = client.post(f"/api/annotate/datasets/{ds}/prelabel", json={"job_id": jid, "mode": "analyze"})
    assert bad.status_code == 422
    # refused when queued, not when the job runs: a detector, a classifier without weights, unknown classes
    det = client.post(f"/api/annotate/datasets/{ds}/prelabel", json={"recipe": SMOKE})
    assert det.status_code == 422 and "image classifier" in det.text
    cls_recipe = "builtin/recipes/resnet18_cls_synthetic_smoke.yaml"
    nw = client.post(f"/api/annotate/datasets/{ds}/prelabel", json={"recipe": cls_recipe})
    assert nw.status_code == 422 and "weights" in nw.text
    other = client.post("/api/annotate/projects", json={"name": "o", "tags": ["cat", "dog", "bird"],
                                                        "task": "classify"}).json()
    unk = client.post(f"/api/annotate/datasets/{other['datasets'][0]['id']}/prelabel", json={"job_id": jid})
    assert unk.status_code == 422 and "not classes of this project" in unk.text
    boxes = client.post("/api/annotate/projects", json={"name": "b", "labels": ["red"]}).json()
    wrong = client.post(f"/api/annotate/datasets/{boxes['datasets'][0]['id']}/prelabel", json={"job_id": jid})
    assert wrong.status_code == 422 and "labels boxes" in wrong.text
    pre = client.post(f"/api/annotate/datasets/{ds}/prelabel", json={"job_id": jid, "mode": "unlabeled", "conf": 0})
    assert pre.status_code == 201, pre.text
    run_job(client, pre.json()["id"])
    pending = [client.get(f"/api/annotate/items/{items[f'val_{k:05d}.jpg']['id']}").json()["annotations"]
               for k in range(9)]
    assert all(len(a) == 1 and a[0]["status"] == "pending" and a[0]["shape_type"] == "tag" for a in pending)
    done = client.get(f"/api/annotate/items/{items[files[0].name]['id']}").json()["annotations"]
    assert [a["status"] for a in done] == ["accepted"]  # labelled images untouched

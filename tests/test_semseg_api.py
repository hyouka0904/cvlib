"""Semantic segmentation through the server: project, masks, readiness, snapshot, training job, report and
samples, pre-labelling, accepting predictions, export and import."""

from __future__ import annotations

import base64
import io
import json
import zipfile
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from cvlib.scheduler.scheduler import SchedulerConfig  # noqa: E402
from cvlib.server import ServerConfig, create_app  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

SEG = "builtin/recipes/resnet18_seg_synthetic_smoke.yaml"
DET = "builtin/recipes/yolox_synthetic_smoke.yaml"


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


def get_mask(client, item_id: int, layer: str = "label") -> np.ndarray:
    r = client.get(f"/api/annotate/items/{item_id}/mask", params={"layer": layer})
    assert r.status_code == 200, r.text
    w, h = int(r.headers["x-width"]), int(r.headers["x-height"])
    return np.frombuffer(zlib.decompress(r.content), np.uint8).reshape(h, w)


def put_mask(client, item_id: int, m: np.ndarray, layer: str = "label", status: str | None = None):
    params = {"layer": layer, **({"status": status} if status else {})}
    return client.put(f"/api/annotate/items/{item_id}/mask", params=params, content=zlib.compress(m.tobytes()))


def test_label_train_report_prelabel_export(client, synthetic_seg):
    p = client.post("/api/annotate/projects", json={"name": "shapes", "labels": ["background", "square", "disc"],
                                                    "task": "semantic_seg"}).json()
    assert p["task"] == "semantic_seg" and [lb["id"] for lb in p["labels"]] == [1, 2, 3]
    ds = p["datasets"][0]["id"]
    assert client.post(f"/api/annotate/datasets/{ds}/folder", json={"path": str(synthetic_seg / "images")}).json()[
        "added"] == 24
    items = {it["name"]: it for it in client.get(f"/api/annotate/datasets/{ds}/items",
                                                 params={"limit": 500}).json()["items"]}
    lut = np.zeros(256, np.uint8)
    lut[[1, 2, 5]] = [1, 2, 3]  # synthetic ids -> project ids
    train = json.loads((synthetic_seg / "train.json").read_text())
    for im in train["images"]:
        it = items[Path(im["file_name"]).name]
        m = lut[cv2.imread(str(synthetic_seg / im["mask_file"]), cv2.IMREAD_UNCHANGED)]
        r = put_mask(client, it["id"], m, status="done")
        assert r.status_code == 200, r.text
    first = items["train_0000.jpg"]
    assert get_mask(client, first["id"]).shape == (first["height"], first["width"])
    empty = items["val_0000.jpg"]
    r = client.get(f"/api/annotate/items/{empty['id']}/mask")
    assert r.headers["x-exists"] == "0" and not get_mask(client, empty["id"]).any()
    # refused: wrong size, unknown value, not zlib, a box on a segmentation project
    assert client.put(f"/api/annotate/items/{first['id']}/mask", content=zlib.compress(b"\0" * 7)).status_code == 422
    assert put_mask(client, first["id"], np.full((first["height"], first["width"]), 9, np.uint8)).status_code == 422
    assert client.put(f"/api/annotate/items/{first['id']}/mask", content=b"nope").status_code == 422
    assert client.put(f"/api/annotate/items/{first['id']}/annotations",
                      json={"annotations": [{"label_id": 1, "geometry": [0, 0, 4, 4]}]}).status_code == 422
    png = client.get(f"/api/annotate/items/{first['id']}/mask.png", params={"color": True})
    assert png.status_code == 200 and cv2.imdecode(np.frombuffer(png.content, np.uint8), -1).ndim == 3

    st = client.get(f"/api/annotate/datasets/{ds}/stats").json()["segmentation"]
    assert st["counts"]["valid"] == 15 and st["counts"]["all_ignore"] == 3 and st["counts"]["unlabeled"] == 6
    snap = client.post(f"/api/annotate/datasets/{ds}/snapshots", json={"name": "s1", "val_fraction": 0.25}).json()
    assert snap["counts"]["task"] == "semantic_seg"
    det = client.post(f"/api/annotate/snapshots/{snap['id']}/train", json={"recipe": DET})
    assert det.status_code == 422 and "semantic segmentation dataset" in det.text
    job = client.post(f"/api/annotate/snapshots/{snap['id']}/train",
                      json={"recipe": SEG, "overrides": ["data.img_size=64", "schedule.epochs=2", "train.batch=6"]})
    assert job.status_code == 201, job.text
    jid = job.json()["id"]
    run_job(client, jid)
    view = client.get(f"/api/jobs/{jid}").json()
    assert view["task"] == "semantic_seg"
    assert "segmentation.json" in view["artifacts"] and "errors.json" not in view["artifacts"]
    rep = client.get(f"/api/jobs/{jid}/segmentation").json()
    assert [c["id"] for c in rep["classes"]] == [1, 2, 3] and {"mIoU", "pixel_acc", "val_loss"} <= set(rep["metrics"])
    assert rep["num_samples"] == snap["counts"]["val"]["images"]
    for kind in ("image", "gt", "pred", "error", "overlay"):
        r = client.get(f"/api/jobs/{jid}/segmentation/samples/0/{kind}")
        assert r.status_code == 200 and r.headers["content-type"] == "image/png", (kind, r.text)
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape[:2] == (rep["samples"][0]["height"], rep["samples"][0]["width"])
    assert client.get(f"/api/jobs/{jid}/segmentation/samples/99/gt").status_code == 404
    assert client.get(f"/api/jobs/{jid}/segmentation/samples/0/nope").status_code == 422
    assert client.get(f"/api/jobs/{jid}/classification").status_code == 404
    assert "samples" not in client.get(f"/api/jobs/{jid}/segmentation", params={"include_samples": False}).json()

    # the inference card: a class mask summary and a colour preview at the image's size
    weights = str(Path(client.get(f"/api/jobs/{jid}").json()["work_dir"]) / "best.pt")
    img = (synthetic_seg / "images" / "val_0000.jpg").read_bytes()
    r = client.post("/api/predict", data={"recipe": SEG, "weights": weights},
                    files={"file": ("x.jpg", img, "image/jpeg")})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["task"] == "semantic_seg" and out["detections"] == []

    color = cv2.imdecode(np.frombuffer(base64.b64decode(out["segmentation"]["color_png"]), np.uint8), -1)
    assert color.shape[:2] == (out["height"], out["width"])
    assert client.post("/api/predict", data={"recipe": SEG},
                       files={"file": ("x.jpg", img, "image/jpeg")}).status_code == 422  # no weights

    # pre-labelling: refused up front for the wrong kind of model, an analysis or no weights
    assert client.post(f"/api/annotate/datasets/{ds}/prelabel", json={"recipe": DET}).status_code == 422
    assert client.post(f"/api/annotate/datasets/{ds}/prelabel", json={"recipe": SEG}).status_code == 422
    assert client.post(f"/api/annotate/datasets/{ds}/prelabel",
                       json={"job_id": jid, "mode": "analyze"}).status_code == 422
    boxes = client.post("/api/annotate/projects", json={"name": "b", "labels": ["square"]}).json()
    wrong = client.post(f"/api/annotate/datasets/{boxes['datasets'][0]['id']}/prelabel", json={"job_id": jid})
    assert wrong.status_code == 422 and "semantic segmentation model" in wrong.text
    part = items["val_0001.jpg"]
    manual = np.zeros((part["height"], part["width"]), np.uint8)
    manual[:6] = 3
    put_mask(client, part["id"], manual)
    pre = client.post(f"/api/annotate/datasets/{ds}/prelabel", json={"job_id": jid, "mode": "all", "conf": 0.0})
    assert pre.status_code == 201, pre.text
    run_job(client, pre.json()["id"])
    pend = get_mask(client, part["id"], "pending")
    assert (pend[:6] == 0).all() and (pend[6:] > 0).all()
    assert client.get(f"/api/annotate/items/{part['id']}").json()["item"]["n_pending"] == 1
    r = client.post(f"/api/annotate/datasets/{ds}/pending", json={"accept": True, "item_ids": [part["id"]]})
    assert r.json()["changed"] == 1
    merged = get_mask(client, part["id"])
    assert (merged[:6] == 3).all() and np.array_equal(merged[6:], pend[6:])
    other = items["val_0002.jpg"]
    assert client.get(f"/api/annotate/items/{other['id']}").json()["item"]["n_pending"] == 1  # not accepted
    assert client.post(f"/api/annotate/datasets/{ds}/pending", json={"accept": False}).json()["changed"] >= 1
    assert client.get(f"/api/annotate/items/{other['id']}").json()["item"]["n_pending"] == 0

    # export, then import into a new dataset of the same images
    r = client.get(f"/api/annotate/datasets/{ds}/export", params={"format": "masks", "all": True})
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert "classes.json" in z.namelist() and "masks/train_0000.png" in z.namelist()
    assert client.get(f"/api/annotate/datasets/{ds}/export", params={"format": "coco"}).status_code == 422
    ds2 = client.post(f"/api/annotate/projects/{p['id']}/datasets", json={"name": "copy"}).json()["id"]
    client.post(f"/api/annotate/datasets/{ds2}/folder", json={"path": str(synthetic_seg / "images")})
    imp = client.post(f"/api/annotate/datasets/{ds2}/import", data={"format": "masks"},
                      files={"file": ("masks.zip", r.content, "application/zip")})
    assert imp.status_code == 200 and imp.json()["items"] == len([n for n in z.namelist() if n.startswith("masks/")])
    it2 = {it["name"]: it for it in client.get(f"/api/annotate/datasets/{ds2}/items",
                                               params={"limit": 500}).json()["items"]}
    assert np.array_equal(get_mask(client, it2["train_0000.jpg"]["id"]), get_mask(client, first["id"]))


def test_mask_png_of_an_unreadable_image(client, tmp_path):
    """Its size is unknown, so there is no empty mask to draw: this ended in a 500."""
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "x.png").write_bytes(b"not an image")
    p = client.post("/api/annotate/projects", json={"name": "m", "labels": ["a", "b"], "task": "semantic_seg"}).json()
    ds = p["datasets"][0]["id"]
    client.post(f"/api/annotate/datasets/{ds}/folder", json={"path": str(tmp_path / "bad")})
    item = client.get(f"/api/annotate/datasets/{ds}/items").json()["items"][0]
    r = client.get(f"/api/annotate/items/{item['id']}/mask.png")
    assert r.status_code == 422 and "x.png" in r.text

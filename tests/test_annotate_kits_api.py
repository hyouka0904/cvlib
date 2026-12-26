"""Panoptic segments, masks of video objects and smart shapes through the server."""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from cvlib.imageio import imwrite  # noqa: E402
from cvlib.scheduler.scheduler import SchedulerConfig  # noqa: E402
from cvlib.server import ServerConfig, create_app  # noqa: E402

A = "/api/annotate"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    cfg = ServerConfig(db=str(tmp_path / "s.db"), scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"),
                       run_scheduler=False, static_dir=tmp_path / "no-gui", annotate_dir=tmp_path / "ann")
    with TestClient(create_app(cfg)) as c:
        yield c


def new(client, task, labels, folder):
    p = client.post(f"{A}/projects", json={"name": task, "task": task, "labels": labels, "dataset": "d"}).json()
    ds = p["datasets"][0]["id"]
    r = client.post(f"{A}/datasets/{ds}/folder", json={"path": str(folder)})
    assert r.status_code == 200, r.text
    return p, ds, client.get(f"{A}/datasets/{ds}/items").json()["items"]


@pytest.fixture
def pictures(tmp_path):
    out = tmp_path / "pics"
    out.mkdir()
    for i in range(2):
        assert imwrite(str(out / f"{i}.png"), np.full((40, 60, 3), 60 + i, np.uint8))
    return out


def test_boxes_alone_do_not_train_outlines_and_unknown_weights_are_refused(client, pictures):
    _, ds, items = new(client, "detect", ["a"], pictures)
    for it in items:
        client.put(f"{A}/items/{it['id']}/annotations", json={"annotations": [
            {"shape_type": "bbox", "geometry": [5, 5, 20, 20], "label_id": 1}], "status": "done"})
    snap = client.post(f"{A}/datasets/{ds}/snapshots", json={"val_fraction": 0.5}).json()
    train = f"{A}/snapshots/{snap['id']}/train"
    r = client.post(train, json={"recipe": "builtin/recipes/yolox_seg_synthetic_smoke.yaml"})
    assert r.status_code == 422 and "only boxes" in r.json()["detail"]
    r = client.post(train, json={"recipe": "builtin/recipes/yolox_synthetic_smoke.yaml", "weights": "yolox_ss"})
    assert r.status_code == 422 and "yolox_s" in r.json()["detail"]
    r = client.post(train, json={"recipe": "builtin/recipes/yolox_synthetic_smoke.yaml"})
    assert r.status_code == 201, r.text


@pytest.fixture
def film(tmp_path):
    import cv2

    out = tmp_path / "films"
    out.mkdir()
    w = cv2.VideoWriter(str(out / "a.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(6):
        w.write(np.full((48, 64, 3), 40 * i, np.uint8))
    w.release()
    return out


def body(*masks):
    return zlib.compress(b"".join(m.tobytes() for m in masks))


def test_segments(client, pictures):
    p, ds, items = new(client, "panoptic", [{"name": "cat"}, {"name": "sky", "isthing": False}], pictures)
    cat, sky = (lb["id"] for lb in p["labels"])
    assert [lb["isthing"] for lb in p["labels"]] == [True, False]
    url = f"{A}/items/{items[0]['id']}/segments"
    label, waiting = np.zeros((40, 60), np.uint8), np.zeros((40, 60), np.uint8)
    label[:10], label[20:30, :20], waiting[20:30] = 1, 2, 3
    r = client.put(url, params={"segments": json.dumps({1: sky, 2: cat, 3: cat}), "status": "in_progress"},
                   content=body(label, waiting))
    assert r.status_code == 200 and (r.json()["n_ann"], r.json()["n_pending"]) == (2, 1)
    got = client.get(f"{A}/items/{items[0]['id']}").json()
    assert {a["geometry"][0]: a["status"] for a in got["annotations"]} == {1: "accepted", 2: "accepted", 3: "pending"}
    r = client.get(f"{A}/items/{items[0]['id']}/mask", params={"layer": "pending"})
    m = np.frombuffer(zlib.decompress(r.content), np.uint8).reshape(40, 60)
    assert (m[20:30, 20:] == 3).all() and not m[20:30, :20].any()  # never under a confirmed segment
    assert client.get(f"{A}/items/{items[0]['id']}/mask.png?color=true").status_code == 200
    for params, data in (({"segments": "[]"}, body(label, waiting)), ({"segments": "{}"}, body(label)),
                         ({"segments": "{}"}, b"x"), ({"segments": "{}"}, body(label, waiting))):
        assert client.put(url, params=params, content=data).status_code == 422
    assert client.post(f"{A}/datasets/{ds}/pending", json={"accept": True}).json() == {"changed": 1}
    st = client.get(f"{A}/datasets/{ds}/stats").json()["readiness"]
    assert st["total"] == 2 and {x["key"]: x["count"] for x in st["rows"]}["not_done"] == 1


def test_video_masks(client, film):
    p, ds, items = new(client, "vos", [], film)
    it = items[0]["id"]
    url = f"{A}/items/{it}/frame/0/mask"
    r = client.get(url)
    assert r.headers["x-state"] == "" and not any(zlib.decompress(r.content))
    q = {"item_id": it, "frame": 0, "direction": "both"}
    r = client.post(f"{A}/datasets/{ds}/prelabel", json=q)
    assert r.status_code == 422 and "no confirmed mask" in r.json()["detail"]
    m = np.zeros((48, 64), np.uint8)
    m[5:20, 5:20] = 1
    assert client.put(url, content=body(m)).json()["n_ann"] == 1
    assert client.get(url).headers["x-state"] == "confirmed"
    r = client.post(f"{A}/datasets/{ds}/prelabel", json=q)
    assert r.status_code == 201, r.text
    job = client.app.state.scheduler.get(r.json()["id"])
    assert Path(job.recipe).stem == "stcn_davis"
    args = list(job.extra_args)
    assert args[args.index("--item"):] == ["--item", str(it), "--frame", "0", "--direction", "both"]
    # what the job stores, reviewed from the page
    from cvlib.annotate import AnnotationStore

    store = AnnotationStore(client.app.state.scheduler.Session, film.parent / "ann")
    for f in range(1, 6):
        assert store.save_frame_mask(it, f, m, confirmed=False)
    got = client.get(f"{A}/items/{it}/mask-frames").json()
    assert [f["state"] for f in got["frames"]] == ["confirmed"] + ["propagated"] * 5 and got["objects"] == [1]
    assert client.post(f"{A}/items/{it}/mask-frames", json={"accept": True, "end": 2}).json() == {"changed": 2}
    assert client.post(f"{A}/datasets/{ds}/pending", json={"accept": False}).json() == {"changed": 3}
    assert client.delete(f"{A}/items/{it}/frame/2/mask").json()["n_ann"] == 2
    assert client.put(f"{A}/items/{it}/frame/99/mask", content=body(m)).status_code == 422
    assert client.get(f"{A}/items/{it}/frame/99/mask").status_code == 422


def test_smart_shapes(client, pictures, film, monkeypatch):
    from cvlib.assist.sam import SamAssistant

    seen = []

    def segment(self, key, read, points, box=None):
        img = read()
        seen.append((key, points, box, int(img.mean())))
        m = np.zeros(img.shape[:2], bool)
        m[10:20, 20:40] = True
        return m, 0.9

    monkeypatch.setattr(SamAssistant, "segment", segment)
    p, ds, items = new(client, "detect", ["a"], pictures)
    url = f"{A}/items/{items[0]['id']}/assist"
    click = {"points": [[25, 15, 1]]}
    r = client.post(url, json={**click, "shape": "bbox"}).json()
    assert r["score"] == 0.9 and np.allclose(r["geometry"], [20, 10, 20, 10], atol=1)
    r = client.post(url, json={**click, "shape": "polygon"}).json()
    assert len(r["geometry"]) >= 8
    r = client.post(url, json={**click, "shape": "rotated_box"}).json()
    assert len(r["geometry"]) == 5
    r = client.post(url, json=click)
    assert sum(zlib.decompress(r.content)) == 200 and r.headers["x-score"] == "0.9000"
    assert client.post(url, json={**click, "shape": "star"}).status_code == 422
    assert client.post(url, json={**click, "frame": 3}).status_code == 422
    _, _, videos = new(client, "vos", [], film)
    url = f"{A}/items/{videos[0]['id']}/assist"
    for f in (0, 3):
        assert client.post(url, json={**click, "frame": f}).status_code == 200
    assert seen[-1][0] != seen[-2][0] and seen[-1][3] > seen[-2][3] + 50  # another frame, encoded on its own


def test_a_model_of_another_task_is_refused(client, pictures):
    _, ds, _ = new(client, "ocr", [], pictures)
    r = client.post(f"{A}/datasets/{ds}/prelabel", json={"recipe": "builtin/recipes/rotated_fcos_synthetic_smoke.yaml",
                                                          "weights": "x.pt"})
    assert r.status_code == 422 and "the project for ocr" in r.json()["detail"]
    r = client.post(f"{A}/datasets/{ds}/prelabel", json={"recipe": "builtin/recipes/crnn_synthetic_smoke.yaml"})
    assert r.status_code == 422 and "needs trained weights" in r.json()["detail"]
    r = client.post(f"{A}/datasets/{ds}/prelabel", json={"recipe": "builtin/recipes/crnn_synthetic_smoke.yaml",
                                                          "weights": "x.pt", "mode": "analyze"})
    assert r.status_code == 422

"""Video annotation: frames, keyframe tracks, export and snapshots of videos, the schema upgrade."""

from __future__ import annotations

import json
import shutil
import sqlite3
import zipfile
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest

from cvlib.annotate import AnnotationStore
from cvlib.annotate.formats import export
from cvlib.annotate.video import FrameReader, annotated_frames, is_outside, link_tracks, shapes_at, video_info
from cvlib.data.coco import COCODetection

N, W, H = 30, 64, 48


def make_video(path: Path, n: int = N) -> Path:
    """An MJPG video whose frame i is filled with grey level 8 * i (readable back to within JPEG error)."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (W, H))
    for i in range(n):
        writer.write(np.full((H, W, 3), 8 * i % 256, np.uint8))
    writer.release()
    return path


def level(img) -> int:
    return round(float(img.mean()) / 8)


@pytest.fixture
def video(tmp_path) -> Path:
    return make_video(tmp_path / "clip.avi")


def key(track, frame, x, y, w=10, h=10, label=1, **attrs):
    return {"shape_type": "bbox", "geometry": [x, y, w, h], "label_id": label, "track_id": track, "frame": frame,
            "attributes": attrs}


def test_video_info_and_frames(video):
    assert video_info(video) == (W, H, N, 10.0)
    reader = FrameReader(keep=1)
    for f in (0, 1, 2, 7, 3, 29, 12, 13):  # forward steps, short skips and seeks
        assert level(reader.read(video, f)) == f
    assert reader.read(video, N + 5) is None
    assert level(reader.read(video, 3)) == 3  # after a failed read the position is unknown: seek
    reader.close()


def test_interpolation_and_outside():
    anns = [key(1, 0, 0, 0), key(1, 10, 20, 10, w=20), key(1, 20, 0, 0, _outside=True), key(1, 25, 5, 5),
            {"shape_type": "bbox", "geometry": [1, 1, 4, 4], "label_id": 2, "frame": 3},  # untracked: frame 3 only
            {"shape_type": "tag", "geometry": [], "label_id": 1, "frame": 0}]
    at = lambda f: shapes_at(anns, f)  # noqa: E731
    anns[0]["flag"] = "fn"  # a flag marks its keyframe, not the frames interpolated from it
    assert at(0)[0]["flag"] == "fn" and at(5)[0]["flag"] == ""
    assert at(5)[0]["geometry"] == [10, 5, 15, 10] and at(5)[0]["source"] == "interpolated"
    assert at(10)[0]["geometry"] == [20, 10, 20, 10] and "source" not in at(10)[0]  # the keyframe itself
    assert at(15)[0]["geometry"] == [20, 10, 20, 10]  # the next keyframe is "outside": hold, do not move
    assert at(20) == [] and at(24) == []
    assert at(29)[0]["geometry"] == [5, 5, 10, 10]  # back in view, held to the end
    assert len(at(3)) == 2 and len(at(4)) == 1
    assert annotated_frames(anns, N, step=10) == [0, 3, 10, 25]
    assert annotated_frames(anns, N, step=4) == [0, 3, 4, 8, 10, 12, 16, 25, 28]


def test_store_export_and_snapshot(tmp_path, video):
    store = AnnotationStore(tmp_path / "a.db", files_dir=tmp_path / "files")
    p = store.create_project("v", ["car", "person"])
    ds = store.create_dataset(p["id"], "d")["id"]
    assert store.add_files(ds, [video, make_video(tmp_path / "b.avi", 12)]) == 2
    items = store.list_items(ds)["items"]
    assert [(i["kind"], i["frames"], i["width"]) for i in items] == [("video", N, W), ("video", 12, W)]
    vid = items[0]["id"]
    with pytest.raises(ValueError, match="outside the item"):
        store.save_annotations(vid, [key(1, N, 0, 0)])
    res = store.save_annotations(vid, [key(1, 0, 0, 0), key(1, 20, 40, 20), key(1, 25, 0, 0, _outside=True),
                                       key(2, 5, 30, 30, label=2)], status="done")
    assert res["item"]["n_ann"] == 3  # the outside marker is not an object
    store.save_annotations(items[1]["id"], [key(1, 0, 2, 2)], status="done")

    coco = store.coco(ds, absolute=False, frame_step=10)
    frames = sorted((im["video"], im["frame"]) for im in coco["images"])
    assert frames == [("b.avi", 0), ("b.avi", 10), ("clip.avi", 0), ("clip.avi", 5), ("clip.avi", 10),
                      ("clip.avi", 20)]
    f10 = next(im for im in coco["images"] if im["video"] == "clip.avi" and im["frame"] == 10)
    boxes = sorted(a["bbox"] for a in coco["annotations"] if a["image_id"] == f10["id"])
    assert boxes == [[20, 10, 10, 10], [30, 30, 10, 10]]  # car interpolated halfway, person held
    assert len({a["id"] for a in coco["annotations"]}) == len(coco["annotations"])
    assert all("_outside" not in a["attributes"] for a in coco["annotations"])

    data, name = export(store, ds, "yolo", frame_step=10)
    z = zipfile.ZipFile(BytesIO(data))
    assert name == "yolo.zip" and "images/clip.avi/000010.jpg" in z.namelist()
    assert "labels/clip.avi/000010.txt" in z.namelist()
    assert level(cv2.imdecode(np.frombuffer(z.read("images/clip.avi/000010.jpg"), np.uint8), 1)) == 10
    data, name = export(store, ds, "coco", frame_step=10)
    assert name == "coco.zip" and "annotations.json" in zipfile.ZipFile(BytesIO(data)).namelist()

    snap = store.snapshot(ds, val_fraction=0.5, frame_step=10)
    train = json.loads((Path(snap["path"]) / "train.json").read_text())
    val = json.loads((Path(snap["path"]) / "val.json").read_text())
    assert {im["video"] for im in train["images"]}.isdisjoint({im["video"] for im in val["images"]})
    for part in (train, val):
        for im in part["images"]:
            assert level(cv2.imread(im["file_name"])) == im["frame"]
    data_set = COCODetection(Path(snap["path"]) / "train.json", "/")
    assert len(data_set) == len(train["images"])


def test_old_database_gets_new_columns(tmp_path):
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE ann_items (id INTEGER PRIMARY KEY, dataset_id INTEGER, kind VARCHAR(10), path TEXT,"
                " name TEXT, width INTEGER, height INTEGER, status VARCHAR(20), n_ann INTEGER, n_pending INTEGER,"
                " fp INTEGER, fn INTEGER, updated_at FLOAT)")
    con.execute("INSERT INTO ann_items VALUES (1, 1, 'image', '/x.jpg', 'x.jpg', 4, 3, 'done', 0, 0, 0, 0, 0)")
    con.commit()
    con.close()
    store = AnnotationStore(db, files_dir=tmp_path / "f")
    assert store.get_item(1)["frames"] == 0 and store.get_item(1)["fps"] == 0.0
    AnnotationStore(db, files_dir=tmp_path / "f")  # a second open finds nothing to add


def test_frame_api(tmp_path, monkeypatch, video):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from cvlib.scheduler.scheduler import SchedulerConfig
    from cvlib.server import ServerConfig, create_app

    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    cfg = ServerConfig(db=str(tmp_path / "s.db"), scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"),
                       run_scheduler=False, static_dir=tmp_path / "no-gui", annotate_dir=tmp_path / "ann")
    with TestClient(create_app(cfg)) as c:
        c.post("/api/annotate/projects", json={"name": "v", "labels": ["car"], "tags": []})
        ds = c.get("/api/annotate/projects").json()[0]["datasets"][0]["id"]
        with video.open("rb") as f:
            up = c.post(f"/api/annotate/datasets/{ds}/upload", files=[("files", ("clip.avi", f))]).json()
        assert up["added"] == 1
        item = c.get(f"/api/annotate/datasets/{ds}/items").json()["items"][0]
        assert item["kind"] == "video" and item["frames"] == N
        r = c.get(f"/api/annotate/items/{item['id']}/frame/17")
        assert r.headers["content-type"] == "image/jpeg"
        assert level(cv2.imdecode(np.frombuffer(r.content, np.uint8), 1)) == 17
        thumb = cv2.imdecode(np.frombuffer(c.get(f"/api/annotate/items/{item['id']}/frame/3?thumb=128").content,
                                           np.uint8), 1)
        assert max(thumb.shape[:2]) == W  # smaller than 128 already: not enlarged
        assert c.get(f"/api/annotate/items/{item['id']}/frame/{N}").status_code == 404
        assert c.get(f"/api/annotate/items/{item['id']}/image?thumb=128").status_code == 200
        saved = c.put(f"/api/annotate/items/{item['id']}/annotations",
                      json={"annotations": [key(1, 0, 0, 0), key(1, 10, 10, 0)], "status": "done"}).json()
        assert saved["item"]["n_ann"] == 2
        snap = c.post(f"/api/annotate/datasets/{ds}/snapshots", json={"val_fraction": 0, "frame_step": 7}).json()
        assert snap["counts"]["train"]["images"] == len(annotated_frames([key(1, 0, 0, 0), key(1, 10, 10, 0)], N, 7))


def test_link_tracks():
    def det(x, label=1, score=0.9):
        return {"shape_type": "bbox", "geometry": [x, 0, 10, 10], "label_id": label, "confidence": score,
                "attributes": {}}
    out = link_tracks([(0, [det(0), det(50)]),
                       (5, [det(2), det(52, label=2)]),  # 50 changes label: its track ends, a new one starts
                       (10, [det(4, score=0.15), det(54, label=2)]),  # half hidden: a weak box continues a track
                       (15, [det(90, score=0.15)]),  # missed once; and a weak box alone starts nothing
                       (20, [det(8), det(120)]),  # 120 is seen a single time
                       (25, [det(10)])], first_id=7)
    by = {}
    for a in out:
        by.setdefault(a["track_id"], []).append((a["frame"], is_outside(a)))
    assert by == {7: [(0, False), (5, False), (10, False), (20, False), (25, False)], 8: [(0, False), (5, True)],
                  9: [(5, False), (10, False), (15, True)]}
    assert [a["geometry"][0] for a in shapes_at(out, 15)] == [6]  # in between: interpolated
    assert link_tracks([]) == [] == link_tracks([(0, []), (5, [])])


def test_link_tracks_keeps_the_objects_apart():
    """Against known truth: objects that cross and hide behind a bar, with missed and false detections."""
    from cvlib.tracking.metrics import evaluate
    from cvlib.tracking.mot import FrameBoxes, SequenceTracks, from_synthetic
    from cvlib.tracking.synthetic import SyntheticSequence, simulate_detections

    truth, found = [], []
    for seed in range(3):
        seq = SyntheticSequence(seed, 240)
        dets, gt, frames = simulate_detections(seq, seed, miss=0.1), from_synthetic(seq), range(0, 240, 5)
        out = link_tracks([(f, [{"geometry": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "label_id": int(n),
                                 "confidence": float(s), "attributes": {}}
                                for b, s, n in zip(dets[f].boxes, dets[f].scores, dets[f].labels)]) for f in frames],
                          fps=seq.fps)
        g, p = SequenceTracks(len(frames)), SequenceTracks(len(frames))
        for i, f in enumerate(frames):
            g.data[i] = gt.at(f)
            if shapes := shapes_at(out, f):
                boxes = np.array([a["geometry"] for a in shapes], float)
                boxes[:, 2:] += boxes[:, :2]
                p.data[i] = FrameBoxes(np.array([a["track_id"] for a in shapes]), boxes,
                                       np.array([a["label_id"] + 1 for a in shapes]), np.ones(len(shapes)))
        truth.append(g)
        found.append(p)
    r = evaluate(truth, found)["all"]
    assert r["IDF1"] > 0.7 and r["IDSW"] <= 5


def test_prelabel_video(tmp_path, video):
    from cvlib.annotate.prelabel import prelabel

    root = Path(__file__).resolve().parents[1]
    store = AnnotationStore(tmp_path / "a.db", files_dir=tmp_path / "files")
    p = store.create_project("v", ["square", "circle", "triangle"])
    ds = store.create_dataset(p["id"], "clips")["id"]
    store.add_files(ds, [video])
    it = store.list_items(ds)["items"][0]
    store.save_annotations(it["id"], [key(3, 0, 1, 1)])  # a person's track survives and keeps its id
    over = ["num_classes=3", "data.img_size=64", "postprocess.score_thr=1.0e-6"]
    out = prelabel(store, ds, root / "configs/recipes/yolox_synthetic_smoke.yaml", None, conf=0.0,
                   mode="all", device="cpu", overrides=over, video_step=10)
    assert out["videos"] == 1 and out["tracks"] > 0, out
    anns = store.get_annotations(it["id"])
    model = [a for a in anns if a["source"] == "model"]
    assert {a["frame"] for a in model} <= {0, 10, 20}
    assert all(a["status"] == "pending" and a["track_id"] > 3 for a in model)
    assert [a for a in anns if a["source"] != "model"][0]["track_id"] == 3
    # running again replaces the predictions instead of piling them up
    again = prelabel(store, ds, root / "configs/recipes/yolox_synthetic_smoke.yaml", None, conf=0.0,
                     mode="all", device="cpu", overrides=over, video_step=10)
    # (a randomly initialised model: the numbers differ between runs, the bookkeeping must not)
    anns = store.get_annotations(it["id"])
    model = [a for a in anns if a["source"] == "model"]
    assert len(anns) - len(model) == 1
    assert len({a["track_id"] for a in model}) == again["tracks"]
    assert sum(1 for a in model if not is_outside(a)) == again["predictions"]


def test_export_mot(tmp_path, video):
    store = AnnotationStore(tmp_path / "a.db", files_dir=tmp_path / "files")
    p = store.create_project("mot", ["car", "person"])
    ds = store.create_dataset(p["id"], "clips")["id"]
    store.add_files(ds, [video])
    it = store.list_items(ds)["items"][0]
    store.save_annotations(it["id"], [key(4, 0, 0, 0), key(4, 2, 4, 0), key(4, 3, 4, 0, _outside=True),
                                      {**key(None, 5, 9, 9, label=2)}], status="done")
    data, name = export(store, ds, "mot")
    z = zipfile.ZipFile(BytesIO(data))
    stem = Path(it["name"]).stem
    gt = z.read(f"{stem}/gt/gt.txt").decode().splitlines()
    assert gt == ["1,4,0.00,0.00,10.00,10.00,1,1,1", "2,4,2.00,0.00,10.00,10.00,1,1,1",
                  "3,4,4.00,0.00,10.00,10.00,1,1,1", "6,5,9.00,9.00,10.00,10.00,1,2,1"]
    ini = z.read(f"{stem}/seqinfo.ini").decode()
    assert f"seqLength={N}" in ini and "frameRate=10" in ini and f"imWidth={W}" in ini
    assert z.read("labels.txt").decode().split() == ["car", "person"]
    # YOLO exports carry a data.yaml with the class names
    yolo = zipfile.ZipFile(BytesIO(export(store, ds, "yolo")[0]))
    assert 'names: ["car", "person"]' in yolo.read("data.yaml").decode()

    # a removed label leaves the export; a second clip of the same name gets its own folder
    store.update_project(p["id"], labels=[store.get_project(p["id"])["labels"][0]])
    other = tmp_path / "b"
    other.mkdir()
    shutil.copy(video, other / Path(video).name)
    store.add_files(ds, [other / Path(video).name])
    it2 = store.list_items(ds)["items"][1]
    store.save_annotations(it2["id"], [key(1, 0, 1, 1)], status="done")
    z = zipfile.ZipFile(BytesIO(export(store, ds, "mot")[0]))
    assert z.read(f"{stem}/gt/gt.txt").decode().splitlines()[-1] == "3,4,4.00,0.00,10.00,10.00,1,1,1"
    gt2 = z.read(f"{stem}-2/gt/gt.txt").decode().splitlines()
    assert gt2[0] == "1,1,1.00,1.00,10.00,10.00,1,1,1" and len(gt2) == N  # held after the last keyframe
    coco = store.coco(ds)
    assert {a["category_id"] for a in coco["annotations"]} == {1}  # no boxes of the removed label


def test_analyze_video(tmp_path, video):
    from cvlib.annotate.prelabel import prelabel

    root = Path(__file__).resolve().parents[1]
    store = AnnotationStore(tmp_path / "a.db", files_dir=tmp_path / "files")
    p = store.create_project("v", ["square", "circle", "triangle"])
    ds = store.create_dataset(p["id"], "clips")["id"]
    store.add_files(ds, [video])
    it = store.list_items(ds)["items"][0]
    store.save_annotations(it["id"], [key(1, 0, 0, 0), key(1, 20, 20, 0), key(1, 25, 20, 0, _outside=True)],
                           status="done")
    over = ["num_classes=3", "data.img_size=64"]

    def run():
        # at conf 0.99 a random model finds nothing: every box on an analysed frame is missed
        return prelabel(store, ds, root / "configs/recipes/yolox_synthetic_smoke.yaml", None, conf=0.99,
                        mode="analyze", device="cpu", overrides=over, video_step=10)

    out = run()
    assert out["videos"] == 1 and out["fn"] == 3 and out["fp"] == 0, out  # frames 0, 10 (interpolated), 20
    anns = sorted(store.get_annotations(it["id"]), key=lambda a: a["frame"])
    assert [(a["frame"], a["flag"]) for a in anns] == [(0, "fn"), (10, "fn"), (20, "fn"), (25, "")]
    pinned = anns[1]
    assert pinned["track_id"] == 1 and pinned["source"] == "analysis" and pinned["geometry"] == [10, 0, 10, 10]
    item = store.get_item(it["id"])
    assert item["fn"] == 3 and item["status"] == "done"
    # a second run flags the pinned keyframe instead of adding another
    assert run()["fn"] == 3 and len(store.get_annotations(it["id"])) == 4


def test_drop_redundant_pins():
    from cvlib.annotate.prelabel import _drop_redundant_pins

    pin = key(1, 10, 10, 0) | {"source": "analysis"}
    anns = [key(1, 0, 0, 0), pin, key(1, 20, 20, 0)]
    # still on the line between its neighbours: a later analysis pins it again if it is still missed
    assert _drop_redundant_pins(anns) == [anns[0], anns[2]]
    # moved by hand: kept
    moved = [anns[0], pin | {"geometry": [12, 3, 10, 10]}, anns[2]]
    assert _drop_redundant_pins(moved) == moved
    # people's keyframes are never touched
    manual = [anns[0], key(1, 10, 10, 0), anns[2]]
    assert _drop_redundant_pins(manual) == manual


def test_frame_cache_is_not_shared_by_a_reused_item_id(tmp_path, video):
    store = AnnotationStore(tmp_path / "a.db", files_dir=tmp_path / "files")
    p = store.create_project("v", ["a"])
    ds = store.create_dataset(p["id"], "clips")["id"]
    store.add_files(ds, [video])
    first = store.list_items(ds)["items"][0]
    old = store.frame_path(first, 3)
    store.delete_items([first["id"]])
    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(video, other / "clip.mp4")
    store.add_files(ds, [other / "clip.mp4"])
    second = store.list_items(ds)["items"][0]
    assert second["id"] == first["id"]  # SQLite reuses the id of the deleted last row
    assert store.frame_path(second, 3) != old

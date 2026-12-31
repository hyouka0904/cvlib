"""Who lands in training, validation and test: fixed parts, groups, snapshots that grow, and the score on the test."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cvlib.annotate import AnnotationStore
from cvlib.annotate.holdout import holdout_overrides
from cvlib.annotate.snapshot import SplitPlan, group_key, part_of_path
from cvlib.cli.main import main


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    return AnnotationStore()


def pictures(folder: Path, names) -> Path:
    for n in names:
        p = folder / n
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), np.random.default_rng(abs(hash(n)) % 2**32).integers(0, 255, (40, 60, 3), np.uint8))
    return folder


def boxes(store, folder, label=True):
    """A detection dataset of the pictures, every one finished with a box."""
    ds = store.create_dataset(store.create_project("p", ["a", "b"])["id"], "d")["id"]
    store.import_folder(ds, folder)
    finish(store, ds)
    return ds


def finish(store, ds):
    for it in store.list_items(ds, limit=1000)["items"]:
        store.save_annotations(it["id"], [{"shape_type": "bbox", "geometry": [5, 5, 20, 20],
                                           "label_id": 1 + it["id"] % 2}], status="done")


def parts(snap):
    """``{name of the picture: part}``"""
    return {Path(im["file_name"]).name: part for part in ("train", "val", "test")
            if (f := Path(snap["path"]) / f"{part}.json").is_file()
            for im in json.loads(f.read_text())["images"] if snap["counts"].get(part)}


@pytest.mark.parametrize(("name", "by", "key"), [
    ("a/b/1.jpg", "folder", "a/b"), ("1.jpg", "folder", ""), ("cam1_001.jpg", "name", "cam1"),
    ("x/rec-2 (3).mp4", "name", "rec-2"), ("0001.jpg", "name", ""), ("a/1.jpg", "", "")])
def test_groups_from_names(name, by, key):
    assert group_key(name, by) == key


def test_parts_from_folders():
    got = [part_of_path(n) for n in ("images/train2017/1.jpg", "Validation/1.jpg", "test/cat/1.jpg", "testing/1.jpg",
                                     "val_set/1.jpg", "trains/1.jpg", "contest/1.jpg", "train.jpg", "valley/1.jpg")]
    assert got == ["train", "val", "test", "test", "val", "", "", "", ""]


def test_three_parts_and_new_images(store, tmp_path):
    ds = boxes(store, pictures(tmp_path / "a", [f"{i:02d}.jpg" for i in range(20)]))
    first = store.snapshot(ds, None, 0.2, test_fraction=0.1)
    assert [first["counts"][p]["images"] for p in ("train", "val", "test")] == [14, 4, 2]
    assert first["counts"]["split"] == {"fixed": 0, "kept": 0}
    old = parts(first)
    store.import_folder(ds, pictures(tmp_path / "b", [f"n{i:02d}.jpg" for i in range(10)]))
    finish(store, ds)
    second = store.snapshot(ds, None, 0.2, test_fraction=0.1)
    new = parts(second)
    assert {n: new[n] for n in old} == old and second["counts"]["split"]["kept"] == 20
    assert [second["counts"][p]["images"] for p in ("train", "val", "test")] == [21, 6, 3]
    # other shares divide anew, and the first ones still find their own division
    store.snapshot(ds, None, 0.5)
    assert parts(store.snapshot(ds, None, 0.2, test_fraction=0.1)) == new
    # nothing in the test part is known to a training on the snapshot
    over = store.snapshot_overrides(second["id"])
    assert not any("test.json" in o for o in over)
    assert any(o == f"data.val.ann_file={(Path(second['path']) / 'test.json').as_posix()}"
               for o in holdout_overrides(over))
    assert holdout_overrides(store.snapshot_overrides(store.snapshot(ds)["id"])) is None


def test_a_dataset_that_comes_divided(store, tmp_path):
    names = [f"images/{p}/{i}.jpg" for p, n in (("train", 6), ("val", 3), ("test", 2)) for i in range(n)]
    ds = boxes(store, pictures(tmp_path / "a", names))
    assert store.split_info(ds)["auto"] == 0
    snap = store.snapshot(ds, None, 0.2)
    assert [snap["counts"][p]["images"] for p in ("train", "val", "test")] == [6, 3, 2]
    assert snap["counts"]["split"]["fixed"] == 11
    for part in ("train", "val", "test"):
        images = json.loads((Path(snap["path"]) / f"{part}.json").read_text())["images"]
        assert {Path(im["file_name"]).parent.name for im in images} == {part}
    # without a validation part the training images give one; the test stays apart
    two = boxes(store, pictures(tmp_path / "b", [f"{p}/{i}.jpg" for p in ("train", "test") for i in range(5)]))
    info = store.split_info(two)
    assert (info["train"], info["test"], info["auto"]) == (0, 5, 5)
    snap = store.snapshot(two, None, 0.2)
    # a fifth of the ten images is two
    assert [snap["counts"][p]["images"] for p in ("train", "val", "test")] == [3, 2, 5]
    # one part alone says nothing
    alone = boxes(store, pictures(tmp_path / "c", ["train/1.jpg", "bus/1.jpg"]))
    assert store.split_info(alone)["auto"] == 2


def test_groups_stay_together(store, tmp_path):
    names = [f"cam{c}_{i:03d}.jpg" for c in range(6) for i in range(5)]
    ds = boxes(store, pictures(tmp_path / "a", names))
    for seed in range(5):
        got = parts(store.snapshot(ds, None, 0.2, seed, test_fraction=0.2, group_by="name"))
        assert all(len({p for n, p in got.items() if n.startswith(f"cam{c}_")}) == 1 for c in range(6))
        assert set(got.values()) == {"train", "val", "test"}
    assert store.split_info(ds, "name")["groups"] == 6
    # a group by hand joins two cameras, and a fixed part takes the whole group along
    assert store.set_split(ds, group="room", q="cam1") == store.set_split(ds, group="room", q="cam2") == 5
    one = store.list_items(ds, q="cam1_000")["items"][0]["id"]
    assert store.set_split(ds, "test", ids=[one]) == 1
    got = parts(store.snapshot(ds, None, 0.2, group_by="name"))
    assert {p for n, p in got.items() if n[:4] in ("cam1", "cam2")} == {"test"}
    assert store.list_items(ds, split="test")["items"][0]["id"] == one
    store.set_split(ds, "", "")
    assert store.split_info(ds)["auto"] == 30 and not store.list_items(ds, split="test")["items"]
    store.set_split(ds, "val")
    with pytest.raises(ValueError, match="none is left for training"):
        store.snapshot(ds)
    with pytest.raises(ValueError, match="one group"):
        same = boxes(store, pictures(tmp_path / "b", [f"IMG_{i}.jpg" for i in range(5)]))
        store.snapshot(same, group_by="name")


def test_every_class_gives_its_share(store, tmp_path):
    p = store.create_project("c", ["x", "y"], task="classify")
    ds = store.create_dataset(p["id"], "d")["id"]
    store.import_folder(ds, pictures(tmp_path / "a", [f"{i:02d}.jpg" for i in range(30)]))
    for i, it in enumerate(store.list_items(ds)["items"]):
        store.save_annotations(it["id"], [{"shape_type": "tag", "geometry": [], "label_id": 1 + (i >= 20)}],
                               status="done")
    c = store.snapshot(ds, None, 0.2, test_fraction=0.1)["counts"]
    assert [c[k]["per_class"] for k in ("train", "val", "test")] == [{"x": 14, "y": 7}, {"x": 4, "y": 2},
                                                                     {"x": 2, "y": 1}]


def test_plans_that_make_no_sense():
    for kw in ({"val": 1.0}, {"val": 0.5, "test": 0.5}, {"test": -0.1}, {"group_by": "size"}):
        with pytest.raises(ValueError):
            SplitPlan(**kw)


def test_scoring_on_the_test_part(tmp_path, monkeypatch, capsys):
    from cvlib.scheduler import Scheduler
    from cvlib.scheduler.db import Job
    from cvlib.scheduler.scheduler import SchedulerConfig
    from cvlib.server import ServerConfig, create_app

    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    cfg = ServerConfig(scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"), run_scheduler=False,
                       static_dir=tmp_path / "no-gui")
    with TestClient(create_app(cfg)) as c:
        store = AnnotationStore()
        ds = boxes(store, pictures(tmp_path / "a", [f"{i:02d}.jpg" for i in range(10)]))
        assert c.post(f"/api/annotate/datasets/{ds}/split", json={"split": "test", "q": "01"}).json() == {"changed": 1}
        assert c.post(f"/api/annotate/datasets/{ds}/split", json={"split": "best"}).status_code == 422
        assert c.get(f"/api/annotate/datasets/{ds}/split").json()["test"] == 1
        assert len(c.get(f"/api/annotate/datasets/{ds}/items?split=test").json()["items"]) == 1
        snap = c.post(f"/api/annotate/datasets/{ds}/snapshots", json={"test_fraction": 0.2}).json()
        assert snap["counts"]["test"]["images"] == 2
        body = {"recipe": "builtin/recipes/yolox_synthetic_smoke.yaml"}
        job = c.post(f"/api/annotate/snapshots/{snap['id']}/train", json=body).json()
        full = c.get(f"/api/jobs/{job['id']}").json()
        assert full["has_test"] is True
        # the jobs of a dataset, however many others came after them
        other = boxes(store, pictures(tmp_path / "b", ["b.jpg"]))
        for _ in range(2):
            c.post("/api/jobs", json={"recipe": "builtin/recipes/yolox_synthetic_smoke.yaml"}).raise_for_status()
        monkeypatch.setattr(Scheduler, "list", lambda self, limit=0, before=None, of=Scheduler.list: of(
            self, limit=1, before=before))  # pages of one job
        assert [j["id"] for j in c.get(f"/api/annotate/datasets/{ds}/jobs").json()] == [job["id"]]
        assert c.get(f"/api/annotate/datasets/{other}/jobs").json() == []
        assert c.get("/api/annotate/datasets/99/jobs").status_code == 404
        monkeypatch.undo()
        monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
        r = c.post(f"/api/jobs/{job['id']}/test")
        assert r.status_code == 422 and "no finished model" in r.json()["detail"]
        Path(full["work_dir"]).mkdir(parents=True, exist_ok=True)
        (Path(full["work_dir"]) / "best.pt").write_bytes(b"x")
        sch = Scheduler()
        with sch.Session.begin() as s:
            s.get(Job, job["id"]).status = "done"
        out = c.post(f"/api/jobs/{job['id']}/test").json()
        assert out["kind"] == "eval" and out["extra_args"][1].endswith("best.pt")
        assert any(o.endswith("/test.json") for o in out["overrides"])
        assert any(o.endswith("/train.json") for o in out["overrides"])
    capsys.readouterr()
    assert main(["annotate", "test", str(job["id"])]) == 0
    assert main(["annotate", "split", str(ds), "val", "--name", "02"]) == 0
    assert "val 1, test 1, auto 8" in capsys.readouterr().out
    assert main(["annotate", "test", str(out["id"])]) == 2
    assert "no test part" in capsys.readouterr().err

"""Video classification projects: one class per whole video, from folders to a trained model and its suggestions."""

import json
import shutil
from pathlib import Path

import pytest
from conftest import ROOT, _load_script
from fastapi.testclient import TestClient

from cvlib.annotate import AnnotationStore
from cvlib.annotate.folders import import_class_folders
from cvlib.annotate.formats import export, import_annotations
from cvlib.annotate.prelabel import prelabel
from cvlib.cli.main import main
from cvlib.core.config import load_recipe
from cvlib.kits.video import VideoKit

SMOKE = ROOT / "configs/recipes/r2plus1d_r18_synthetic_smoke.yaml"
SMALL = ["pretrained=null", "data.img_size=32", "clip.frames=4", "clip.test_clips=2", "train.batch=2",
         "data.num_workers=0", "schedule.epochs=1"]


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    out = tmp_path_factory.mktemp("videos")
    _load_script("make_synthetic_kits").video(out / "synthetic_video", 0.1, 0)
    return out / "synthetic_video" / "train"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    return AnnotationStore(tmp_path / "home" / "annotate.db")


def dataset(store, *names):
    return store.create_dataset(store.create_project("clips", names, task="video")["id"], "d")["id"]


def classes(store, ds):
    names = {t["id"]: t["name"] for t in store.get_dataset(ds)["project"]["tags"]}
    return {it["name"]: [names[a["label_id"]] for a in anns] for it, anns in store.iter_annotations(ds)}


def test_folders_become_classes(store, videos, tmp_path):
    ds, found = dataset(store), sorted(videos.glob("*/*.mp4"))
    res = import_class_folders(store, ds, videos)
    assert res["added"] == res["items"] == len(found)
    assert classes(store, ds) == {f"{f.parent.name}/{f.name}": [f.parent.name] for f in found}
    ready = store.stats(ds)["classification"]["counts"]
    assert ready["labeled"] == len(found) and ready["videos"] == 0
    item = store.list_items(ds)["items"][0]
    with pytest.raises(ValueError, match="whole videos"):
        store.save_annotations(item["id"], [{"shape_type": "bbox", "geometry": [0, 0, 5, 5], "label_id": 1}])

    # an archive brings its videos along, a folder of pictures none
    other = dataset(store)
    res = import_annotations(store, other, "folders", {"walk/a.mp4": found[0].read_bytes(), "walk/a.jpg": b"x"})
    assert res["added"] == 1 and classes(store, other) == {"walk/a.mp4": ["walk"]}
    (tmp_path / "pics" / "cat").mkdir(parents=True)
    (tmp_path / "pics" / "cat" / "1.jpg").write_bytes(b"x")
    with pytest.raises(ValueError, match="no folders with videos"):
        import_class_folders(store, other, tmp_path / "pics")
    with pytest.raises(ValueError, match="labels videos"):
        store.add_files(other, [tmp_path / "pics" / "cat" / "1.jpg"])

    # the list of classes goes out and comes back
    data = export(store, ds, "coco")[0]
    assert json.loads(data)["task"] == "video"
    again = dataset(store)
    store.import_folder(again, videos)
    assert import_annotations(store, again, "coco", {"a.json": data})["items"] == len(found)
    assert classes(store, again) == classes(store, ds)
    with pytest.raises(ValueError, match="not packed"):
        export(store, ds, "folders")


def test_snapshot_training_and_suggestions(store, videos, tmp_path):
    ds = dataset(store)
    here = tmp_path / "mine"
    shutil.copytree(videos, here)
    import_class_folders(store, ds, here)
    snap = store.snapshot(ds, val_fraction=0.5)
    assert snap["counts"]["task"] == "video" and snap["counts"]["val"]["images"]
    over = [*store.snapshot_overrides(snap["id"]), *SMALL]
    # a recipe of a published dataset names folders of its own
    assert "root" not in {k for k, v in load_recipe(ROOT / "configs/recipes/r2plus1d_r18_ucf101.yaml",
                                                   over)["data"]["train"].items() if v}
    run = tmp_path / "run"
    assert main(["train", str(SMOKE), "--work-dir", str(run), "--device", "cpu", "--set", *over]) == 0

    item = store.list_items(ds)["items"][0]
    store.save_annotations(item["id"], [], status="unlabeled")
    store.add_files(ds, [_broken(tmp_path)])
    res = prelabel(store, ds, SMOKE, str(run / "best.pt"), 0.0, overrides=over, device="cpu")
    assert (res["task"], res["items"], res["predictions"], res["unreadable"]) == ("video", 1, 1, 1)
    a, = store.get_annotations(item["id"])
    assert a["status"] == "pending" and 0 < a["confidence"] <= 1 and len(a["attributes"]["_top"]) == 3

    Path(store.list_items(ds)["items"][1]["path"]).unlink()
    recipe = load_recipe(SMOKE, over)
    with pytest.raises(ValueError, match="are gone"):
        for part in ("train", "val"):
            VideoKit(recipe).dataset(recipe["data"][part], False)


def _broken(folder: Path) -> Path:
    path = folder / "broken.mp4"
    path.write_bytes(b"no video")
    return path


def test_over_the_api_and_the_command_line(tmp_path, monkeypatch, videos, capsys):
    from cvlib.scheduler.scheduler import SchedulerConfig
    from cvlib.server import ServerConfig, create_app

    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    cfg = ServerConfig(scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"), run_scheduler=False,
                       static_dir=tmp_path / "no-gui", annotate_dir=tmp_path / "ann")
    with TestClient(create_app(cfg)) as c:
        p = c.post("/api/annotate/projects", json={"name": "v", "task": "video"}).json()
        ds = p["datasets"][0]["id"]
        r = c.post(f"/api/annotate/datasets/{ds}/folder", json={"path": str(videos), "classes": True}).json()
        assert r["added"] == r["classed"] > 0
        snap = c.post(f"/api/annotate/datasets/{ds}/snapshots", json={}).json()
        job = c.post(f"/api/annotate/snapshots/{snap['id']}/train",
                     json={"recipe": "builtin/recipes/r2plus1d_r18_video.yaml"})
        assert job.status_code == 201 and not job.json()["warnings"], job.text
        wrong = c.post(f"/api/annotate/snapshots/{snap['id']}/train",
                       json={"recipe": "builtin/recipes/resnet18_cls.yaml"})
        assert wrong.status_code == 422 and "video" in wrong.json()["detail"]
        boxes = c.post(f"/api/annotate/snapshots/{snap['id']}/train",
                       json={"recipe": "builtin/recipes/yolox_s_voc.yaml"})
        assert boxes.status_code == 422 and "video classification dataset" in boxes.json()["detail"]
        ask = {"recipe": "builtin/recipes/resnet18_cls.yaml", "weights": "x.pt"}
        r = c.post(f"/api/annotate/datasets/{ds}/prelabel", json=ask)
        assert r.status_code == 422 and "video classifier" in r.json()["detail"]
        r = c.post(f"/api/annotate/datasets/{ds}/prelabel", json={"recipe": "builtin/recipes/r2plus1d_r18_video.yaml"})
        assert r.status_code == 422 and "weights" in r.json()["detail"]
    db = ["--db", str(tmp_path / "cli.db")]
    assert main(["annotate", *db, "new", "clips", "--task", "video", "--labels", "left", "right"]) == 0
    assert main(["annotate", *db, "import", "1", str(videos), "--format", "folders"]) == 0
    assert main(["annotate", *db, "ls"]) == 0
    assert "[video] (3 classes" in capsys.readouterr().out

"""Labelled stretches of long videos: a class per segment, cut out while reading, never as a file of its own."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import ROOT
from fastapi.testclient import TestClient

from cvlib.annotate import AnnotationStore
from cvlib.annotate.folders import import_class_folders
from cvlib.annotate.formats import export, import_annotations
from cvlib.annotate.prelabel import prelabel
from cvlib.cli.main import main
from cvlib.core.config import load_recipe
from cvlib.kits import clips
from cvlib.kits.video import VideoKit

SMOKE = ROOT / "configs/recipes/r2plus1d_r18_synthetic_smoke.yaml"
SMALL = ["pretrained=null", "data.img_size=32", "clip.frames=4", "clip.stride=2", "clip.test_clips=2", "train.batch=2",
         "data.num_workers=0", "schedule.epochs=1"]
RED, BLUE = 1, 2


def film(path: Path, frames: int = 200) -> Path:
    """Every frame is another grey; a wide bar, so that the coding does not blur the number away."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(frames):
        out.write(np.full((48, 64, 3), i, np.uint8))
    out.release()
    return path


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    return AnnotationStore()


@pytest.fixture
def ds(store, tmp_path):
    (tmp_path / "films").mkdir()
    ds = store.create_dataset(store.create_project("day", ["red", "blue"], task="video")["id"], "d")["id"]
    store.add_files(ds, [film(tmp_path / "films" / f"{k}.mp4") for k in "abc"])
    return ds


def cut(first, last, label, **more):
    return {"shape_type": "tag", "geometry": [first, last], "label_id": label, **more}


def items(store, ds):
    return [it["id"] for it in store.list_items(ds)["items"]]


def test_a_video_has_one_class_or_segments(store, ds):
    a = items(store, ds)[0]
    store.save_annotations(a, [cut(0, 9, RED), cut(10, 199, BLUE)])
    whole = {"shape_type": "tag", "label_id": RED}
    for bad, why in (([cut(0, 9, RED), cut(9, 20, BLUE)], "overlap"), ([cut(5, 200, RED)], "outside"),
                     ([cut(9, 5, RED)], "outside"), ([cut(0, 9, RED), whole], "not both"),
                     ([cut(0, 1.5, RED)], "first frame"), ([dict(cut(0, 1, RED), geometry=[1])], "first frame")):
        with pytest.raises(ValueError, match=why):
            store.save_annotations(a, bad)
    assert len(store.get_annotations(a)) == 2
    pictures = store.create_dataset(store.create_project("p", ["x", "y"], task="classify")["id"], "d")["id"]
    assert pictures and store.stats(pictures)["classification"]["counts"]["segments"] == 0


def test_readiness_snapshot_and_training(store, ds, tmp_path):
    a, b, c = items(store, ds)
    for it, one in ((a, RED), (b, BLUE)):  # one video of each kind: still one is held out
        store.save_annotations(it, [cut(0, 9, one), cut(20, 29, 3 - one)], status="done")
    counts = store.snapshot(ds, val_fraction=0.2)["counts"]
    assert (counts["train"]["images"], counts["val"]["images"], counts["val"]["segments"]) == (1, 1, 2)
    store.save_annotations(a, [cut(0, 39, RED), cut(150, 189, BLUE), cut(60, 80, RED, status="pending")], status="done")
    store.save_annotations(b, [cut(20, 59, BLUE)], status="done")
    store.save_annotations(c, [{"shape_type": "tag", "geometry": [], "label_id": RED}], status="done")
    stats = store.stats(ds)["classification"]
    assert (stats["counts"]["labeled"], stats["counts"]["segments"], stats["counts"]["multiple"]) == (3, 3, 0)
    assert [x["count"] for x in stats["per_class"]] == [2, 2]
    snap = store.snapshot(ds, val_fraction=0.3)
    parts = [json.loads((Path(snap["path"]) / f"{p}.json").read_text()) for p in ("train", "val")]
    assert sum(len(p["annotations"]) for p in parts) == 4
    assert not {im["id"] for im in parts[0]["images"]} & {im["id"] for im in parts[1]["images"]}
    n = snap["counts"]["train"]["images"], snap["counts"]["val"]["images"]
    assert sum(n) == 3 and min(n) == 1 and "segments" not in snap["counts"]["skipped"]

    over = [*store.snapshot_overrides(snap["id"]), *SMALL]
    kit = VideoKit(recipe := load_recipe(SMOKE, over))
    rows = [r for p in ("train", "val") for r in kit.dataset(recipe["data"][p], False).rows]
    assert sorted((r["first"], r["last"]) for r in rows if r["last"]) == [(0, 39), (20, 59), (150, 189)]
    data = kit.dataset({"ann_file": str(Path(snap["path"]) / ("train.json" if a in {
        im["id"] for im in parts[0]["images"]} else "val.json"))}, False)
    late = next(r for r in data.rows if r["first"] == 150)
    shades = [round(float(f.mean())) for clip in data.load(late) for f in clip]
    assert 144 <= min(shades) and max(shades) <= 191  # nothing from outside the segment

    run = tmp_path / "run"
    assert main(["train", str(SMOKE), "--work-dir", str(run), "--device", "cpu", "--set", *over]) == 0
    report = json.loads((run / "report.json").read_text())
    assert report["num_samples"] == len(parts[1]["annotations"])

    # the model goes through the long videos and suggests segments; labelled ones stay
    store.save_annotations(b, [], status="unlabeled")
    res = prelabel(store, ds, SMOKE, str(run / "best.pt"), 0.0, overrides=over, device="cpu", stretch=4.0)
    assert res["items"] == 1 and res["predictions"] >= 1
    found = [x["geometry"] for x in store.get_annotations(b)]
    assert found[0][0] == 0 and found[-1][1] == 199 and all(x[1] + 1 == y[0] for x, y in zip(found, found[1:]))
    assert store.get_item(b)["doubt"] is not None
    with pytest.raises(ValueError, match="stretch"):
        other = store.create_dataset(store.create_project("p", ["x", "y"], task="classify")["id"], "d")["id"]
        prelabel(store, other, SMOKE, str(run / "best.pt"), stretch=1.0)


def test_neighbouring_pieces_of_one_class_join(tmp_path, monkeypatch):
    kit, path = VideoKit(load_recipe(SMOKE, SMALL)), film(tmp_path / "x.mp4", 45)  # 4.5 s
    says = {0: [.9, .1], 10: [.7, .3], 20: [.2, .8], 30: [.45, .55], 40: [.5, .5]}
    monkeypatch.setattr(kit, "classify", lambda m, p, d, first, last: np.array(says[first]))
    got = kit.stretches(None, path, None, 1.0, 0.6)
    assert [(a, b) for a, b, _ in got] == [(0, 19), (20, 29)] and got[0][2] == pytest.approx([.8, .2])
    # the rest of half a second is long enough for a piece of its own; a shorter one goes to the piece before
    says[40] = [.1, .9]
    assert [(a, b) for a, b, _ in kit.stretches(None, path, None, 1.0)] == [(0, 19), (20, 44)]
    says[0], says[30] = [.9, .1], [.1, .9]
    assert [(a, b) for a, b, _ in kit.stretches(None, path, None, 3.0)] == [(0, 29), (30, 44)]
    assert [(a, b) for a, b, _ in kit.stretches(None, path, None, 60)] == [(0, 44)]


def test_out_and_in_again(store, ds, tmp_path):
    a, b, c = items(store, ds)
    store.save_annotations(a, [cut(0, 39, RED), cut(150, 189, BLUE)], status="done")
    store.save_annotations(b, [{"shape_type": "tag", "geometry": [], "label_id": BLUE}], status="done")
    data = export(store, ds, "coco")[0]
    assert [x.get("segment") for x in json.loads(data)["annotations"]] == [[0, 39], [150, 189], None]
    again = store.create_dataset(store.create_project("again", task="video")["id"], "d")["id"]
    store.import_folder(again, tmp_path / "films")
    first, second, _ = items(store, again)
    store.save_annotations(first, [])
    import_annotations(store, again, "coco", {"x.json": data})
    assert [x["geometry"] for x in store.get_annotations(first)] == [[0, 39], [150, 189]]
    # added to what is there, nothing lies over it and no class of the whole video comes next to segments
    store.save_annotations(first, [cut(30, 60, 1)])
    store.save_annotations(second, [cut(30, 60, 1)])
    import_annotations(store, again, "coco", {"x.json": data}, mode="append")
    assert [x["geometry"] for x in store.get_annotations(first)] == [[30, 60], [150, 189]]
    assert [x["geometry"] for x in store.get_annotations(second)] == [[30, 60]]
    (tmp_path / "more" / "red").mkdir(parents=True)
    film(tmp_path / "more" / "red" / "z.mp4", 20)
    import_class_folders(store, again, tmp_path / "more")
    z = items(store, again)[-1]
    store.save_annotations(z, [cut(0, 5, 2)])
    import_class_folders(store, again, tmp_path / "more", mode="append")
    assert [x["geometry"] for x in store.get_annotations(z)] == [[0, 5]]


def test_far_frames_are_read_by_a_jump_only_where_that_is_exact(tmp_path, monkeypatch):
    path = film(tmp_path / "x.mp4")
    clips._seeks_right.cache_clear()
    want = [150, 151, 170, 230]  # the last one is past the end
    jumped = [round(float(f.mean())) for f in clips.read_frames(path, want)]
    assert clips._seeks_right(str(path), path.stat().st_mtime)
    monkeypatch.setattr(clips, "_seeks_right", lambda *_: False)
    assert jumped == [round(float(f.mean())) for f in clips.read_frames(path, want)]
    monkeypatch.setattr(clips, "_seeks_right", lambda *_: True)
    assert round(float(clips.read_frames(path, [500])[0].mean())) > 190  # its last frame


def test_suggestions_over_the_api(tmp_path, monkeypatch):
    from cvlib.scheduler.scheduler import SchedulerConfig
    from cvlib.server import ServerConfig, create_app

    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    cfg = ServerConfig(scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"), run_scheduler=False,
                       static_dir=tmp_path / "no-gui", annotate_dir=tmp_path / "ann")
    ask = {"recipe": "builtin/recipes/r2plus1d_r18_video.yaml", "weights": "x.pt", "stretch": 2}
    with TestClient(create_app(cfg)) as c:
        ids = [c.post("/api/annotate/projects", json={"name": t, "task": t, "tags": [{"name": "a"}, {"name": "b"}]}
                      ).json()["datasets"][0]["id"] for t in ("video", "classify")]
        job = c.post(f"/api/annotate/datasets/{ids[0]}/prelabel", json=ask)
        assert job.status_code == 201, job.text
        args = c.get(f"/api/jobs/{job.json()['id']}").json()["extra_args"]
        assert args[args.index("--stretch") + 1] == "2.0"
        r = c.post(f"/api/annotate/datasets/{ids[1]}/prelabel", json=ask)
        assert r.status_code == 422 and "stretch" in r.json()["detail"]

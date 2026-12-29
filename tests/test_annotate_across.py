"""Training on several datasets of a project at once."""

import json
from pathlib import Path

import numpy as np
import pytest

from cvlib.annotate import AnnotationStore


@pytest.fixture
def store(tmp_path):
    return AnnotationStore(tmp_path / "db.sqlite", tmp_path / "files")


def picture(tmp_path, name):
    import cv2

    p = tmp_path / name
    if not p.exists():
        cv2.imwrite(str(p), np.zeros((40, 60, 3), np.uint8))
    return p


def fill(store, tmp_path, project, names, label=1, status="done", shape=None):
    ds = store.create_dataset(project, "d")["id"]
    store.add_files(ds, [picture(tmp_path, n) for n in names])
    for it in store.list_items(ds)["items"]:
        store.save_annotations(it["id"], [shape or {"geometry": [label, 1, 9, 9], "label_id": label}], status=status)
    return ds


def parts(snap):
    out = {}
    for part in ("train", "val"):
        with open(f"{snap['path']}/{part}.json") as f:
            out[part] = json.load(f)
    return out


def names(data):
    return sorted(Path(im["file_name"]).name for im in data["images"])


def test_boxes_of_two_datasets(store, tmp_path):
    p = store.create_project("p", labels=["a", "b"])["id"]
    one = fill(store, tmp_path, p, [f"a{i}.png" for i in range(5)])
    two = fill(store, tmp_path, p, [f"b{i}.png" for i in range(5)], 2)
    fill(store, tmp_path, p, ["c0.png"], 2)  # not asked for
    before = store.snapshot(two, val_fraction=0.2)
    held = names(parts(before)["val"])
    snap = store.snapshot(one, val_fraction=0.2, also=[two, one])
    got = parts(snap)
    assert len(names(got["train"]) + names(got["val"])) == 10
    assert held[0] in names(got["val"])  # what the other dataset held out stays held out
    assert snap["counts"]["datasets"] == [one, two] and snap["dataset_id"] == one
    assert {a["category_id"] for a in got["train"]["annotations"]} == {1, 2}
    assert "datasets" not in store.snapshot(one)["counts"]
    foreign = fill(store, tmp_path, store.create_project("q", labels=["a"])["id"], ["d.png"])
    with pytest.raises(ValueError, match="one project"):
        store.snapshot(one, also=[foreign])


def test_a_file_in_both_is_taken_once(store, tmp_path):
    p = store.create_project("p", labels=["a", "b"])["id"]
    one = fill(store, tmp_path, p, ["x.png", "y.png", "z.png"])
    two = fill(store, tmp_path, p, ["x.png", "y.png"], 2)
    three = fill(store, tmp_path, p, ["x.png"], 2)
    y = next(i["id"] for i in store.list_items(one)["items"] if i["name"].endswith("y.png"))
    store.set_status([y], "in_progress")  # only the second dataset has it finished
    for also in ([two, three], [three, two]):
        got = parts(store.snapshot(one, val_fraction=0, also=also))["train"]
        assert names(got) == ["x.png", "y.png", "z.png"]
        by = {im["id"]: im["file_name"][-5:] for im in got["images"]}
        assert {by[a["image_id"]]: a["category_id"] for a in got["annotations"]} \
            == {"x.png": 1, "y.png": 2, "z.png": 1}


def test_classes_and_masks(store, tmp_path):
    p = store.create_project("c", task="classify", tags=["a", "b"])["id"]
    tag = {"shape_type": "tag", "geometry": []}
    one = fill(store, tmp_path, p, ["a0.png", "a1.png"], shape={**tag, "label_id": 1})
    two = fill(store, tmp_path, p, ["b0.png", "b1.png"], shape={**tag, "label_id": 2})
    snap = store.snapshot(one, val_fraction=0.5, also=[two])
    assert snap["counts"]["train"]["per_class"] == snap["counts"]["val"]["per_class"] == {"a": 1, "b": 1}
    assert store.across(one, [two]).stats(one)["classification"]["counts"]["labeled"] == 4
    assert store.stats(one)["classification"]["counts"]["labeled"] == 2

    p = store.create_project("m", task="semantic_seg", labels=["a", "b"])["id"]
    ds = []
    for k in (1, 2):
        d = store.create_dataset(p, "d")["id"]
        store.add_files(d, [picture(tmp_path, f"m{k}{i}.png") for i in range(2)])
        for it in store.list_items(d)["items"]:
            store.save_item_mask(it["id"], np.full((40, 60), k, np.uint8), "label", "done")
        ds.append(d)
    snap = store.snapshot(ds[0], val_fraction=0.25, also=ds[1:])
    assert snap["counts"]["train"]["images"] + snap["counts"]["val"]["images"] == 4


def test_small_datasets_still_hold_something_out(store, tmp_path):
    p = store.create_project("p", labels=["a"])["id"]
    ds = [fill(store, tmp_path, p, [f"{n}.png"]) for n in "ab"]
    for d in ds:
        store.snapshot(d)  # a single file: validation repeats the training
    got = parts(store.snapshot(ds[0], also=ds[1:]))
    assert len(names(got["train"])) == len(names(got["val"])) == 1 and names(got["train"]) != names(got["val"])

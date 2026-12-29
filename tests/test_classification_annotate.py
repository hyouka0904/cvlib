"""Classification projects: single-label image classes, readiness counts, snapshots and pre-labelling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cvlib.annotate import AnnotationStore
from cvlib.annotate.prelabel import classifier_mapping, prelabel
from cvlib.core.config import load_recipe
from cvlib.data.classification import build_dataset

CLS_SMOKE = Path(__file__).resolve().parents[1] / "configs" / "recipes" / "resnet18_cls_synthetic_smoke.yaml"


@pytest.fixture
def project(tmp_path, synthetic_cls):
    """A classification project over the 9 synthetic validation images (val_0000k has class k % 3)."""
    store = AnnotationStore(tmp_path / "a.db", files_dir=tmp_path / "files")
    p = store.create_project("colours", tags=["red", "green", "blue"], task="classify")
    d = store.create_dataset(p["id"], "d")
    files = sorted((synthetic_cls / "images").glob("val_*.jpg"))
    store.add_files(d["id"], files)
    items = {it["name"]: it for it in store.list_items(d["id"])["items"]}
    ids = {t["name"]: t["id"] for t in p["tags"]}
    return store, d["id"], items, ids


def tag(label_id, status="accepted", source="manual", confidence=None):
    return {"shape_type": "tag", "geometry": [], "label_id": label_id, "status": status, "source": source,
            "confidence": confidence}


def test_classify_project_classes_and_tag_only_annotations(project):
    store, did, items, ids = project
    p = store.get_dataset(did)["project"]
    assert p["task"] == "classify" and p["labels"] == [] and [t["name"] for t in p["tags"]] == ["red", "green", "blue"]
    assert all("color" in t for t in p["tags"])  # classes get colours like box labels
    it = items["val_00000.jpg"]
    with pytest.raises(ValueError, match="only image classes"):
        store.save_annotations(it["id"], [{"shape_type": "bbox", "geometry": [0, 0, 4, 4], "label_id": ids["red"]}])
    with pytest.raises(ValueError, match="project task"):
        store.create_project("x", task="segment")
    # labels given for a classification project become its classes
    p2 = store.create_project("y", labels=["cat", "dog"], task="classify")
    assert [t["name"] for t in p2["tags"]] == ["cat", "dog"] and p2["labels"] == []


def test_readiness_counts_and_stratified_snapshot(project):
    store, did, items, ids = project
    names = ["red", "green", "blue"]
    for k in range(6):  # six labelled and done
        store.save_annotations(items[f"val_{k:05d}.jpg"]["id"], [tag(ids[names[k % 3]])], status="done")
    store.save_annotations(items["val_00006.jpg"]["id"], [tag(ids["red"]), tag(ids["blue"])], status="done")
    store.save_annotations(items["val_00007.jpg"]["id"], [tag(ids["green"])])  # in progress
    store.save_annotations(items["val_00008.jpg"]["id"], [tag(ids["blue"], "pending", "model", 0.9)], status="done")
    st = store.stats(did)["classification"]
    assert st["counts"] == {"total": 9, "labeled": 6, "unlabeled": 1, "pending": 1, "multiple": 1, "not_done": 1,
                            "videos": 0, "segments": 0}
    assert st["examples"]["multiple"] == [items["val_00006.jpg"]["id"]]
    assert [c["count"] for c in st["per_class"]] == [2, 2, 2] and st["empty_classes"] == []
    listed = {it["name"]: it["tags"] for it in store.list_items(did)["items"]}  # each thumbnail's class
    assert listed["val_00006.jpg"] == {"accepted": [ids["red"], ids["blue"]], "pending": []}
    assert listed["val_00008.jpg"] == {"accepted": [], "pending": [ids["blue"]]}
    snap = store.snapshot(did, "s", val_fraction=0.5, seed=0)
    assert snap["counts"]["task"] == "classify"
    assert snap["counts"]["val"]["per_class"] == {"red": 1, "green": 1, "blue": 1}  # one per class
    assert snap["counts"]["train"]["images"] == 3
    assert snap["counts"]["skipped"]["multiple"] == 1 and snap["counts"]["skipped"]["pending"] == 1
    train = json.loads(open(f"{snap['path']}/train.json").read())
    assert train["task"] == "classify" and [c["name"] for c in train["categories"]] == names
    assert all("bbox" not in a for a in train["annotations"])
    over = store.snapshot_overrides(snap["id"])
    assert "num_classes=3" in over and any(o.endswith("val.json") for o in over)
    recipe = load_recipe(Path(__file__).parents[1] / "configs/recipes/proxy_anchor_r50_cub.yaml", over)  # has folders
    assert len(build_dataset(recipe["data"]["train"])) == 3
    store.update_project(store.get_dataset(did)["project"]["id"], tags=[*store.get_dataset(did)["project"]["tags"],
                                                                        {"name": "black"}])
    assert "num_classes=3" in store.snapshot_overrides(snap["id"])  # frozen with the snapshot


def test_removed_class_counts_the_same_in_readiness_and_snapshot(project):
    store, did, items, ids = project
    names = ["red", "green", "blue"]
    for k in range(6):
        store.save_annotations(items[f"val_{k:05d}.jpg"]["id"], [tag(ids[names[k % 3]])], status="done")
    pid = store.get_dataset(did)["project"]["id"]
    store.update_project(pid, tags=[t for t in store.get_project(pid)["tags"] if t["name"] != "blue"])
    st = store.stats(did)["classification"]
    snap = store.snapshot(did, val_fraction=0.0)
    used = snap["counts"]["train"]["images"]
    assert st["counts"]["labeled"] == used == 4  # the two blue images have no class any more
    assert st["counts"]["unlabeled"] == 5


def test_export_and_import_keep_image_classes(project, tmp_path, synthetic_cls):
    from cvlib.annotate.formats import export, import_annotations
    from cvlib.data.classification import ClassificationDataset

    store, did, items, ids = project
    names = ["red", "green", "blue"]
    for k in range(6):
        store.save_annotations(items[f"val_{k:05d}.jpg"]["id"], [tag(ids[names[k % 3]])], status="done")
    store.save_annotations(items["val_00006.jpg"]["id"], [tag(ids["blue"], "pending", "model", 0.7)], status="done")
    data, name = export(store, did, "coco", include_pending=True)
    out = json.loads(data)
    assert name == "annotations.json" and out["task"] == "classify" and len(out["annotations"]) == 7
    assert [c["name"] for c in out["categories"]] == names and all("bbox" not in a for a in out["annotations"])
    (tmp_path / "cls.json").write_bytes(export(store, did, "coco")[0])  # accepted classes only: trainable as is
    ds = ClassificationDataset(tmp_path / "cls.json", synthetic_cls / "images")
    assert len(ds) == 6 and ds.labels == [0, 1, 2, 0, 1, 2]
    with pytest.raises(ValueError, match="folders, coco, not yolo"):
        export(store, did, "yolo")
    # into a new project: classes come by name, the pending prediction stays pending
    p2 = store.create_project("copy", tags=["blue", "red"], task="classify")
    d2 = store.create_dataset(p2["id"], "d")["id"]
    store.add_files(d2, sorted((synthetic_cls / "images").glob("val_*.jpg")))
    res = import_annotations(store, d2, "coco", {name: data})
    assert res["annotations"] == 7 and res["unmatched_count"] == 0
    tags2 = {t["name"]: t["id"] for t in store.get_project(p2["id"])["tags"]}
    assert set(tags2) == {"blue", "red", "green"}  # green was added
    st = store.stats(d2)["classification"]
    assert st["counts"]["labeled"] == 6 and st["counts"]["pending"] == 1
    with pytest.raises(ValueError, match="has boxes"):
        import_annotations(store, d2, "coco", {"det.json": json.dumps(
            {"images": [], "categories": [], "annotations": [{"image_id": 1, "category_id": 1,
                                                              "bbox": [0, 0, 1, 1]}]}).encode()})


def test_snapshot_explains_why_nothing_is_ready(project):
    store, did, items, ids = project
    store.save_annotations(items["val_00000.jpg"]["id"], [tag(ids["red"], "pending", "model", 0.8)])
    with pytest.raises(ValueError, match="no image is ready: 9 have no accepted class \\(1 with pending"):
        store.snapshot(did)


def test_classifier_mapping():
    project = [{"id": 4, "name": "red"}, {"id": 9, "name": "Green"}, {"id": 2, "name": "blue"}]
    same = [{"id": 4, "name": "red"}, {"id": 9, "name": "Green"}, {"id": 2, "name": "blue"}]
    assert classifier_mapping(same, [], project) == {0: 4, 1: 9, 2: 2}
    other = [{"id": 1, "name": "blue"}, {"id": 2, "name": "green"}]
    assert classifier_mapping(other, [], project) == {0: 2, 1: 9}
    with pytest.raises(ValueError, match=r"\['cat'\] are not classes of this project"):
        classifier_mapping([{"id": 1, "name": "cat"}], [], project)


def test_prelabel_keeps_reviewed_and_manual_labels(project, cls_trained):
    store, did, items, ids = project
    work, _ = cls_trained
    manual = items["val_00000.jpg"]["id"]
    store.save_annotations(manual, [tag(ids["blue"])])  # a person said blue (the image is red): keep it
    out = prelabel(store, did, CLS_SMOKE, str(work / "best.pt"), conf=0.0, mode="all",
                   overrides=["data.img_size=32"], device="cpu")
    assert out["task"] == "classify" and out["kept_labeled"] == 1 and out["predictions"] == 8
    assert [a["label_id"] for a in store.get_annotations(manual)] == [ids["blue"]]
    anns = store.get_annotations(items["val_00001.jpg"]["id"])
    assert len(anns) == 1 and anns[0]["status"] == "pending" and anns[0]["source"] == "model"
    assert anns[0]["label_id"] in ids.values() and 0 < anns[0]["confidence"] <= 1
    top = anns[0]["attributes"]["_top"]
    assert len(top) == 3
    now = store.get_item(items["val_00001.jpg"]["id"])
    assert now["doubt"] == pytest.approx(1 - top[0][1] + top[1][1], abs=1e-3)  # how close the second class comes
    # accept one, change another to a manual class; re-running keeps both and replaces only model predictions
    a2 = items["val_00002.jpg"]["id"]
    store.save_annotations(a2, [dict(store.get_annotations(a2)[0], status="accepted")], status="done")
    a3 = items["val_00003.jpg"]["id"]
    store.save_annotations(a3, [tag(ids["green"])], status="done")
    again = prelabel(store, did, CLS_SMOKE, str(work / "best.pt"), conf=0.0, mode="all",
                     overrides=["data.img_size=32"], device="cpu")
    assert again["kept_labeled"] == 1  # only the in-progress manual one is in the "all" set; done items are not
    assert store.get_annotations(a2)[0]["status"] == "accepted"
    assert [a["label_id"] for a in store.get_annotations(a3)] == [ids["green"]]
    assert len(store.get_annotations(items["val_00001.jpg"]["id"])) == 1  # replaced, not duplicated
    high = prelabel(store, did, CLS_SMOKE, str(work / "best.pt"), conf=1.01, mode="all",
                    overrides=["data.img_size=32"], device="cpu")
    assert high["predictions"] == 0 and high["low_confidence"] == high["items"]
    with pytest.raises(ValueError, match="error analysis"):
        prelabel(store, did, CLS_SMOKE, str(work / "best.pt"), mode="analyze")


def test_prelabel_refuses_a_classifier_with_unknown_classes(tmp_path, synthetic_cls, cls_trained):
    store = AnnotationStore(tmp_path / "b.db", files_dir=tmp_path / "files")
    p = store.create_project("animals", tags=["cat", "dog"], task="classify")
    d = store.create_dataset(p["id"], "d")
    store.add_files(d["id"], sorted((synthetic_cls / "images").glob("val_*.jpg"))[:2])
    with pytest.raises(ValueError, match="not classes of this project"):
        prelabel(store, d["id"], CLS_SMOKE, str(cls_trained[0] / "best.pt"), overrides=["data.img_size=32"],
                 device="cpu")

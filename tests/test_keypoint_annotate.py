"""Keypoint projects in the annotation store: skeletons, instance validation, readiness, snapshots, COCO keypoints
export / import and per-point pre-labelling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cvlib.annotate import AnnotationStore
from cvlib.annotate.formats import export, import_annotations
from cvlib.data.keypoints import TEMPLATES

KPT_SMOKE = Path(__file__).resolve().parents[1] / "configs" / "recipes" / "resnet18_kpt_synthetic_smoke.yaml"


@pytest.fixture
def kpt_project(tmp_path, synthetic_kpt):
    store = AnnotationStore(tmp_path / "db.sqlite", tmp_path / "files")
    p = store.create_project("kites", ["kite"], task="keypoint", skeleton="kite5")
    ds = store.create_dataset(p["id"], "train")
    store.add_files(ds["id"], sorted((synthetic_kpt / "images").glob("train_*.png")), root=synthetic_kpt / "images")
    return store, p, ds


def _inst(label: int, box, kps, state=None, conf=None):
    attrs = {"keypoints": kps}
    if state is not None:
        attrs["kp_state"] = state
    if conf is not None:
        attrs["kp_conf"] = conf
    return {"shape_type": "keypoints", "geometry": box, "label_id": label, "attributes": attrs}


def test_project_needs_one_category_with_a_skeleton(tmp_path):
    store = AnnotationStore(tmp_path / "db.sqlite", tmp_path / "files")
    with pytest.raises(ValueError, match="needs a skeleton"):
        store.create_project("x", ["person"], task="keypoint")
    with pytest.raises(ValueError, match="one object category"):
        store.create_project("x", ["a", "b"], task="keypoint", skeleton="kite5")
    with pytest.raises(ValueError, match="unknown skeleton template"):
        store.create_project("x", ["a"], task="keypoint", skeleton="horse")
    p = store.create_project("x", [{"name": "person", "skeleton": TEMPLATES["coco_person"]}], task="keypoint")
    assert p["labels"][0]["skeleton"]["keypoints"][0] == "nose" and p["labels"][0]["id"] == 1
    custom = store.create_project("c", [{"name": "tool", "skeleton": {
        "keypoints": ["tip", "handle_l", "handle_r"], "edges": [[0, 1], [0, 2]], "flip_pairs": [[1, 2]]}}],
        task="keypoint")
    assert custom["labels"][0]["skeleton"]["sigmas"] is None


def test_instances_are_validated(kpt_project):
    store, p, ds = kpt_project
    it = store.list_items(ds["id"])["items"][0]
    lid = p["labels"][0]["id"]
    ok = _inst(lid, [10, 10, 30, 30], [20, 12, 2, 12, 20, 1, 0, 0, 0, 20, 38, 2, 99, 99, 0])
    saved = store.save_annotations(it["id"], [ok])["annotations"][0]["attributes"]
    assert saved["keypoints"][12:15] == [0.0, 0.0, 0]  # v=0 drops its coordinates
    assert saved["kp_state"] == [""] * 5 and saved["kp_conf"] == [None] * 5
    with pytest.raises(ValueError, match="has 4 keypoints but the skeleton has 5"):
        store.save_annotations(it["id"], [_inst(lid, [0, 0, 5, 5], [1, 1, 2] * 4)])
    with pytest.raises(ValueError, match="visibility"):
        store.save_annotations(it["id"], [_inst(lid, [0, 0, 5, 5], [1, 1, 3] + [0, 0, 0] * 4)])
    with pytest.raises(ValueError, match="positive width"):
        store.save_annotations(it["id"], [_inst(lid, [0, 0, 0, 5], [0, 0, 0] * 5)])
    # unlabelled points may carry null coordinates (some exporters write them); a NaN confidence becomes null
    nulls = dict(_inst(lid, [0, 0, 5, 5], [None, None, 0] + [1, 1, 2] * 4), attributes={
        "keypoints": [None, None, 0] + [1, 1, 2] * 4, "kp_conf": [float("nan"), 0.5, None, None, None]})
    a = store.save_annotations(it["id"], [nulls])["annotations"][0]["attributes"]
    assert a["keypoints"][:3] == [0.0, 0.0, 0] and a["kp_conf"][:2] == [None, 0.5]
    with pytest.raises(ValueError, match="needs numbers"):
        store.save_annotations(it["id"], [_inst(lid, [0, 0, 5, 5], [None, 1, 2] + [0, 0, 0] * 4)])
    with pytest.raises(ValueError, match="visibility"):
        store.save_annotations(it["id"], [_inst(lid, [0, 0, 5, 5], [1, 1, True] + [0, 0, 0] * 4)])
    with pytest.raises(ValueError, match="keypoint project labels instances"):
        store.save_annotations(it["id"], [{"shape_type": "bbox", "geometry": [0, 0, 5, 5], "label_id": lid}])
    other = store.create_project("d", ["car"])
    od = store.create_dataset(other["id"], "d")
    store.add_files(od["id"], [Path(it["path"])], root=Path(it["path"]).parent)
    oit = store.list_items(od["id"])["items"][0]
    with pytest.raises(ValueError, match="belong in a keypoint project"):
        store.save_annotations(oit["id"], [_inst(other["labels"][0]["id"], [0, 0, 5, 5], [0, 0, 0] * 5)])


def test_skeleton_edits_keep_stored_points(kpt_project):
    store, p, ds = kpt_project
    it = store.list_items(ds["id"])["items"][0]
    lid = p["labels"][0]["id"]
    store.save_annotations(it["id"], [_inst(lid, [0, 0, 10, 10], [1, 1, 2] * 5)])
    sk = dict(p["labels"][0]["skeleton"])
    reordered = dict(sk, keypoints=["top", "right", "left", "bottom", "centre"])
    with pytest.raises(ValueError, match="'left' would move from #1 to #2"):
        store.update_project(p["id"], labels=[dict(p["labels"][0], skeleton=reordered)])
    with pytest.raises(ValueError, match="centre would be removed"):
        store.update_project(p["id"], labels=[dict(p["labels"][0], skeleton=dict(sk, keypoints=sk["keypoints"][:4],
                                                                               edges=[[0, 1]]))])
    grown = dict(sk, keypoints=["apex", *sk["keypoints"][1:], "tail"], edges=[[0, 1]])
    store.update_project(p["id"], labels=[dict(p["labels"][0], skeleton=grown)])
    a = store.get_annotations(it["id"])[0]["attributes"]
    assert len(a["keypoints"]) == 18 and a["keypoints"][15:] == [0.0, 0.0, 0] and len(a["kp_state"]) == 6


def test_readiness_snapshot_and_pending_points(kpt_project):
    store, p, ds = kpt_project
    items = store.list_items(ds["id"])["items"]
    lid = p["labels"][0]["id"]
    full = [20, 12, 2, 12, 20, 1, 30, 22, 2, 20, 38, 2, 20, 24, 2]
    store.save_annotations(items[0]["id"], [_inst(lid, [10, 10, 30, 30], full),
                                            _inst(lid, [50, 50, 20, 20], [0, 0, 0] * 5)], status="done")
    pend = _inst(lid, [5, 5, 20, 20], [10, 10, 2] + [0, 0, 0] * 4, ["pending", "", "", "", ""], [0.7] + [None] * 4)
    store.save_annotations(items[1]["id"], [pend], status="done")
    store.save_annotations(items[2]["id"], [_inst(lid, [5, 5, 20, 20], full)])  # not done
    st = store.stats(ds["id"])["keypoints"]
    assert st["instances"]["usable"] == 1 and st["instances"]["no_keypoints"] == 1
    assert st["instances"]["pending_only"] == 1 and st["instances"]["pending_points"] == 1
    assert st["items"]["not_done"] == len(items) - 2 and st["per_keypoint"][1]["occluded"] == 1
    assert "left out" in st["handling"]["pending_only"]
    assert store.get_item(items[1]["id"])["n_pending"] == 1
    snap = store.snapshot(ds["id"], val_fraction=0.0)
    train = json.loads((Path(snap["path"]) / "train.json").read_text())
    assert train["task"] == "keypoint" and len(train["annotations"]) == 1
    assert train["categories"][0]["keypoints"] == TEMPLATES["kite5"]["keypoints"]
    assert train["categories"][0]["flip_pairs"] == [[2, 3]]  # 1-based like COCO's skeleton
    assert snap["counts"]["skipped"]["pending_only"] == 1
    # num_classes too, so a detector trained on the same boxes records its class count
    assert store.snapshot_overrides(snap["id"])[-2:] == ["num_keypoints=5", "num_classes=1"]
    # accept the pending point: it now counts
    assert store.resolve_keypoint_pending(ds["id"], accept=True) == 1
    assert store.stats(ds["id"])["keypoints"]["instances"]["usable"] == 2
    assert store.get_item(items[1]["id"])["n_pending"] == 0


def test_coco_keypoints_round_trip_and_validation(kpt_project, synthetic_kpt, tmp_path):
    store, p, ds = kpt_project
    data = (synthetic_kpt / "train.json").read_bytes()
    res = import_annotations(store, ds["id"], "coco", {"train.json": data})
    src = json.loads(data)
    assert res["items"] > 0 and res["annotations"] == len(src["annotations"]) and not res["warnings"]
    content, name = export(store, ds["id"], "coco")
    out = json.loads(content)
    assert name == "kite_keypoints.json" and out["categories"][0]["skeleton"] == src["categories"][0]["skeleton"]
    by_name = {Path(im["file_name"]).name: im["id"] for im in src["images"]}
    src_anns = sorted((Path(next(i["file_name"] for i in src["images"] if i["id"] == a["image_id"])).name,
                       a["keypoints"]) for a in src["annotations"])
    names = {im["id"]: Path(im["file_name"]).name for im in out["images"]}
    out_anns = sorted((names[a["image_id"]], a["keypoints"]) for a in out["annotations"])
    assert by_name and out_anns == src_anns
    # wrong order / count / flip pairs are refused with the difference
    bad = json.loads(data)
    bad["categories"][0]["keypoints"] = ["top", "right", "left", "bottom", "centre"]
    with pytest.raises(ValueError, match="another order"):
        import_annotations(store, ds["id"], "coco", {"b.json": json.dumps(bad).encode()})
    bad = json.loads(data)
    bad["annotations"][0]["keypoints"] = bad["annotations"][0]["keypoints"][:12]
    with pytest.raises(ValueError, match="annotation 1 has 12 keypoint values"):
        import_annotations(store, ds["id"], "coco", {"b.json": json.dumps(bad).encode()})
    bad = json.loads(data)
    bad["categories"][0]["flip_pairs"] = []
    with pytest.raises(ValueError, match="flip pairs differ"):
        import_annotations(store, ds["id"], "coco", {"b.json": json.dumps(bad).encode()})
    edges = json.loads(data)
    edges["categories"][0]["skeleton"] = [[1, 2]]
    edges["annotations"][0]["bbox"] = []
    res = import_annotations(store, ds["id"], "coco", {"e.json": json.dumps(edges).encode()})
    assert res["warnings"] and res["skipped"]["no_box"] == 1
    with pytest.raises(ValueError, match="COCO keypoints"):
        export(store, ds["id"], "yolo")


def test_prelabel_fills_only_free_points_and_keeps_corrections(kpt_project, kpt_trained, synthetic_kpt):
    from cvlib.annotate.prelabel import prelabel

    store, p, ds = kpt_project
    work, _ = kpt_trained
    lid = p["labels"][0]["id"]
    src = json.loads((synthetic_kpt / "train.json").read_text())
    items = {it["name"]: it for it in store.list_items(ds["id"])["items"]}
    im = next(i for i in src["images"] if any(a["image_id"] == i["id"] for a in src["annotations"]))
    ann = next(a for a in src["annotations"] if a["image_id"] == im["id"])
    it = items[Path(im["file_name"]).name]
    # one confirmed point (top), one corrected (left), one rejected (right), the rest empty
    kps = [11.0, 12.0, 2, 13.0, 14.0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    store.save_annotations(it["id"], [_inst(lid, ann["bbox"], kps, ["", "manual", "rejected", "", ""])])
    res = prelabel(store, ds["id"], KPT_SMOKE, str(work / "best.pt"), conf=0.0, mode="all")
    assert res["task"] == "keypoint" and res["items"] == 1 and res["no_instances"] == len(items) - 1
    a = store.get_annotations(it["id"])[0]["attributes"]
    assert a["keypoints"][:6] == [11.0, 12.0, 2, 13.0, 14.0, 1] and a["kp_state"][:3] == ["", "manual", "rejected"]
    assert a["keypoints"][6:9] == [0.0, 0.0, 0]
    assert a["kp_state"][3:] == ["pending", "pending"] and all(c is not None for c in a["kp_conf"][3:])
    assert store.get_item(it["id"])["n_pending"] == 1
    # the user corrects one pending point (bottom) and the rerun keeps it; centre is refreshed
    a["keypoints"][9:12] = [1.0, 2.0, 2]
    a["kp_state"][3] = "manual"
    store.save_annotations(it["id"], [_inst(lid, ann["bbox"], a["keypoints"], a["kp_state"], a["kp_conf"])])
    res = prelabel(store, ds["id"], KPT_SMOKE, str(work / "best.pt"), conf=0.0, mode="all")
    b = store.get_annotations(it["id"])[0]["attributes"]
    assert b["keypoints"][9:12] == [1.0, 2.0, 2] and b["kp_state"] == ["", "manual", "rejected", "manual", "pending"]
    assert res["kept_points"] == 3 and res["rejected_points"] == 1 and res["predicted_points"] == 1
    # by default an image with a confirmed point is left alone, and one with boxes only (in progress) is filled in
    empty = _inst(lid, ann["bbox"], [0] * 15, [""] * 5)
    store.save_annotations(it["id"], [empty])
    assert store.get_item(it["id"])["status"] == "in_progress"
    assert prelabel(store, ds["id"], KPT_SMOKE, str(work / "best.pt"), conf=0.0)["items"] == 1
    store.save_annotations(it["id"], [_inst(lid, ann["bbox"], b["keypoints"], b["kp_state"], b["kp_conf"])])
    assert prelabel(store, ds["id"], KPT_SMOKE, str(work / "best.pt"), conf=0.0)["items"] == 0
    # a high floor leaves the free point unlabelled; reject clears the rest
    prelabel(store, ds["id"], KPT_SMOKE, str(work / "best.pt"), conf=1.0, mode="all")
    assert store.resolve_keypoint_pending(ds["id"], accept=False) in (0, 1)
    c = store.get_annotations(it["id"])[0]["attributes"]
    assert "pending" not in c["kp_state"] and c["keypoints"][:6] == [11.0, 12.0, 2, 13.0, 14.0, 1]
    with pytest.raises(ValueError, match="error analysis"):
        prelabel(store, ds["id"], KPT_SMOKE, str(work / "best.pt"), mode="analyze")


def test_prelabel_refuses_another_skeleton(tmp_path, kpt_trained):
    from cvlib.annotate.prelabel import prelabel
    from cvlib.data.keypoints import SkeletonError

    store = AnnotationStore(tmp_path / "db.sqlite", tmp_path / "files")
    p = store.create_project("people", ["person"], task="keypoint", skeleton="coco_person")
    ds = store.create_dataset(p["id"], "d")
    with pytest.raises(SkeletonError, match="lacks"):
        prelabel(store, ds["id"], KPT_SMOKE, str(kpt_trained[0] / "best.pt"))


def test_cli_creates_keypoint_projects(tmp_path, synthetic_kpt):
    from cvlib.cli.main import main

    db = str(tmp_path / "cli.db")
    assert main(["annotate", "--db", db, "new", "kites", "--task", "keypoint", "--labels", "kite",
                 "--skeleton", "kite5"]) == 0
    assert main(["annotate", "--db", db, "add-images", "1", str(synthetic_kpt / "images")]) == 0
    assert main(["annotate", "--db", db, "import", "1", str(synthetic_kpt / "train.json"), "--format", "coco"]) \
        in (0, None)
    out = tmp_path / "out.json"
    assert main(["annotate", "--db", db, "export", "1", str(out), "--format", "coco"]) in (0, None)
    assert json.loads(out.read_text())["categories"][0]["keypoints"][-1] == "centre"

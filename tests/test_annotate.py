"""Annotation store, import / export, quality checks, snapshots and pre-labelling."""

from __future__ import annotations

import json
import zipfile
from io import BytesIO
from pathlib import Path

import pytest
from sqlalchemy import update

from cvlib.annotate import AnnotationStore
from cvlib.annotate.db import Item
from cvlib.annotate.formats import bundle_from_bytes, export, import_annotations, read_bundle
from cvlib.annotate.prelabel import class_mapping, match, prelabel, progress_writer
from cvlib.cli.main import main
from cvlib.data.coco import COCODetection

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["square", "circle", "triangle"]


@pytest.fixture
def store(tmp_path) -> AnnotationStore:
    return AnnotationStore(tmp_path / "a.db", files_dir=tmp_path / "files")


@pytest.fixture
def ds(store, synthetic_dataset):
    p = store.create_project("shapes", CLASSES, tags=["night"])
    d = store.create_dataset(p["id"], "train")
    assert store.import_folder(d["id"], synthetic_dataset / "train") == 12
    return d["id"]


def box(label, x, y, w, h, **kw):
    return {"shape_type": "bbox", "geometry": [x, y, w, h], "label_id": label, **kw}


def test_projects_and_labels(store):
    p = store.create_project("p", ["car", {"name": "person", "attributes": [{"name": "occluded", "type": "bool"}]}])
    assert [lb["id"] for lb in p["labels"]] == [1, 2] and p["labels"][0]["color"].startswith("#")
    # ids survive edits; new labels get fresh ids
    p = store.update_project(p["id"], labels=[p["labels"][1], {"name": "bike"}])
    assert [(lb["id"], lb["name"]) for lb in p["labels"]] == [(2, "person"), (3, "bike")]
    with pytest.raises(ValueError, match="unique"):
        store.update_project(p["id"], labels=[{"name": "a"}, {"name": "a"}])
    with pytest.raises(ValueError, match="attribute type"):
        store.create_project("q", [{"name": "x", "attributes": [{"name": "a", "type": "colour"}]}])
    assert store.list_projects()[0]["name"] == "p"


def test_items_paging_and_status(store, ds):
    page = store.list_items(ds, limit=5)
    assert len(page["items"]) == 5 and page["next"] == page["items"][-1]["id"]
    rest = store.list_items(ds, after=page["next"], limit=100)
    assert len(rest["items"]) == 7 and rest["next"] is None
    it = page["items"][0]
    assert it["width"] == 128 and it["status"] == "unlabeled" and it["name"].endswith(".jpg")
    # re-importing skips known files
    assert store.import_folder(ds, Path(it["path"]).parent) == 0

    saved = store.save_annotations(it["id"], [box(1, 10, 10, 20, 20), {"shape_type": "tag", "label_id": 1}])
    assert saved["item"]["status"] == "in_progress" and saved["item"]["n_ann"] == 1
    with pytest.raises(ValueError, match="not defined"):
        store.save_annotations(it["id"], [box(9, 0, 0, 5, 5)])
    with pytest.raises(ValueError, match="positive"):
        store.save_annotations(it["id"], [box(1, 0, 0, 0, 5)])
    assert store.set_status([it["id"]], "done") == 1
    assert store.list_items(ds, status="done")["items"][0]["id"] == it["id"]
    nb = store.neighbours(page["items"][1]["id"])
    assert nb["prev"] == it["id"] and nb["next"] == page["items"][2]["id"]
    assert store.neighbours(it["id"], status="done") == {"prev": None, "next": None}
    counts = store.get_dataset(ds)["status_counts"]
    assert counts["done"] == 1 and counts["unlabeled"] == 11


def test_pending_review(store, ds):
    items = store.list_items(ds)["items"]
    for it in items[:2]:
        store.save_annotations(it["id"], [box(1, 0, 0, 10, 10, status="pending", source="model", confidence=0.9),
                                          box(2, 50, 50, 10, 10, status="pending", source="model", confidence=0.2)])
    assert store.get_dataset(ds)["pending"] == 4
    assert [i["id"] for i in store.list_items(ds, order="pending")["items"]] == [items[0]["id"], items[1]["id"]]
    assert store.resolve_pending(ds, accept=True, min_confidence=0.5) == 2
    assert store.resolve_pending(ds, accept=False) == 2
    it = store.get_item(items[0]["id"])
    assert it["n_ann"] == 1 and it["n_pending"] == 0


def test_stats_and_checks(store, ds):
    a, b = store.list_items(ds, limit=2)["items"]
    store.save_annotations(a["id"], [box(1, 10, 10, 2, 2), box(1, 100, 100, 50, 50), box(2, 20, 20, 30, 30),
                                     box(2, 21, 20, 30, 30)], status="done")
    store.save_annotations(b["id"], [box(1, 5, 5, 40, 40), box(3, 0, 0, 5, 5, status="pending", confidence=0.5)],
                           status="done")
    st = store.stats(ds)
    assert {c["name"]: c["count"] for c in st["labels"]} == {"square": 3, "circle": 2, "triangle": 0}
    assert st["boxes"] == 5 and sum(st["sizes"].values()) == 5 and sum(st["size_hist"]) == 5
    ck = store.checks(ds)
    assert ck["totals"] == {"tiny": 1, "out_of_bounds": 1, "duplicate": 1, "pending_in_done": 1}


def test_coco_snapshot_trains_from_absolute_paths(store, ds, synthetic_dataset):
    res = import_annotations(store, ds, "coco", read_bundle(synthetic_dataset / "train.json"))
    assert res["items"] == 12 and res["unmatched_count"] == 0
    snap = store.snapshot(ds, val_fraction=0.25, seed=1)
    assert snap["counts"]["train"]["images"] == 9 and snap["counts"]["val"]["images"] == 3
    over = store.snapshot_overrides(snap["id"])
    assert "num_classes=3" in over and "data.train.img_dir=/" in over
    # the overrides go through the recipe loader exactly as a job would use them
    from cvlib.core.config import load_recipe

    recipe = load_recipe(ROOT / "configs/recipes/yolox_synthetic_smoke.yaml", over)
    train = COCODetection(recipe["data"]["train"]["ann_file"], recipe["data"]["train"]["img_dir"])
    ref = COCODetection(synthetic_dataset / "train.json", synthetic_dataset / "train")
    assert len(train) == 9 and train.class_names == ref.class_names
    assert train.load(0)[0].shape == (128, 128, 3)
    total = sum(len(train._targets[i][0]) for i in range(len(train)))
    assert total == snap["counts"]["train"]["boxes"]


def test_export_import_roundtrip(store, ds, synthetic_dataset):
    import_annotations(store, ds, "coco", read_bundle(synthetic_dataset / "train.json"))
    ref = {it["name"]: sorted((a["label_id"], tuple(round(v) for v in a["geometry"])) for a in anns)
           for it, anns in store.iter_annotations(ds)}
    for fmt in ("coco", "yolo", "voc"):
        data, name = export(store, ds, fmt)
        p2 = store.create_project(f"copy-{fmt}", [])  # labels come from the file
        d2 = store.create_dataset(p2["id"], "d")
        store.import_folder(d2["id"], synthetic_dataset / "train")
        if fmt == "yolo":  # YOLO class ids are positions: give the classes in the same order
            store.update_project(p2["id"], labels=[{"name": n} for n in CLASSES])
        res = import_annotations(store, d2["id"], fmt, bundle_from_bytes(data, name))
        assert res["unmatched_count"] == 0, fmt
        names = {lb["id"]: lb["name"] for lb in store.get_project(p2["id"])["labels"]}
        src_names = {lb["id"]: lb["name"] for lb in store.get_project(1)["labels"]}
        got = {it["name"]: sorted((names[a["label_id"]], tuple(round(v) for v in a["geometry"])) for a in anns)
               for it, anns in store.iter_annotations(d2["id"])}
        want = {k: sorted((src_names[lab], g) for lab, g in v) for k, v in ref.items()}
        assert got == want, fmt
    with zipfile.ZipFile(BytesIO(export(store, ds, "yolo")[0])) as z:
        assert z.read("classes.txt").decode().split() == CLASSES


def test_match_and_class_mapping():
    gts = [box(1, 0, 0, 10, 10), box(2, 50, 50, 10, 10)]
    preds = [dict(box(1, 1, 1, 10, 10), confidence=0.9), dict(box(1, 50, 50, 10, 10), confidence=0.8)]
    fp, fn = match(preds, gts, 0.5)
    assert fp == {1} and fn == {1}
    labels = [{"id": 5, "name": "Car"}, {"id": 7, "name": "person"}]
    assert class_mapping(["person", "bicycle", "car"], labels, 3) == {0: 7, 2: 5}
    assert class_mapping(None, labels, 2) == {0: 5, 1: 7}
    assert class_mapping(["a", "b", "c"], labels, 3) == {}


def test_prelabel_and_analyze(store, ds, synthetic_dataset, tmp_path):
    recipe = ROOT / "configs/recipes/yolox_synthetic_smoke.yaml"
    over = ["num_classes=3", "data.img_size=128", "postprocess.score_thr=1.0e-6"]
    prog = tmp_path / "metrics.jsonl"
    # a randomly initialised model with conf 0 predicts plenty of boxes; classes map by position
    out = prelabel(store, ds, recipe, None, conf=0.0, mode="unlabeled", device="cpu", overrides=over,
                   progress=progress_writer(prog))
    assert out["items"] == 12 and out["predictions"] > 0, out
    assert json.loads(prog.read_text().splitlines()[-1])["progress"] == 1.0
    it = store.list_items(ds, order="pending")["items"][0]
    anns = store.get_annotations(it["id"])
    assert anns and all(a["status"] == "pending" and a["source"] == "model" for a in anns)
    assert it["status"] == "unlabeled"  # predictions alone do not count as labelling

    # analyze: one finished item with a box the model surely misses at conf 0.99
    store.save_annotations(it["id"], [box(1, 3, 3, 9, 9)], status="done")
    out = prelabel(store, ds, recipe, None, conf=0.99, mode="analyze", device="cpu", overrides=over)
    assert out["items"] == 1 and out["fn"] == 1
    item = store.get_item(it["id"])
    assert item["fn"] == 1 and store.get_dataset(ds)["errors"] == 1
    assert store.get_annotations(it["id"])[0]["flag"] == "fn"
    assert store.list_items(ds, order="errors")["items"][0]["id"] == it["id"]


def test_cli(tmp_path, synthetic_dataset, capsys):
    db = str(tmp_path / "c.db")
    assert main(["annotate", "--db", db, "new", "shapes", "--labels", *CLASSES]) == 0
    assert main(["annotate", "--db", db, "add-images", "1", str(synthetic_dataset / "train")]) == 0
    assert main(["annotate", "--db", db, "import", "1", str(synthetic_dataset / "train.json"), "--format", "coco"]) == 0
    out = tmp_path / "voc.zip"
    assert main(["annotate", "--db", db, "export", "1", str(out), "--format", "voc"]) == 0
    assert zipfile.is_zipfile(out)
    assert main(["annotate", "--db", db, "snapshot", "1", "--val", "0.25"]) == 0
    assert main(["annotate", "--db", db, "ls"]) == 0
    text = capsys.readouterr().out
    assert "added 12 images" in text and "dataset 1: default" in text and "data.train.ann_file=" in text


def test_import_tolerates_bom_and_reports_bad_files(store, ds):
    it = store.list_items(ds)["items"][0]
    stem = Path(it["name"]).stem
    files = {"classes.txt": "\ufeffcircle\nsquare\n".encode(),
             f"labels/{stem}.txt": "\ufeff1 0.5 0.5 0.2 0.2\n".encode()}
    res = import_annotations(store, ds, "yolo", files)
    assert res["items"] == 1 and res["unmatched_count"] == 0
    names = {lb["id"]: lb["name"] for lb in store.get_dataset(ds)["project"]["labels"]}
    assert "\ufeffcircle" not in names.values()
    assert [names[a["label_id"]] for a in store.get_annotations(it["id"])] == ["square"]
    with pytest.raises(ValueError, match="not valid XML"):
        import_annotations(store, ds, "voc", {"a.xml": b"<annotation><object>"})
    bad = {"images": [{"id": 1, "file_name": it["name"]}], "annotations": [{"image_id": 1, "bbox": [0, 0, 5, 5]}]}
    with pytest.raises(ValueError, match="malformed coco"):
        import_annotations(store, ds, "coco", {"a.json": json.dumps(bad).encode()})
    with pytest.raises(KeyError):
        import_annotations(store, 999, "coco", {})


def test_import_reads_yolo_polygons_and_refuses_malformed_lines(store, ds):
    """A YOLO segmentation line is a polygon, not a box with a confidence; a short line or a VOC object without
    a box is an error instead of being dropped (with replace, that silently erased the image's labels)."""
    it = store.list_items(ds)["items"][0]
    stem, W, H = Path(it["name"]).stem, it["width"], it["height"]
    files = {"classes.txt": b"circle\nsquare\n",
             f"{stem}.txt": b"0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n1 0.5 0.5 0.2 0.2 0.9\n\n"}
    import_annotations(store, ds, "yolo", files)
    poly, box = store.get_annotations(it["id"])
    assert poly["shape_type"] == "polygon" and poly["geometry"] == pytest.approx(
        [0.1 * W, 0.1 * H, 0.5 * W, 0.1 * H, 0.5 * W, 0.5 * H, 0.1 * W, 0.5 * H])
    assert box["shape_type"] == "bbox" and box["confidence"] == pytest.approx(0.9)
    for line, msg in ((b"0 0.5", "got 2 values"), (b"0 1 2 3 4 5 6 7", "got 8 values"), (b"0 a b c d", "not numbers")):
        with pytest.raises(ValueError, match=msg):
            import_annotations(store, ds, "yolo", {"classes.txt": b"circle\n", f"{stem}.txt": line})
    assert len(store.get_annotations(it["id"])) == 2  # nothing was replaced
    with pytest.raises(ValueError, match="has no bndbox"):
        import_annotations(store, ds, "voc", {"a.xml": f"<annotation><filename>{it['name']}</filename><object>"
                                                       "<name>circle</name></object></annotation>".encode()})


def test_new_label_does_not_reuse_a_deleted_id(store, ds):
    p = store.get_dataset(ds)["project"]
    it = store.list_items(ds)["items"][0]
    last = max(p["labels"], key=lambda lb: lb["id"])
    store.save_annotations(it["id"], [box(last["id"], 1, 1, 5, 5)], status="done")
    kept = [lb for lb in p["labels"] if lb["id"] != last["id"]]
    labels = store.update_project(p["id"], labels=[*kept, {"name": "bike"}])["labels"]
    bike = next(lb for lb in labels if lb["name"] == "bike")
    assert bike["id"] > last["id"]  # the old boxes stay "unknown label", not bikes
    # tags too
    store.update_project(p["id"], tags=[{"name": "night"}])
    t1 = store.get_project(p["id"])["tags"][0]["id"]
    assert store.update_project(p["id"], tags=[{"name": "rain"}])["tags"][0]["id"] > t1


def test_item_with_a_removed_label_stays_savable(store, ds):
    p = store.get_dataset(ds)["project"]
    it = store.list_items(ds)["items"][0]
    gone, keep = p["labels"][0], p["labels"][1]
    store.save_annotations(it["id"], [box(gone["id"], 1, 1, 5, 5)], status="in_progress")
    store.update_project(p["id"], labels=[lb for lb in p["labels"] if lb["id"] != gone["id"]])
    # the editor sends the old box back together with a new one
    anns = store.get_annotations(it["id"]) + [box(keep["id"], 10, 10, 5, 5)]
    store.save_annotations(it["id"], anns)
    assert len(store.get_annotations(it["id"])) == 2
    # a label the item never had must still exist
    other = store.list_items(ds)["items"][1]
    with pytest.raises(ValueError, match="not defined"):
        store.save_annotations(other["id"], [box(gone["id"], 1, 1, 5, 5)])


def test_counters_follow_bulk_accept_and_reject(store, ds):
    it, it2 = store.list_items(ds)["items"][:2]
    fp = dict(box(1, 1, 1, 5, 5), status="pending", source="model", confidence=0.9, flag="fp")
    fn = dict(box(2, 20, 20, 5, 5), flag="fn")
    store.save_annotations(it["id"], [fp, fn], status="done")
    store.save_annotations(it2["id"], [fp], status="done")
    item = store.get_item(it["id"])
    assert (item["fp"], item["fn"], item["n_pending"]) == (1, 1, 1)
    store.resolve_pending(ds, accept=False)  # dropping the false positives
    item = store.get_item(it["id"])
    assert (item["fp"], item["fn"], item["n_pending"]) == (0, 1, 0)
    # accepting a prediction clears its fp flag, as the editor does
    store.save_annotations(it2["id"], [fp], status="done")
    store.resolve_pending(ds, accept=True)
    item2 = store.get_item(it2["id"])
    assert item2["fp"] == 0 and item2["n_ann"] == 1
    assert store.get_annotations(it2["id"])[0]["flag"] == ""


# ---------------------------------------------------------------------------- snapshots, edits during a run
def test_snapshot_never_writes_into_an_older_folder(store, ds):
    for it in store.list_items(ds, limit=4)["items"]:
        store.save_annotations(it["id"], [box(1, 1, 1, 9, 9)], status="done")
    first = store.snapshot(ds, "a", 0.5)
    kept = (Path(first["path"]) / "train.json").read_text()
    from cvlib.annotate.db import Snapshot

    with store.Session.begin() as s:  # SQLite gives the id of a deleted row to the next one
        s.delete(s.get(Snapshot, first["id"]))
    second = store.snapshot(ds, "b", 0.25, seed=3)
    assert second["path"] != first["path"] and (Path(first["path"]) / "train.json").read_text() == kept


def test_non_finite_geometry_is_refused(store, ds):
    it = store.list_items(ds, limit=1)["items"][0]
    with pytest.raises(ValueError):
        store.save_annotations(it["id"], [box(1, float("nan"), 1, 9, 9)])
    assert store.get_annotations(it["id"]) == []


def test_least_sure_first(store, ds):
    ids = [it["id"] for it in store.list_items(ds)["items"]][:4]

    def guess(conf, **more):
        return {"shape_type": "bbox", "geometry": [1, 1, 9, 9], "label_id": 1, "confidence": conf, "source": "model",
                "status": "pending", **more}

    store.save_annotations(ids[0], [guess(0.9), guess(0.7)])
    store.save_annotations(ids[1], [guess(0.4), guess(0.99, status="accepted")])
    store.save_annotations(ids[2], [guess(0.6)])
    store.save_annotations(ids[3], [guess(0.1, flag="fp")])  # an error analysis asks nothing about doubt
    page = store.list_items(ds, order="unsure")["items"]
    assert [it["id"] for it in page] == [ids[1], ids[2], ids[0]]
    assert [round(it["doubt"], 3) for it in page] == [0.6, 0.4, 0.2]
    first = store.list_items(ds, order="unsure", limit=1)
    assert [it["id"] for it in store.list_items(ds, order="unsure", limit=1, after=first["next"])["items"]] == [ids[2]]
    assert store.neighbours(ids[2], order="unsure") == {"prev": ids[1], "next": ids[0]}
    assert store.neighbours(ids[1], order="unsure") == {"prev": None, "next": ids[2]}
    assert store.neighbours(ids[2], "done", "unsure") == {"prev": None, "next": None}
    store.save_annotations(ids[1], [], status="done")  # reviewed: it leaves the list, the least sure one is next
    assert store.get_item(ids[1])["doubt"] is None
    assert store.neighbours(ids[1], order="unsure") == {"prev": None, "next": ids[2]}
    with store.Session.begin() as s:  # a database from before the column
        s.execute(update(Item).values(doubt=None))
    assert [it["id"] for it in store.list_items(ds, order="unsure")["items"]] == [ids[2], ids[0]]


def test_prelabel_leaves_items_finished_during_the_run(store, ds, monkeypatch):
    from cvlib.server.inference import InferenceService

    first, second, third = (it["id"] for it in store.list_items(ds, limit=3)["items"])
    real, calls = InferenceService.predict, []

    def predict(self, *a, **kw):  # while the model looks at the first image, people finish the first and the third
        if not calls:
            store.save_annotations(first, [box(1, 3, 3, 9, 9)], status="done")
            store.save_annotations(third, [box(2, 4, 4, 9, 9)], status="done")
        calls.append(1)
        return real(self, *a, **kw)

    monkeypatch.setattr(InferenceService, "predict", predict)
    seen = []
    out = prelabel(store, ds, ROOT / "configs/recipes/yolox_synthetic_smoke.yaml", None, conf=0.0, device="cpu",
                   overrides=["num_classes=3", "data.img_size=64", "postprocess.score_thr=1.0e-6"],
                   progress=lambda n, total: seen.append((n, total)))
    assert out["changed"] == 2 and out["items"] == 10 and len(calls) == 11
    assert seen == [(n, 12) for n in range(1, 13)]
    for iid in (first, third):
        assert store.get_item(iid)["status"] == "done" and len(store.get_annotations(iid)) == 1
    assert store.get_annotations(second)

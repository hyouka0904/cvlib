"""Polygon annotations: validation, statistics, checks, COCO segmentation export and import."""

from __future__ import annotations

import json

import pytest

from cvlib.annotate import AnnotationStore
from cvlib.annotate.formats import export, import_annotations
from cvlib.annotate.shapes import polygon_area, shape_box

CLASSES = ["square", "circle", "triangle"]


@pytest.fixture
def store(tmp_path) -> AnnotationStore:
    return AnnotationStore(tmp_path / "a.db", files_dir=tmp_path / "files")


@pytest.fixture
def ds(store, synthetic_dataset):
    p = store.create_project("shapes", CLASSES)
    d = store.create_dataset(p["id"], "train")
    store.import_folder(d["id"], synthetic_dataset / "train")
    return d["id"]


def poly(label, *pts, **kw):
    return {"shape_type": "polygon", "geometry": list(pts), "label_id": label, **kw}


TRI = (10, 10, 50, 10, 10, 40)  # right triangle, legs 40 and 30: area 600, box [10, 10, 40, 30]


def test_area_and_box():
    assert polygon_area(TRI) == 600
    assert shape_box({"shape_type": "polygon", "geometry": list(TRI)}) == [10, 10, 40, 30]
    assert shape_box({"shape_type": "bbox", "geometry": [1, 2, 3, 4]}) == [1, 2, 3, 4]
    assert shape_box({"shape_type": "tag", "geometry": []}) is None


def test_validation(store, ds):
    it = store.list_items(ds)["items"][0]
    with pytest.raises(ValueError, match="3 points"):
        store.save_annotations(it["id"], [poly(1, 0, 0, 5, 5)])
    with pytest.raises(ValueError, match="3 points"):
        store.save_annotations(it["id"], [poly(1, 0, 0, 5, 5, 10, 10)])  # collinear: zero area
    store.save_annotations(it["id"], [poly(1, *TRI)], status="done")
    assert store.get_item(it["id"])["n_ann"] == 1


def test_stats_checks_and_coco(store, ds):
    a, b = store.list_items(ds)["items"][:2]
    store.save_annotations(a["id"], [poly(1, *TRI), poly(1, 11, 10, 50, 10, 10, 40)], status="done")
    store.save_annotations(b["id"], [{"shape_type": "bbox", "geometry": [5, 5, 20, 20], "label_id": 2}], status="done")
    st = store.stats(ds)
    assert st["boxes"] == 3 and st["labels"][0]["count"] == 2
    kinds = [i["kind"] for i in store.checks(ds)["issues"]]
    assert kinds == ["duplicate"]
    coco = store.coco(ds)
    tri = [x for x in coco["annotations"] if "segmentation" in x]
    assert len(tri) == 2 and tri[0]["bbox"] == [10, 10, 40, 30] and tri[0]["area"] == 600
    assert tri[0]["segmentation"] == [list(map(float, TRI))]
    sq = [x for x in coco["annotations"] if "segmentation" not in x]
    assert sq[0]["bbox"] == [5, 5, 20, 20]


def test_export_import_roundtrip(store, ds):
    it = store.list_items(ds)["items"][0]
    store.save_annotations(it["id"], [poly(3, *TRI)], status="done")
    data, name = export(store, ds, "coco")
    files = {name: data}
    # YOLO / VOC take the polygon's box
    yolo, _ = export(store, ds, "yolo")
    assert yolo
    import_annotations(store, ds, "coco", files)
    assert store.get_annotations(it["id"])[0]["shape_type"] == "bbox"
    res = import_annotations(store, ds, "coco", files, polygons=True)
    assert res
    got = store.get_annotations(it["id"])[0]
    assert got["shape_type"] == "polygon" and got["geometry"] == list(map(float, TRI))
    assert json.loads(data)["annotations"][0]["segmentation"]

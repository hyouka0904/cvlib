"""Labels that come with their pictures in one archive, as dataset sites and other tools hand them out."""

import io
import json

import numpy as np
import pytest
from PIL import Image

from cvlib.annotate.formats import import_annotations
from cvlib.annotate.shapes import join_parts, polygon_area
from cvlib.annotate.store import AnnotationStore


def png(n: int) -> bytes:
    out = io.BytesIO()
    Image.fromarray(np.full((40, 60, 3), n, np.uint8)).save(out, "png")
    return out.getvalue()


@pytest.fixture
def store(tmp_path):
    return AnnotationStore(f"sqlite:///{tmp_path / 'a.db'}", tmp_path / "files")


def new(store, task, labels):
    return store.create_dataset(store.create_project("p", labels, task=task)["id"], "d")["id"]


def labels_of(store, ds):
    names = {lb["id"]: lb["name"] for lb in store.get_dataset(ds)["project"]["labels"]}
    return {it["name"]: [names[a["label_id"]] for a in anns if a["shape_type"] != "tag"]
            for it, anns in store.iter_annotations(ds)}


@pytest.mark.parametrize("names", ["names: [dog, cat]", "names: {0: dog, 1: cat}"])
def test_a_yolo_dataset_brings_its_pictures_and_class_names(store, names):
    ds = new(store, "detect", ["cat", "dog"])  # not the order of the file
    files = {"data.yaml": names.encode(), "README.roboflow.txt": b"Provided by a user", "train/images/a.png": png(1),
             "valid/images/a.png": png(2), "train/labels/a.txt": b"0 0.5 0.5 0.2 0.2",
             "valid/labels/a.txt": b"1 0.5 0.5 0.2 0.2"}
    res = import_annotations(store, ds, "yolo", files)
    assert (res["added"], res["items"], res["unmatched_count"]) == (2, 2, 0)
    assert labels_of(store, ds) == {"train/images/a.png": ["dog"], "valid/images/a.png": ["cat"]}
    assert import_annotations(store, ds, "yolo", files)["added"] == 0  # the second time they are here


def test_a_coco_file_finds_the_pictures_next_to_it(store):
    ds = new(store, "detect", ["cat"])

    def coco(n):
        return json.dumps({"categories": [{"id": 1, "name": "cat"}], "images": [{"id": 1, "file_name": "a.png"}],
                           "annotations": [{"id": k, "image_id": 1, "category_id": 1, "bbox": [1, 1, 9, 9]}
                                           for k in range(n)]}).encode()

    res = import_annotations(store, ds, "coco", {"train/x.json": coco(1), "train/a.png": png(1), "test/x.json": coco(2),
                                                 "test/a.png": png(2)})
    assert res["added"] == 2 and labels_of(store, ds) == {"train/a.png": ["cat"], "test/a.png": ["cat", "cat"]}


def test_an_mvtec_folder_brings_its_pictures_although_their_names_repeat(store):
    ds = new(store, "anomaly", ["defect"])
    mask = io.BytesIO()
    m = np.zeros((40, 60), np.uint8)
    m[10:20, 10:30] = 255
    Image.fromarray(m).save(mask, "png")
    files = {"x/train/good/000.png": png(1), "x/test/good/000.png": png(2), "x/test/hole/000.png": png(3),
             "x/ground_truth/hole/000_mask.png": mask.getvalue()}
    for added in (3, 0):
        res = import_annotations(store, ds, "mvtec", files)
        assert (res["added"], res["items"], res["unmatched_count"]) == (added, 3, 0)
    assert labels_of(store, ds) == {"x/train/good/000.png": [], "x/test/good/000.png": [],
                                    "x/test/hole/000.png": ["hole"]}


def test_an_object_in_several_parts_keeps_its_outline(store):
    a, b = [0, 0, 10, 0, 10, 10, 0, 10], [20, 10, 30, 10, 30, 0, 20, 0]  # the other way round
    outline = join_parts([np.array(p, float).reshape(-1, 2) for p in (a, b)])
    assert polygon_area(outline.reshape(-1)) == 200
    ds = new(store, "detect", ["cat"])
    coco = {"categories": [{"id": 1, "name": "cat"}], "images": [{"id": 1, "file_name": "a.png"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 30, 10], "segmentation": [a, b]}]}
    import_annotations(store, ds, "coco", {"a.json": json.dumps(coco).encode(), "a.png": png(1)}, polygons=True)
    (_, anns), = store.iter_annotations(ds)
    assert anns[0]["shape_type"] == "polygon"

"""One folder per class into and out of a classification project; COCO outlines into class masks."""

import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from cvlib.annotate import AnnotationStore
from cvlib.annotate.folders import import_class_folders
from cvlib.annotate.formats import bundle_from_bytes, export, import_annotations
from cvlib.cli.main import main


def png(seed: int, w: int = 20, h: int = 10) -> bytes:
    img = np.random.default_rng(seed).integers(0, 255, (h, w, 3), np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    return AnnotationStore(tmp_path / "home" / "annotate.db")


def project(store, task, names):
    whole = task == "classify"
    p = store.create_project("p", [] if whole else names, tags=names if whole else [], task=task)
    return store.create_dataset(p["id"], "d")["id"]


def classes(store, dataset):
    names = {t["id"]: t["name"] for t in store.get_dataset(dataset)["project"]["tags"]}
    return {it["name"]: (it["status"], [names[a["label_id"]] for a in anns])
            for it, anns in store.iter_annotations(dataset)}


def test_an_archive_with_a_folder_per_class(store, tmp_path):
    dataset = project(store, "classify", ["cat"])
    (tmp_path / "up.png").write_bytes(png(1))
    store.add_files(dataset, [tmp_path / "up.png"])
    files = {"set/train/cat/1.png": png(1), "set/train/dog/1.png": png(2), "set/val/dog/1.png": png(3),
             "set/readme.txt": b"x", "__MACOSX/set/train/cat/._1.png": b"x", "loose.png": png(4)}
    res = import_annotations(store, dataset, "folders", files)
    assert (res["items"], res["added"], res["unmatched"]) == (3, 2, ["loose.png"])
    assert classes(store, dataset) == {"up.png": ("done", ["cat"]), "set/train/dog/1.png": ("done", ["dog"]),
                                       "set/val/dog/1.png": ("done", ["dog"])}
    assert import_annotations(store, dataset, "folders", files)["added"] == 0  # the same archive again
    assert len(classes(store, dataset)) == 3
    with zipfile.ZipFile(io.BytesIO(export(store, dataset, "folders")[0])) as z:
        assert sorted(n.split("/")[0] for n in z.namelist()) == ["cat", "dog", "dog"]
        again = bundle_from_bytes(export(store, dataset, "folders")[0], "a.zip")
    assert import_annotations(store, dataset, "folders", again)["added"] == 0


def test_a_picture_in_two_folders_keeps_both(store):
    dataset = project(store, "classify", ["a", "b"])
    import_annotations(store, dataset, "folders", {"a/1.png": png(1)})
    import_annotations(store, dataset, "folders", {"b/1.png": png(1)}, mode="append")
    assert list(classes(store, dataset).values()) == [("done", ["a", "b"])]


def test_archives_without_folders_leave_nothing(store):
    dataset = project(store, "classify", ["a"])
    with pytest.raises(ValueError, match="one folder per class"):
        import_annotations(store, dataset, "folders", {"1.png": png(1)})
    assert not list((store.files_dir / "files").rglob("*.png"))
    with pytest.raises(ValueError, match="folders"):
        import_annotations(store, project(store, "detect", ["a"]), "folders", {"a/1.png": png(1)})


def test_a_folder_is_used_in_place(store, tmp_path, capsys):
    dataset = project(store, "classify", ["cat"])
    for n, c in enumerate(["cat", "dog", "dog"]):
        (tmp_path / "set" / c).mkdir(parents=True, exist_ok=True)
        (tmp_path / "set" / c / f"{n}.png").write_bytes(png(n))
    assert main(["annotate", "--db", str(tmp_path / "home" / "annotate.db"), "import", str(dataset),
                 str(tmp_path / "set"), "--format", "folders"]) == 0
    assert "added 3 images" in capsys.readouterr().out
    assert {Path(p).parent.name for p in store.item_paths(dataset)} == {"cat", "dog"}
    assert import_class_folders(store, dataset, tmp_path / "set")["added"] == 0
    assert len(list((tmp_path / "set").rglob("*.png"))) == 3


def test_outlines_become_class_masks(store, tmp_path):
    dataset = project(store, "semantic_seg", ["cat"])
    for n in range(2):
        (tmp_path / f"{n}.png").write_bytes(png(n))
    store.add_files(dataset, [tmp_path / "0.png", tmp_path / "1.png"])
    big, small = [[0, 0, 10, 0, 10, 10, 0, 10]], [[2, 2, 4, 2, 4, 4, 2, 4]]
    coco = {"images": [{"id": n, "file_name": f"{n}.png", "width": 20, "height": 10} for n in range(3)],
            "categories": [{"id": 7, "name": "cat"}, {"id": 8, "name": "eye"}, {"id": 9, "name": "unused"}],
            "annotations": [
                {"id": 1, "image_id": 0, "category_id": 8, "segmentation": small, "area": 4, "bbox": [2, 2, 2, 2]},
                {"id": 2, "image_id": 0, "category_id": 7, "segmentation": big, "area": 100, "bbox": [0, 0, 10, 10]}]}
    res = import_annotations(store, dataset, "coco", {"a.json": json.dumps(coco).encode()})
    assert (res["items"], res["unmatched"]) == (2, ["2.png"])
    labels = {lb["name"]: lb["id"] for lb in store.get_dataset(dataset)["project"]["labels"]}
    assert set(labels) == {"cat", "background", "eye"}
    first, second = sorted(store.item_paths(dataset).values())
    m = store.read_item_mask(first)
    assert (m[3, 3], m[8, 8], m[5, 15]) == (labels["eye"], labels["cat"], labels["background"])
    assert (store.read_item_mask(second) == labels["background"]).all()
    del coco["annotations"][0]["segmentation"]
    with pytest.raises(ValueError, match="no outline"):
        import_annotations(store, dataset, "coco", {"a.json": json.dumps(coco).encode()})


def test_label_files_find_uploaded_pictures(store, tmp_path):
    """Uploads once got a random prefix; such pictures are still found by the name they had."""
    from cvlib.annotate.formats import _Matcher

    dataset = project(store, "detect", ["a"])
    for n, name in enumerate(["0123abcd-1.png", "0123abcd-2.png", "2.png", "0123abcd-3.png", "4567abcd-3.png"]):
        (tmp_path / name).write_bytes(png(n))
        store.add_files(dataset, [tmp_path / name])
    match = _Matcher(store, dataset)
    assert match.file("1.png")["name"] == match.stem("labels/1.txt")["name"] == "0123abcd-1.png"
    assert match.file("2.png")["name"] == "2.png"
    assert match.file("3.png") is None  # which of the two?

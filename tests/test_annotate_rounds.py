"""cvlib.annotate.rounds: what people do while a model goes through a data set stays, in every task."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from cvlib.annotate import AnnotationStore
from cvlib.annotate.rounds import Round

LABELS = [{"name": "a"}, {"name": "b"}]


@pytest.fixture
def store(tmp_path):
    return AnnotationStore(tmp_path / "a.db", tmp_path / "files")


def dataset(store, tmp_path, n=3, **project):
    folder = tmp_path / "pictures"
    folder.mkdir()
    for i in range(n):
        cv2.imwrite(str(folder / f"{i}.png"), np.full((32, 32, 3), 40 * i, np.uint8))
    pid = store.create_project("p", labels=LABELS, **project)["id"]
    ds = store.create_dataset(pid, "d")["id"]
    store.import_folder(ds, folder)
    return ds, [it["id"] for it in store.list_items(ds)["items"]]


def box(x=1, **more):
    return {"shape_type": "bbox", "geometry": [x, 1, 9, 9], "label_id": 1, **more}


def suggested(x=5):
    return box(x, source="model", status="pending", confidence=0.5)


def test_only_items_nobody_touched_are_saved(store, tmp_path):
    ds, (edited, finished, deleted, moved, free) = dataset(store, tmp_path, 5)
    round_, seen, saved = Round(store, ds, "all", ("items",), lambda n, total: seen.append((n, total))), [], []
    for work in round_:
        iid = work.item["id"]
        if iid == edited:  # drawn while the model looks at it, not finished
            store.save_annotations(iid, [box()], status="in_progress")
        elif iid == finished:
            store.set_status([iid], "done")
        elif iid == deleted:
            store.delete_items([iid])
        elif iid == moved:  # opened, nothing changed
            store.set_status([iid], "in_progress")
        if work.save([*work.labels, suggested()]):
            saved.append(iid)
    assert saved == [moved, free] and seen == [(n, 5) for n in range(1, 6)]
    assert [a["geometry"][0] for a in store.get_annotations(edited)] == [1] and store.get_annotations(finished) == []
    assert store.get_item(moved)["status"] == "in_progress", "the status of now, not of the start"
    report = round_.report(task="detect")
    assert report["changed"] == 3 and report["total"] == 5 and report["items"] == 0 and report["task"] == "detect"


def test_items_that_left_the_round_before_their_turn_are_not_shown(store, tmp_path):
    ds, (first, second, third) = dataset(store, tmp_path)
    round_ = Round(store, ds, "unlabeled", ())
    store.set_status([second], "done")
    assert [w.item["id"] for w in round_] == [first, third] and round_.totals == {"changed": 1}
    assert [w.item["id"] for w in Round(store, ds, "analyze", ())] == [second]
    assert Round(store, ds, "all", (), wanted=lambda anns: bool(anns)).todo == []


def test_pixels_are_guarded_like_shapes(store, tmp_path):
    ds, (first, second, _) = dataset(store, tmp_path, task="semantic_seg")
    left = []
    for work in Round(store, ds, "all", ()):
        if work.item["id"] == first:
            store.save_item_mask(first, np.ones((32, 32), np.uint8), status="in_progress")
        if not work.unchanged():
            left.append(work.item["id"])
    assert left == [first]


def test_frames_of_a_video_are_guarded_one_by_one(store, tmp_path):
    ds, (item, *_) = dataset(store, tmp_path)
    with store.Session.begin() as s:
        it = store._item(s, item)
        it.kind, it.frames = "video", 3
    store.save_annotations(item, [box(1, frame=0), box(2, frame=2)], status="in_progress")
    work = next(iter(Round(store, ds, "all", ())))
    one, other = work.at(0), work.at(2)
    store.save_annotations(item, [box(7, frame=2)], frame=2)
    assert one.save([box(3, frame=0)]) and not other.save([box(4, frame=2)])
    assert sorted(a["geometry"][0] for a in store.get_annotations(item)) == [3, 7]

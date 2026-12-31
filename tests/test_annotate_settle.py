"""One version out of two people's labels."""

import cv2
import numpy as np
import pytest

from cvlib.annotate import AnnotationStore
from cvlib.annotate.agreement import agreement
from cvlib.cli.main import main


@pytest.fixture
def store(tmp_path):
    return AnnotationStore(tmp_path / "db.sqlite", tmp_path / "files")


def pair(store, tmp_path, task, n=1, **project):
    """Two datasets with the same pictures; returns their ids and the items of both."""
    p = store.create_project(task, task=task, **project)["id"]
    paths = [tmp_path / f"{i}.png" for i in range(n)]
    for f in paths:
        cv2.imwrite(str(f), np.zeros((60, 100, 3), np.uint8))
    out = []
    for k in range(2):
        d = store.create_dataset(p, f"d{k}")["id"]
        store.add_files(d, paths)
        out.append((d, [i["id"] for i in store.list_items(d)["items"]]))
    return out


def box(x, label=1, **more):
    return {"geometry": [x, 5, 20, 20], "label_id": label, **more}


def geometry(store, item):
    return sorted((a["geometry"][0], a["label_id"]) for a in store.get_annotations(item))


def test_boxes_one_by_one(store, tmp_path):
    (d1, (a,)), (d2, (b,)) = pair(store, tmp_path, "detect", labels=["x", "y"])
    store.signed([a], "Ann", lambda: store.save_annotations(a, [box(0), box(30), box(70)], "done"))
    with pytest.raises(ValueError, match="not finished in 'd1'"):
        store.differences(a, b)
    store.save_annotations(b, [box(1), box(31, 2)], "done")
    got = store.differences(a, b)
    assert not got["whole"] and not got["settled"] and len(got["rows"]) == 3
    assert [r["differs"] for r in got["rows"]] == [False, True, True] and got["rows"][2]["second"] is None
    before = agreement(store, d1, d2)
    mine, theirs = ([x["id"] for x in got[k]["annotations"]] for k in ("first", "second"))
    it = store.signed([a], "Cy", lambda: store.settle(a, b, {"first": mine[:1], "second": theirs[1:]}))
    assert it["status"] == "reviewed" and it["settled_with"] == d2 and "before" not in it
    assert store.get_item(a)["reviewed_by"] == "Cy" and store.get_item(a)["labeled_by"] == "Ann"
    assert geometry(store, a) == [(0, 1), (31, 2)]
    after = agreement(store, d1, d2)  # still what the two had answered
    assert after["shapes"] == before["shapes"] and after["files"][0]["settled"] and not before["files"][0]["settled"]
    again = store.differences(a, b)  # and it can be decided again
    assert again["settled"] and [x["id"] for x in again["first"]["annotations"]] == mine
    store.settle(a, b, "second")
    assert geometry(store, a) == [(1, 1), (31, 2)]
    with pytest.raises(ValueError, match="no shapes"):
        store.settle(a, b, {"first": [999]})
    back = store.unsettle(a)
    assert back["status"] == "done" and back["settled_with"] is None and back["reviewed_by"] == ""
    assert geometry(store, a) == [(0, 1), (30, 1), (70, 1)] and geometry(store, b) == [(1, 1), (31, 2)]
    with pytest.raises(ValueError, match="not settled"):
        store.unsettle(a)


def test_classes_and_the_command(store, tmp_path, capsys):
    tag = {"shape_type": "tag", "geometry": []}
    (d1, one), (d2, two) = pair(store, tmp_path, "classify", 3, tags=["x", "y"])
    for i, (x, y) in enumerate([(1, 1), (1, 2), (2, 1)]):
        store.save_annotations(one[i], [{**tag, "label_id": x}], "done")
        store.save_annotations(two[i], [{**tag, "label_id": y}], "done")
    assert store.differences(one[1], two[1])["whole"]
    with pytest.raises(ValueError, match="as a whole"):
        store.settle(one[1], two[1], {"first": []})
    with pytest.raises(ValueError, match="same file"):
        store.settle(one[1], two[0], "first")
    cmd = ["annotate", "--db", str(tmp_path / "db.sqlite"), "settle", str(d1), str(d2)]
    assert main([*cmd, "--take", "second", "--by", "x" * 200]) != 0  # refused before anything is written
    assert [store.get_item(i)["status"] for i in one] == ["done"] * 3
    capsys.readouterr()
    assert main([*cmd]) == 0 and "2 files are open" in capsys.readouterr().out
    assert main([*cmd, "--take", "second", "--name", "1.png", "--by", "Cy"]) == 0
    assert store.get_annotations(one[1])[0]["label_id"] == 2 and store.get_item(one[1])["reviewed_by"] == "Cy"
    assert main([*cmd]) == 0 and "1 files are open" in capsys.readouterr().out


def test_masks(store, tmp_path):
    (d1, (a,)), (d2, (b,)) = pair(store, tmp_path, "semantic_seg", labels=["x", "y"])
    left, right = np.zeros((60, 100), np.uint8), np.zeros((60, 100), np.uint8)
    left[:30], right[:40] = 1, 2
    store.save_item_mask(a, left, "label", "done")
    store.save_item_mask(b, right, "label", "done")
    before = agreement(store, d1, d2)["pixels"]
    store.settle(a, b, "second")
    assert (store.read_item_mask(a) == right).all() and (store.original().read_item_mask(a) == left).all()
    assert agreement(store, d1, d2)["pixels"] == before
    store.settle(a, b, "first")
    assert (store.read_item_mask(a) == left).all() and store.get_item(a)["status"] == "reviewed"
    kept = tmp_path / "files" / "masks" / "settled" / str(a)
    assert kept.is_dir()
    store.unsettle(a)
    assert (store.read_item_mask(a) == left).all() and not kept.exists()
    store.settle(a, b, "second")
    store.delete_items([a])
    assert not kept.exists()


def test_panoptic(store, tmp_path):
    (d1, (a,)), (d2, (b,)) = pair(store, tmp_path, "panoptic", labels=["x", "y"])
    m, none = np.zeros((60, 100), np.uint8), np.zeros((60, 100), np.uint8)
    m[:30], m[30:] = 1, 2
    store.save_segments(a, m, none, {1: 1, 2: 1}, "done")
    store.save_segments(b, m, none, {1: 1, 2: 2}, "done")
    store.settle(a, b, "second")
    assert store.segments(a) == {1: 1, 2: 2}
    store.unsettle(a)
    assert store.segments(a) == {1: 1, 2: 1}


def video(tmp_path, frames=12):
    p = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(frames):
        w.write(np.full((48, 64, 3), i * 9, np.uint8))
    w.release()
    return p


def test_objects_and_segments_of_videos(store, tmp_path):
    v = video(tmp_path)
    p = store.create_project("o", task="vos", labels=["object"])["id"]
    items = []
    for k in range(2):
        d = store.create_dataset(p, f"d{k}")["id"]
        store.add_files(d, [v])
        items.append(store.list_items(d)["items"][0]["id"])
        m = np.zeros((48, 64), np.uint8)
        m[: 10 + 10 * k] = k + 1
        store.save_frame_mask(items[k], 2 * k, m)
        store.set_status([items[k]], "done")
    a, b = items
    store.settle(a, b, "second")
    assert [f["frame"] for f in store.mask_frames(a)["frames"]] == [2] and store.read_frame_mask(a, 2)[0].max() == 2
    assert store.get_item(a)["status"] == "reviewed"
    store.unsettle(a)
    assert [f["frame"] for f in store.mask_frames(a)["frames"]] == [0] and store.get_item(a)["status"] == "done"

    p = store.create_project("s", task="video", tags=["x", "y"])["id"]
    items = []
    for cuts in ([(0, 5, 1), (6, 11, 2)], [(0, 7, 1)]):
        d = store.create_dataset(p, "d")["id"]
        store.add_files(d, [v])
        items.append(store.list_items(d)["items"][0]["id"])
        store.save_annotations(items[-1], [{"shape_type": "tag", "geometry": [s, e], "label_id": c}
                                           for s, e, c in cuts], "done")
    a, b = items
    got = store.differences(a, b)
    assert not got["whole"] and [r["differs"] for r in got["rows"]] == [False, True]
    ids = {k: [x["id"] for x in got[k]["annotations"]] for k in ("first", "second")}
    with pytest.raises(ValueError):  # frames 6 and 7 would have two classes
        store.settle(a, b, {"first": ids["first"][1:], "second": ids["second"]})
    assert store.get_item(a)["settled_with"] is None and len(store.get_annotations(a)) == 2
    store.settle(a, b, ids | {"second": []})
    assert store.get_item(a)["settled_with"]


def test_texts_and_the_api(store, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cvlib.server import ServerConfig, create_app

    (d1, (a,)), (d2, (b,)) = pair(store, tmp_path, "ocr", labels=["text"])
    store.save_annotations(a, [box(0, attributes={"text": "O1"})], "done")
    store.save_annotations(b, [box(0, attributes={"text": "01"})], "done")
    rep = agreement(store, d1, d2)
    assert rep["files"][0]["score"] == 1 and rep["files"][0]["differs"]  # only the text is another one
    app = create_app(ServerConfig(run_scheduler=False, static_dir=tmp_path / "no-gui", annotate_dir=tmp_path / "files",
                                  db=str(tmp_path / "db.sqlite")))
    with TestClient(app) as c:
        got = c.get(f"/api/annotate/items/{a}/differences", params={"other": b}).json()
        assert got["rows"][0]["differs"] and got["version"]
        body = {"other": b, "take": {"second": [got["second"]["annotations"][0]["id"]]}}
        url = f"/api/annotate/items/{a}/settle"
        assert c.post(url, json=body, headers={"X-Base": "old"}).status_code == 409
        r = c.post(url, json=body, headers={"X-Base": got["version"], "X-Annotator": "Cy"}).json()
        assert r["item"]["reviewed_by"] == "Cy" and r["version"] != got["version"]
        assert store.get_annotations(a)[0]["attributes"]["text"] == "01"
        assert c.post(url, json={"other": b, "take": "both"}).status_code == 422
        assert c.delete(url).json()["item"]["status"] == "done"
        assert c.delete(url).status_code == 422

        d = store.create_dataset(store.create_project("o", task="vos", labels=["object"])["id"], "o")["id"]
        store.add_files(d, [video(tmp_path)])
        (v,) = [i["id"] for i in store.list_items(d)["items"]]
        store.save_frame_mask(v, 2, np.full((48, 64), 1, np.uint8))
        shown = {f: cv2.imdecode(np.frombuffer(c.get(f"/api/annotate/items/{v}/mask.png?color=true&frame={f}").content,
                                               np.uint8), 1).max() for f in (0, 2)}
        assert shown[0] == 0 and shown[2] > 0


def test_numbers_that_are_given_out_again(store, tmp_path):
    """SQLite gives the number of a deleted dataset to the next one, and a new class must not get a class's old id."""
    (d1, (a,)), (d2, (b,)) = pair(store, tmp_path, "detect", labels=["x", "y"])
    store.save_annotations(a, [box(0, 2)], "done")
    store.save_annotations(b, [box(40)], "done")
    store.settle(a, b, "second")
    store.delete_dataset(d2)
    project = store.get_dataset(d1)["project_id"]
    again = store.create_dataset(project, "again")["id"]
    store.add_files(again, [tmp_path / "0.png"])
    (c,) = [i["id"] for i in store.list_items(again)["items"]]
    store.save_annotations(c, [box(0, 2)], "done")
    assert again == d2
    rep = agreement(store, d1, again)["files"][0]
    assert not rep["settled"] and not rep["differs"]  # compared with what the first had answered
    store.update_project(project, labels=[{"id": 1, "name": "x"}, {"name": "z"}])
    assert [lb["id"] for lb in store.get_project(project)["labels"]] == [1, 3]


def test_what_one_side_drew_better_is_to_be_decided(store, tmp_path):
    (d1, (a,)), (d2, (b,)) = pair(store, tmp_path, "detect", labels=["x"])
    store.save_annotations(a, [box(0)], "done")
    store.save_annotations(b, [box(5)], "done")  # overlap 0.6: the same object, but not the same box
    rep = agreement(store, d1, d2)
    assert rep["files"][0]["score"] == 1 and rep["files"][0]["differs"] and not rep["pairs"]
    assert [r["differs"] for r in store.differences(a, b)["rows"]] == [True]

    (d1, (a,)), (d2, (b,)) = pair(store, tmp_path, "semantic_seg", labels=["x"])
    small, large = np.zeros((60, 100), np.uint8), np.zeros((60, 100), np.uint8)
    small[:20], large[:40] = 1, 1
    store.save_item_mask(a, small, "label", "done")
    store.save_item_mask(b, large, "label", "done")
    rep = agreement(store, d1, d2)
    assert rep["files"][0]["score"] == 0.5 and rep["files"][0]["differs"] and not rep["unshared"]
    store.save_item_mask(b, np.zeros((60, 100), np.uint8), "label", "done")
    rep = agreement(store, d1, d2)
    assert rep["unshared"] == 1 and rep["files"][0]["differs"]

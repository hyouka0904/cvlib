"""Several people: assignment, who labelled what, second opinions and how well they agree."""

from collections import Counter

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cvlib.annotate import AnnotationStore
from cvlib.annotate.agreement import agreement, kappa
from cvlib.cli.main import main
from cvlib.scheduler.scheduler import SchedulerConfig
from cvlib.server.app import ServerConfig, create_app


@pytest.fixture
def store(tmp_path):
    return AnnotationStore(tmp_path / "db.sqlite", tmp_path / "files")


def images(tmp_path, n=6):
    import cv2

    out = []
    for i in range(n):
        p = tmp_path / "img" / f"{i:02d}.png"
        p.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(p), np.full((40, 60, 3), 20 * i, np.uint8))
        out.append(p)
    return out


def dataset(store, tmp_path, task="detect", n=6, **kw):
    ds = store.create_dataset(store.create_project("p", task=task, **kw)["id"], "default")["id"]
    store.add_files(ds, images(tmp_path, n))
    return ds


def ids(store, ds):
    return [it["id"] for it in store.list_items(ds)["items"]]


def box(label, *geometry, kind="bbox", **kw):
    return {"shape_type": kind, "geometry": list(geometry), "label_id": label, **kw}


def test_assign_share_and_filter(store, tmp_path):
    ds = dataset(store, tmp_path, labels=["cat"])
    a = ids(store, ds)
    assert store.assign(ds, ["小明", " Ann  Lee "]) == {"小明": 3, "Ann Lee": 3}
    assert [i["id"] for i in store.list_items(ds, who="Ann Lee")["items"]] == a[3:]  # neighbours stay together
    assert store.neighbours(a[4], who="Ann Lee") == {"prev": a[3], "next": a[5]}
    assert store.neighbours(a[3], who="Ann Lee")["prev"] is None
    store.assign(ds, [""], ids=a[:2])
    assert ids_of(store, ds, "-") == a[:2]
    assert store.assign(ds, ["Bo", "Cy", "Di"], only_free=True) == {"Bo": 0, "Cy": 1, "Di": 1}
    store.save_annotations(a[5], [], status="done")
    assert store.people(ds)[0] == {"name": "Ann Lee", "assigned": 3, "finished": 1, "labeled": 0, "reviewed": 0}
    for bad in ([], ["-"], ["x" * 61], ["Bo", ""]):
        with pytest.raises(ValueError):
            store.assign(ds, bad)


def ids_of(store, ds, who):
    return [i["id"] for i in store.list_items(ds, who=who)["items"]]


def test_server_notes_who_labelled(tmp_path):
    app = create_app(ServerConfig(db=str(tmp_path / "db.sqlite"),
                                  scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path)))
    with TestClient(app) as c:
        store = AnnotationStore(tmp_path / "db.sqlite")
        ds = dataset(store, tmp_path, labels=["cat"], n=2)
        a, b = ids(store, ds)
        url = f"/api/annotate/items/{a}/annotations"

        def save(who, status=None):
            head = {"X-Annotator": who} if who else {}
            r = c.put(url, json={"annotations": [box(1, 1, 1, 9, 9)], "status": status}, headers=head)
            assert r.status_code == 200, r.text
            it = store.get_item(a)
            assert r.json()["item"]["labeled_by"] == it["labeled_by"]
            return it["labeled_by"], it["reviewed_by"]

        assert save("%E5%B0%8F%E6%98%8E") == ("小明", "")
        assert save("Ann") == ("Ann", "")  # took over an open item
        assert save(None) == ("Ann", "")  # a script without a name changes nothing
        assert save("Ann", "done") == ("Ann", "")
        assert save("Bo") == ("Ann", "")  # a correction of a finished item
        assert save("Bo", "reviewed") == ("Ann", "Bo")
        assert save("Cy", "reviewed") == ("Ann", "Bo")
        assert c.post("/api/annotate/items/status", json={"ids": [a, b], "status": "done"},
                      headers={"X-Annotator": "Di"}).json() == {"changed": 2}
        assert [(store.get_item(i)["labeled_by"], store.get_item(i)["reviewed_by"]) for i in (a, b)] \
            == [("Ann", ""), ("Di", "")]
        c.post("/api/annotate/items/status", json={"ids": [a], "status": "unlabeled"})
        assert store.get_item(a)["labeled_by"] == ""
        assert c.put(url, json={"annotations": []}, headers={"X-Annotator": "x" * 70}).status_code == 422
        r = c.post(f"/api/annotate/datasets/{ds}/assign", json={"names": ["Bo", "Cy"]})
        assert r.json() == {"assigned": {"Bo": 1, "Cy": 1}}
        assert [i["id"] for i in c.get(f"/api/annotate/datasets/{ds}/items?who=Cy").json()["items"]] == [b]
        assert c.get(f"/api/annotate/items/{a}?who=Bo").json()["next"] is None
        assert {p["name"] for p in c.get(f"/api/annotate/datasets/{ds}/people").json()} == {"Bo", "Cy", "Di"}
        d = c.post(f"/api/annotate/datasets/{ds}/second", json={"share": 1, "assignee": "Cy"}).json()
        assert d["items"] == 2 and d["name"] == "default (Cy)"
        r = c.get(f"/api/annotate/datasets/{ds}/agreement?other={d['id']}").json()
        assert (r["items"], r["waiting"]) == (0, 2)
        assert c.get(f"/api/annotate/datasets/{ds}/agreement?other={ds}").status_code == 422


def test_second_dataset_is_blind(store, tmp_path):
    ds = dataset(store, tmp_path, labels=["cat"], n=6)
    a = ids(store, ds)
    store.save_annotations(a[0], [box(1, 1, 1, 9, 9)], status="done")
    d = store.second_dataset(ds, 0.5, "Bo")
    rows = store.list_items(d["id"])["items"]
    assert len(rows) == 3 and {(r["status"], r["n_ann"], r["assignee"], r["width"]) for r in rows} \
        == {("unlabeled", 0, "Bo", 60)}
    assert store.second_dataset(ds, 0.01, status="done")["items"] == 1
    assert store.get_dataset(ds)["status_counts"]["done"] == 1
    for share in (0, 1.5):
        with pytest.raises(ValueError):
            store.second_dataset(ds, share)


def test_kappa():
    # the textbook case: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no
    assert kappa(Counter({("y", "y"): 20, ("y", "n"): 5, ("n", "y"): 10, ("n", "n"): 15})) == pytest.approx(0.4)
    assert kappa(Counter({("y", "y"): 3})) is None and kappa(Counter()) is None


def two(store, ds, first, second, status="done"):
    """Label the items of ``ds`` and of a second dataset with the same files."""
    other = store.second_dataset(ds, 1.0)["id"]
    for d, all_anns in ((ds, first), (other, second)):
        for i, anns in zip(ids(store, d), all_anns):
            store.save_annotations(i, anns, status=status)
    return other


def test_agreement_of_classes(store, tmp_path):
    ds = dataset(store, tmp_path, "classify", tags=["cat", "dog"], n=4)
    cat, dog = ([box(k, kind="tag")] for k in (1, 2))
    other = two(store, ds, [cat, cat, dog, []], [cat, dog, dog, dog])
    rep = agreement(store, ds, other)
    assert rep["classes"]["same"] == 0.5 and rep["items"] == 4 and rep["shapes"] is None
    assert {(p["first"], p["second"]) for p in rep["pairs"]} == {("cat", "dog"), ("-", "dog")}
    assert [f["score"] for f in rep["files"]] == [0, 0, 1, 1]
    back = agreement(store, other, ds)["classes"]
    assert back == pytest.approx(rep["classes"])


def test_agreement_of_shapes(store, tmp_path):
    ds = dataset(store, tmp_path, labels=["cat", "dog"], n=3)
    other = two(store, ds,
                [[box(1, 0, 0, 10, 10), box(2, 30, 0, 10, 10)], [box(1, 0, 0, 10, 10)], []],
                [[box(1, 0, 0, 10, 8), box(1, 30, 0, 10, 10), box(2, 0, 25, 5, 5)],
                 [box(1, 0, 0, 10, 0, 10, 10, 0, 10, kind="polygon"),
                  box(1, 1, 1, 10, 10, status="pending", source="model", confidence=0.4)], []])
    s = agreement(store, ds, other)
    assert s["shapes"] == {"first": 3, "second": 4, "paired": 3, "f1": pytest.approx(4 / 7), "iou": 0.5,
                           "overlap": pytest.approx((0.8 + 1 + 1) / 3), "texts": None, "points": None}
    assert {(p["first"], p["second"]): p["count"] for p in s["pairs"]} == {("dog", "cat"): 1, ("-", "dog"): 1}
    assert [f["score"] for f in s["files"]] == [pytest.approx(0.4), 1, 1]  # nothing on both sides agrees
    assert agreement(store, ds, other, iou=0.9)["shapes"]["paired"] == 2


def test_agreement_of_rotated_boxes_texts_and_keypoints(store, tmp_path):
    ds = dataset(store, tmp_path, "rotated", labels=["ship"], n=1)
    other = two(store, ds, [[box(1, 20, 20, 20, 8, 30, kind="rotated_box")]],
                [[box(1, 20, 20, 8, 20, 120, kind="rotated_box")]])
    assert agreement(store, ds, other)["shapes"]["overlap"] == pytest.approx(1, abs=0.02)  # the same rectangle

    ds = dataset(store, tmp_path, "ocr", n=1)
    other = two(store, ds, *[[[box(1, 0, 0, 20, 10, attributes={"text": t}),
                               box(1, 30, 0, 20, 10, attributes={"text": "b"})]] for t in ("a", "x")])
    assert agreement(store, ds, other)["shapes"]["texts"] == 0.5

    ds = dataset(store, tmp_path, "keypoint", n=1, skeleton="coco_person")
    points = [v for k in range(17) for v in (5 + k, 10, 2)]
    moved = [*points]
    moved[0] += 15
    moved[5] = 0  # not labelled by the second person
    other = two(store, ds, *[[[box(1, 0, 0, 30, 30, kind="keypoints", attributes={"keypoints": p})]]
                             for p in (points, moved)])
    assert agreement(store, ds, other)["shapes"]["points"] == pytest.approx(15 / 16)


def test_agreement_of_pixels(store, tmp_path):
    ds = dataset(store, tmp_path, "semantic_seg", labels=["road", "sky"], n=2)
    other = store.second_dataset(ds, 1.0)["id"]
    a, b = np.ones((40, 60), np.uint8), np.ones((40, 60), np.uint8)
    b[:10] = 2
    b[10:20] = 0  # only one side labelled these: not compared
    store.save_item_mask(ids(store, ds)[0], a, "label", "done")
    store.save_item_mask(ids(store, other)[0], b, "label", "done")
    rep = agreement(store, ds, other)
    assert rep["pixels"]["same"] == pytest.approx(2 / 3) and rep["pixels"]["miou"] == pytest.approx(1 / 3)
    assert rep["pairs"] == [{"first": "road", "second": "sky", "count": 600}] and rep["waiting"] == 1

    ds = dataset(store, tmp_path, "panoptic", labels=["car"], n=1)
    other = store.second_dataset(ds, 1.0)["id"]
    none = np.zeros((40, 60), np.uint8)
    for d, number in ((ds, 1), (other, 7)):  # the numbers of the segments are not the classes
        store.save_segments(ids(store, d)[0], a * number, none, {number: 1}, "done")
    assert agreement(store, ds, other)["pixels"]["same"] == 1


def test_agreement_of_videos(store, tmp_path):
    import cv2

    p = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(40):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()

    def both(task, first, second, **kw):
        ds = store.create_dataset(store.create_project(task, task=task, **kw)["id"], "a")["id"]
        store.add_files(ds, [p])
        return agreement(store, ds, two(store, ds, [first], [second]))

    tags = {"tags": ["walk", "run"]}
    r = both("video", [box(1, kind="tag")], [box(1, kind="tag")], **tags)
    assert r["classes"]["same"] == 1 and r["shapes"] is None
    r = both("video", [box(1, 0, 19, kind="tag"), box(2, 20, 39, kind="tag")], [box(1, kind="tag")], **tags)
    assert r["classes"] is None and r["shapes"]["overlap"] == 0.5 and r["shapes"]["f1"] == pytest.approx(2 / 3)
    # the same motion with keyframes in different places
    r = both("detect", [box(1, 0, 0, 10, 10, track_id=1, frame=0), box(1, 30, 0, 10, 10, track_id=1, frame=30)],
             [box(1, 0, 0, 10, 10, track_id=4, frame=0), box(1, 15, 0, 10, 10, track_id=4, frame=15),
              box(1, 30, 0, 10, 10, track_id=4, frame=30)], labels=["cat"])
    assert r["shapes"]["f1"] == 1 and r["shapes"]["overlap"] == pytest.approx(1)

    ds = store.create_dataset(store.create_project("vos", task="vos")["id"], "a")["id"]
    store.add_files(ds, [p])
    other = store.second_dataset(ds, 1.0)["id"]
    m = np.zeros((48, 64), np.uint8)
    m[:10, :10] = 1
    for d, number in ((ds, 1), (other, 2)):
        i = ids(store, d)[0]
        store.save_frame_mask(i, 0, m * number)
        store.set_status([i], "done")
    store.save_frame_mask(ids(store, ds)[0], 5, m)  # the other side has no mask there: not compared
    assert agreement(store, ds, other)["shapes"]["f1"] == 1


def test_agreement_of_defects_and_refusals(store, tmp_path):
    ds = dataset(store, tmp_path, "anomaly", labels=["scratch"], n=2)
    good, bad = [box(1, kind="tag")], [box(1, 0, 0, 9, 9)]
    rep = agreement(store, ds, two(store, ds, [good, bad], [good, good]))
    assert rep["classes"]["same"] == 0.5 and rep["pairs"][0] == {"first": "scratch", "second": "good", "count": 1}
    with pytest.raises(ValueError, match="different projects"):
        agreement(store, ds, dataset(store, tmp_path, "anomaly", labels=["scratch"], n=1))


def test_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    db = str(tmp_path / "db.sqlite")
    store = AnnotationStore(db)
    ds = dataset(store, tmp_path, "classify", tags=["cat", "dog"], n=4)

    def run(*args):
        assert main(["annotate", "--db", db, *map(str, args)]) in (0, None)
        return capsys.readouterr().out

    assert "Ann: 2 items" in run("assign", ds, "Ann", "Bo")
    assert "Ann" in run("assign", ds)
    assert "nobody: 4 items" in run("assign", ds, "-")
    assert "4 files without labels" in run("second", ds, "--share", 1, "--to", "Bo")
    other = ds + 1
    for d, k in ((ds, 1), (other, 2)):
        store.save_annotations(ids(store, d)[0], [box(k, kind="tag")], status="done")
    text = run("agree", ds, other)
    assert "1 files compared, 3 not finished" in text and "cat / dog: 1" in text

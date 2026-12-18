"""Detection error breakdown (TIDE-style)."""

from __future__ import annotations

import pytest

from cvlib.engine.errors import analyze, format_table


def gt(*boxes):
    """boxes: (image, category, x, y, w, h)."""
    images = sorted({b[0] for b in boxes} | {1})
    return {"images": [{"id": i} for i in images],
            "annotations": [{"id": k + 1, "image_id": b[0], "category_id": b[1], "bbox": list(b[2:]), "iscrowd": 0}
                            for k, b in enumerate(boxes)],
            "categories": [{"id": 1}, {"id": 2}]}


def det(img, cat, score, *box):
    return {"image_id": img, "category_id": cat, "score": score, "bbox": list(box)}


def test_perfect():
    g = gt((1, 1, 0, 0, 10, 10), (1, 2, 50, 50, 10, 10))
    r = analyze(g, [det(1, 1, 0.9, 0, 0, 10, 10), det(1, 2, 0.8, 50, 50, 10, 10)])
    assert r["ap50"] == pytest.approx(1.0)
    assert all(v == pytest.approx(0) for v in r["dap"].values())
    assert r["counts"]["tp"] == 2


@pytest.mark.parametrize("bad, kind", [
    (det(1, 2, 0.95, 0, 0, 10, 10), "cls"),     # right box, wrong class
    (det(1, 1, 0.95, 0, 0, 10, 4), "loc"),      # right class, IoU 0.4
    (det(1, 2, 0.95, 0, 0, 10, 4), "both"),
    (det(1, 1, 0.95, 200, 200, 10, 10), "bkg"),
])
def test_each_error_type(bad, kind):
    # class 2 needs ground truth of its own, or its false positives do not count in the mean
    g = gt((1, 1, 0, 0, 10, 10), (1, 1, 50, 50, 10, 10), (1, 2, 100, 100, 10, 10))
    r = analyze(g, [bad, det(1, 1, 0.9, 50, 50, 10, 10), det(1, 2, 0.5, 100, 100, 10, 10)])
    assert r["counts"][kind] == 1
    assert r["dap"][kind] > 0.1
    others = [t for t in r["dap"] if t not in (kind, "miss")]
    assert all(r["dap"][t] == pytest.approx(0) for t in others)


def test_dupe_and_miss():
    g = gt((1, 1, 0, 0, 10, 10), (2, 1, 0, 0, 10, 10))
    r = analyze(g, [det(1, 1, 0.9, 0, 0, 10, 10), det(1, 1, 0.95, 0, 0, 10, 9.5)])  # image 2 never found
    assert r["counts"]["dupe"] == 1 and r["counts"]["miss"] == 1
    assert r["dap"]["miss"] > 0 and r["dap"]["dupe"] >= 0
    # fixing the miss leaves one box: found, so AP50 becomes 1 when the dupe sits below the hit
    assert r["ap50"] + r["special"]["fn"] == pytest.approx(r["ap50"] + r["dap"]["miss"])
    assert "dAP" in format_table(r)


def test_fixed_cls_error_cannot_steal_a_found_box():
    g = gt((1, 1, 0, 0, 10, 10))
    r = analyze(g, [det(1, 1, 0.9, 0, 0, 10, 10), det(1, 2, 0.95, 0, 0, 10, 10)])
    # the cls error targets a box already found: fixing it drops it (no second true positive)
    assert r["counts"] == {"cls": 1, "loc": 0, "both": 0, "dupe": 0, "bkg": 0, "miss": 0, "tp": 1}
    assert r["ap50"] + r["dap"]["cls"] == pytest.approx(1.0)


def test_matches_pycocotools_ap50(synthetic_dataset):
    """The baseline AP50 is the same number COCOeval reports (101-point interpolation)."""
    import contextlib
    import io
    import json
    import random

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ann = synthetic_dataset / "train.json"
    g = json.loads(ann.read_text())
    rng = random.Random(0)
    res = []
    for a in g["annotations"]:
        x, y, w, h = a["bbox"]
        if rng.random() < 0.8:
            j = rng.uniform(-0.3, 0.3)
            res.append(det(a["image_id"], a["category_id"], rng.random(), x + j * w, y, w, h))
        if rng.random() < 0.3:
            res.append(det(a["image_id"], rng.choice([c["id"] for c in g["categories"]]), rng.random() * 0.5,
                           rng.uniform(0, 100), rng.uniform(0, 100), 20, 20))
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ann))
        ev = COCOeval(coco, coco.loadRes(res), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    assert analyze(g, res)["ap50"] == pytest.approx(ev.stats[1], abs=0.02)


def test_nothing_detected_is_all_miss():
    g = gt((1, 1, 0, 0, 10, 10), (1, 2, 50, 50, 10, 10))
    r = analyze(g, [])
    assert r["ap50"] == 0 and r["counts"]["miss"] == 2
    assert r["dap"]["miss"] == pytest.approx(1.0) and r["special"]["fn"] == pytest.approx(1.0)


def test_matches_pycocotools_with_crowds_and_many_detections(synthetic_dataset):
    """Crowd regions ignore the detections on them and only the 100 best detections of an image count."""
    import contextlib
    import io
    import json
    import random

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    g = json.loads((synthetic_dataset / "train.json").read_text())
    rng = random.Random(1)
    cats = [c["id"] for c in g["categories"]]
    next_id = max(a["id"] for a in g["annotations"]) + 1
    res = []
    for im in g["images"]:
        # a crowd region of class cats[0] in the corner; detections on it are ignored
        g["annotations"].append({"id": next_id, "image_id": im["id"], "category_id": cats[0], "bbox": [0, 0, 60, 60],
                                 "area": 3600, "iscrowd": 1})
        next_id += 1
        for _ in range(3):
            res.append(det(im["id"], cats[0], rng.uniform(0.5, 1), rng.uniform(0, 20), rng.uniform(0, 20), 30, 30))
    for a in g["annotations"]:
        if not a.get("iscrowd"):
            x, y, w, h = a["bbox"]
            shift = rng.uniform(-0.3, 0.3) * w
            res.append(det(a["image_id"], a["category_id"], rng.uniform(0.2, 0.9), x + shift, y, w, h))
    first = g["images"][0]["id"]  # 150 top-scored junk boxes of one class push its real ones past the 100 cut
    res += [det(first, cats[1], rng.uniform(0.95, 1), rng.uniform(0, 200), rng.uniform(0, 200), 10, 10)
            for _ in range(150)]  # COCO cuts per image and class
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = g
        coco.createIndex()
        ev = COCOeval(coco, coco.loadRes(res), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    assert analyze(g, res)["ap50"] == pytest.approx(ev.stats[1], abs=1e-3)


def test_merge_ranks_drops_padded_repeats():
    from cvlib.engine.evaluator import merge_ranks

    # 3 images on 2 ranks: the sampler pads rank 1 with image 1 again
    r0 = [det(1, 1, 0.9, 0, 0, 5, 5), det(1, 1, 0.8, 9, 9, 5, 5), det(3, 1, 0.7, 0, 0, 5, 5)]
    r1 = [det(2, 1, 0.9, 0, 0, 5, 5), det(1, 1, 0.9, 0, 0, 5, 5), det(1, 1, 0.8, 9, 9, 5, 5)]
    merged = merge_ranks([r0, r1])
    assert sorted((d["image_id"], d["score"]) for d in merged) == [(1, 0.8), (1, 0.9), (2, 0.9), (3, 0.7)]

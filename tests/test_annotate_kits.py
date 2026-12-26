"""Rotated box, text, anomaly, panoptic and video object projects: each from a folder of files over labels, a snapshot
and a training run to predictions that a person corrects. The runs are the smoke recipes, so only the path counts."""

from __future__ import annotations

import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from cvlib.annotate import AnnotationStore
from cvlib.annotate import formats as F
from cvlib.annotate.prelabel import prelabel
from cvlib.annotate.shapes import box_corners, mask_shape, quad_to_box, shape_mask
from cvlib.cli import main as cli
from cvlib.cli.main import main
from cvlib.imageio import imread, imwrite

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "configs/recipes"


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import make_synthetic_kits as kits
    finally:
        sys.path.pop(0)
    out = tmp_path_factory.mktemp("kit_sources")
    for name in ("rotated", "ocr", "anomaly", "panoptic", "vos"):
        kits.MAKERS[name](out / name, 0.34, 0)
    return out


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    return AnnotationStore(tmp_path / "home/cvlib.db")


def project(store, task, labels, folder, name="p"):
    p = store.create_project(name, labels, task=task)
    ds = store.create_dataset(p["id"], "d")["id"]
    assert store.import_folder(ds, folder) > 0
    return p, ds


def second(store, p, folder):
    ds = store.create_dataset(p["id"], "again")["id"]
    store.import_folder(ds, folder)
    return ds


def train(recipe, sets, wd, *more):
    assert main(["train", str(RECIPES / f"{recipe}_synthetic_smoke.yaml"), "--work-dir", str(wd), "--device", "cpu",
                 "--set", *sets, *more]) == 0
    return json.loads((wd / "report.json").read_text(encoding="utf-8")), str(wd / "best.pt")


def score_test_part(store, ds, recipe, best, tmp_path):
    """A snapshot with a test part, on which ``cvlib eval`` scores the model."""
    from cvlib.annotate.holdout import holdout_overrides

    snap = store.snapshot(ds, None, 0.2, test_fraction=0.2)
    assert snap["counts"]["test"]
    assert main(["eval", str(RECIPES / f"{recipe}_synthetic_smoke.yaml"), "--weights", best, "--device", "cpu",
                 "--save", str(tmp_path / "test.json"),
                 "--set", *holdout_overrides(store.snapshot_overrides(snap["id"]))]) == 0
    record = json.loads((tmp_path / "test.json").read_text(encoding="utf-8"))
    return snap["counts"]["test"], record


def everything(store, ds):
    """``{item name: shapes}`` without what differs between two datasets."""
    return {it["name"]: sorted((a["shape_type"], tuple(np.round(a["geometry"], 0)), a["label_id"],
                                (a["attributes"] or {}).get("text")) for a in anns)
            for it, anns in store.iter_annotations(ds)}


def pending(store, ds):
    return sum(it["n_pending"] for it, _ in store.iter_annotations(ds))


def members(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        return {n: z.read(n) for n in z.namelist()}


def test_command_line_lists_match():
    from cvlib.annotate.store import PROJECT_TASKS

    assert cli.PROJECT_TASKS == PROJECT_TASKS and cli.FORMATS == F.FORMATS


def test_shapes():
    box = [50.0, 40.0, 60.0, 20.0, 30.0]
    c = box_corners(box)
    assert np.allclose(quad_to_box(c), box, atol=0.02)
    assert np.allclose(quad_to_box(np.roll(c, 2, 0)), [50, 40, 60, 20, -150], atol=0.02)  # upside down text
    assert quad_to_box(np.array([[0, 0], [100, 0], [80, 40], [20, 40]])) is None
    m = shape_mask([{"shape_type": "rotated_box", "geometry": box}], 100, 100)
    assert m.sum() == pytest.approx(1200, rel=0.05)
    got = mask_shape(m, "rotated_box")
    assert np.allclose(got[:4], box[:4], atol=2) and abs(got[4] - 30) < 3
    assert mask_shape(np.zeros((5, 5), bool), "polygon") is None
    x, y, w, h = mask_shape(m, "bbox")
    assert abs(x + w / 2 - 50) < 1.5 and abs(y + h / 2 - 40) < 1.5


def test_files_of_the_wrong_kind_are_left_out(store, data, tmp_path):
    p = store.create_project("v", [], task="vos")
    ds = store.create_dataset(p["id"], "d")["id"]
    assert store.import_folder(ds, data / "vos") == len(list((data / "vos").glob("*.mp4")))
    with pytest.raises(ValueError, match="this project labels videos"):
        store.import_folder(store.create_dataset(p["id"], "x")["id"], data / "rotated/images")
    p = store.create_project("t", [], task="ocr")
    assert [lb["name"] for lb in p["labels"]] == ["text"]
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    shutil.copy(next((data / "vos").glob("*.mp4")), mixed)
    shutil.copy(next((data / "rotated/images").glob("*")), mixed)
    assert store.import_folder(store.create_dataset(p["id"], "d")["id"], mixed) == 1


# ---------------------------------------------------------------------------- rotated boxes


def test_rotated_boxes(store, data, tmp_path):
    p, ds = project(store, "rotated", [], data / "rotated/images")
    res = F.import_annotations(store, ds, "coco", (data / "rotated/train.json").read_bytes() and
                               F.read_bundle(data / "rotated/train.json"))
    assert res["items"] and res["annotations"] and not res["unmatched"]
    p = store.get_project(p["id"])
    truth = everything(store, ds)
    assert {s[0] for rows in truth.values() for s in rows} == {"rotated_box"}
    # the same boxes through every format
    for fmt in ("coco", "dota", "yolo"):
        blob, name = F.export(store, ds, fmt)
        other = second(store, p, data / "rotated/images")
        F.import_annotations(store, other, fmt, F.bundle_from_bytes(blob, name))
        for (it, a), (_, b) in zip(store.iter_annotations(ds), store.iter_annotations(other), strict=True):
            assert len(a) == len(b), (fmt, it["name"])
            for s, t in zip(a, b):
                assert s["label_id"] == t["label_id"]
                assert np.abs(box_corners(s["geometry"])[:, None] - box_corners(t["geometry"])[None]
                              ).sum(2).min(1).max() < 0.5, fmt
        store.delete_dataset(other)
    # what a person may draw and what not
    it = store.list_items(ds)["items"][0]
    for bad in ([1, 2, 3], [5, 5, 0, 4, 0]):
        with pytest.raises(ValueError, match="rotated box"):
            store.save_annotations(it["id"], [{"shape_type": "rotated_box", "geometry": bad,
                                               "label_id": p["labels"][0]["id"]}])
    with pytest.raises(ValueError, match="holds rotated_box"):
        store.save_annotations(it["id"], [{"shape_type": "bbox", "geometry": [1, 2, 3, 4], "label_id": 1}])
    assert store.stats(ds)["boxes"] == res["annotations"]
    assert all(i["kind"] != "out_of_bounds" for i in store.checks(ds)["issues"])

    snap = store.snapshot(ds, "s", 0.25, 0)
    report, best = train("rotated_fcos", [*store.snapshot_overrides(snap["id"]), "schedule.epochs=1"], tmp_path / "run")
    assert report["task"] == "rotated"
    # predictions on new images, corrected and accepted
    new = second(store, p, data / "rotated/images")
    out = prelabel(store, new, RECIPES / "rotated_fcos_synthetic_smoke.yaml", best, conf=0.0, device="cpu")
    assert out["items"] == out["total"] > 0 and out["predictions"] > 0
    assert pending(store, new) == out["predictions"]
    assert store.resolve_pending(new, True) == out["predictions"] and pending(store, new) == 0
    with pytest.raises(ValueError, match="the model is for"):
        prelabel(store, new, RECIPES / "crnn_synthetic_smoke.yaml", best, device="cpu")
    with pytest.raises(ValueError, match="needs trained weights"):
        prelabel(store, new, RECIPES / "rotated_fcos_synthetic_smoke.yaml", device="cpu")


# ---------------------------------------------------------------------------- texts


@pytest.fixture
def signs(data, tmp_path):
    """Pictures with three words each, one of them turned, and what they say."""
    import cv2

    rng = np.random.default_rng(0)
    rows = [ln.split("\t") for ln in (data / "ocr/train.txt").read_text(encoding="utf-8").splitlines()]
    out, texts = tmp_path / "signs", {}
    out.mkdir()
    for n in range(6):
        img, found = np.full((200, 300, 3), 90, np.uint8), []
        for k, (rel, text) in enumerate(rows[3 * n:3 * n + 3]):
            w = cv2.resize(imread(str(data / "ocr" / rel)), (90, 30))
            deg = float(rng.uniform(-35, 35)) if k == 2 else 0.0
            box = [70 + 130 * (k % 2), 50 + 90 * (k // 2), 90, 30, deg]
            q = box_corners(box)
            m = cv2.getAffineTransform(np.float32([[0, 0], [90, 0], [90, 30]]), np.float32(q[:3]))
            cv2.warpAffine(w, m, (300, 200), dst=img, borderMode=cv2.BORDER_TRANSPARENT)
            found.append((box, text))
        assert imwrite(str(out / f"sign{n}.png"), img)
        texts[f"sign{n}.png"] = found
    return out, texts


def test_texts(store, data, signs, tmp_path):
    folder, truth = signs
    p, ds = project(store, "ocr", [], folder)
    label = p["labels"][0]["id"]
    for it in store.list_items(ds)["items"]:
        rows = [{"shape_type": "rotated_box", "geometry": b, "label_id": label, "attributes": {"text": f" {t} "}}
                for b, t in truth[it["name"]]]
        rows.append({"shape_type": "bbox", "geometry": [5, 170, 40, 20], "label_id": label})  # nobody can read it
        store.save_annotations(it["id"], rows, status="done")
    r = store.stats(ds)["readiness"]
    assert (r["used"], r["total"]) == (18, 24)
    assert next(x for x in r["rows"] if x["key"] == "no_text")["count"] == 6
    assert set(r["characters"]) == {c for f in truth.values() for _, t in f for c in t}
    with pytest.raises(ValueError, match="holds bbox"):
        store.save_annotations(it["id"], [{"shape_type": "tag", "geometry": [], "label_id": 1}])

    for fmt in ("coco", "icdar"):
        blob, name = F.export(store, ds, fmt)
        other = second(store, p, folder)
        F.import_annotations(store, other, fmt, F.bundle_from_bytes(blob, name))
        a, b = everything(store, ds), everything(store, other)
        assert {k: [s[3] or "" for s in v] for k, v in a.items()} == {k: [s[3] or "" for s in v] for k, v in b.items()}
        assert all(np.allclose(s[1][:2], t[1][:2], atol=1) for k in a for s, t in zip(a[k], b[k])
                   if s[0] == t[0] == "rotated_box")
        store.delete_dataset(other)

    snap = store.snapshot(ds, "s", 0.34, 0)
    out = Path(snap["path"])
    lines = [ln.split("\t") for f in ("train.txt", "val.txt") for ln in (out / f).read_text("utf-8").splitlines()]
    assert len(lines) == 18 and all(imread(str(out / rel)) is not None for rel, _ in lines)
    assert sorted(t for _, t in lines) == sorted(t for f in truth.values() for _, t in f)
    report, best = train("crnn", [*store.snapshot_overrides(snap["id"]), "schedule.epochs=1"], tmp_path / "run")
    assert report["task"] == "ocr"
    n, record = score_test_part(store, ds, "crnn", best, tmp_path)
    assert record["images"] == n["texts"]

    # a model reads the boxes somebody drew; rejecting keeps the boxes
    new = second(store, p, folder)
    first = store.list_items(new)["items"][0]
    drawn = [{"shape_type": "rotated_box", "geometry": b, "label_id": label} for b, _ in truth[first["name"]]]
    store.save_annotations(first["id"], drawn)
    monkey_text(store, new, best)
    anns = store.get_annotations(first["id"])
    assert len(anns) == 3 and all(a["status"] == "pending" and a["attributes"]["text"] == "Ab1" for a in anns)
    monkey_text(store, new, best)  # a second run reads them again
    assert len(store.get_annotations(first["id"])) == 3
    store.resolve_pending(new, False)
    anns = store.get_annotations(first["id"])
    assert len(anns) == 3 and all(a["status"] == "accepted" and not a["attributes"]["text"] for a in anns)
    assert store.get_item(first["id"])["n_pending"] == 0 and store.get_item(first["id"])["n_ann"] == 3


def monkey_text(store, ds, best):
    """Pre-label with a reader that always reads the same (one epoch of training reads nothing)."""
    from cvlib.kits.ocr import OCRKit

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(OCRKit, "read", lambda self, model, image, device: ("Ab1", 0.9))
        prelabel(store, ds, RECIPES / "crnn_synthetic_smoke.yaml", best, mode="all", device="cpu")


def test_icdar_lines():
    from cvlib.annotate.texts import read_icdar

    rows = read_icdar("a", '10,10,50,10,50,30,10,30,"a, ""b"""\n5, 6, 25, 16, "x"\n'
                      '10 20 40 60 "y z"\n1,1,9,1,9,5,1,5,###\n')
    assert [r["attributes"]["text"] for r in rows] == ['a, "b"', "x", "y z", ""]
    assert rows[1]["geometry"][:4] == [15, 11, 20, 10]
    with pytest.raises(ValueError, match="line 1"):
        read_icdar("a", "1,2,3")


# ---------------------------------------------------------------------------- anomalies


def test_anomalies(store, data, tmp_path):
    p, ds = project(store, "anomaly", ["spot"], data / "anomaly")
    assert [t["name"] for t in p["tags"]] == ["good", "spot"]
    with pytest.raises(ValueError, match="good"):
        store.create_project("q", ["good"], task="anomaly")
    # the folders already say what is what; ground_truth pictures are no images of the dataset
    masks = [it["id"] for it in store.list_items(ds, limit=1000)["items"] if "ground_truth" in it["path"]]
    store.delete_items(masks)
    res = F.import_annotations(store, ds, "mvtec", F.read_bundle(data / "anomaly"))
    p = store.get_project(p["id"])
    r = store.stats(ds)["readiness"]
    assert r["used"] == r["total"] == res["items"] and not r["warnings"]
    names = {c["name"]: c["count"] for c in r["classes"]}
    assert names["good"] == len(list((data / "anomaly").glob("*/good/*"))) and sum(names.values()) == r["used"]

    blob, name = F.export(store, ds, "mvtec")
    files = members(blob)
    other = store.create_dataset(p["id"], "back")["id"]  # train/good and test/good have files of one name
    store.import_folder(other, data / "anomaly")
    store.delete_items([i["id"] for i in store.list_items(other, limit=1000)["items"] if "ground_truth" in i["path"]])
    back = F.import_annotations(store, other, "mvtec", F.bundle_from_bytes(blob, name))
    assert not back["unmatched"] and back["items"] == res["items"]
    assert any(k.startswith("train/good/") for k in files) and any(k.startswith("ground_truth/") for k in files)
    blob, name = F.export(store, ds, "coco")
    assert json.loads(blob)["tags"][0]["name"] == "good"

    with pytest.raises(ValueError, match="is its test"):
        store.snapshot(ds, test_fraction=0.2)
    assert store.split_info(ds)["auto"] == store.get_dataset(ds)["items"]  # MVTec's folders are no split of ours
    snap = store.snapshot(ds, "s", 0.25, 0)
    out = Path(snap["path"])
    truth = next((out / "ground_truth").rglob("*.png"))
    m = imread(str(truth), 0)
    source = next(it for it, _ in store.iter_annotations(ds) if f"{it['id']:06d}_mask" == truth.stem)
    real = imread(str(Path(Path(source["path"]).as_posix().replace("/test/", "/ground_truth/")).with_name(
        Path(source["path"]).stem + "_mask.png")), 0)
    assert ((m > 0) ^ (real > 0)).sum() < 0.1 * (real > 0).sum()
    report, best = train("patchcore_r18", [*store.snapshot_overrides(snap["id"]), "pretrained=null"], tmp_path / "run")
    assert report["task"] == "anomaly"

    new = store.create_dataset(p["id"], "again")["id"]
    store.import_folder(new, data / "anomaly/test")
    decided = store.list_items(new)["items"][0]
    store.save_annotations(decided["id"], [{"shape_type": "tag", "geometry": [], "label_id": 1}])
    res = prelabel(store, new, RECIPES / "patchcore_r18_synthetic_smoke.yaml", best, mode="all", device="cpu",
                   overrides=["pretrained=null"])
    assert res["items"] == res["total"]
    for it, anns in store.iter_annotations(new, include_pending=True):
        assert anns and (it["id"] != decided["id"] or len(anns) == 1)
        for a in anns:
            if a["shape_type"] == "polygon":
                pts = np.reshape(a["geometry"], (-1, 2))
                assert (pts >= -1).all() and (pts <= [it["width"] + 1, it["height"] + 1]).all()
    with pytest.raises(ValueError, match="own training"):
        prelabel(store, new, RECIPES / "patchcore_r18_synthetic_smoke.yaml", "resnet18_a1_in1k_backbone", device="cpu")
    # good and a defect at once is a conflict, which no snapshot uses
    good = next(it for it, a in store.iter_annotations(ds) if a[0]["shape_type"] == "tag" and a[0]["label_id"] == 1)
    store.save_annotations(good["id"], [{"shape_type": "tag", "geometry": [], "label_id": 1},
                                        {"shape_type": "bbox", "geometry": [1, 1, 9, 9], "label_id": 1}])
    r2 = store.stats(ds)["readiness"]
    assert r2["used"] == r["used"] - 1 and {x["key"]: x["count"] for x in r2["rows"]}["conflict"] == 1
    # a new kind of defect gets its tag
    p = store.update_project(p["id"], labels=[*p["labels"], {"name": "crack"}])
    assert p["tags"][-1] == {**p["tags"][-1], "name": "crack", "id": p["labels"][-1]["id"] + 1}


# ---------------------------------------------------------------------------- panoptic segments


def test_panoptic(store, data, tmp_path):
    p, ds = project(store, "panoptic", [], data / "panoptic/images")
    files = {}
    for f in F.read_bundle(data / "panoptic").items():
        files[f[0]] = f[1]
    res = F.import_annotations(store, ds, "coco", files)
    assert res["items"] and res["annotations"] and not res["unmatched"]
    p = store.get_project(p["id"])
    assert {lb["isthing"] for lb in p["labels"]} == {True, False}
    blob, name = F.export(store, ds, "coco")
    other = second(store, p, data / "panoptic/images")
    F.import_annotations(store, other, "coco", F.bundle_from_bytes(blob, name))
    for (a, _), (b, _) in zip(store.iter_annotations(ds), store.iter_annotations(other), strict=True):
        ma, mb = store.read_item_mask(a["id"]), store.read_item_mask(b["id"])
        assert ((ma > 0) == (mb > 0)).all() and len(np.unique(ma)) == len(np.unique(mb))
    snap = store.snapshot(ds, "s", 0.25, 0)
    report, best = train("panoptic_deeplab", [*store.snapshot_overrides(snap["id"]), "schedule.epochs=1"],
                         tmp_path / "run")
    assert report["task"] == "panoptic"
    n, record = score_test_part(store, ds, "panoptic_deeplab", best, tmp_path)
    assert record["images"] == n["images"]

    new = second(store, p, data / "panoptic/images")
    it = store.list_items(new)["items"][0]
    stuff = next(lb["id"] for lb in p["labels"] if not lb["isthing"])
    thing = next(lb["id"] for lb in p["labels"] if lb["isthing"])
    label = np.zeros((it["height"], it["width"]), np.uint8)
    label[:10] = 7
    empty = np.zeros_like(label)
    with pytest.raises(ValueError, match="no class"):
        store.save_segments(it["id"], label, empty, {})
    with pytest.raises(ValueError, match="not defined"):
        store.save_segments(it["id"], label, empty, {7: 99})
    store.save_segments(it["id"], label, empty, {7: stuff, 8: thing}, "in_progress")
    assert store.segments(it["id"]) == {7: stuff}
    recipe = RECIPES / "panoptic_deeplab_synthetic_smoke.yaml"
    res = prelabel(store, new, recipe, best, conf=0.0, mode="all", device="cpu")
    assert res["items"] == res["total"]
    # after an epoch the network finds little; what it could find
    from cvlib.kits.base import Prediction
    from cvlib.kits.run import KitModel

    names = {lb["id"]: lb["name"] for lb in p["labels"]}

    def predict(self, image):
        ids = np.zeros(image.shape[:2], np.int32)
        ids[:30], ids[40:60, 10:30], ids[40:60, 50:70] = 1, 2, 3
        return Prediction({"segments": [
            {"id": i, "name": names[c], "thing": c == thing, "score": 0.5 + i / 10, "share": 0.1}
            for i, c in ((1, stuff), (2, thing), (3, thing))]}, arrays={"segment_ids": ids})

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(KitModel, "predict", predict)
        res = prelabel(store, new, recipe, best, conf=0.0, mode="all", device="cpu")
    assert res["predictions"] == 3 * res["total"]
    assert pending(store, new) == 3 * res["total"]
    assert (store.read_item_mask(it["id"]) == label).all()
    assert store.resolve_segments_pending(new, True) > 0
    assert pending(store, new) == 0
    m, segs = store.read_item_mask(it["id"]), store.segments(it["id"])
    assert segs[int(m[0, 0])] == stuff and (m[:10] == m[0, 0]).all() and set(np.unique(m)) - {0} == set(segs)
    assert sum(c == stuff for c in segs.values()) == 1  # stuff is one segment
    with pytest.raises(ValueError, match="save masks"):
        store.save_annotations(it["id"], [{"shape_type": "bbox", "geometry": [1, 1, 2, 2], "label_id": thing}])


# ---------------------------------------------------------------------------- objects in videos


def object_mask(data, name, frame):
    from cvlib.kits.vos import read_object_mask

    return read_object_mask(data / f"vos/masks/{name}/{frame:05d}.png")


def test_video_objects(store, data, tmp_path):
    p, ds = project(store, "vos", [], data / "vos")
    items = {Path(i["name"]).stem: i for i in store.list_items(ds)["items"]}
    name, it = next(iter(sorted(items.items())))
    recipe = RECIPES / "stcn_synthetic_smoke.yaml"
    n = it["frames"]
    assert n >= 5
    # the published weights are not needed for the path: a random network carries the masks on
    report, best = train("stcn", ["schedule.epochs=1", *(
        f"data.{s}.{k}={v}" for s in ("train", "val") for k, v in
        (("img_dir", data / "vos/images"), ("mask_dir", data / "vos/masks"), ("list", data / f"vos/{s}.txt")))],
        tmp_path / "first")
    first = object_mask(data, name, 0)
    with pytest.raises(ValueError, match="no confirmed mask"):
        prelabel(store, ds, recipe, best, device="cpu", item=it["id"], frame=0)
    assert store.save_frame_mask(it["id"], 0, first)
    out = prelabel(store, ds, recipe, best, device="cpu", item=it["id"], frame=0)
    assert out["frames"] == n - 1
    state = store.mask_frames(it["id"])
    assert [f["state"] for f in state["frames"]] == ["confirmed"] + ["propagated"] * (n - 1)
    now = store.get_item(it["id"])
    assert (now["n_ann"], now["n_pending"], now["status"]) == (1, n - 1, "in_progress")
    # a correction, then again from there: confirmed frames stay, earlier ones are not touched
    before = store.read_frame_mask(it["id"], 1)[0]
    fixed, last = object_mask(data, name, 2).copy(), object_mask(data, name, n - 1)
    fixed[:6, :6] = 9  # an object that appears
    store.save_frame_mask(it["id"], 2, fixed)
    store.save_frame_mask(it["id"], n - 1, last)
    out = prelabel(store, ds, recipe, best, device="cpu", item=it["id"], frame=2)
    assert (out["frames"], out["kept"]) == (n - 4, 1)
    assert (store.read_frame_mask(it["id"], 1)[0] == before).all()
    assert (store.read_frame_mask(it["id"], 2)[0] == fixed).all()
    assert (store.read_frame_mask(it["id"], n - 1)[0] == last).all()
    assert 9 in store.mask_frames(it["id"])["objects"]
    out = prelabel(store, ds, recipe, best, device="cpu", item=it["id"], frame=2, direction="backward")
    assert (out["frames"], out["kept"]) == (1, 1)
    assert not store.save_frame_mask(it["id"], 2, first, confirmed=False)  # never over a confirmed one
    # accept a part, throw the rest away
    assert store.resolve_frames(it["id"], True, 0, 1) == 1
    assert store.resolve_frames(it["id"], False) == n - 4
    assert [f["frame"] for f in store.mask_frames(it["id"])["frames"]] == [0, 1, 2, n - 1]
    store.save_frame_mask(it["id"], 1, None)
    assert store.get_item(it["id"])["n_ann"] == 3 and store.read_frame_mask(it["id"], 1) == (None, "")

    # every video through the DAVIS files
    for nm, i in items.items():
        for f in range(0, i["frames"], 2):
            store.save_frame_mask(i["id"], f, object_mask(data, nm, f))
        store.set_status([i["id"]], "done")
    r = store.stats(ds)["readiness"]
    assert r["used"] == len(items)
    blob, fname = F.export(store, ds, "davis")
    other = second(store, p, data / "vos")
    res = F.import_annotations(store, other, "davis", F.bundle_from_bytes(blob, fname))
    assert res["items"] == len(items) and not res["unmatched"]
    for (a, _), (b, _) in zip(store.iter_annotations(ds), store.iter_annotations(other), strict=True):
        assert store.mask_frames(a["id"]) == store.mask_frames(b["id"])
        assert (store.read_frame_mask(a["id"], 0)[0] == store.read_frame_mask(b["id"], 0)[0]).all()
    folder = store.files_dir / "masks" / f"v{b['id']}"
    assert folder.is_dir()
    store.delete_dataset(other)
    assert not folder.exists()
    snap = store.snapshot(ds, "s", 0.34, 0)
    report, best = train("stcn", [*store.snapshot_overrides(snap["id"]), "schedule.epochs=1"], tmp_path / "run")
    assert report["task"] == "vos"
    assert score_test_part(store, ds, "stcn", best, tmp_path)[0]["videos"] == 1


def test_every_video_with_a_frame_is_propagated(store, data, tmp_path):
    from cvlib.annotate.videomask import propagate

    p, ds = project(store, "vos", [], data / "vos")
    it = store.list_items(ds)["items"][0]
    seen = []

    class Copy:
        def given(self, image, mask):
            seen.append("given")
            self.mask = mask

        def step(self, image):
            seen.append("step")
            return self.mask

    m = np.zeros((it["height"], it["width"]), np.uint8)
    m[5:9, 5:9] = 3
    store.save_frame_mask(it["id"], 2, m)
    ticks = []
    out = propagate(store, it["id"], 2, Copy, "both", lambda a, b: ticks.append((a, b)))
    assert out["frames"] == it["frames"] - 1 and ticks[-1] == (it["frames"] - 1,) * 2
    assert seen.count("given") == 2
    store.save_frame_mask(it["id"], 3, np.zeros_like(m))
    with pytest.raises(ValueError, match="shows no object"):
        propagate(store, it["id"], 3, Copy)
    assert store.resolve_videos_pending(ds, True) == it["frames"] - 2

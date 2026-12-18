"""Instance segmentation: masks, data pipeline, model, mask evaluation, task checks, train/prelabel."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from cvlib.data.coco import COCODetection
from cvlib.data.loader import collate
from cvlib.data.transforms import SegAugmentConfig, SegTrainTransform, resize_image
from cvlib.detectors.base import Detections
from cvlib.engine.evaluator import COCOEvaluator, segm_ground_truth
from cvlib.ops.masks import (
    downsample,
    encode_rle,
    mask_box,
    mask_to_polygon,
    paste_masks,
    rasterize,
    segmentation_to_polygons,
)
from cvlib.tasks import check_recipe, check_recipe_file

ROOT = Path(__file__).resolve().parents[1]
SEG_SMOKE = ROOT / "configs/recipes/yolox_seg_synthetic_smoke.yaml"


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


# ---------------------------------------------------------------------------------------------- masks
def test_rasterize_polygon_and_back():
    sq = [np.array([[10, 20], [60, 20], [60, 50], [10, 50]], np.float32)]
    m = rasterize(sq, 80, 100)
    assert m.sum() == 50 * 30
    assert mask_box(m).tolist() == [10, 20, 60, 50]
    poly, info = mask_to_polygon(m)
    assert info == {"dropped_parts": 0, "holes": 0}
    assert iou(rasterize([np.array(poly).reshape(-1, 2)], 80, 100) > 0, m > 0) > 0.95
    assert mask_box(np.zeros((4, 4), np.uint8)) is None
    assert mask_to_polygon(np.zeros((8, 8), np.uint8))[0] is None


def test_mask_to_polygon_limits():
    m = np.zeros((60, 60), np.uint8)
    cv2.rectangle(m, (5, 5), (40, 40), 1, -1)
    cv2.rectangle(m, (15, 15), (25, 25), 0, -1)  # a hole
    cv2.rectangle(m, (50, 50), (55, 55), 1, -1)  # a second, smaller part
    poly, info = mask_to_polygon(m)
    assert info == {"dropped_parts": 1, "holes": 1}
    xs, ys = poly[0::2], poly[1::2]
    assert max(xs) < 45 and max(ys) < 45  # the largest part only


def test_segmentation_formats():
    assert segmentation_to_polygons([[0, 0, 10, 0, 10, 10]], 20, 20)[0].shape == (3, 2)
    assert segmentation_to_polygons([[0, 0, 10, 0]], 20, 20) == []  # degenerate
    m = np.zeros((20, 30), np.uint8)
    m[5:15, 3:20] = 1
    rle = encode_rle(m)
    polys = segmentation_to_polygons(rle, 20, 30)
    assert iou(rasterize(polys, 20, 30) > 0, m > 0) > 0.9


@pytest.mark.parametrize("mode,size", [("letterbox", (256, 256)), ("stretch", (256, 256)), ("keep_ratio", (192, 320))])
def test_paste_masks_maps_back_to_original(mode, size):
    """A mask drawn on the original image, resized like the network input and downsampled to stride 4,
    pastes back onto the original image where it started."""
    h, w = 300, 500
    gt = np.zeros((h, w), np.uint8)
    cv2.circle(gt, (380, 120), 70, 1, -1)
    img = np.dstack([gt * 255] * 3).astype(np.uint8)
    net, r = resize_image(img, size, mode, 0)
    small = downsample((net[..., 0] > 127).astype(np.uint8), 4)
    out = paste_masks(torch.from_numpy(small).float()[None], 4, r, (h, w))[0].numpy()
    assert out.shape == (h, w)
    assert iou(out, gt > 0) > 0.9


# ----------------------------------------------------------------------------------------------- data
def _with_box_only(ds: Path, tmp_path: Path) -> Path:
    data = json.loads((ds / "train.json").read_text())
    data["annotations"][0].pop("segmentation")
    out = tmp_path / "mixed.json"
    out.write_text(json.dumps(data))
    return out


def test_dataset_with_masks(synthetic_dataset, tmp_path):
    ann = _with_box_only(synthetic_dataset, tmp_path)
    ds = COCODetection(ann, synthetic_dataset / "train", with_masks=True)
    first = json.loads(ann.read_text())["annotations"][0]["image_id"]
    idx = [im["id"] for im in ds.images].index(first)
    img, boxes, labels, meta = ds.load(idx)
    assert len(meta["polygons"]) == len(boxes) == len(labels) == len(meta["has_mask"])
    assert not meta["has_mask"][0] and meta["polygons"][0] == []
    plain = COCODetection(ann, synthetic_dataset / "train")
    assert "polygons" not in plain.load(idx)[3]


@pytest.mark.parametrize("seed", range(4))
def test_seg_transform_keeps_instances_aligned(synthetic_dataset, tmp_path, seed):
    import random

    random.seed(seed)
    np.random.seed(seed)
    ann = _with_box_only(synthetic_dataset, tmp_path)
    ds = COCODetection(ann, synthetic_dataset / "train", with_masks=True)
    t = SegTrainTransform(128, SegAugmentConfig(affine_prob=1.0, flip_prob=0.5, scale=(0.6, 1.6)), mask_stride=4)
    batch = []
    for i in range(len(ds)):
        img, boxes, labels, meta = t(*ds.load(i))
        n = len(boxes)
        assert len(labels) == n and meta["masks"].shape == (n, 32, 32) and len(meta["has_mask"]) == n
        for b, m, has in zip(boxes, meta["masks"], meta["has_mask"]):
            if has:  # the box is the mask's box (masks are at stride 4)
                mb = mask_box(m)
                assert mb is not None and np.abs(mb * 4 - b).max() <= 8 + 1e-3  # area downsampling can drop a thin edge
            else:
                assert m.sum() == 0  # a box-only instance never gets its rectangle as a mask
        batch.append((img, boxes, labels, meta))
    images, targets, _ = collate(batch[:4])
    assert all(tg["masks"].shape[1:] == (32, 32) and tg["has_mask"].dtype == torch.bool for tg in targets)


def test_seg_augment_rejects_mosaic():
    with pytest.raises(ValueError, match="mosaic"):
        SegAugmentConfig.from_cfg({"mosaic_prob": 1.0})
    assert SegAugmentConfig.from_cfg({"mosaic_prob": 0.0, "scale": [0.5, 1.0]}).scale == (0.5, 1.0)


# ---------------------------------------------------------------------------------------------- model
def _seg_detector(num_classes: int = 3):
    from cvlib.api import detector_from_recipe
    from cvlib.core.config import load_recipe

    r = load_recipe(SEG_SMOKE)
    r["num_classes"] = num_classes
    return detector_from_recipe(r)


def test_model_losses_and_box_only_instances():
    torch.manual_seed(0)
    det = _seg_detector()
    x = torch.rand(1, 3, 128, 128) * 255
    masks = torch.zeros(1, 32, 32, dtype=torch.uint8)
    masks[0, 4:20, 4:20] = 1
    t = {"boxes": torch.tensor([[16.0, 16, 80, 80]]), "labels": torch.tensor([1]), "masks": masks,
         "has_mask": torch.tensor([True])}
    det.train()
    losses = det(x, [t])
    assert losses["loss_mask"] > 0 and torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert det.model.nodes["proto"].out[1].weight.grad is not None
    box_only = det(x, [dict(t, has_mask=torch.tensor([False]))])
    assert float(box_only["loss_mask"]) == 0.0 and box_only["loss_cls"] > 0
    det.eval()
    det.postprocess.score_thr = 0.0
    d = det.predict(x)[0]
    assert d.masks is not None and d.masks.shape[1:] == (32, 32) and d.mask_stride == 4
    assert d.image_masks(0.5, (256, 256)).shape == (len(d), 256, 256)


def test_detections_without_masks_unchanged():
    d = Detections(torch.tensor([[0.0, 0, 10, 10]]), torch.tensor([0.9]), torch.tensor([0]))
    assert d.unresize(0.5).boxes.tolist() == [[0, 0, 20, 20]] and d.masks is None
    with pytest.raises(ValueError):
        d.image_masks(1.0, (10, 10))


def test_seg_export_refused():
    with pytest.raises(NotImplementedError):
        _seg_detector().postprocess.deploy(None)


# ------------------------------------------------------------------------------------------ evaluation
def test_mask_eval_perfect_and_box_only_gt(synthetic_dataset, tmp_path):
    ann = _with_box_only(synthetic_dataset, tmp_path)
    data = json.loads(ann.read_text())
    _, converted = segm_ground_truth(data)
    assert converted == 1
    ims = {im["id"]: im for im in data["images"]}
    results = []
    for a in data["annotations"]:
        im = ims[a["image_id"]]
        r = {"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 0.9}
        if a.get("segmentation"):
            polys = segmentation_to_polygons(a["segmentation"], im["height"], im["width"])
            r["segmentation"] = encode_rle(rasterize(polys, im["height"], im["width"]))
        results.append(r)
    ev = COCOEvaluator(str(ann), sorted({c["id"] for c in data["categories"]}), ("bbox", "segm"))
    m = ev.score(results)
    assert m["AP"] > 0.99 and m["mask_AP"] > 0.85 and m["mask_AP50"] > 0.99
    assert "Box AP" in m["_summary"] and "Mask AP (1 box-only" in m["_summary"]
    det_only = COCOEvaluator(str(ann), [1, 2, 3]).score(results)
    assert "mask_AP" not in det_only


# ------------------------------------------------------------------------------------------ task checks
def test_task_checks(synthetic_dataset, tmp_path):
    from cvlib.core.config import load_recipe

    over = [f"data.train.ann_file={synthetic_dataset / 'train.json'}",
            f"data.val.ann_file={synthetic_dataset / 'val.json'}"]
    assert check_recipe_file(SEG_SMOKE, over) == ([], [])
    r = load_recipe(SEG_SMOKE, over)
    errors, _ = check_recipe({**r, "criterion": {"type": "YOLOXCriterion"}})
    assert any("criterion is YOLOXCriterion" in e for e in errors)
    errors, _ = check_recipe({**r, "augment": {"pipeline": "yolox"}})
    assert any("augment pipeline 'yolox'" in e for e in errors)
    det = load_recipe(ROOT / "configs/recipes/yolox_synthetic_smoke.yaml")
    errors, _ = check_recipe({**det, "criterion": {"type": "YOLOXSegCriterion"}})
    assert errors  # a detection graph with the seg criterion
    assert check_recipe(r, "export")[0]

    mixed = _with_box_only(synthetic_dataset, tmp_path)
    _, warnings = check_recipe_file(SEG_SMOKE, [f"data.train.ann_file={mixed}", over[1]])
    assert len(warnings) == 1 and "1 of" in warnings[0] and "box but no polygon" in warnings[0]
    boxes_only = json.loads(mixed.read_text())
    for a in boxes_only["annotations"]:
        a.pop("segmentation", None)
    (tmp_path / "boxes.json").write_text(json.dumps(boxes_only))
    errors, _ = check_recipe_file(SEG_SMOKE, [f"data.train.ann_file={tmp_path / 'boxes.json'}", over[1]])
    assert errors and "no polygons" in errors[0]


@pytest.mark.parametrize("path", sorted((ROOT / "configs/recipes").glob("*.yaml")), ids=lambda p: p.stem)
def test_existing_recipes_pass_task_checks(path):
    from cvlib.core.config import load_recipe

    assert check_recipe(load_recipe(path), scan_data=False)[0] == []


def test_scheduler_refuses_incompatible_recipe(tmp_path, synthetic_dataset):
    from cvlib.scheduler import Scheduler

    sch = Scheduler(tmp_path / "q.db")
    with pytest.raises(ValueError, match="criterion"):
        sch.add(SEG_SMOKE, overrides=["criterion.type=YOLOXCriterion"])
    mixed = _with_box_only(synthetic_dataset, tmp_path)
    job = sch.add(SEG_SMOKE, overrides=[f"data.train.ann_file={mixed}",
                                        f"data.val.ann_file={synthetic_dataset / 'val.json'}"])
    assert job.warnings and "box but no polygon" in job.warnings[0]


# -------------------------------------------------------------------------------- train / predict / prelabel
def test_train_predict_prelabel(synthetic_dataset, tmp_path):
    from cvlib.annotate.prelabel import prelabel
    from cvlib.annotate.store import AnnotationStore
    from cvlib.core.config import load_recipe
    from cvlib.engine.trainer import Trainer
    from cvlib.server.inference import InferenceService

    torch.set_num_threads(2)
    ds = synthetic_dataset
    over = [f"data.train.ann_file={_with_box_only(ds, tmp_path)}", f"data.train.img_dir={ds / 'train'}",
            f"data.val.ann_file={ds / 'val.json'}", f"data.val.img_dir={ds / 'val'}", "data.img_size=96",
            "schedule.epochs=1", "schedule.no_aug_epochs=0", "train.batch=4", "postprocess.score_thr=1.0e-6"]
    recipe = load_recipe(SEG_SMOKE, over)
    t = Trainer(recipe, tmp_path / "run", device="cpu")
    assert t.train_data.post.mask_stride == 4
    metrics = t.train()
    assert {"AP", "AP50", "mask_AP", "mask_AP50"} <= set(metrics)
    assert (tmp_path / "run" / "best.pt").exists()

    img = cv2.imread(str(ds / "val" / "00000.jpg"))
    big = cv2.resize(img, (200, 150))  # a non-square original: outputs must be in its pixels
    res = InferenceService("cpu").predict(big, SEG_SMOKE, str(tmp_path / "run" / "best.pt"), conf=0.0,
                                          overrides=over + ["num_classes=3"])
    assert res["task"] == "instance_seg" and res["detections"]
    for d in res["detections"]:
        assert "polygon" in d
        if d["polygon"]:
            xs, ys = d["polygon"][0::2], d["polygon"][1::2]
            assert 0 <= min(xs) and max(xs) <= 200 and 0 <= min(ys) and max(ys) <= 150

    store = AnnotationStore(tmp_path / "a.db", files_dir=tmp_path / "files")
    p = store.create_project("shapes", ["square", "circle", "triangle"])
    dsid = store.create_dataset(p["id"], "train")["id"]
    store.import_folder(dsid, ds / "train")
    out = prelabel(store, dsid, SEG_SMOKE, str(tmp_path / "run" / "best.pt"), conf=0.0, device="cpu",
                   overrides=over + ["num_classes=3"])
    assert out["items"] == 12 and out["predictions"] + out["empty_masks"] > 0
    shapes = [a for it, _ in store.iter_annotations(dsid, ("unlabeled",)) for a in store.get_annotations(it["id"])]
    assert len(shapes) == out["predictions"]  # a one-epoch model may predict only empty masks
    assert all(a["shape_type"] == "polygon" and a["status"] == "pending" for a in shapes)


def test_prelabel_turns_masks_into_polygons(synthetic_dataset, tmp_path, monkeypatch):
    from cvlib.annotate.prelabel import prelabel
    from cvlib.annotate.store import AnnotationStore
    from cvlib.server.inference import InferenceService

    class Loaded:
        names, num_classes, weights = ["square", "circle", "triangle"], 3, "fake"

    def fake_predict(self, image, *a, **k):
        return {"detections": [
            {"box": [10, 10, 50, 50], "score": 0.9, "label": 1, "polygon": [10, 10, 50, 10, 50, 50, 10, 50]},
            {"box": [60, 60, 70, 70], "score": 0.8, "label": 0, "polygon": None},  # an empty mask
        ]}

    monkeypatch.setattr(InferenceService, "load", lambda self, *a, **k: Loaded())
    monkeypatch.setattr(InferenceService, "predict", fake_predict)
    store = AnnotationStore(tmp_path / "a.db", files_dir=tmp_path / "files")
    p = store.create_project("shapes", ["square", "circle", "triangle"])
    dsid = store.create_dataset(p["id"], "train")["id"]
    store.import_folder(dsid, synthetic_dataset / "train")
    out = prelabel(store, dsid, SEG_SMOKE, None, conf=0.0)
    assert out["predictions"] == 12 and out["empty_masks"] == 12
    it = store.list_items(dsid)["items"][0]
    (a,) = store.get_annotations(it["id"])
    assert a["shape_type"] == "polygon" and a["geometry"] == [10, 10, 50, 10, 50, 50, 10, 50]
    assert a["status"] == "pending" and a["source"] == "model" and a["confidence"] == 0.9
    # analyze mode compares polygon predictions by their boxes
    store.save_annotations(it["id"], [{"shape_type": "polygon", "geometry": [10, 10, 50, 10, 50, 50, 10, 50],
                                       "label_id": a["label_id"]}], status="done")
    res = prelabel(store, dsid, SEG_SMOKE, None, conf=0.0, mode="analyze")
    assert res["fp"] == 0 and res["fn"] == 0

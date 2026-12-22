"""Semantic segmentation core: metrics, class map, masks, transforms, criterion, trainer, CLI."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from cvlib.data.segmentation import (
    IGNORE_INDEX,
    SegmentationDataset,
    SegTrainTransform,
    SegValTransform,
    colorize,
    id_lut,
    index_to_id,
    read_mask,
    resize_pair,
    scan_masks,
    seg_class_map,
    unresize_probs,
    write_mask,
)
from cvlib.engine.segment import confusion, metrics_from_confusion, segmentation_report

SEG_SMOKE = Path(__file__).resolve().parents[1] / "configs" / "recipes" / "resnet18_seg_synthetic_smoke.yaml"


def seg_sets(data: Path, size: int = 64) -> list[str]:
    return [f"data.train.ann_file={data / 'train.json'}", f"data.val.ann_file={data / 'val.json'}",
            f"data.img_size={size}"]

CLASSES = [{"id": 1, "name": "background", "color": "#000000"}, {"id": 2, "name": "square", "color": "#ff0000"},
           {"id": 5, "name": "disc", "color": "#00ff00"}]


# ---------------------------------------------------------------------------- metrics


def test_iou_and_miou_match_a_hand_computation():
    # 3 classes, IGNORE_INDEX pixels must not count anywhere
    gt = np.array([[0, 0, 1, 1],
                   [0, 0, 1, 255],
                   [2, 2, 255, 255]], np.uint8)
    pr = np.array([[0, 1, 1, 1],
                   [0, 0, 0, 2],
                   [2, 0, 1, 1]], np.uint8)
    cm = confusion(gt, pr, 3)
    # rows truth, columns prediction, over the 9 labelled pixels
    assert cm.tolist() == [[3, 1, 0], [1, 2, 0], [1, 0, 1]]
    m = metrics_from_confusion(cm)
    # class 0: TP 3, FP 2 (from 1 and 2), FN 1 -> 3 / 6; class 1: TP 2, FP 1, FN 1 -> 2 / 4; class 2: 1 / 2
    assert m["iou"] == pytest.approx([3 / 6, 2 / 4, 1 / 2])
    assert m["mIoU"] == pytest.approx((0.5 + 0.5 + 0.5) / 3)
    assert m["pixel_acc"] == pytest.approx(6 / 9)
    assert m["acc"] == pytest.approx([3 / 4, 2 / 3, 1 / 2])


def test_absent_classes_and_miou():
    """A class missing from the truth and never predicted has no IoU and is left out of the mean; one that is
    predicted without being in the truth counts with IoU 0."""
    gt = np.zeros((2, 2), np.uint8)
    pr = np.zeros((2, 2), np.uint8)
    m = metrics_from_confusion(confusion(gt, pr, 3))
    assert m["iou"] == [1.0, None, None] and m["mIoU"] == 1.0 and m["present"] == [True, False, False]
    pr[0, 0] = 2
    m = metrics_from_confusion(confusion(gt, pr, 3))
    assert m["iou"][2] == 0.0 and m["iou"][0] == pytest.approx(3 / 4)
    assert m["mIoU"] == pytest.approx((0.75 + 0.0) / 2)
    rep = segmentation_report(confusion(gt, pr, 3), CLASSES, loss=0.5)
    assert rep["per_class"][1]["iou"] is None and rep["per_class"][2]["present"] is True
    assert rep["metrics"]["val_loss"] == 0.5 and rep["best_metric"] == "mIoU"
    with pytest.raises(ValueError, match="no labelled pixels"):
        segmentation_report(np.zeros((3, 3), np.int64), CLASSES)


# ---------------------------------------------------------------------------- class map and masks


def test_class_map_lut_and_reserved_values():
    classes = seg_class_map([CLASSES[2], CLASSES[0], CLASSES[1]])
    assert [c["id"] for c in classes] == [1, 2, 5]
    lut = id_lut(classes)
    assert lut[1] == 0 and lut[2] == 1 and lut[5] == 2
    assert lut[0] == IGNORE_INDEX and lut[3] == IGNORE_INDEX and lut[255] == IGNORE_INDEX
    back = index_to_id(classes)
    assert back[0] == 1 and back[1] == 2 and back[2] == 5 and back[IGNORE_INDEX] == 0
    with pytest.raises(ValueError, match="1..254"):
        seg_class_map([{"id": 255, "name": "x"}])
    with pytest.raises(ValueError, match="1..254"):
        seg_class_map([{"id": 0, "name": "x"}])
    assert seg_class_map([{"id": 3, "name": "a"}])[0]["color"].startswith("#")


def test_mask_png_round_trip_and_refusals(tmp_path):
    m = np.zeros((5, 7), np.uint8)
    m[1:3, 2:5] = 254
    m[4] = 1
    write_mask(tmp_path / "m.png", m)
    assert np.array_equal(read_mask(tmp_path / "m.png", (5, 7)), m)
    with pytest.raises(ValueError, match="image is 6x5"):
        read_mask(tmp_path / "m.png", (5, 6))
    cv2.imwrite(str(tmp_path / "c.png"), np.zeros((5, 7, 3), np.uint8))
    with pytest.raises(ValueError, match="one channel"):
        read_mask(tmp_path / "c.png")
    cv2.imwrite(str(tmp_path / "w.png"), np.full((5, 7), 300, np.uint16))
    with pytest.raises(ValueError, match="does not fit"):
        read_mask(tmp_path / "w.png")
    assert colorize(np.array([[0, 2]], np.uint8), CLASSES).tolist() == [[[0, 0, 0], [0, 0, 255]]]


def test_scan_counts_valid_blank_missing_and_invalid(tmp_path):
    write_mask(tmp_path / "a.png", np.array([[1, 2], [0, 0]], np.uint8))
    write_mask(tmp_path / "b.png", np.zeros((2, 2), np.uint8))
    write_mask(tmp_path / "c.png", np.array([[1, 9], [9, 0]], np.uint8))  # 9: a class that does not exist
    st = scan_masks([("a", tmp_path / "a.png", (2, 2)), ("b", tmp_path / "b.png", (2, 2)),
                     ("c", tmp_path / "c.png", (2, 2)), ("d", tmp_path / "d.png", (2, 2)),
                     ("e", tmp_path / "a.png", (3, 2))], CLASSES)
    assert (st.valid, st.all_ignore, st.missing) == (2, 1, 2)
    assert st.invalid_pixels == 2 and st.invalid_values == [9] and st.examples["invalid"] == ["c"]
    assert st.class_pixels == [2, 1, 0] and st.labelled_pixels == 3
    write_mask(tmp_path / "v.png", np.array([[1, 255], [255, 0]], np.uint8))  # VOC void borders are ignored
    st = scan_masks([("v", tmp_path / "v.png", (2, 2))], CLASSES)
    assert st.invalid_pixels == 0 and st.valid == 1 and st.labelled_pixels == 1


def test_dataset_skips_blank_masks_and_maps_ids(synthetic_seg):
    ds = SegmentationDataset(synthetic_seg / "train.json")
    assert ds.skipped["all_ignore"] == 3 and len(ds) == 15
    image, mask, meta = ds.load(0)
    assert mask.shape == image.shape[:2] and set(np.unique(mask)) <= {0, 1, 2, IGNORE_INDEX}
    raw = read_mask(meta["mask_file"])
    assert np.array_equal(mask == IGNORE_INDEX, raw == 0)
    assert np.array_equal(mask == 2, raw == 5)
    assert SegmentationDataset(synthetic_seg / "train.json", keep_all_ignore=True).__len__() == 18


# ---------------------------------------------------------------------------- transforms


def _coded(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """An image whose colour encodes the class of each pixel, so image / mask alignment can be checked."""
    rng = np.random.default_rng(0)
    mask = np.zeros((h, w), np.uint8)
    for k in (1, 2):
        y, x = rng.integers(0, h - 12), rng.integers(0, w - 12)
        mask[y:y + 12, x:x + 12] = k
    colours = np.array([[30, 30, 30], [0, 0, 250], [0, 250, 0]], np.uint8)
    return colours[mask], mask


def test_val_resize_keeps_ids_and_pads_with_ignore():
    img, mask = _coded(40, 90)
    out, m, ratio = resize_pair(img, mask, (64, 64), "letterbox")
    assert out.shape == (64, 64, 3) and m.shape == (64, 64)
    assert set(np.unique(m)) <= {0, 1, 2, IGNORE_INDEX}  # nearest: no in-between values
    nh = int(40 * ratio[1])
    assert (m[nh:] == IGNORE_INDEX).all() and (m[:nh] != IGNORE_INDEX).all()
    _, m2, r2 = resize_pair(img, mask, (32, 48), "stretch")
    assert m2.shape == (32, 48) and r2 == (48 / 90, 32 / 40)
    with pytest.raises(ValueError, match="letterbox or stretch"):
        SegValTransform(64, "keep_ratio")


def test_train_transform_moves_image_and_mask_together():
    img, mask = _coded(50, 80)
    t = SegTrainTransform(48, scale=(0.6, 1.4), hflip=0.5, hsv=False)
    for seed in range(12):
        import random

        random.seed(seed)
        x, m, _ = t(img, mask, {})
        im = x.transpose(1, 2, 0).astype(np.uint8)
        assert m.shape == (48, 48) and set(np.unique(m)) <= {0, 1, 2, IGNORE_INDEX}
        # away from region borders (bilinear blends there), the colour must match the mask's class
        core = cv2.erode((m == 1).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if core.any():
            assert (im[core][:, 2] > 200).all() and (im[core][:, 1] < 50).all()
        core = cv2.erode((m == 2).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if core.any():
            assert (im[core][:, 1] > 200).all()


def test_unresize_maps_predictions_back_to_the_original_image():
    img, mask = _coded(40, 90)
    _, m, ratio = resize_pair(img, mask, (64, 64), "letterbox")
    onehot = torch.nn.functional.one_hot(torch.from_numpy(np.where(m == IGNORE_INDEX, 0, m)).long(), 3)
    probs = onehot.permute(2, 0, 1).float()
    back = unresize_probs(probs, (40, 90), ratio, "letterbox")
    assert tuple(back.shape) == (3, 40, 90)
    agree = (back.argmax(0).numpy() == mask).mean()
    assert agree > 0.95


# ---------------------------------------------------------------------------- criterion and model


def test_criterion_ignores_pixels_and_survives_an_all_ignored_batch():
    from cvlib.detectors.segmenter import SegmentationCriterion

    crit = SegmentationCriterion()
    logits = torch.randn(2, 3, 4, 4, requires_grad=True)
    mask = torch.randint(0, 3, (2, 4, 4))
    full = crit(logits, [{"mask": m} for m in mask])["loss"]
    ign = mask.clone()
    ign[:, :, :2] = IGNORE_INDEX
    part = crit(logits, [{"mask": m} for m in ign])["loss"]
    ref = torch.nn.functional.cross_entropy(logits, ign, ignore_index=IGNORE_INDEX)
    assert part.item() == pytest.approx(ref.item()) and part.item() != pytest.approx(full.item())
    out = crit(logits, [{"mask": torch.full((4, 4), IGNORE_INDEX)} for _ in range(2)])
    assert out["loss"].item() == 0.0 and not torch.isnan(out["loss"])
    out["loss"].backward()
    assert logits.grad is not None and torch.count_nonzero(logits.grad) == 0


def test_graph_and_recipe_checks(synthetic_seg, synthetic_dataset, tmp_path):
    from cvlib.core.config import load_recipe
    from cvlib.tasks import check_recipe

    rec = load_recipe(SEG_SMOKE, seg_sets(synthetic_seg))
    errors, warnings = check_recipe(rec, "train")
    assert errors == [] and any("no labelled pixel" in w for w in warnings)
    for resize in ("keep_ratio", "center_crop"):
        e, _ = check_recipe(load_recipe(SEG_SMOKE, seg_sets(synthetic_seg) + [f"input.resize={resize}"]), "train")
        assert any("letterbox or stretch" in x for x in e)
    e, _ = check_recipe(load_recipe(SEG_SMOKE, seg_sets(synthetic_seg) + ["criterion.type=YOLOXCriterion"]))
    assert any("SegmentationCriterion" in x for x in e)
    # a detection dataset for a segmenter, and a segmentation dataset for a detector
    det_file = synthetic_dataset / "annotations" / "instances_train.json"
    if not det_file.exists():
        det_file = next(synthetic_dataset.rglob("*train*.json"))
    e, _ = check_recipe(load_recipe(SEG_SMOKE, [f"data.train.ann_file={det_file}", f"data.val.ann_file={det_file}"]))
    assert any("semantic segmentation snapshot" in x for x in e)
    det = Path(__file__).resolve().parents[1] / "configs" / "recipes" / "yolox_nano_synthetic_smoke.yaml"
    if det.exists():
        e, _ = check_recipe(load_recipe(det, [f"data.train.ann_file={synthetic_seg / 'train.json'}",
                                              f"data.val.ann_file={synthetic_seg / 'val.json'}"]))
        assert any("semantic segmentation dataset" in x for x in e)
    e, _ = check_recipe(rec, "export")
    assert any("ONNX export" in x for x in e)


# ---------------------------------------------------------------------------- training, eval, predict


def test_training_writes_report_predictions_and_resumes(seg_trained, synthetic_seg):
    from cvlib.core.config import load_recipe
    from cvlib.data.classification import ClassMapError
    from cvlib.engine.segment import SegmentationTrainer

    work, metrics = seg_trained
    assert {"mIoU", "pixel_acc", "mean_acc", "val_loss"} <= set(metrics)
    rep = json.loads((work / "segmentation.json").read_text())
    assert rep["task"] == "semantic_seg" and [c["id"] for c in rep["classes"]] == [1, 2, 5]
    assert rep["metrics"]["mIoU"] == pytest.approx(metrics["mIoU"]) and len(rep["samples"]) == 6
    s = rep["samples"][0]
    pred = read_mask(work / s["pred_file"])
    assert pred.shape == (s["height"], s["width"]) and set(np.unique(pred)) <= {1, 2, 5}
    assert rep["train_scan"]["all_ignore"] == 3
    ckpt = torch.load(work / "best.pt", weights_only=True)
    assert ckpt["task"] == "semantic_seg" and ckpt["best_metric"] == "mIoU" and ckpt["classes"][2]["id"] == 5
    best = max(json.loads(x)["mIoU"] for x in (work / "metrics.jsonl").read_text().splitlines() if '"mIoU"' in x)
    assert ckpt["best_mIoU"] == pytest.approx(best)
    info = json.loads((work / "run_info.json").read_text())
    assert info["task"] == "semantic_seg" and info["classes"][1]["name"] == "square"

    # resume with other classes is refused; a classification checkpoint is refused
    other = synthetic_seg.parent / "seg_other"
    other.mkdir(exist_ok=True)
    data = json.loads((synthetic_seg / "train.json").read_text())
    data["categories"][2]["name"] = "circle"
    (other / "train.json").write_text(json.dumps(data))
    recipe = load_recipe(SEG_SMOKE, seg_sets(synthetic_seg) + [f"data.train.ann_file={other / 'train.json'}",
                                                                f"data.train.img_dir={synthetic_seg}",
                                                                f"data.train.mask_dir={synthetic_seg}",
                                                                "data.val=null"])
    with pytest.raises(ClassMapError, match="cannot resume"):
        SegmentationTrainer(recipe, other / "run", device="cpu", resume=work / "last.pt")


def test_cli_eval_and_predict_give_original_sizes(seg_trained, synthetic_seg, tmp_path, capsys):
    from cvlib.cli.main import main

    work, metrics = seg_trained
    sets = seg_sets(synthetic_seg)
    assert main(["eval", str(SEG_SMOKE), "--weights", str(work / "best.pt"), "--save", str(tmp_path / "ev.json"),
                 "--set", *sets]) == 0
    rep = json.loads((tmp_path / "segmentation.json").read_text())
    best = torch.load(work / "best.pt", weights_only=True)["best_mIoU"]  # best.pt may be an earlier epoch
    assert rep["metrics"]["mIoU"] == pytest.approx(best, abs=1e-6)
    src = synthetic_seg / "images"
    out = tmp_path / "pred"
    assert main(["predict", str(SEG_SMOKE), str(src), "--weights", str(work / "best.pt"), "--output", str(out),
                 "--save", str(tmp_path / "p.json"), "--set", *sets]) == 0
    for f in sorted(src.glob("val_*.jpg"))[:4]:
        img = cv2.imread(str(f))
        m = read_mask(out / "masks" / f"{f.stem}.png")
        assert m.shape == img.shape[:2] and set(np.unique(m)) <= {1, 2, 5}
        assert cv2.imread(str(out / "overlay" / f.name)).shape == img.shape
    assert json.loads((out / "classes.json").read_text())["classes"][2]["id"] == 5
    # a checkpoint of another graph does not load partially
    bad = tmp_path / "bad.pt"
    torch.save({"model": {"nodes.head.cls.weight": torch.zeros(1)}}, bad)
    assert main(["predict", str(SEG_SMOKE), str(src), "--weights", str(bad), "--set", *sets]) == 2
    assert main(["eval", str(SEG_SMOKE), "--weights", str(bad), "--set", *sets]) == 2


def test_palette_reads_short_hex_and_survives_bad_colours():
    from cvlib.data.segmentation import colorize, palette

    pal = palette([{"id": 1, "color": "#ff8000"}, {"id": 2, "color": "#0f0"}, {"id": 3, "color": "red"},
                   {"id": 4, "color": "#12345"}, {"id": 5}])
    assert tuple(pal[1]) == (0, 128, 255) and tuple(pal[2]) == (0, 255, 0)  # BGR
    assert pal[3].any() and pal[4].any() and not pal[5].any() and not pal[0].any()
    assert colorize(np.array([[3, 0]], np.uint8), [{"id": 3, "color": "nonsense"}]).shape == (1, 2, 3)


def test_cli_predict_keeps_masks_of_images_sharing_a_stem(seg_trained, synthetic_seg, tmp_path):
    from cvlib.cli.main import main

    src = tmp_path / "imgs"
    src.mkdir()
    jpg = sorted((synthetic_seg / "images").glob("val_*.jpg"))[0]
    img = cv2.imread(str(jpg))
    cv2.imwrite(str(src / "a.jpg"), img)
    cv2.imwrite(str(src / "a.png"), cv2.resize(img, (img.shape[1] * 2, img.shape[0])))  # same stem, other size
    out = tmp_path / "out"
    assert main(["predict", str(SEG_SMOKE), str(src), "--weights", str(seg_trained[0] / "best.pt"), "--output",
                 str(out), "--save", str(tmp_path / "p.json"), "--set", *seg_sets(synthetic_seg)]) == 0
    res = json.loads((tmp_path / "p.json").read_text())["results"]
    masks = [r["mask"] for r in res]
    assert len(set(masks)) == 2
    for r in res:
        assert read_mask(r["mask"]).shape == (r["height"], r["width"])

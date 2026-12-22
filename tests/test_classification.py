"""Image classification: class map, metrics, data, converter, training, CLI and compatibility checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cvlib.core.config import load_recipe
from cvlib.data.classification import (
    ClassificationDataset,
    ClassMapError,
    ClsTrainTransform,
    ClsValTransform,
    check_class_map,
    class_map,
    collate,
)
from cvlib.engine.classify import classification_report, confusion_matrix, metrics_from_confusion

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs" / "recipes" / "resnet18_cls_synthetic_smoke.yaml"
CLASSES = [{"id": 1, "name": "red"}, {"id": 2, "name": "green"}, {"id": 3, "name": "blue"}]


def _recipe(data: Path, **extra) -> dict:
    sets = [f"data.train.ann_file={data / 'train.json'}", f"data.train.img_dir={data}",
            f"data.val.ann_file={data / 'val.json'}", f"data.val.img_dir={data}", "data.img_size=32"]
    return load_recipe(SMOKE, sets + [f"{k}={v}" for k, v in extra.items()])


# ---------------------------------------------------------------- class map


def test_class_map_sorts_by_id_and_rejects_repeats():
    assert class_map([{"id": 7, "name": "dog"}, {"id": 3, "name": "cat"}]) == [{"id": 3, "name": "cat"},
                                                                                {"id": 7, "name": "dog"}]
    with pytest.raises(ClassMapError, match="repeat"):
        class_map([{"id": 1, "name": "a"}, {"id": 1, "name": "b"}])


def test_check_class_map_names_the_difference():
    check_class_map(CLASSES, [dict(c) for c in CLASSES])
    swapped = [CLASSES[1] | {"id": 1}, CLASSES[0] | {"id": 2}, CLASSES[2]]
    with pytest.raises(ClassMapError, match=r"output index 0 is 'red'.*'green'.*index 1 there: the class order"):
        check_class_map(CLASSES, swapped)
    with pytest.raises(ClassMapError, match="has 3 classes .* has 2"):
        check_class_map(CLASSES, CLASSES[:2])
    check_class_map(None, CLASSES)  # nothing to compare


# ---------------------------------------------------------------- metrics (known answers)


def test_confusion_matrix_and_metrics_known_answer():
    labels = np.array([0, 0, 0, 1, 1, 2])
    preds = np.array([0, 0, 1, 1, 2, 2])
    cm = confusion_matrix(labels, preds, 3)
    assert cm.tolist() == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
    m = metrics_from_confusion(cm)
    assert m["top1"] == pytest.approx(4 / 6)
    assert m["support"] == [3, 2, 1] and m["predicted"] == [2, 2, 2]
    # per class: P = 2/2, 1/2, 1/2; R = 2/3, 1/2, 1/1
    f1 = [2 * 1 * (2 / 3) / (1 + 2 / 3), 0.5, 2 * 0.5 / 1.5]
    assert m["f1"] == pytest.approx(f1)
    assert m["macro_f1"] == pytest.approx(sum(f1) / 3)


def test_macro_f1_ignores_classes_absent_from_truth_and_predictions():
    m = metrics_from_confusion(confusion_matrix(np.array([0, 1]), np.array([0, 1]), 3))
    assert m["macro_f1"] == 1.0 and m["top1"] == 1.0


def test_report_predictions_and_top5():
    probs = np.eye(7)[[0, 1, 2]] * 0.9 + 0.1 / 7
    rep = classification_report(np.array([0, 1, 3]), probs, [{"id": i + 1, "name": f"c{i}"} for i in range(7)], 0.5,
                                [{"file": f"f{i}.jpg"} for i in range(3)])
    assert rep["metrics"]["top1"] == pytest.approx(2 / 3)
    assert "top5" in rep["metrics"] and rep["metrics"]["val_loss"] == 0.5
    wrong = rep["predictions"][2]
    assert wrong["true"] == 3 and wrong["pred"] == 2 and wrong["file"] == "f2.jpg"
    assert rep["confusion"][3][2] == 1 and rep["best_metric"] == "top1"
    with pytest.raises(ValueError, match="gives 7 classes"):
        classification_report(np.array([0]), probs[:1], CLASSES)


# ---------------------------------------------------------------- data


def test_dataset_skips_unlabeled_and_multi_class_images(tmp_path):
    import cv2

    for i in range(4):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.zeros((8, 8, 3), np.uint8))
    data = {"task": "classify", "images": [{"id": i + 1, "file_name": f"{i}.png"} for i in range(4)],
            "categories": [{"id": 5, "name": "b"}, {"id": 2, "name": "a"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 5}, {"id": 2, "image_id": 2, "category_id": 2},
                            {"id": 3, "image_id": 3, "category_id": 2}, {"id": 4, "image_id": 3, "category_id": 5},
                            {"id": 5, "image_id": 1, "category_id": 5}]}  # a repeated label is still one class
    (tmp_path / "d.json").write_text(json.dumps(data))
    ds = ClassificationDataset(tmp_path / "d.json", tmp_path)
    assert ds.class_names == ["a", "b"]  # output order = ascending category id
    assert len(ds) == 2 and ds.labels == [1, 0]
    assert ds.skipped == {"unlabeled": 1, "multiple": 1}
    assert ds.counts() == [1, 1]


def test_dataset_refuses_detection_files(synthetic_dataset):
    with pytest.raises(ValueError, match="detection file"):
        ClassificationDataset(synthetic_dataset / "val.json", synthetic_dataset / "val")


def test_image_folder_dataset(tmp_path):
    import cv2

    for c in ("dog", "cat"):
        (tmp_path / c).mkdir()
        cv2.imwrite(str(tmp_path / c / "x.jpg"), np.zeros((8, 8, 3), np.uint8))
    for hidden in (".ipynb_checkpoints", "dog/.thumbs"):  # tool folders are neither classes nor images
        (tmp_path / hidden).mkdir()
        cv2.imwrite(str(tmp_path / hidden / "y.jpg"), np.zeros((8, 8, 3), np.uint8))
    ds = ClassificationDataset(root=tmp_path)
    assert ds.classes == [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}] and ds.labels == [0, 1]


def test_classification_augment_rejects_detection_keys():
    with pytest.raises(ValueError, match="mosaic_prob.*do not apply"):
        ClsTrainTransform.from_cfg(32, {"pipeline": "classify", "mosaic_prob": 0.5})
    assert ClsTrainTransform.from_cfg(32, {"pipeline": "classify", "hflip": 0.0}).hflip == 0.0


def test_transforms_and_collate():
    img = np.random.default_rng(0).integers(0, 255, (40, 60, 3), dtype=np.uint8)
    x, lab, _ = ClsTrainTransform(32)(img, 2, {})
    assert x.shape == (3, 32, 32) and lab == 2
    for mode in ("center_crop", "stretch", "letterbox"):
        assert ClsValTransform((24, 32), mode)(img, 0, {})[0].shape == (3, 24, 32)
    with pytest.raises(ValueError, match="fixed input size"):
        ClsValTransform(32, "keep_ratio")
    images, targets, metas = collate([(x, 2, {"a": 1}), (x, 0, {"a": 2})])
    assert images.shape == (2, 3, 32, 32) and [int(t["labels"]) for t in targets] == [2, 0]


# ---------------------------------------------------------------- model and weights


def test_resnet18_matches_torchvision_through_converter():
    torchvision = pytest.importorskip("torchvision")
    from cvlib.api import detector_from_recipe
    from cvlib.weights.convert import CONVERTERS

    torch.manual_seed(0)
    tv = torchvision.models.resnet18(num_classes=5).eval()
    for m in tv.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.2, 0.2)
            m.running_var.uniform_(0.5, 1.5)
    recipe = load_recipe(SMOKE)
    recipe["num_classes"] = 5
    det = detector_from_recipe(recipe, with_criterion=False).eval()
    res = det.model.load_state_dict(CONVERTERS["torchvision_resnet_cls"](tv.state_dict()), strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(det.model(x), tv(x), atol=1e-5)
    backbone = CONVERTERS["torchvision_resnet"](tv.state_dict())
    assert not any(k.startswith("__unmapped__") for k in backbone) and "nodes.head.fc.weight" not in backbone


def test_classifier_head_and_pool_shapes():
    from cvlib.graph.shapes import Shape
    from cvlib.modules.classify import ClassifierHead, GlobalPool

    feat = Shape(64, 32, "feature")
    vec = GlobalPool.infer_shape([feat], GlobalPool.Args(pool="avgmax"))[0]
    assert vec.kind == "vector" and vec.channels == 64  # mean of avg and max, not a concat
    head = ClassifierHead([vec], ClassifierHead.Args(num_classes=4, hidden=16))
    assert head(torch.randn(3, 64)).shape == (3, 4)
    head4d = ClassifierHead([feat], ClassifierHead.Args(num_classes=4))
    assert head4d(torch.randn(2, 64, 5, 5)).shape == (2, 4)


# ---------------------------------------------------------------- training, eval, predict


@pytest.fixture
def trained(cls_trained):
    return cls_trained


def test_training_writes_class_map_report_and_best(trained):
    work, metrics = trained
    assert {"top1", "macro_f1", "val_loss"} <= set(metrics)
    ckpt = torch.load(work / "best.pt", map_location="cpu", weights_only=True)
    assert ckpt["classes"] == CLASSES and ckpt["best_metric"] == "top1" and ckpt["task"] == "classify"
    import yaml

    saved = yaml.safe_load((work / "recipe.yaml").read_text())
    assert saved["classes"] == CLASSES and saved["num_classes"] == 3
    rep = json.loads((work / "classification.json").read_text())
    assert rep["num_samples"] == 9 and len(rep["confusion"]) == 3 and rep["val_counts"] == [3, 3, 3]
    assert sum(map(sum, rep["confusion"])) == 9 and len(rep["predictions"]) == 9
    rows = [json.loads(line) for line in (work / "metrics.jsonl").read_text().splitlines()]
    assert any(r["phase"] == "val" and "top1" in r for r in rows)


def test_last_checkpoint_carries_the_best_of_its_own_epoch(trained):
    work, _ = trained
    rep = json.loads((work / "classification.json").read_text())
    last = torch.load(work / "last.pt", map_location="cpu", weights_only=True)
    best = torch.load(work / "best.pt", map_location="cpu", weights_only=True)
    # last.pt is written before the epoch's evaluation; a resume must still know the best so far
    assert last["best_top1"] == best["best_top1"] >= rep["metrics"]["top1"] - 1e-9
    assert last["best_epoch"] == rep["best_epoch"] and last["best_epoch"] is not None


def test_predictor_refuses_weights_that_do_not_fit(trained, tmp_path):
    from cvlib.engine.predictor import ClassifierPredictor

    work, _ = trained
    ckpt = torch.load(work / "best.pt", map_location="cpu", weights_only=True)
    head = [k for k in ckpt["model"] if k.endswith("weight") and ckpt["model"][k].ndim == 2]
    assert head
    for k in head:
        del ckpt["model"][k]
    if ckpt.get("ema"):
        for k in head:
            ckpt["ema"].pop(k, None)
    torch.save(ckpt, tmp_path / "partial.pt")
    with pytest.raises(ValueError, match="do not fit"):
        ClassifierPredictor(work / "recipe.yaml", str(tmp_path / "partial.pt"), device="cpu")
    assert ClassifierPredictor(work / "recipe.yaml", str(work / "best.pt"), device="cpu").report.loaded


def test_empty_validation_set_stops_before_training(tmp_path):
    import cv2

    from cvlib.cli.main import main
    from cvlib.engine.classify import ClassificationTrainer

    for split, n in (("train", 2), ("val", 0)):
        for c in ("a", "b"):
            (tmp_path / split / c).mkdir(parents=True)
            for i in range(n):
                cv2.imwrite(str(tmp_path / split / c / f"{i}.png"), np.zeros((8, 8, 3), np.uint8))
    recipe = load_recipe(SMOKE, ["data.img_size=8"])
    recipe["data"]["train"], recipe["data"]["val"] = {"root": str(tmp_path / "train")}, {"root": str(tmp_path / "val")}
    with pytest.raises(ValueError, match="validation set has no labelled images"):
        ClassificationTrainer(recipe, tmp_path / "w", device="cpu")
    assert main(["eval", str(SMOKE), "--weights", str(tmp_path / "none.pt"), "--set",
                 f"data.val.root={tmp_path / 'val'}", "data.val.ann_file=",
                 "data.img_size=8"]) == 2


def test_one_class_is_refused_clearly(tmp_path):
    import cv2

    from cvlib.engine.classify import ClassificationTrainer
    from cvlib.tasks import check_recipe

    (tmp_path / "a").mkdir()
    cv2.imwrite(str(tmp_path / "a" / "x.png"), np.zeros((8, 8, 3), np.uint8))
    recipe = load_recipe(SMOKE, ["data.img_size=8"])
    recipe["data"]["train"], recipe["data"]["val"] = {"root": str(tmp_path)}, None
    with pytest.raises(ValueError, match="at least two classes"):
        ClassificationTrainer(recipe, tmp_path / "w", device="cpu")
    (tmp_path / "one.json").write_text(json.dumps({"task": "classify", "categories": [{"id": 1, "name": "a"}],
                                                   "images": [{"id": 1, "file_name": "a/x.png"}],
                                                   "annotations": [{"id": 1, "image_id": 1, "category_id": 1}]}))
    recipe["data"]["train"] = {"ann_file": str(tmp_path / "one.json"), "img_dir": str(tmp_path)}
    assert any("at least two" in e for e in check_recipe(recipe, "train")[0])  # refused before queueing


def test_resume_refuses_another_class_order(trained, synthetic_cls, tmp_path):
    from cvlib.engine.classify import ClassificationTrainer

    work, _ = trained
    data = json.loads((synthetic_cls / "train.json").read_text())
    data["categories"] = [{"id": 1, "name": "green"}, {"id": 2, "name": "red"}, {"id": 3, "name": "blue"}]
    (tmp_path / "train.json").write_text(json.dumps(data))
    recipe = _recipe(synthetic_cls)
    recipe["data"]["train"]["ann_file"] = str(tmp_path / "train.json")
    recipe["data"]["val"] = None
    with pytest.raises(ClassMapError, match="cannot resume.*class order"):
        ClassificationTrainer(recipe, tmp_path / "w", device="cpu", resume=work / "last.pt")


def test_cli_eval_predict_and_mismatch(trained, synthetic_cls, tmp_path, capsys):
    from cvlib.cli.main import main

    work, _ = trained
    sets = ["--set", f"data.val.ann_file={synthetic_cls / 'val.json'}", f"data.val.img_dir={synthetic_cls}",
            "data.img_size=32"]
    assert main(["eval", str(SMOKE), "--weights", str(work / "best.pt"), "--save", str(tmp_path / "r.json"),
                 *sets]) == 0
    assert json.loads((tmp_path / "classification.json").read_text())["num_samples"] == 9
    img = synthetic_cls / "images" / "val_00000.jpg"
    assert main(["predict", str(SMOKE), str(img), "--weights", str(work / "best.pt"), "--save",
                 str(tmp_path / "p.json"), "--output", str(tmp_path / "p.jpg"), "--set", "data.img_size=32"]) == 0
    res = json.loads((tmp_path / "p.json").read_text())
    assert res["classes"] == CLASSES and res["results"][0]["name"] in {"red", "green", "blue"}
    assert (tmp_path / "p.jpg").is_file()
    data = json.loads((synthetic_cls / "val.json").read_text())
    data["categories"] = [{"id": 1, "name": "green"}, {"id": 2, "name": "red"}, {"id": 3, "name": "blue"}]
    (tmp_path / "swapped.json").write_text(json.dumps(data))
    capsys.readouterr()
    assert main(["eval", str(SMOKE), "--weights", str(work / "best.pt"), *sets[:1],
                 f"data.val.ann_file={tmp_path / 'swapped.json'}", *sets[2:]]) == 2
    assert "class order differs" in capsys.readouterr().err


def test_cli_refuses_partial_weights_and_keeps_subfolder_names(trained, synthetic_cls, tmp_path, capsys):
    import shutil

    from cvlib.cli.main import main

    work, _ = trained
    ckpt = torch.load(work / "best.pt", map_location="cpu", weights_only=True)
    for key in ("model", "ema"):
        if ckpt.get(key):
            ckpt[key] = {k: v for k, v in ckpt[key].items() if ".fc." not in k and not k.startswith("fc.")}
    torch.save(ckpt, tmp_path / "partial.pt")
    sets = ["--set", f"data.val.ann_file={synthetic_cls / 'val.json'}", f"data.val.img_dir={synthetic_cls}",
            "data.img_size=32"]
    capsys.readouterr()
    assert main(["eval", str(SMOKE), "--weights", str(tmp_path / "partial.pt"), *sets]) == 2
    assert "do not fit" in capsys.readouterr().err
    for sub in ("a", "b"):  # the same file name in two sub-folders
        (tmp_path / "src" / sub).mkdir(parents=True)
        shutil.copy(synthetic_cls / "images" / "val_00000.jpg", tmp_path / "src" / sub / "x.jpg")
    assert main(["predict", str(SMOKE), str(tmp_path / "src"), "--weights", str(work / "best.pt"),
                 "--output", str(tmp_path / "out"), "--set", "data.img_size=32"]) == 0
    assert (tmp_path / "out" / "a" / "x.jpg").is_file() and (tmp_path / "out" / "b" / "x.jpg").is_file()


def test_predictor_rejects_mismatched_expected_classes(trained):
    from cvlib.engine.predictor import ClassifierPredictor

    work, _ = trained
    pred = ClassifierPredictor(SMOKE, str(work / "best.pt"), ["data.img_size=32"], "cpu")
    out = pred.classify([np.zeros((20, 30, 3), np.uint8)] * 3)
    assert len(out) == 3 and out[0].probs.shape == (3,)
    with pytest.raises(ClassMapError):
        ClassifierPredictor(SMOKE, str(work / "best.pt"), ["data.img_size=32"], "cpu",
                            expected_classes=CLASSES[::-1])


# ---------------------------------------------------------------- task checks


def test_resize_defaults_and_checks_follow_the_task(trained):
    from cvlib.engine.predictor import ClassifierPredictor
    from cvlib.tasks import check_recipe

    work, _ = trained
    import yaml

    rec = yaml.safe_load((work / "recipe.yaml").read_text())
    rec["input"].pop("resize", None)  # a recipe that leaves the resize to the default
    (work.parent / "noresize.yaml").write_text(yaml.safe_dump(rec))
    pred = ClassifierPredictor(work.parent / "noresize.yaml", str(work / "best.pt"), device="cpu")
    assert pred.det.input_spec.resize == "center_crop"  # as in training and evaluation, not letterbox
    cls = load_recipe(SMOKE, ["input.resize=keep_ratio"])
    assert any("fixed input" in e for e in check_recipe(cls, "predict", scan_data=False)[0])
    det = load_recipe(ROOT / "configs/recipes/yolox_s_coco.yaml", ["input.resize=center_crop"])
    assert any("classification only" in e for e in check_recipe(det, "train", scan_data=False)[0])


def test_task_checks_across_detection_and_classification(synthetic_cls, synthetic_dataset):
    from cvlib.tasks import check_recipe

    errs, _ = check_recipe(_recipe(synthetic_cls), "train")
    assert errs == []
    rec = _recipe(synthetic_cls)
    rec["data"]["val"]["ann_file"] = str(synthetic_dataset / "val.json")
    errs, _ = check_recipe(rec, "eval")
    assert any("box annotations" in e for e in errs)
    det = load_recipe(ROOT / "configs" / "recipes" / "yolox_synthetic_smoke.yaml")
    det["data"]["val"]["ann_file"] = str(synthetic_cls / "val.json")
    errs, _ = check_recipe(det, "eval")
    assert any("classification dataset" in e for e in errs)
    rec = _recipe(synthetic_cls)
    rec["criterion"] = {"type": "YOLOXCriterion"}
    assert any("criterion" in e for e in check_recipe(rec, "train", scan_data=False)[0])
    assert any("export" in e.lower() for e in check_recipe(_recipe(synthetic_cls), "export")[0])


def test_inference_service_classifies_whole_image(cls_trained, synthetic_cls):
    """The GUI's single-image inference returns the class (not boxes) for a classifier."""
    import cv2

    from cvlib.server.inference import InferenceService

    work, _ = cls_trained
    img = cv2.imread(str(next((synthetic_cls / "images").glob("val_*.jpg"))))
    svc = InferenceService(device="cpu")
    res = svc.predict(img, work / "recipe.yaml", str(work / "best.pt"))
    assert res["task"] == "classify" and res["detections"] == []
    c = res["classification"]
    assert c["name"] in {"red", "green", "blue"} and 0 <= c["score"] <= 1
    assert len(c["top"]) == 3 and res["class_names"] == ["red", "green", "blue"]
    with pytest.raises(ValueError, match="needs weights"):
        svc.predict(img, work / "recipe.yaml", None)

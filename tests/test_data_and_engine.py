from __future__ import annotations

import pickle

import numpy as np
import pytest

from cvlib.core.config import load_recipe, parse_overrides
from cvlib.data import AugmentConfig, COCODetection, MosaicDataset, TrainTransform, ValTransform, build_loader
from cvlib.data.transforms import letterbox
from cvlib.engine.schedule import WarmupCosine
from cvlib.engine.trainer import plan_batches


def test_letterbox_keeps_aspect_ratio():
    img = np.zeros((100, 200, 3), np.uint8)
    out, r = letterbox(img, (64, 64))
    assert out.shape == (64, 64, 3) and r == pytest.approx(0.32)


def test_dataset_and_negative_samples(synthetic_dataset):
    ds = COCODetection(synthetic_dataset / "train.json", synthetic_dataset / "train")
    assert ds.num_classes == 3 and len(ds) == 12
    counts = [len(ds.load(i)[1]) for i in range(len(ds))]
    assert 0 in counts  # images without objects are kept


def test_dataset_without_image_size_keeps_boxes(synthetic_dataset, tmp_path):
    import json

    data = json.loads((synthetic_dataset / "train.json").read_text())
    ref = COCODetection(synthetic_dataset / "train.json", synthetic_dataset / "train")
    for i, im in enumerate(data["images"]):
        if i % 2:
            im["width"] = im["height"] = 0  # header unreadable at import
        else:
            del im["width"], im["height"]
    (tmp_path / "a.json").write_text(json.dumps(data))
    ds = COCODetection(tmp_path / "a.json", synthetic_dataset / "train")
    assert [len(ds.load(i)[1]) for i in range(len(ds))] == [len(ref.load(i)[1]) for i in range(len(ref))]


def test_mosaic_pipeline_outputs_valid_boxes(synthetic_dataset):
    ds = COCODetection(synthetic_dataset / "train.json", synthetic_dataset / "train")
    aug = AugmentConfig(mosaic_prob=1.0, mixup_prob=1.0)
    data = MosaicDataset(ds, 96, aug, TrainTransform(96, aug))
    pickle.dumps(data)  # must survive the spawn start method (Windows)
    for i in range(6):
        img, boxes, labels, meta = data[i]
        assert img.shape == (3, 96, 96)
        assert len(boxes) == len(labels)
        if len(boxes):
            assert (boxes >= 0).all() and (boxes[:, [0, 2]] <= 96).all() and (boxes[:, [1, 3]] <= 96).all()
            assert ((boxes[:, 2:] - boxes[:, :2]) > 0).all()


def test_loader_collates(synthetic_dataset):
    ds = COCODetection(synthetic_dataset / "val.json", synthetic_dataset / "val", ValTransform(64))
    images, targets, metas = next(iter(build_loader(ds, 2, shuffle=False, num_workers=0)))
    assert tuple(images.shape) == (2, 3, 64, 64)
    assert len(targets) == 2 and "ratio" in metas[0]


def test_plan_batches():
    assert plan_batches(64, 8, 1) == (8, 8)
    assert plan_batches(64, 8, 4) == (8, 2)
    assert plan_batches(64, None, 2) == (32, 1)
    assert plan_batches(4, 16, 1) == (4, 1)


def test_warmup_cosine():
    s = WarmupCosine(0.1, total_steps=100, warmup_steps=10, no_aug_steps=10, min_lr_ratio=0.05)
    assert s(0) == 0.0
    assert s(5) == pytest.approx(0.025)
    assert s(10) == pytest.approx(0.1)
    assert s(95) == pytest.approx(0.005)
    assert s(50) < s(20)


def test_recipe_overrides_and_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    (tmp_path / "r.yaml").write_text(
        "model: m.yaml\ndata:\n  train: {ann_file: '${CVLIB_HOME}/a.json', img_dir: imgs}\ntrain: {batch: 8}\n")
    cfg = load_recipe(tmp_path / "r.yaml", ["train.batch=4", "train.amp=fp32"])
    assert cfg["train"] == {"batch": 4, "amp": "fp32"}
    assert cfg["model"] == str((tmp_path / "m.yaml").resolve())
    assert cfg["data"]["train"]["ann_file"] == str(tmp_path / "home" / "a.json")
    assert cfg["data"]["train"]["img_dir"] == str((tmp_path / "imgs").resolve())
    assert parse_overrides(["a.b=[1, 2]"]) == [("a.b", [1, 2])]


def test_warmup_constant():
    from cvlib.engine.schedule import WarmupConstant

    s = WarmupConstant(1e-4, warmup_steps=4)
    assert s(0) == pytest.approx(2.5e-5) and s(3) == pytest.approx(1e-4) and s(1000) == pytest.approx(1e-4)

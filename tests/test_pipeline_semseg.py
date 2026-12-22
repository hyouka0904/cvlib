"""Semantic segmentation pipeline nodes: model checks, the segment-images template, mask files at the original
size with checkpoint class ids, overlays that line up with the image."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from cvlib.pipeline.spec import PipelineSpec, validate
from cvlib.pipeline.templates import TEMPLATES, template
from cvlib.pipeline.types import compatible

ROOT = Path(__file__).resolve().parents[1]
SEG_SMOKE = ROOT / "configs" / "recipes" / "resnet18_seg_synthetic_smoke.yaml"
CLS_SMOKE = ROOT / "configs" / "recipes" / "resnet18_cls_synthetic_smoke.yaml"


def test_template_structure_and_port_types():
    assert compatible("SegMask", "SegMask") and not compatible("Image", "SegMask")
    assert "segment-images" in TEMPLATES
    errs = [i for i in validate(template("segment-images"), deep=False) if i.level == "error"]
    assert errs and all(i.node in ("images", "segmenter") for i in errs)  # only the unfilled input and model
    spec = template("segment-images", recipe=str(SEG_SMOKE), weights="x.pt", conf=0.4)
    assert spec.nodes["segmenter"].params["conf"] == 0.4


def test_segmenter_node_checks(seg_trained, synthetic_seg, tmp_path):
    work, _ = seg_trained
    imgs = str(synthetic_seg / "images" / "val_*.jpg")
    best = str(work / "best.pt")
    msgs = [str(i) for i in validate(template("segment-images", images=imgs, recipe=str(CLS_SMOKE),
                                              weights=best), deep=False)]
    assert any("needs a semantic segmentation model" in m and "Classification Model" in m for m in msgs)
    msgs = [str(i) for i in validate(template("segment-images", images=imgs, recipe=str(SEG_SMOKE),
                                              weights="resnet18_imagenet_tv"), deep=False)]
    assert any("backbone weights without classes" in m for m in msgs)
    assert any("no weights" in str(i) for i in validate(template("segment-images", images=imgs,
                                                                 recipe=str(SEG_SMOKE)), deep=False))
    ok = template("segment-images", images=imgs, recipe=str(SEG_SMOKE), weights=best)
    assert not [i for i in validate(ok, deep=True) if i.level == "error"]
    d = ok.to_dict()
    d["nodes"]["segmenter"]["params"]["overrides"] = ["input.resize=keep_ratio"]
    assert [i for i in validate(PipelineSpec.from_dict(d), deep=False) if i.level == "error"]
    d = ok.to_dict()
    d["nodes"]["masks"]["params"] = {"folder": "same", "overlay_folder": "same"}
    assert any("different folders" in str(i) for i in validate(PipelineSpec.from_dict(d), deep=False))
    d["nodes"]["masks"]["params"] = {"folder": "../out"}
    assert [i for i in validate(PipelineSpec.from_dict(d), deep=False) if i.level == "error"]


def test_segment_images_run_writes_aligned_masks(seg_trained, synthetic_seg, tmp_path):
    from cvlib.engine.predictor import SegmentationPredictor
    from cvlib.pipeline.runner import run_pipeline

    work, _ = seg_trained
    imgs = sorted((synthetic_seg / "images").glob("val_000[0-3].jpg"))
    spec = template("segment-images", images=str(synthetic_seg / "images" / "val_000[0-3].jpg"),
                    recipe=str(SEG_SMOKE), weights=str(work / "best.pt"))
    d = spec.to_dict()
    d["nodes"]["segmenter"]["params"]["overrides"] = ["data.img_size=64"]
    d["nodes"]["masks"]["params"] = {"color_folder": "color"}
    spec = PipelineSpec.from_dict(d)
    spec.save(tmp_path / "seg.yaml")
    res = run_pipeline(PipelineSpec.load(tmp_path / "seg.yaml"), tmp_path / "run", device="cpu",
                       log=lambda *_: None)
    out = tmp_path / "run" / "outputs"
    classes = json.loads((out / "masks" / "classes.json").read_text())
    assert [c["id"] for c in classes["classes"]] == [1, 2, 5] and classes["ignore_value"] == 0
    pred = SegmentationPredictor(SEG_SMOKE, str(work / "best.pt"), ["data.img_size=64"], "cpu")
    for f in imgs:
        image = cv2.imread(str(f))
        m = cv2.imread(str(out / "masks" / f"{f.stem}.png"), cv2.IMREAD_UNCHANGED)
        assert m.dtype == np.uint8 and m.ndim == 2 and m.shape == image.shape[:2]  # original size, not 64x64
        assert set(np.unique(m)) <= {1, 2, 5}
        assert np.array_equal(m, pred.to_ids(pred.segment(image)[0]))  # same as the predictor, pixel for pixel
        ov = cv2.imread(str(out / "overlay" / f"{f.stem}.jpg"))
        assert ov.shape == image.shape
        col = cv2.imread(str(out / "color" / f"{f.stem}.png"))
        assert col.shape == image.shape
        # the overlay carries the class colour where the mask has that class (palette is BGR)
        disc = m == 5
        if disc.sum() > 20:
            assert ov[disc][:, 1].mean() > ov[disc][:, 2].mean()  # disc colour #40c040: green dominates
    assert res["frames"] == 4 and res["nodes"]["segmenter"]["images"] == 4
    assert len(res["nodes"]["masks"]["files"]) == 4 and res["nodes"]["masks"]["classes"] == "masks/classes.json"
    assert res["provenance"]["nodes"]["segmenter"]["classes"] == classes["classes"]


def test_segmenter_confidence_floor_leaves_pixels_unlabelled(seg_trained, synthetic_seg, tmp_path):
    from cvlib.pipeline.runner import run_pipeline

    work, _ = seg_trained
    spec = template("segment-images", images=str(synthetic_seg / "images" / "val_0000.jpg"),
                    recipe=str(SEG_SMOKE), weights=str(work / "best.pt"), conf=0.999)
    d = spec.to_dict()
    d["nodes"]["segmenter"]["params"]["overrides"] = ["data.img_size=64"]
    run_pipeline(PipelineSpec.from_dict(d), tmp_path / "run", device="cpu", log=lambda *_: None)
    m = cv2.imread(str(tmp_path / "run" / "outputs" / "masks" / "val_0000.png"), cv2.IMREAD_UNCHANGED)
    assert (m == 0).any()

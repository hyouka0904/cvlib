"""Crop and classification pipeline nodes: crop geometry, detection ↔ class mapping, templates, runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import Field

from cvlib.core.schema import Args
from cvlib.pipeline.classify_nodes import crop_detections
from cvlib.pipeline.nodes import Node, Port, register
from cvlib.pipeline.spec import PipelineSpec, validate
from cvlib.pipeline.templates import template
from cvlib.pipeline.types import ClassificationResult, DetectionResult, compatible
from cvlib.tracking.base import FrameDetections

CLS_SMOKE = Path(__file__).resolve().parents[1] / "configs" / "recipes" / "resnet18_cls_synthetic_smoke.yaml"


def dets(boxes, scores=None, labels=None, names=("square", "circle", "triangle")):
    n = len(boxes)
    return DetectionResult(FrameDetections(np.asarray(boxes, float).reshape(-1, 4),
                                           scores if scores is not None else np.linspace(0.9, 0.5, n),
                                           labels if labels is not None else np.zeros(n, int)), list(names))


IMG = np.arange(100 * 80 * 3, dtype=np.uint8).reshape(100, 80, 3)  # H 100, W 80


def test_crop_geometry_and_skip_reasons():
    d = dets([[10, 20, 30, 50],      # 0 inside
              [-10, -5, 15, 10],     # 1 partly outside: clipped
              [90, 10, 120, 40],     # 2 entirely outside (x1 >= W)
              [40, 40, 40, 60],      # 3 zero width
              [5, 5, 6, 6],          # 4 1 px: small
              [60, 90, 85, 130],     # 5 clipped bottom-right
              [np.nan, 0, 10, 10]])  # 6 invalid
    res = crop_detections(IMG, d, min_size=2)
    assert [c.index for c in res.crops] == [0, 1, 5]
    assert {s["index"]: s["reason"] for s in res.skipped} == {2: "outside", 3: "empty", 4: "small", 6: "invalid"}
    c0, c1, c5 = res.crops
    assert c0.box == (10, 20, 30, 50) and c0.image.shape == (30, 20, 3)
    assert np.array_equal(c0.image, IMG[20:50, 10:30])  # the crop is the box in original pixels
    assert c1.box == (0, 0, 15, 10) and c1.image.shape == (10, 15, 3)
    assert c5.box == (60, 90, 80, 100) and c5.image.shape == (10, 20, 3)


def test_crop_padding_fractional_boxes_and_limit():
    d = dets([[10.4, 10.6, 20.2, 30.1], [0, 0, 40, 40], [50, 50, 60, 60]], scores=np.array([0.5, 0.9, 0.7]))
    res = crop_detections(IMG, d, padding=0.1)
    assert res.crops[0].box == pytest.approx((10.4 - 0.98, 10.6 - 1.95, 20.2 + 0.98, 30.1 + 1.95))
    assert res.crops[0].image.shape[:2] == (int(np.ceil(32.05)) - int(np.floor(8.65)), 22 - 9)
    lim = crop_detections(IMG, d, max_crops=2)  # the two best scores (indices 1 and 2) are kept
    assert [c.index for c in lim.crops] == [1, 2] and lim.skipped == [{"index": 0, "reason": "limit"}]
    assert crop_detections(IMG, dets([])).crops == []


def test_objects_link_each_box_to_its_class():
    d = dets([[0, 0, 10, 10], [200, 200, 220, 220], [20, 20, 40, 40]], labels=np.array([2, 0, 1]))
    res = ClassificationResult(
        items=[{"index": 0, "box": [0, 0, 10, 10], "label": 1, "name": "green", "score": 0.8, "top": []},
               {"index": 2, "box": [20, 20, 40, 40], "label": 0, "name": "red", "score": 0.6, "top": []}],
        names=["red", "green", "blue"], source=d, skipped=[{"index": 1, "reason": "outside"}])
    objs = res.objects()
    assert [(o["index"], o["det_name"], o.get("cls_name"), o.get("skip_reason")) for o in objs] == [
        (0, "triangle", "green", None), (1, "square", None, "outside"), (2, "circle", "red", None)]
    assert objs[2]["box"] == [20, 20, 40, 40] and objs[2]["det_score"] == pytest.approx(0.5)


def test_invalid_and_far_boxes_give_valid_json_and_drawings():
    from cvlib.viz import draw_box_classifications

    d = dets([[np.nan, 0, 10, 10], [0, 0, np.inf, 5], [-1e12, -1e12, 1e12, 1e12], [5, 5, 30, 30]])
    crops = crop_detections(IMG, d)
    res = ClassificationResult(items=[{"index": c.index, "box": list(c.box), "label": 0, "name": "red",
                                       "score": 0.9, "top": []} for c in crops.crops],
                               names=["red"], source=d, skipped=crops.skipped)
    objs = res.objects()
    text = json.dumps(objs, allow_nan=False)  # browsers reject NaN / Infinity in JSON
    assert objs[0]["box"] is None and objs[0]["skip_reason"] == "invalid" and objs[1]["box"] is None
    assert json.loads(text)[3]["cls_name"] == "red"
    out = draw_box_classifications(IMG, objs)
    assert out.shape == IMG.shape and not np.array_equal(out, IMG)


def test_port_types_and_templates_validate_structure():
    assert compatible("Crops", "Crops") and not compatible("Image", "Crops")
    assert not compatible("Classifications", "Detections")
    for name in ("classify-images", "detect-classify"):
        spec = template(name)
        errs = [i for i in validate(spec, deep=False) if i.level == "error"]
        assert errs and all(i.node in ("images", "detector", "classifier") for i in errs)  # only unfilled inputs


def test_classifier_node_checks(cls_trained, synthetic_cls, tmp_path):
    work, _ = cls_trained
    imgs = str(synthetic_cls / "images" / "val_0000*.jpg")
    det_recipe = str(Path(CLS_SMOKE).parent / "yolox_synthetic_smoke.yaml")
    spec = template("classify-images", images=imgs, recipe=det_recipe, weights=str(work / "best.pt"))
    msgs = [str(i) for i in validate(spec, deep=False)]
    assert any("this node needs an image classification model" in m for m in msgs)
    spec = template("classify-images", images=imgs, recipe=str(CLS_SMOKE), weights="resnet18_imagenet_tv")
    assert any("backbone weights without classes" in str(i) for i in validate(spec, deep=False))
    spec = template("classify-images", images=imgs, recipe=str(CLS_SMOKE), weights=str(work / "best.pt"))
    d = spec.to_dict()
    d["nodes"]["classifier"]["inputs"]["crops"] = "images.image"
    msgs = [str(i) for i in validate(PipelineSpec.from_dict(d), deep=False)]
    assert any("takes Crops" in m for m in msgs)
    spec = template("classify-images", images=imgs, recipe=str(CLS_SMOKE), weights=str(work / "best.pt"))
    d = spec.to_dict()
    d["nodes"]["classifier"]["params"]["overrides"] = ["input.resize=keep_ratio"]
    assert any("fixed input" in str(i) for i in validate(PipelineSpec.from_dict(d), deep=False))


class FixedParams(Args):
    boxes: dict[str, list[list[float]]] = Field(default_factory=dict)  # file name -> [x1, y1, x2, y2, label]


@register
class FixedDetections(Node):
    """Test node: known detections per image file."""

    type, category, label = "test_fixed_detections", "model", "Fixed detections"
    Params = FixedParams
    inputs = {"image": Port("Image")}
    outputs = {"detections": "Detections"}

    def process(self, frame, inputs):
        rows = self.p.boxes.get(Path(frame.source).name, [])
        b = np.array([r[:4] for r in rows], float).reshape(-1, 4)
        return {"detections": DetectionResult(FrameDetections(b, np.linspace(0.95, 0.5, len(rows)),
                                                              np.array([int(r[4]) for r in rows], int)),
                                              ["square", "circle", "triangle"])}


def test_detect_crop_classify_run_maps_classes_to_boxes(cls_trained, synthetic_cls, tmp_path):
    """Known answer: the scene's ground-truth boxes plus an off-image and a zero-area box go in; every real
    box comes out with its crop box and a class, the two bad boxes are reported as skipped."""
    from cvlib.pipeline.runner import run_pipeline

    work, _ = cls_trained
    gt = json.loads((synthetic_cls / "scenes" / "val.json").read_text())
    boxes: dict[str, list] = {}
    for im in gt["images"]:
        rows = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3],
                 a["category_id"] - 1] for a in gt["annotations"] if a["image_id"] == im["id"]]
        boxes[im["file_name"]] = rows + [[300, 300, 340, 340, 0], [10, 10, 10, 30, 1]]
    spec = template("detect-classify", images=str(synthetic_cls / "scenes" / "val"),
                    classifier_recipe=str(CLS_SMOKE), classifier_weights=str(work / "best.pt"))
    d = spec.to_dict()
    d["nodes"]["detector"] = {"type": "test_fixed_detections", "params": {"boxes": boxes},
                              "inputs": {"image": "images.image"}, "position": [280, 0]}
    d["nodes"]["classifier"]["params"]["overrides"] = ["data.img_size=32"]
    d["nodes"]["classifier"]["params"]["batch"] = 2  # several batches per image: indices must survive batching
    res = run_pipeline(PipelineSpec.from_dict(d), tmp_path / "run", device="cpu", log=lambda *_: None)
    out = tmp_path / "run" / "outputs"
    lines = [json.loads(x) for x in (out / "objects.jsonl").read_text().splitlines()]
    assert len(lines) == len(gt["images"])
    for line in lines:
        rows = boxes[Path(line["source"]).name]
        objs = line["objects"]
        assert [o["index"] for o in objs] == list(range(len(rows)))
        for o, r in zip(objs[:-2], rows[:-2]):
            assert o["box"] == pytest.approx(r[:4]) and o["crop_box"] == pytest.approx(r[:4])
            assert o["det_label"] == r[4] and o["cls_name"] in ("red", "green", "blue") and 0 < o["cls_score"] <= 1
        assert objs[-2]["skip_reason"] == "outside" and objs[-1]["skip_reason"] == "empty"
        assert "cls_name" not in objs[-1]
    assert len(list((out / "images").glob("*.jpg"))) == len(gt["images"])
    crop_summary = res["nodes"]["crop"]
    assert crop_summary["skipped"] == {"outside": len(gt["images"]), "empty": len(gt["images"])}


def test_classify_images_run(cls_trained, synthetic_cls, tmp_path):
    from cvlib.pipeline.runner import run_pipeline

    work, _ = cls_trained
    spec = template("classify-images", images=str(synthetic_cls / "images" / "val_0000[0-2].jpg"),
                    recipe=str(CLS_SMOKE), weights=str(work / "best.pt"))
    d = spec.to_dict()
    d["nodes"]["classifier"]["params"]["overrides"] = ["data.img_size=32"]
    run_pipeline(PipelineSpec.from_dict(d), tmp_path / "run", device="cpu", log=lambda *_: None)
    out = tmp_path / "run" / "outputs"
    lines = [json.loads(x) for x in (out / "classes.jsonl").read_text().splitlines()]
    assert len(lines) == 3
    for line in lines:
        c = line["classification"]
        assert c["index"] is None and c["name"] in ("red", "green", "blue") and c["class_id"] in (1, 2, 3)
        assert len(c["top"]) == 3
    assert sorted(p.name for p in (out / "images").iterdir()) == [f"val_0000{k}.jpg" for k in range(3)]

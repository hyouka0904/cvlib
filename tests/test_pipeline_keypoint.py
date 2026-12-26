"""Keypoint pipeline node: detection ↔ skeleton mapping, skipped boxes, frames without detections, template."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import Field

from cvlib.core.schema import Args
from cvlib.data.keypoints import TEMPLATES
from cvlib.pipeline.nodes import Node, Port, register
from cvlib.pipeline.spec import PipelineSpec, validate
from cvlib.pipeline.templates import template
from cvlib.pipeline.types import DetectionResult
from cvlib.tracking.base import FrameDetections

KPT_SMOKE = Path(__file__).resolve().parents[1] / "configs" / "recipes" / "resnet18_kpt_synthetic_smoke.yaml"


class KFixedParams(Args):
    boxes: dict[str, list[list[float]]] = Field(default_factory=dict)  # file name -> [x1, y1, x2, y2, score]


@register
class KFixedDetections(Node):
    """Test node: known detections per image file (none for files not listed)."""

    type, category, label = "test_kpt_fixed_detections", "model", "Fixed detections"
    Params = KFixedParams
    inputs = {"image": Port("Image")}
    outputs = {"detections": "Detections"}

    def process(self, frame, inputs):
        rows = self.p.boxes.get(Path(frame.source).name, [])
        b = np.array([r[:4] for r in rows], float).reshape(-1, 4)
        return {"detections": DetectionResult(FrameDetections(b, np.array([r[4] for r in rows], float),
                                                              np.zeros(len(rows), int)), ["kite"])}


def test_template_validates_and_fills_both_models(tmp_path):
    spec = template("detect-keypoints", images=str(tmp_path), recipe="det.yaml", weights="det.pt",
                    keypoint_recipe="kpt.yaml", keypoint_weights="kpt.pt")
    d = spec.to_dict()["nodes"]
    assert d["detector"]["params"]["recipe"] == "det.yaml" and d["keypoints"]["params"]["weights"] == "kpt.pt"
    assert d["keypoints"]["inputs"] == {"image": "images.image", "crops": "crop.crops"}
    issues = validate(PipelineSpec.from_dict(spec.to_dict()), deep=False)
    assert all(i.node in ("images", "detector", "keypoints") for i in issues if i.level == "error")


def test_keypoint_node_refuses_other_models(cls_trained, tmp_path):
    spec = template("detect-keypoints", images=str(tmp_path), keypoint_recipe=str(
        Path(__file__).resolve().parents[1] / "configs" / "recipes" / "resnet18_cls_synthetic_smoke.yaml"),
        keypoint_weights=str(cls_trained[0] / "best.pt"))
    issues = [i for i in validate(spec, deep=False) if i.node == "keypoints"]
    assert issues and "use the Classification Model node" in issues[0].message


def test_run_maps_every_detection_back_to_the_image(kpt_trained, synthetic_kpt, tmp_path):
    """Ground-truth boxes as detections plus an off-image and a zero-area box; one image has no detection.
    Each skeleton must sit on its own box, in original pixels, with its detection's index and score."""
    from cvlib.pipeline.runner import run_pipeline

    work, _ = kpt_trained
    gt = json.loads((synthetic_kpt / "val.json").read_text())
    boxes: dict[str, list] = {}
    for im in gt["images"][1:]:  # the first image gets no detections at all
        rows = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3], 0.9 - 0.1 * n]
                for n, a in enumerate(a for a in gt["annotations"] if a["image_id"] == im["id"])]
        boxes[Path(im["file_name"]).name] = rows + [[500, 500, 540, 540, 0.3], [10, 10, 10, 30, 0.2]]
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for im in gt["images"]:
        (img_dir / Path(im["file_name"]).name).write_bytes((synthetic_kpt / im["file_name"]).read_bytes())
    spec = template("detect-keypoints", images=str(img_dir), keypoint_recipe=str(KPT_SMOKE),
                    keypoint_weights=str(work / "best.pt"))
    d = spec.to_dict()
    d["nodes"]["detector"] = {"type": "test_kpt_fixed_detections", "params": {"boxes": boxes},
                              "inputs": {"image": "images.image"}, "position": [280, 0]}
    d["nodes"]["keypoints"]["params"]["batch"] = 1  # one instance per batch: indices must survive batching
    res = run_pipeline(PipelineSpec.from_dict(d), tmp_path / "run", device="cpu", log=lambda *_: None)
    out = tmp_path / "run" / "outputs"
    lines = [json.loads(x) for x in (out / "keypoints.jsonl").read_text().splitlines()]
    assert len(lines) == len(gt["images"])
    hits = 0
    for line in lines:
        name = Path(line["source"]).name
        assert line["skeleton"] == ["top", "left", "right", "bottom", "centre"]
        assert line["skeleton_edges"] == TEMPLATES["kite5"]["edges"]  # 0-based, for drawing
        rows = boxes.get(name, [])
        objs = line["keypoints"]
        assert [o["index"] for o in objs] == list(range(len(rows)))
        if not rows:
            continue
        for o, r in zip(objs[:-2], rows[:-2]):
            assert o["det_box"] == pytest.approx(r[:4], abs=0.01) and o["det_score"] == pytest.approx(r[4])
            assert o["box"] == pytest.approx([r[0], r[1], r[2] - r[0], r[3] - r[1]], abs=0.01)
            assert [k["name"] for k in o["keypoints"]][0] == "top"
            c = o["keypoints"][4]  # the centre point lies inside its own (widened) box
            w, h = r[2] - r[0], r[3] - r[1]
            assert r[0] - 0.3 * w <= c["x"] <= r[2] + 0.3 * w and r[1] - 0.3 * h <= c["y"] <= r[3] + 0.3 * h
            assert 0 <= c["score"] <= 1
            hits += 1
        assert objs[-2]["skip_reason"] == "outside" and objs[-1]["skip_reason"] == "empty"
        assert "keypoints" not in objs[-1]
    assert hits == sum(len(r) - 2 for r in boxes.values())
    assert len(list((out / "images").glob("*.jpg"))) == len(gt["images"])
    assert res["nodes"]["keypoints"]["instances"] == hits
    prov = json.loads((tmp_path / "run" / "result.json").read_text())["provenance"]
    assert '"skeleton"' in json.dumps(prov) and '"keypoint_config"' in json.dumps(prov)


def test_a_template_without_models_finds_the_skeletons_of_people():
    nodes = template("track-keypoints", video="a.mp4").to_dict()["nodes"]
    assert nodes["detector"]["params"]["classes"] == [0] and nodes["keypoints"]["params"]["weights"]
    spec = template("track-keypoints", video="a.mp4", keypoint_recipe="k.yaml", keypoint_weights="k.pt")
    nodes = spec.to_dict()["nodes"]
    assert "classes" not in nodes["detector"]["params"] and nodes["keypoints"]["params"]["weights"] == "k.pt"

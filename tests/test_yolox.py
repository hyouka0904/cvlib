from __future__ import annotations

from pathlib import Path

import pytest
import torch

import cvlib.modules  # noqa: F401
from cvlib.detectors import build_detector
from cvlib.graph import load_graph_spec
from cvlib.weights.convert import CONVERTERS, load_into

RECIPE = {"criterion": {"type": "YOLOXCriterion"}, "postprocess": {"type": "YOLOXPostprocess"}}


def make_detector(yolox_yaml, num_classes=3):
    spec = load_graph_spec(yolox_yaml).with_scale("tiny").override_args({"head": {"num_classes": num_classes}})
    return build_detector(spec, RECIPE)


def test_loss_is_finite_and_backpropagates(yolox_yaml):
    torch.manual_seed(0)
    det = make_detector(yolox_yaml).train()
    images = torch.rand(2, 3, 128, 128) * 255
    targets = [
        {"boxes": torch.tensor([[10.0, 10.0, 60.0, 70.0], [70.0, 20.0, 120.0, 90.0]]), "labels": torch.tensor([0, 2])},
        {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)},
    ]
    losses = det(images, targets, use_l1=True)
    for k in ("loss", "loss_iou", "loss_obj", "loss_cls", "loss_l1"):
        assert torch.isfinite(losses[k]), k
    assert losses["num_fg"] > 0
    losses["loss"].backward()
    grads = [p.grad for p in det.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_postprocess_returns_detections(yolox_yaml):
    det = make_detector(yolox_yaml).eval()
    out = det.predict(torch.rand(2, 3, 96, 128) * 255)
    assert len(out) == 2
    for d in out:
        assert d.boxes.shape[1] == 4 and d.scores.ndim == 1 and len(d) == d.labels.shape[0]


def test_official_converter_maps_every_key(yolox_yaml):
    """Build an 'official-style' state dict from our model by inverting the mapping."""
    det = make_detector(yolox_yaml, num_classes=80)
    ours = det.model.state_dict()
    inverse = {
        "nodes.stem.": "backbone.backbone.stem.",
        "nodes.dark2_down.": "backbone.backbone.dark2.0.", "nodes.dark2.": "backbone.backbone.dark2.1.",
        "nodes.dark3_down.": "backbone.backbone.dark3.0.", "nodes.dark3.": "backbone.backbone.dark3.1.",
        "nodes.dark4_down.": "backbone.backbone.dark4.0.", "nodes.dark4.": "backbone.backbone.dark4.1.",
        "nodes.dark5_down.": "backbone.backbone.dark5.0.", "nodes.spp.": "backbone.backbone.dark5.1.",
        "nodes.dark5.": "backbone.backbone.dark5.2.", "nodes.head.": "head.",
    }
    official = {}
    for k, v in ours.items():
        for a, b in sorted(inverse.items(), key=lambda kv: -len(kv[0])):
            if k.startswith(a):
                official[b + k[len(a):]] = v
                break
        else:
            official["backbone." + k[len("nodes."):]] = v
    converted = CONVERTERS["yolox_official"](official)
    report = load_into(det.model, converted)
    assert report.complete, report.summary()


def test_partial_load_reports_shape_mismatch(yolox_yaml):
    src = make_detector(yolox_yaml, num_classes=80).model.state_dict()
    det = make_detector(yolox_yaml, num_classes=3)
    report = load_into(det.model, src)
    assert report.shape_mismatch and all("cls_preds" in k for k in report.shape_mismatch)
    assert not report.unexpected


def test_weights_of_another_model_are_refused(tmp_path):
    from cvlib.api import detector_from_recipe, load_pretrained
    from cvlib.core.config import load_recipe

    recipe = Path(__file__).resolve().parents[1] / "configs/recipes/yolox_synthetic_smoke.yaml"
    det = detector_from_recipe(load_recipe(recipe, ["num_classes=3"]))
    torch.save({"model": {"encoder.layer.weight": torch.zeros(2, 2)}}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="do not belong to this model"):
        load_pretrained(det, {"path": str(tmp_path / "other.pt")})
    own = {"model": {f"model.{k}": v for k, v in det.model.state_dict().items()}}
    torch.save(own, tmp_path / "own.pt")
    assert load_pretrained(det, {"path": str(tmp_path / "own.pt")}).complete

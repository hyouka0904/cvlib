"""Mask R-CNN: anchors, box coding, RoI masks on the image, training step, inference and the GluonCV converter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from cvlib.api import detector_from_recipe
from cvlib.core.config import load_recipe
from cvlib.detectors.base import Detections
from cvlib.modules.mask_rcnn import base_anchors, clip_boxes, decode_deltas, encode_deltas, sample_balanced
from cvlib.ops.masks import paste_roi_masks

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs/recipes/mask_rcnn_synthetic_smoke.yaml"


@pytest.fixture(scope="module")
def det():
    torch.manual_seed(0)
    return detector_from_recipe({**load_recipe(SMOKE), "num_classes": 3})


def test_anchors_are_those_of_the_published_weights():
    # rpn.anchor_generator.0.anchors of mask_rcnn_fpn_resnet50_v1b_coco, first cell
    assert base_anchors(32, [0.5, 1, 2]).tolist() == [[-15, -4, 30, 19], [-8, -8, 23, 23], [-3, -14, 18, 29]]
    assert base_anchors(512, [0.5]).tolist() == [[-360, -184, 375, 199]]


def test_box_deltas_round_trip():
    a = torch.tensor([[10.0, 20, 60, 90], [0, 0, 8, 8]])
    b = torch.tensor([[14.0, 10, 80, 100], [2, 1, 12, 20]])
    for stds in ((1.0,) * 4, (0.1, 0.1, 0.2, 0.2)):
        assert torch.allclose(decode_deltas(encode_deltas(b, a, stds), a, stds), b, atol=1e-4)
    assert clip_boxes(torch.tensor([[-5.0, 3, 200, 90]]), (64, 100)).tolist() == [[0, 3, 99, 63]]


def test_sample_balanced_limits_positives_and_skips_ignored():
    lab = torch.tensor([1] * 10 + [0] * 50 + [-1] * 40)
    pos, neg = sample_balanced(lab, 16, 0.25)
    assert len(pos) == 4 and len(neg) == 12 and (lab[pos] == 1).all() and (lab[neg] == 0).all()
    pos, neg = sample_balanced(torch.tensor([1, -1, 0]), 16, 0.25)
    assert len(pos) == 1 and len(neg) == 1


def test_roi_masks_are_placed_inside_their_boxes():
    half = torch.zeros(28, 28)
    half[:, :14] = 1  # the left half of the object
    d = Detections(torch.tensor([[10.0, 5, 50, 25], [-20, -20, 20, 20], [30, 30, 30, 40]]), torch.ones(3),
                   torch.zeros(3).long(), masks=torch.stack([half, torch.ones(28, 28), half]), roi_masks=True)
    m = d.image_masks(1.0, (40, 60)).numpy()
    assert m.shape == (3, 40, 60)
    ys, xs = np.nonzero(m[0])
    assert (xs.min(), ys.min(), ys.max()) == (10, 5, 24) and abs(int(xs.max()) - 29) <= 1
    assert m[1, 0:19, 0:19].all() and not m[1, 20:].any()  # a box that starts outside the image
    assert not m[2].any()  # an empty box
    assert d.pick(slice(1, 2)).roi_masks and len(d.pick(d.scores > 2)) == 0
    assert paste_roi_masks(torch.zeros(0, 28, 28), torch.zeros(0, 4), (4, 5)).shape == (0, 4, 5)


def test_training_step_updates_every_part(det):
    det.train()
    torch.manual_seed(1)
    x = torch.rand(2, 3, 128, 160) * 255
    masks = torch.zeros(1, 128, 160, dtype=torch.uint8)
    masks[0, 30:80, 40:100] = 1
    t = [{"boxes": torch.tensor([[40.0, 30, 100, 80]]), "labels": torch.tensor([1]), "masks": masks,
          "has_mask": torch.tensor([True])},
         {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0).long(), "masks": torch.zeros(0, 128, 160),
          "has_mask": torch.zeros(0).bool()}]
    losses = det(x, t)
    assert {"loss_rpn_obj", "loss_rpn_box", "loss_cls", "loss_box", "loss_mask"} <= set(losses)
    assert torch.isfinite(losses["loss"]) and losses["loss_mask"] > 0
    det.zero_grad()
    losses["loss"].backward()
    missing = [n for n, p in det.model.named_parameters() if p.grad is None]
    assert not missing
    no_object = det(x, [t[1], t[1]])  # a batch without objects
    assert torch.isfinite(no_object["loss"]) and no_object["loss_mask"] == 0
    det.zero_grad()
    no_object["loss"].backward()
    assert not [n for n, p in det.model.named_parameters() if p.grad is None]


def test_inference_returns_boxes_with_masks(det):
    det.eval()
    old, det.postprocess.score_thr = det.postprocess.score_thr, 0.0
    out = det.predict(torch.rand(2, 3, 128, 160) * 255)
    det.postprocess.score_thr = old
    assert len(out) == 2
    for d in out:
        assert 0 < len(d) <= 100 and d.masks.shape == (len(d), 28, 28) and d.roi_masks
        assert d.image_masks(0.5, (256, 320)).shape == (len(d), 256, 320)
    det.postprocess.score_thr = 1.0
    empty = det.predict(torch.rand(1, 3, 128, 160))[0]
    det.postprocess.score_thr = old
    assert len(empty) == 0 and empty.image_masks(1.0, (128, 160)).shape == (0, 128, 160)


def test_converter_names_every_tensor():
    from cvlib.weights.convert import mask_rcnn_gluon

    det = detector_from_recipe(load_recipe(ROOT / "configs/recipes/mask_rcnn_r50_fpn_coco.yaml"), with_criterion=False)
    want = {k for k in det.model.state_dict() if "num_batches" not in k}
    src = {}
    for s, n in zip((1, 2, 3, 4), (3, 4, 6, 3)):
        for kind, count in (("layers", n * 3), ("down", 1)):
            for i in range(count):
                src[f"features.resnetv1b_{kind}{s}_conv{i}_weight"] = 0
                for leaf in ("gamma", "beta", "running_mean", "running_var"):
                    src[f"features.resnetv1b_{kind}{s}_batchnorm{i}_{leaf}"] = 0
    src["features.resnetv1b_conv0_weight"] = 0
    src.update({f"features.resnetv1b_batchnorm0_{x}": 0 for x in ("gamma", "beta", "running_mean", "running_var")})
    src.update({f"features.P{p}_conv{c}_{x}": 0 for p in range(2, 7) for c in ("1", "_lat") for x in ("weight", "bias")
                if (p, c) != (6, "_lat")})
    heads = ["box_features.1", "box_features.3", "class_predictor", "box_predictor", "rpn.rpn_head.conv1.0",
             "rpn.rpn_head.score", "rpn.rpn_head.loc", "mask.mask", *[f"mask.deconv.{i}" for i in (0, 2, 4, 6, 8)]]
    src.update({f"{h}.{x}": 0 for h in heads for x in ("weight", "bias")})
    src["rpn.anchor_generator.0.anchors"] = 0
    assert set(mask_rcnn_gluon(src)) == want

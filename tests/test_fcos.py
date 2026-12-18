"""FCOS: numerical equivalence with torchvision's fcos_resnet50_fpn (random weights, no download)."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torchvision
from torchvision.models.detection import fcos_resnet50_fpn
from torchvision.models.detection.image_list import ImageList

from cvlib.api import detector_from_recipe
from cvlib.core.config import load_recipe
from cvlib.data.loader import collate
from cvlib.data.transforms import ValTransform, resize_image
from cvlib.detectors.base import InputSpec
from cvlib.detectors.fcos import FCOSCriterion, decode, encode
from cvlib.engine.schedule import WarmupMultiStep
from cvlib.weights.convert import COCO80_IDS, CONVERTERS, load_into

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pair():
    torch.manual_seed(0)
    tv = fcos_resnet50_fpn(weights=None, weights_backbone=None, num_classes=91).eval()
    with torch.no_grad():  # non-trivial BN statistics and head weights, so mapping mistakes show up
        for m in tv.modules():
            if isinstance(m, (torch.nn.BatchNorm2d, torchvision.ops.FrozenBatchNorm2d)):
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.1, 0.1)
                m.running_mean.uniform_(-0.1, 0.1)
                m.running_var.uniform_(0.5, 1.5)
        for p in tv.head.parameters():
            p.normal_(0, 0.05)
    rec = load_recipe(ROOT / "configs/recipes/fcos_r50_fpn_coco.yaml")
    rec.pop("pretrained")
    rec["postprocess"]["score_thr"] = 0.05
    det = detector_from_recipe(rec).eval()
    report = load_into(det.model, CONVERTERS["fcos_torchvision"](tv.state_dict()))
    assert report.complete, report.summary()
    tv.score_thresh = 0.05
    x = torch.rand(2, 3, 320, 416, generator=torch.Generator().manual_seed(1)) * 255
    xn = det.normalize(x)
    with torch.no_grad():
        out = det.model(xn)
        feats = list(tv.backbone(xn).values())
        tv_out = tv.head(feats)
        anchors = tv.anchor_generator(ImageList(xn, [(320, 416)] * 2), feats)
    return det, tv, out, tv_out, anchors, feats


def test_param_count():
    rec = load_recipe(ROOT / "configs/recipes/fcos_r50_fpn_coco.yaml")
    rec.pop("pretrained")
    det = detector_from_recipe(rec)
    tv = fcos_resnet50_fpn(weights=None, weights_backbone=None)
    own = sum(p.numel() for p in det.model.parameters())
    ref = sum(p.numel() for p in tv.parameters())
    # torchvision's BatchNorm is trainable without pretrained weights (frozen buffers in cvlib),
    # and its COCO classifier has 91 rows instead of 80
    bn = sum(p.numel() for m in tv.modules() if isinstance(m, torch.nn.BatchNorm2d) for p in m.parameters())
    assert ref - bn - own == 11 * (256 * 9 + 1)
    assert own == 32_244_245


def test_head_outputs_match_torchvision(pair):
    _, _, out, tv_out, anchors, _ = pair
    assert torch.equal(out["anchors"], anchors[0])
    torch.testing.assert_close(out["cls_logits"], tv_out["cls_logits"][..., COCO80_IDS], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out["bbox_regression"], tv_out["bbox_regression"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out["bbox_ctrness"], tv_out["bbox_ctrness"], atol=1e-5, rtol=1e-5)


def test_non_divisible_input_uses_torchvision_strides(pair):
    det, tv, *_ = pair
    xn = torch.randn(1, 3, 288, 352)
    with torch.no_grad():
        out = det.model(xn)
        feats = list(tv.backbone(xn).values())
        anchors = tv.anchor_generator(ImageList(xn, [(288, 352)]), feats)
    assert torch.equal(out["anchors"], anchors[0])


def test_loss_matches_torchvision(pair):
    det, tv, out, tv_out, anchors, feats = pair
    targets = [
        {"boxes": torch.tensor([[10.0, 20.0, 200.0, 180.0], [150.0, 40.0, 400.0, 310.0], [30.0, 30.0, 60.0, 70.0]]),
         "labels": torch.tensor([0, 17, 79])},
        {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)},
    ]
    tv_targets = [{"boxes": t["boxes"], "labels": torch.tensor(COCO80_IDS)[t["labels"]]} for t in targets]
    npl = [f.shape[-2] * f.shape[-1] for f in feats]
    ref = tv.compute_loss(tv_targets, tv_out, anchors, npl)
    ours = FCOSCriterion()(out, targets)
    # torchvision's focal loss covers 91 classes; the 11 unused rows add background-only terms
    unused = [i for i in range(91) if i not in COCO80_IDS]
    extra = torchvision.ops.sigmoid_focal_loss(tv_out["cls_logits"][..., unused],
                                               torch.zeros_like(tv_out["cls_logits"][..., unused]),
                                               reduction="sum")
    num_fg = ours["num_fg"] * 2
    torch.testing.assert_close(ours["loss_cls"], ref["classification"] - extra / num_fg, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ours["loss_giou"], ref["bbox_regression"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ours["loss_ctr"], ref["bbox_ctrness"], atol=1e-5, rtol=1e-5)
    assert num_fg > 0


def test_postprocess_matches_torchvision(pair):
    det, tv, out, tv_out, anchors, feats = pair
    npl = [f.shape[-2] * f.shape[-1] for f in feats]
    # restrict torchvision to the 80 real classes so both pick candidates from the same pool
    split = {k: list(v[..., COCO80_IDS].split(npl, 1) if k == "cls_logits" else v.split(npl, 1))
             for k, v in tv_out.items()}
    ref = tv.postprocess_detections(split, [list(a.split(npl)) for a in anchors], [(320, 416)] * 2)
    ours = det.postprocess(out)
    for r, d in zip(ref, ours):
        assert len(d) == len(r["boxes"]) > 0
        torch.testing.assert_close(d.boxes, r["boxes"], atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(d.scores, r["scores"], atol=1e-6, rtol=1e-5)
        assert torch.equal(d.labels, r["labels"])


def test_box_coder_round_trip():
    anchors = torch.tensor([[0.0, 0.0, 8.0, 8.0], [-16.0, 16.0, 16.0, 48.0]])
    boxes = torch.tensor([[1.0, 2.0, 7.0, 9.0], [-10.0, 20.0, 30.0, 40.0]])
    torch.testing.assert_close(decode(encode(anchors, boxes), anchors), boxes)


def test_keep_ratio_resize_and_padded_collate():
    img = np.full((300, 500, 3), 7, np.uint8)
    out, r = resize_image(img, (200, 300), "keep_ratio", (1, 2, 3))
    assert r == (300 / 500, 180 / 300)  # long side capped at 300
    assert out.shape == (192, 320, 3)  # 180x300 padded to multiples of 32
    assert (out[185, 0] == [1, 2, 3]).all() and (out[0, 310] == [1, 2, 3]).all()

    spec = InputSpec.from_cfg({"color": "rgb", "scale": 1 / 255, "mean": [0.485, 0.456, 0.406],
                               "std": [0.229, 0.224, 0.225], "resize": "keep_ratio"})
    pad = spec.resize_pad_value()
    t = ValTransform((200, 300), "keep_ratio", pad)
    a = t(img, np.zeros((0, 4), np.float32), np.zeros(0, np.int64), {"image_id": 1})
    b = t(np.zeros((400, 200, 3), np.uint8), np.zeros((0, 4), np.float32), np.zeros(0, np.int64), {"image_id": 2})
    images, _, _ = collate([a, b])
    assert images.shape == (2, 3, 320, 320)
    norm = (images[1:, :, 310:, 310:].flip(1) / 255 - torch.tensor(spec.mean).view(1, 3, 1, 1)) \
        / torch.tensor(spec.std).view(1, 3, 1, 1)
    assert norm.abs().max() < 1e-5  # padding normalises to zero, as in torchvision


def test_multistep_schedule():
    s = WarmupMultiStep(0.01, [100, 200], gamma=0.1, warmup_steps=10, warmup_factor=0.001)
    assert s(0) == pytest.approx(1e-5)
    assert s(10) == pytest.approx(0.01)
    assert s(150) == pytest.approx(0.001)
    assert s(250) == pytest.approx(0.0001)


def test_torchvision_resnet_converter():
    rec = load_recipe(ROOT / "configs/recipes/fcos_r50_fpn_coco.yaml")
    rec.pop("pretrained")
    det = detector_from_recipe(rec)
    sd = torchvision.models.resnet50().state_dict()
    report = load_into(det.model, CONVERTERS["torchvision_resnet"](sd))
    assert not report.unexpected and not report.shape_mismatch
    assert all(not k.startswith(("nodes.stem", "nodes.res")) for k in report.missing)

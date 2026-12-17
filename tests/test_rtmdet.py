"""RTMDet: sizes, MMDetection key mapping, assignment, losses, postprocess, data pipeline and schedule."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cvlib.api import detector_from_recipe
from cvlib.core.config import load_recipe
from cvlib.data.transforms import RTMDetAugmentConfig, RTMDetTrainDataset
from cvlib.detectors.rtmdet import (
    RTMDetCriterion,
    distance2bbox,
    dynamic_soft_label_assign,
    quality_focal_loss,
)
from cvlib.engine.ema import ModelEMA
from cvlib.engine.schedule import WarmupFlatCosine
from cvlib.weights.convert import CONVERTERS, load_into

ROOT = Path(__file__).resolve().parents[1]

# MMDetection model-zoo parameter counts (README: tiny 4.8 rounded, s 8.89, m 24.71, l 52.3, x 94.86 M)
PARAMS = {"tiny": 4_896_168, "s": 8_886_924, "m": 24_709_188, "l": 52_315_804, "x": 94_855_572}


def make(size: str, **post):
    rec = load_recipe(ROOT / f"configs/recipes/rtmdet_{size}_coco.yaml")
    rec.pop("pretrained", None)
    rec["postprocess"].update(post)
    torch.manual_seed(0)
    return detector_from_recipe(rec)


@pytest.mark.parametrize("size", list(PARAMS))
def test_param_counts(size):
    det = make(size)
    assert sum(p.numel() for p in det.model.parameters()) == PARAMS[size]
    head = det.model.nodes["head"]
    assert head.exp_on_reg == (size in ("m", "l", "x"))


def _to_mmdet(key: str) -> str:
    """cvlib key -> MMDetection key, written from MMDetection's module layout."""
    node, rest = key[len("nodes."):].split(".", 1)
    if node.startswith("stem"):
        return f"backbone.stem.{node[4:]}.{rest}"
    if node.endswith("_down"):
        return f"backbone.{node[:-5]}.0.{rest}"
    if node == "spp":
        return f"backbone.stage4.1.{rest}"
    if node == "stage4":
        return f"backbone.stage4.2.{rest}"
    if node.startswith("stage"):
        return f"backbone.{node}.1.{rest}"
    neck = {"reduce5": "reduce_layers.0", "reduce4": "reduce_layers.1", "td4": "top_down_blocks.0",
            "td3": "top_down_blocks.1", "down3": "downsamples.0", "down4": "downsamples.1",
            "pan4": "bottom_up_blocks.0", "pan5": "bottom_up_blocks.1", "out3": "out_convs.0",
            "out4": "out_convs.1", "out5": "out_convs.2"}
    if node in neck:
        return f"neck.{neck[node]}.{rest}"
    assert node == "head"
    return f"bbox_head.{rest}"


def test_official_converter_maps_every_key():
    det = make("s")
    own = det.model.state_dict()
    official = {_to_mmdet(k): v.clone() for k, v in own.items()}
    # MMDetection's layout: one SPP and attention per backbone stage, shared head convs per level
    assert "backbone.stage4.1.conv1.conv.weight" in official
    assert "backbone.stage2.1.attention.fc.weight" in official
    assert "bbox_head.cls_convs.2.1.conv.weight" in official and "bbox_head.rtm_reg.2.bias" in official
    assert "neck.top_down_blocks.0.blocks.0.conv2.depthwise_conv.conv.weight" in official
    report = load_into(det.model, CONVERTERS["rtmdet_official"](official))
    assert report.complete, report.summary()
    backbone = {k: v for k, v in official.items() if k.startswith("backbone.")}
    backbone["head.fc.weight"] = torch.zeros(1000, 512)
    report = load_into(det.model, CONVERTERS["cspnext_imagenet"](backbone))
    assert not report.unexpected and not report.shape_mismatch
    assert all(k.startswith(("nodes.reduce", "nodes.td", "nodes.down", "nodes.pan", "nodes.out", "nodes.head"))
               for k in report.missing)


def test_head_shares_convs_but_not_norms():
    head = make("tiny").model.nodes["head"]
    assert head.cls_convs[2][1].conv is head.cls_convs[0][1].conv
    assert head.reg_convs[1][0].conv is head.reg_convs[0][0].conv
    assert head.cls_convs[1][0].bn is not head.cls_convs[0][0].bn


def test_ema_updates_shared_tensors_once():
    lin = torch.nn.Linear(2, 2, bias=False)
    model = torch.nn.ModuleDict({"a": lin, "b": lin})
    ema = ModelEMA(model, decay=0.5, ramp=1e-9)
    with torch.no_grad():
        model["a"].weight.add_(1.0)
    before = ema.ema["a"].weight.clone()
    ema.update(model)
    torch.testing.assert_close(ema.ema["a"].weight, 0.5 * before + 0.5 * model["a"].weight)


def test_eval_output_and_postprocess():
    det = make("tiny", score_thr=0.0, max_det=50).eval()
    with torch.no_grad():
        out = det.model(det.normalize(torch.rand(2, 3, 160, 192) * 255))
        dets = det.postprocess(out)
    n = 20 * 24 + 10 * 12 + 5 * 6
    assert out["cls_logits"].shape == (2, n, 80) and out["distances"].shape == (2, n, 4)
    assert out["points"][:2].tolist() == [[0.0, 0.0], [8.0, 0.0]] and out["strides"][-1] == 32
    assert len(dets) == 2 and len(dets[0]) == 50
    b = dets[0].boxes
    assert (b[:, 0] >= 0).all() and (b[:, 2] <= 192).all() and (b[:, 3] <= 160).all()
    assert ((b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])).all()


def _ref_qfl(pred, label, score, beta=2.0):
    """MMDetection's quality_focal_loss, written out with the background label = num_classes."""
    p = pred.sigmoid()
    loss = F.binary_cross_entropy_with_logits(pred, torch.zeros_like(pred), reduction="none") * p.pow(beta)
    pos = ((label >= 0) & (label < pred.size(1))).nonzero().squeeze(1)
    pl = label[pos]
    sf = score[pos] - p[pos, pl]
    loss[pos, pl] = F.binary_cross_entropy_with_logits(pred[pos, pl], score[pos], reduction="none") * sf.abs().pow(beta)
    return loss.sum(1).sum()


def test_quality_focal_loss_matches_reference():
    g = torch.Generator().manual_seed(0)
    pred = torch.randn(50, 7, generator=g)
    labels = torch.full((50,), -1)
    labels[[3, 10, 11, 40]] = torch.tensor([0, 6, 2, 2])
    scores = torch.zeros(50)
    scores[[3, 10, 11, 40]] = torch.tensor([0.9, 0.3, 0.55, 0.1])
    ref_labels = labels.clone()
    ref_labels[ref_labels < 0] = 7
    torch.testing.assert_close(quality_focal_loss(pred, labels, scores), _ref_qfl(pred, ref_labels, scores))


def test_assignment_picks_points_inside_and_near_the_box():
    ys, xs = torch.meshgrid(torch.arange(10.0), torch.arange(10.0), indexing="ij")
    points = torch.stack([xs.flatten(), ys.flatten()], 1) * 8
    strides = torch.full((100,), 8.0)
    gt = torch.tensor([[20.0, 20.0, 52.0, 44.0], [0.5, 60.0, 30.0, 79.0]])
    labels = torch.tensor([1, 0])
    # predictions: each point predicts the first gt box, perfect class scores for it
    boxes = gt[0].expand(100, 4).clone()
    logits = torch.full((100, 3), -5.0)
    logits[:, 1] = 5.0
    idx, iou = dynamic_soft_label_assign(points, strides, boxes, logits, gt, labels)
    inside0 = (points[:, 0] > 20) & (points[:, 0] < 52) & (points[:, 1] > 20) & (points[:, 1] < 44)
    inside1 = (points[:, 0] > 0.5) & (points[:, 0] < 30) & (points[:, 1] > 60) & (points[:, 1] < 79)
    # dynamic k for gt 0 = sum of the top-13 IoUs, and those are all 1 (13 points predict it exactly)
    assert (idx == 0).sum() == 13
    torch.testing.assert_close(iou[idx == 0], torch.ones(13))
    assert (iou[idx == -1] == 0).all()  # a positive may still have IoU 0 (gt 1 here), as in MMDetection
    # candidates must lie inside some gt box (as in MMDetection, not necessarily the matched one),
    # and the soft centre prior keeps most of gt 0's points inside gt 0
    assert (idx[~(inside0 | inside1)] == -1).all()
    assert inside0[idx == 0].sum() >= 12
    assert (idx == 1).sum() >= 1
    # no gt: everything is background
    idx, _ = dynamic_soft_label_assign(points, strides, boxes, logits, gt[:0], labels[:0])
    assert (idx == -1).all()


def test_criterion_rewards_matching_predictions():
    det = make("tiny").train()
    x = torch.rand(2, 3, 128, 128) * 255
    targets = [{"boxes": torch.tensor([[16.0, 16.0, 80.0, 72.0]]), "labels": torch.tensor([3])},
               {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}]
    out = det.model(det.normalize(x), targets=targets)
    crit = RTMDetCriterion()
    losses = crit(out, targets)
    assert losses["num_fg"] > 0 and torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert det.model.nodes["head"].rtm_cls[0].weight.grad.abs().sum() > 0

    # a "perfect" output: exact boxes everywhere, confident right class only on the points the assigner picks
    perfect = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in out.items()}
    pts = perfect["points"]
    gt = targets[0]["boxes"][0]
    perfect["distances"][0] = torch.stack([pts[:, 0] - gt[0], pts[:, 1] - gt[1], gt[2] - pts[:, 0],
                                           gt[3] - pts[:, 1]], 1)
    perfect["cls_logits"][:] = -12.0
    boxes = distance2bbox(pts, perfect["distances"][0])
    idx, iou = dynamic_soft_label_assign(pts, perfect["strides"], boxes, perfect["cls_logits"][0],
                                         targets[0]["boxes"], targets[0]["labels"])
    assert (idx == 0).sum() == 13
    perfect["cls_logits"][0, idx == 0, 3] = 12.0
    good = crit(perfect, targets)
    assert good["loss_bbox"] < 1e-5 and good["loss"] < 1e-3 < losses["loss"]


def test_distance2bbox():
    pts = torch.tensor([[8.0, 16.0]])
    torch.testing.assert_close(distance2bbox(pts, torch.tensor([[1.0, 2.0, 3.0, 4.0]])),
                               torch.tensor([[7.0, 14.0, 11.0, 20.0]]))


def test_train_pipeline_stages(synthetic_dataset):
    from cvlib.data.coco import COCODetection

    ds = COCODetection(synthetic_dataset / "train.json", synthetic_dataset / "train")
    data = RTMDetTrainDataset(ds, 96, RTMDetAugmentConfig(resize_ratio=(0.5, 2.0), mixup_cache=4))
    rng_state = np.random.get_state()
    np.random.seed(0)
    for stage in (True, False):
        data.enable_mosaic = stage
        for i in range(6):
            img, boxes, labels, meta = data[i]
            assert img.shape == (3, 96, 96) and img.dtype == np.float32
            assert boxes.shape == (len(labels), 4)
            if len(boxes):
                assert (boxes >= 0).all() and (boxes[:, [0, 2]] <= 96).all() and (boxes[:, [1, 3]] <= 96).all()
                assert ((boxes[:, 2:] - boxes[:, :2]) > 0).all()
    assert 1 < len(data._cache) <= 4
    np.random.set_state(rng_state)


def test_flat_cosine_schedule():
    s = WarmupFlatCosine(0.004, total_steps=300, flat_steps=150, warmup_steps=10, warmup_factor=1e-5,
                         min_lr_ratio=0.05)
    assert s(0) == pytest.approx(0.004 * 1e-5)
    assert s(10) == pytest.approx(0.004) and s(149) == pytest.approx(0.004)
    assert s(225) == pytest.approx(0.0002 + 0.5 * 0.0038)
    assert s(300) == pytest.approx(0.0002) and s(400) == pytest.approx(0.0002)

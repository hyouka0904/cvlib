from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

import cvlib.modules  # noqa: F401
from cvlib.data.transforms import DETRTrainTransform, ValTransform, iou_crop, resize_image
from cvlib.detectors import build_detector
from cvlib.detectors.rtdetr import HungarianMatcher, RTDETRCriterion
from cvlib.graph import load_graph_spec
from cvlib.modules.rtdetr import contrastive_denoising_group, sincos_pos_embed_2d
from cvlib.weights.convert import CONVERTERS, load_into

ROOT = Path(__file__).resolve().parents[1]
YAML = ROOT / "configs" / "models" / "rtdetr_r18vd.yaml"
RECIPE = {"criterion": {"type": "RTDETRCriterion"}, "postprocess": {"type": "RTDETRPostprocess", "num_top_queries": 20},
          "input": {"color": "rgb", "scale": 1 / 255, "resize": "stretch"}}


def make_detector(num_classes: int = 3, **decoder):
    args = {"num_classes": num_classes, "num_queries": 30, "num_denoising": 10, **decoder}
    spec = load_graph_spec(YAML).override_args({"decoder": args})
    return build_detector(spec, RECIPE)


def targets_example():
    return [
        {"boxes": torch.tensor([[10.0, 10.0, 60.0, 70.0], [70.0, 20.0, 120.0, 90.0]]), "labels": torch.tensor([0, 2])},
        {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)},
    ]


def test_param_count_matches_official():
    det = build_detector(load_graph_spec(YAML), RECIPE, with_criterion=False)
    # every tensor of the official rtdetr_r18vd checkpoint loads with matching shape
    assert sum(p.numel() for p in det.model.parameters()) == 20_184_464


def test_eval_output_and_postprocess():
    det = make_detector().eval()
    images = torch.rand(2, 3, 128, 160) * 255
    out = det.model(det.normalize(images))
    assert out["pred_logits"].shape == (2, 30, 3)
    assert out["pred_boxes"].shape == (2, 30, 4)
    assert out["image_size"] == (128, 160)
    dets = det.predict(images)
    assert len(dets) == 2 and all(len(d) == 20 for d in dets)
    assert (dets[0].scores[:-1] >= dets[0].scores[1:]).all()


def test_training_loss_with_denoising_backpropagates():
    torch.manual_seed(0)
    det = make_detector().train()
    losses = det(torch.rand(2, 3, 128, 128) * 255, targets_example())
    for k in ("loss", "loss_vfl", "loss_bbox", "loss_giou"):
        assert torch.isfinite(losses[k]), k
    losses["loss"].backward()
    grads = [p.grad for p in det.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert det.model.nodes["decoder"].denoising_class_embed.weight.grad is not None


def test_training_without_any_objects():
    det = make_detector().train()
    empty = [{"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)}] * 2
    losses = det(torch.rand(2, 3, 96, 96) * 255, empty)
    assert torch.isfinite(losses["loss"])
    assert float(losses["loss_bbox"].detach()) == 0.0


def test_denoising_groups_and_mask():
    embed = torch.nn.Embedding(4, 8, padding_idx=3)
    tg = [{"labels": torch.tensor([0, 1]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.2]])},
          {"labels": torch.tensor([2]), "boxes": torch.tensor([[0.4, 0.6, 0.3, 0.3]])}]
    q, box, mask, meta = contrastive_denoising_group(tg, 3, embed, 10, 0.5, 1.0, num_queries=5)
    groups = meta["dn_num_group"]
    assert groups == 5 and meta["dn_num_split"] == [20, 5]
    assert q.shape == (2, 20, 8) and box.shape == (2, 20, 4)
    assert [len(i) for i in meta["dn_positive_idx"]] == [2 * groups, 1 * groups]
    assert mask.shape == (25, 25)
    assert mask[20:, :20].all() and not mask[20:, 20:].any()  # matching queries never see denoising queries
    assert not mask[:4, :4].any() and mask[:4, 4:20].all()  # a group sees itself, not the others
    assert contrastive_denoising_group([{"labels": torch.zeros(0, dtype=torch.long), "boxes": torch.zeros(0, 4)}],
                                       3, embed, 10, 0.5, 1.0, 5) is None


def test_matcher_and_perfect_predictions():
    gt = [{"labels": torch.tensor([1, 0]), "boxes": torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.7, 0.6, 0.3, 0.4]])}]
    boxes = torch.tensor([[[0.5, 0.5, 0.1, 0.1], [0.7, 0.6, 0.3, 0.4], [0.3, 0.3, 0.2, 0.2]]])
    logits = torch.full((1, 3, 2), -8.0)
    logits[0, 1, 0] = logits[0, 2, 1] = 8.0
    (rows, cols), = HungarianMatcher()(logits, boxes, gt)
    assert dict(zip(rows.tolist(), cols.tolist())) == {1: 1, 2: 0}
    losses = RTDETRCriterion()({"pred_logits": logits, "pred_boxes": boxes, "targets": gt})
    assert float(losses["loss_bbox"]) < 1e-6 and float(losses["loss_giou"]) < 1e-6


def test_position_embedding_layout():
    pe = sincos_pos_embed_2d(w=3, h=2, dim=8)
    assert pe.shape == (1, 6, 8)
    # row-major: second token is (row 0, col 1) -> height part constant, width part changes
    assert torch.equal(pe[0, 0, :4], pe[0, 1, :4]) and not torch.equal(pe[0, 0, 4:], pe[0, 1, 4:])


def _to_official(key: str) -> str:
    """Inverse of the rtdetr_official mapping, to fabricate an official-style state dict."""
    node, rest = key.split(".", 2)[1:]
    bb = {"stem": "backbone.conv1", "res2": "backbone.res_layers.0", "res3": "backbone.res_layers.1",
          "res4": "backbone.res_layers.2", "res5": "backbone.res_layers.3", "aifi": "encoder.encoder.0",
          "lat5": "encoder.lateral_convs.0", "lat4": "encoder.lateral_convs.1", "fpn4": "encoder.fpn_blocks.0",
          "fpn3": "encoder.fpn_blocks.1", "down3": "encoder.downsample_convs.0",
          "down4": "encoder.downsample_convs.1", "pan4": "encoder.pan_blocks.0", "pan5": "encoder.pan_blocks.1"}
    if node in bb:
        return f"{bb[node]}.{rest}"
    if node.startswith("proj"):
        i = int(node[4:]) - 3
        return f"encoder.input_proj.{i}.{rest.replace('conv.', '0.', 1).replace('norm.', '1.', 1)}"
    if node == "decoder":
        return f"decoder.decoder.{rest}" if rest.startswith("layers.") else f"decoder.{rest}"
    raise KeyError(key)


def test_official_converter_maps_every_key():
    det = make_detector(num_classes=80, num_queries=300, num_denoising=100)
    own = det.model.state_dict()
    official = {_to_official(k): v.clone() for k, v in own.items() if not k.endswith("num_batches_tracked")}
    report = load_into(det.model, CONVERTERS["rtdetr_official"](official))
    assert report.complete, report.summary()


def test_presnet_imagenet_converter_loads_backbone_only():
    det = make_detector()
    own = det.model.state_dict()
    backbone = {_to_official(k)[len("backbone."):]: v for k, v in own.items()
                if k.split(".")[1] in {"stem", "res2", "res3", "res4", "res5"}}
    report = load_into(det.model, CONVERTERS["presnet_imagenet"](backbone))
    assert not report.unexpected and not report.shape_mismatch
    assert all(k.split(".")[1] not in {"stem", "res2", "res3", "res4", "res5"} for k in report.missing)


def test_stretch_resize_and_val_transform():
    img = np.zeros((100, 200, 3), np.uint8)
    out, r = resize_image(img, (64, 64), "stretch")
    assert out.shape == (64, 64, 3) and r == (64 / 200, 64 / 100)
    _, boxes, _, meta = ValTransform(64, "stretch")(img, np.array([[0, 0, 200, 100]], np.float32),
                                                    np.array([0]), {})
    assert np.allclose(boxes, [[0, 0, 64, 64]]) and meta["ratio"] == r
    with pytest.raises(ValueError):
        resize_image(img, (64, 64), "bogus")


def test_detr_train_transform_keeps_boxes_valid(synthetic_dataset):
    from cvlib.data.coco import COCODetection

    random.seed(0)
    np.random.seed(0)
    ds = COCODetection(synthetic_dataset / "train.json", synthetic_dataset / "train")
    tf = DETRTrainTransform(96)
    for i in range(len(ds)):
        img, boxes, labels, meta = tf(*ds.load(i))
        assert img.shape == (3, 96, 96) and len(boxes) == len(labels)
        if len(boxes):
            assert (boxes >= 0).all() and (boxes <= 96 + 1e-3).all()
            assert ((boxes[:, 2:] - boxes[:, :2]) >= 1).all()


def test_iou_crop_without_boxes_is_identity():
    img = np.zeros((50, 60, 3), np.uint8)
    out, b, lab = iou_crop(img, np.zeros((0, 4), np.float32), np.zeros((0,), np.int64))
    assert out is img and len(b) == 0


@pytest.mark.parametrize("variant,params", [
    ("r34vd", 31_441_668), ("r50vd", 42_891_372), ("r50vd_m", 36_593_772), ("r101vd", 76_556_268),
])
def test_variant_param_counts(variant, params):
    # learnable parameters only: R50 / R101 keep backbone BatchNorm frozen (buffers)
    spec = load_graph_spec(ROOT / "configs" / "models" / f"rtdetr_{variant}.yaml")
    det = build_detector(spec, RECIPE, with_criterion=False)
    assert sum(p.numel() for p in det.model.parameters()) == params


def test_frozen_batchnorm_matches_batchnorm_in_eval():
    from cvlib.modules.resnet import FrozenBatchNorm2d

    bn = torch.nn.BatchNorm2d(4).eval()
    with torch.no_grad():
        bn.weight.uniform_(0.5, 1.5)
        bn.bias.uniform_(-1, 1)
        bn.running_mean.uniform_(-1, 1)
        bn.running_var.uniform_(0.5, 2)
    fbn = FrozenBatchNorm2d(4)
    fbn.load_state_dict(bn.state_dict())
    x = torch.randn(2, 4, 5, 5)
    assert torch.allclose(fbn.train()(x), bn(x), atol=1e-6)
    assert not list(fbn.parameters())


def test_r50_converter_maps_every_key_and_backbone_is_frozen():
    spec = load_graph_spec(ROOT / "configs" / "models" / "rtdetr_r50vd.yaml")
    det = build_detector(spec, RECIPE, with_criterion=False)
    assert not any(n.startswith("nodes.res") or n.startswith("nodes.stem") for n, _ in det.model.named_parameters()
                   if "norm" in n)
    own = det.model.state_dict()
    official = {_to_official(k): v.clone() for k, v in own.items() if not k.endswith("num_batches_tracked")}
    assert "backbone.res_layers.1.blocks.0.short.conv.conv.weight" in official  # vd shortcut: avg-pool + 1x1 conv
    report = load_into(det.model, CONVERTERS["rtdetr_official"](official))
    assert report.complete, report.summary()


def test_freeze_nodes():
    from cvlib.engine.trainer import build_param_groups, freeze_nodes

    det = make_detector()
    assert freeze_nodes(det, ["stem"]) == ["stem"]
    assert all(not p.requires_grad for p in det.model.nodes["stem"].parameters())
    grouped = {id(p) for g in build_param_groups(det, 1e-4) for p in g["params"]}
    assert not grouped & {id(p) for p in det.model.nodes["stem"].parameters()}
    with pytest.raises(KeyError):
        freeze_nodes(det, ["nope"])


def test_tiny_input_with_fewer_tokens_than_queries():
    det = make_detector(num_queries=300).train()  # 64 px -> 64 + 16 + 4 tokens < 300 queries
    losses = det(torch.rand(2, 3, 64, 64) * 255, targets_example())
    assert torch.isfinite(losses["loss"])
    out = det.eval().model(det.normalize(torch.rand(1, 3, 64, 64) * 255))
    assert out["pred_logits"].shape[1] == 84

from pathlib import Path

import pytest
import torch

from cvlib.api import detector_from_recipe
from cvlib.core.config import load_recipe
from cvlib.detectors.dfine import DFINECriterion, union_indices
from cvlib.modules.dfine import (
    bbox2distance,
    deformable_attention_v2,
    distance2bbox,
    integral,
    weighting_function,
)
from cvlib.modules.rtdetr import deformable_attention
from cvlib.weights.convert import CONVERTERS, load_into

ROOT = Path(__file__).resolve().parents[1]


def make(size: str = "n", **decoder):
    rec = load_recipe(ROOT / f"configs/recipes/dfine_{size}_coco.yaml")
    rec.pop("pretrained")
    rec["num_classes"] = decoder.pop("num_classes", 80)
    rec["graph_overrides"] = {"decoder": decoder} if decoder else {}
    return detector_from_recipe(rec)


@pytest.mark.parametrize("size,params", [("n", 3_782_691), ("s", 10_321_875), ("m", 19_590_062),
                                         ("l", 31_244_150), ("x", 62_621_558)])
def test_param_counts_match_official(size, params):
    det = make(size)
    assert sum(p.numel() for p in det.model.parameters() if p.requires_grad) == params


def test_weighting_function_matches_reference():
    up, scale, reg_max = torch.tensor([0.5]), torch.tensor([4.0]), 32
    w = weighting_function(reg_max, up, scale)
    ub1 = 0.5 * 4.0
    step = (ub1 + 1) ** (2 / (reg_max - 2))
    ref = ([-2 * ub1] + [-(step ** i) + 1 for i in range(reg_max // 2 - 1, 0, -1)] + [0.0]
           + [step ** i - 1 for i in range(1, reg_max // 2)] + [2 * ub1])
    assert w.shape == (reg_max + 1,)
    assert torch.allclose(w, torch.tensor(ref), atol=1e-6)
    assert torch.all(w[1:] > w[:-1])


def test_bin_targets_interpolate_the_edge_distances():
    up, scale, reg_max = torch.tensor([0.5]), torch.tensor([4.0]), 32
    ref = torch.tensor([[0.5, 0.5, 0.2, 0.3], [0.3, 0.6, 0.1, 0.1]])
    gt = torch.tensor([[0.42, 0.37, 0.61, 0.66], [0.26, 0.56, 0.33, 0.64]])  # xyxy
    idx, w_right, w_left = bbox2distance(ref, gt, reg_max, scale, up)
    values = weighting_function(reg_max, up, scale)
    lo = idx.long()
    recovered = values[lo] * w_left + values[lo + 1] * w_right
    # decode the recovered edge distances back to a box: must reproduce the ground truth
    boxes = distance2bbox(ref, recovered.reshape(2, 4), scale)
    from cvlib.ops.boxes import cxcywh_to_xyxy
    assert torch.allclose(cxcywh_to_xyxy(boxes), gt, atol=1e-5)


def test_integral_of_one_hot_picks_the_bin():
    values = weighting_function(32, torch.tensor([0.5]), torch.tensor([4.0]))
    logits = torch.full((1, 1, 4 * 33), -1e4)
    for e, b in enumerate([0, 16, 20, 32]):
        logits[0, 0, e * 33 + b] = 1e4
    out = integral(logits, values, 32)
    assert torch.allclose(out[0, 0], values[[0, 16, 20, 32]])


def test_deformable_attention_v2_matches_uniform_version():
    torch.manual_seed(0)
    shapes = [(8, 8), (4, 4)]
    value = torch.randn(2, 80, 4, 8)
    loc = torch.rand(2, 5, 4, 2, 3, 2)
    w = torch.rand(2, 5, 4, 2, 3)
    ref = deformable_attention(value, shapes, loc, w)
    out = deformable_attention_v2(value, shapes, loc.flatten(3, 4), w.flatten(3, 4), [3, 3])
    assert torch.allclose(ref, out, atol=1e-6)


def test_union_indices_keeps_most_frequent_target():
    a = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
    b = [(torch.tensor([0, 2]), torch.tensor([0, 1]))]
    c = [(torch.tensor([1, 3]), torch.tensor([2, 2]))]
    (rows, cols), = union_indices(a, [b, c])
    got = dict(zip(rows.tolist(), cols.tolist()))
    assert got[0] == 0 and got[2] == 1 and got[3] == 2 and got[1] in (1, 2)
    empty = [(torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long))]
    assert len(union_indices(empty, [empty])[0][0]) == 0


def test_eval_output_and_postprocess():
    det = make("n").eval()
    with torch.no_grad():
        out = det.model(det.normalize(torch.rand(1, 3, 320, 320) * 255))
        res = det.postprocess(out)
    assert out["pred_logits"].shape == (1, 300, 80) and out["pred_boxes"].shape == (1, 300, 4)
    assert res[0].boxes.shape == (300, 4)


def test_training_losses_and_distillation():
    torch.manual_seed(0)
    det = make("n", num_classes=3, num_queries=50, num_denoising=10).train()
    x = torch.rand(2, 3, 128, 128) * 255
    t = [{"boxes": torch.tensor([[10.0, 20, 60, 90], [40, 30, 120, 110]]), "labels": torch.tensor([0, 2])},
         {"boxes": torch.tensor([[5.0, 5, 50, 70]]), "labels": torch.tensor([1])}]
    losses = det(x, t)
    assert set(losses) == {"loss", "loss_vfl", "loss_bbox", "loss_giou", "loss_fgl", "loss_ddf"}
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert all(p.grad is not None for p in det.parameters() if p.requires_grad)
    # once the box heads differ between layers, DDF distils the last layer into the earlier ones
    with torch.no_grad():
        for p in det.model.nodes["decoder"].parameters():
            p.add_(torch.randn_like(p) * 0.02)
    assert det(x, t)["loss_ddf"] > 0


def test_criterion_perfect_predictions_have_no_box_loss():
    crit = DFINECriterion()
    boxes = torch.tensor([[[0.3, 0.3, 0.2, 0.2], [0.7, 0.6, 0.3, 0.4]]])
    logits = torch.full((1, 2, 3), -8.0)
    logits[0, 0, 1] = logits[0, 1, 2] = 8.0
    corners = torch.zeros(1, 2, 4 * 33)
    out = {"pred_logits": logits, "pred_boxes": boxes, "pred_corners": corners, "ref_points": boxes,
           "up": torch.tensor([0.5]), "reg_scale": torch.tensor([4.0]), "reg_max": 32,
           "targets": [{"boxes": boxes[0], "labels": torch.tensor([1, 2])}]}
    losses = crit(out)
    assert losses["loss_bbox"] < 1e-6 and losses["loss_giou"] < 1e-6


def _to_official(key: str, levels: list[int]) -> str:
    node, rest = key.split(".", 2)[1:]
    if node == "stem":
        return f"backbone.stem.{rest}"
    if node.startswith("stage"):
        return f"backbone.stages.{int(node[5:]) - 1}.{rest}"
    if node.startswith("proj"):
        return f"encoder.input_proj.{levels.index(int(node[4:]))}.{rest}"
    if node == "aifi":
        return f"encoder.encoder.0.{rest}"
    top = levels[::-1][:-1]
    if node.startswith("lat"):
        return f"encoder.lateral_convs.{top.index(int(node[3:]))}.{rest}"
    if node.startswith("fpn"):
        return f"encoder.fpn_blocks.{top.index(int(node[3:]) + 1)}.{rest}"
    if node.startswith("down"):
        return f"encoder.downsample_convs.{levels.index(int(node[4:]))}.0.{rest}"
    if node.startswith("pan"):
        return f"encoder.pan_blocks.{levels.index(int(node[3:]) - 1)}.{rest}"
    if node == "decoder":
        inner = rest.startswith(("layers.", "lqe_layers."))
        return f"decoder.decoder.{rest}" if inner else f"decoder.{rest}"
    raise KeyError(key)


@pytest.mark.parametrize("size,levels", [("n", [4, 5]), ("s", [3, 4, 5])])
def test_official_converter_maps_every_key(size, levels):
    det = make(size)
    own = det.model.state_dict()
    official = {_to_official(k, levels): v.clone() for k, v in own.items()}
    official["decoder.anchors"] = torch.zeros(1, 4, 4)
    official["decoder.decoder.up"] = own["nodes.decoder.up"]
    report = load_into(det.model, CONVERTERS["dfine_official"](official))
    assert report.complete, report.summary()


def test_hgnetv2_imagenet_converter_and_frozen_backbone():
    det = make("l")
    own = det.model.state_dict()
    backbone = {_to_official(k, [3, 4, 5])[len("backbone."):]: v for k, v in own.items()
                if k.split(".")[1] in {"stem", "stage1", "stage2", "stage3", "stage4"}}
    report = load_into(det.model, CONVERTERS["hgnetv2_imagenet"](backbone))
    assert not report.unexpected and not report.shape_mismatch
    assert all(k.split(".")[1] not in {"stem", "stage1", "stage2", "stage3", "stage4"} for k in report.missing)
    # L / X use frozen BatchNorm in the backbone
    stem = det.model.nodes["stem"]
    assert type(stem.stem1.bn).__name__ == "FrozenBatchNorm2d"


def test_tiny_input():
    det = make("n", num_queries=300, num_denoising=20).train()
    t = [{"boxes": torch.tensor([[4.0, 4, 30, 40]]), "labels": torch.tensor([3])}]
    losses = det(torch.rand(1, 3, 96, 96) * 255, t)
    assert torch.isfinite(losses["loss"])

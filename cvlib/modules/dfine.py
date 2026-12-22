"""D-FINE components: HGNetv2 backbone stages, the RepNCSPELAN4 / SCDown blocks of
its hybrid encoder, and the decoder with Fine-grained Distribution Refinement
(FDR) and location-quality estimation.

Portions of this file are derived from D-FINE
(https://github.com/Peterande/D-FINE), Copyright (c) 2024 The D-FINE Authors,
which builds on RT-DETR (https://github.com/lyuwenyu/RT-DETR), Copyright (c)
2023 lyuwenyu, and PaddleDetection's HGNetv2 (Copyright (c) PaddlePaddle
Authors); all licensed under the Apache License 2.0. Modified for cvlib's graph
components: the backbone is split into a stem node and one node per stage, the
encoder is expressed as graph nodes, and deformable attention uses
``grid_sample`` only.
"""

from __future__ import annotations

import copy
import math
from collections import OrderedDict
from typing import Any, Literal

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn
from torch.nn import init

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args, depth_field, width_field
from cvlib.graph.shapes import Shape
from cvlib.modules.layers import check_kernel
from cvlib.modules.resnet import ConvNormLayer, FrozenBatchNorm2d, NormAct
from cvlib.modules.rtdetr import (
    MLP,
    RepVggBlock,
    RTDETRDecoder,
    bias_init_with_prob,
    contrastive_denoising_group,
    inverse_sigmoid,
)
from cvlib.ops.boxes import xyxy_to_cxcywh

# --------------------------------------------------------------------------- HGNetv2


class LearnableAffineBlock(nn.Module):
    def __init__(self, scale: float = 1.0, bias: float = 0.0) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([scale]))
        self.bias = nn.Parameter(torch.tensor([bias]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x + self.bias


class ConvBNAct(nn.Module):
    """Conv (no bias) -> BN -> ReLU -> optional learnable affine. Keys ``conv`` / ``bn`` / ``lab``."""

    def __init__(self, c_in: int, c_out: int, k: int, s: int = 1, groups: int = 1, use_act: bool = True,
                 use_lab: bool = False, frozen_norm: bool = False) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, padding=(k - 1) // 2, groups=groups, bias=False)
        self.bn = FrozenBatchNorm2d(c_out) if frozen_norm else nn.BatchNorm2d(c_out)
        self.act = nn.ReLU() if use_act else nn.Identity()
        self.lab = LearnableAffineBlock() if use_act and use_lab else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lab(self.act(self.bn(self.conv(x))))


class LightConvBNAct(nn.Module):
    """1x1 conv (no activation) followed by a depthwise kxk conv."""

    def __init__(self, c_in: int, c_out: int, k: int, use_lab: bool, frozen_norm: bool) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(c_in, c_out, 1, use_act=False, use_lab=use_lab, frozen_norm=frozen_norm)
        self.conv2 = ConvBNAct(c_out, c_out, k, groups=c_out, use_lab=use_lab, frozen_norm=frozen_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x))


class HGStemArgs(Args):
    mid_ch: int = width_field(description="Stem width")
    out_ch: int = width_field(description="Output channels")
    use_lab: bool = Field(False, description="Learnable affine after each activation")
    freeze_norm: bool = Field(False, description="Use frozen BatchNorm")


@MODULES.register("HGStem", category="backbone")
class HGStem(nn.Module):
    """HGNetv2 stem (stride 4): strided conv, a pooled and a convolved branch, concat, two convs."""

    Args = HGStemArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: HGStemArgs) -> list[Shape]:
        if args.mid_ch % 2:
            raise ValueError("mid_ch must be even")
        return [Shape(args.out_ch, in_shapes[0].stride * 4)]

    def __init__(self, in_shapes: list[Shape], args: HGStemArgs):
        super().__init__()
        c, m, lab, fn = in_shapes[0].channels, args.mid_ch, args.use_lab, args.freeze_norm
        self.stem1 = ConvBNAct(c, m, 3, 2, use_lab=lab, frozen_norm=fn)
        self.stem2a = ConvBNAct(m, m // 2, 2, 1, use_lab=lab, frozen_norm=fn)
        self.stem2b = ConvBNAct(m // 2, m, 2, 1, use_lab=lab, frozen_norm=fn)
        self.stem3 = ConvBNAct(m * 2, m, 3, 2, use_lab=lab, frozen_norm=fn)
        self.stem4 = ConvBNAct(m, args.out_ch, 1, 1, use_lab=lab, frozen_norm=fn)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, ceil_mode=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(self.stem1(x), (0, 1, 0, 1))
        x2 = self.stem2b(F.pad(self.stem2a(x), (0, 1, 0, 1)))
        x = torch.cat([self.pool(x), x2], dim=1)
        return self.stem4(self.stem3(x))


class HGBlock(nn.Module):
    def __init__(self, c_in: int, mid: int, c_out: int, layers: int, k: int, residual: bool, light: bool,
                 use_lab: bool, agg: str, fn: bool) -> None:
        super().__init__()
        self.residual = residual
        self.layers = nn.ModuleList()
        for i in range(layers):
            ci = c_in if i == 0 else mid
            self.layers.append(LightConvBNAct(ci, mid, k, use_lab, fn) if light
                               else ConvBNAct(ci, mid, k, 1, use_lab=use_lab, frozen_norm=fn))
        total = c_in + layers * mid
        if agg == "se":
            self.aggregation = nn.Sequential(
                ConvBNAct(total, c_out // 2, 1, use_lab=use_lab, frozen_norm=fn),
                ConvBNAct(c_out // 2, c_out, 1, use_lab=use_lab, frozen_norm=fn))
        else:
            self.aggregation = nn.Sequential(ConvBNAct(total, c_out, 1, use_lab=use_lab, frozen_norm=fn),
                                             EseModule(c_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        outs = [x]
        for layer in self.layers:
            x = layer(x)
            outs.append(x)
        x = self.aggregation(torch.cat(outs, dim=1))
        return x + identity if self.residual else x


class EseModule(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.conv(x.mean((2, 3), keepdim=True)).sigmoid()


class HGStageArgs(Args):
    mid_ch: int = width_field(description="Channels of each layer inside a block")
    out_ch: int = width_field(description="Output channels")
    n: int = depth_field(1, description="Number of HG blocks")
    layers: int = Field(3, ge=1, description="Conv layers per block")
    downsample: bool = Field(True, description="Depthwise stride-2 conv before the blocks")
    light: bool = Field(False, description="Light blocks (1x1 + depthwise kxk)")
    k: int = Field(3, ge=1, description="Kernel size")
    agg: Literal["se", "ese"] = Field("se", description="Feature aggregation")
    use_lab: bool = False
    freeze_norm: bool = False


@MODULES.register("HGStage", category="backbone")
class HGStage(nn.Module):
    """HGNetv2 stage: optional depthwise downsample, then HG blocks (residual after the first)."""

    Args = HGStageArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: HGStageArgs) -> list[Shape]:
        check_kernel(args.k)
        return [Shape(args.out_ch, in_shapes[0].stride * (2 if args.downsample else 1))]

    def __init__(self, in_shapes: list[Shape], args: HGStageArgs):
        super().__init__()
        c = in_shapes[0].channels
        fn = args.freeze_norm
        self.downsample = (ConvBNAct(c, c, 3, 2, groups=c, use_act=False, use_lab=args.use_lab, frozen_norm=fn)
                           if args.downsample else nn.Identity())
        self.blocks = nn.Sequential(*[
            HGBlock(c if i == 0 else args.out_ch, args.mid_ch, args.out_ch, args.layers, args.k, i > 0,
                    args.light, args.use_lab, args.agg, fn)
            for i in range(args.n)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.downsample(x))


# --------------------------------------------------------------------------- encoder blocks


class CSPLayer(nn.Module):
    """CSP layer with RepVGG bottlenecks, as used inside RepNCSPELAN4 (keys match CSPRepLayer)."""

    def __init__(self, c_in: int, c_out: int, n: int, act: str) -> None:
        super().__init__()
        self.conv1 = ConvNormLayer(c_in, c_out, 1, 1, act=act)
        self.conv2 = ConvNormLayer(c_in, c_out, 1, 1, act=act)
        self.bottlenecks = nn.Sequential(*[RepVggBlock(c_out, c_out, act=act) for _ in range(n)])
        self.conv3 = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv3(self.bottlenecks(self.conv1(x)) + self.conv2(x))


class RepNCSPELAN4Args(Args):
    out_ch: int = width_field(description="Output channels")
    c3: int = width_field(description="Width of the first 1x1 conv (split in two)")
    c4: int = width_field(description="Width of the two CSP branches")
    n: int = depth_field(3, description="RepVGG blocks per CSP branch")
    act: NormAct = "silu"


@MODULES.register("RepNCSPELAN4", category="neck")
class RepNCSPELAN4(nn.Module):
    """CSP-ELAN block (GELAN, YOLOv9) with RepVGG bottlenecks, as in D-FINE's encoder."""

    Args = RepNCSPELAN4Args
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: RepNCSPELAN4Args) -> list[Shape]:
        if args.c3 % 2:
            raise ValueError("c3 must be even (it is split in two)")
        return [in_shapes[0].with_channels(args.out_ch)]

    def __init__(self, in_shapes: list[Shape], args: RepNCSPELAN4Args):
        super().__init__()
        c3, c4, act = args.c3, args.c4, args.act
        self.c = c3 // 2
        self.cv1 = ConvNormLayer(in_shapes[0].channels, c3, 1, 1, act=act)
        self.cv2 = nn.Sequential(CSPLayer(c3 // 2, c4, args.n, act), ConvNormLayer(c4, c4, 3, 1, act=act))
        self.cv3 = nn.Sequential(CSPLayer(c4, c4, args.n, act), ConvNormLayer(c4, c4, 3, 1, act=act))
        self.cv4 = ConvNormLayer(c3 + 2 * c4, args.out_ch, 1, 1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.append(self.cv2(y[-1]))
        y.append(self.cv3(y[-1]))
        return self.cv4(torch.cat(y, 1))


class SCDownArgs(Args):
    out_ch: int = width_field(description="Output channels")
    k: int = Field(3, ge=1)
    s: int = Field(2, ge=1)


@MODULES.register("SCDown", category="neck")
class SCDown(nn.Module):
    """Spatial-channel decoupled downsampling: 1x1 conv, then a depthwise strided conv (no activations)."""

    Args = SCDownArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: SCDownArgs) -> list[Shape]:
        check_kernel(args.k, args.s)
        return [Shape(args.out_ch, in_shapes[0].stride * args.s)]

    def __init__(self, in_shapes: list[Shape], args: SCDownArgs):
        super().__init__()
        self.cv1 = ConvNormLayer(in_shapes[0].channels, args.out_ch, 1, 1)
        self.cv2 = ConvNormLayer(args.out_ch, args.out_ch, args.k, args.s, groups=args.out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv2(self.cv1(x))


# --------------------------------------------------------------------------- FDR helpers


def weighting_function(reg_max: int, up: torch.Tensor, reg_scale: torch.Tensor) -> torch.Tensor:
    """Non-uniform bin values W(n), n = 0..reg_max (symmetric around W(reg_max / 2) = 0)."""
    u1 = (up.abs() * reg_scale.abs()).reshape(1)
    u2 = u1 * 2
    step = (u1 + 1) ** (2 / (reg_max - 2))
    half = reg_max // 2
    i_left = torch.arange(half - 1, 0, -1, device=up.device, dtype=up.dtype)
    i_right = torch.arange(1, half, device=up.device, dtype=up.dtype)
    left = -(step ** i_left) + 1
    right = step ** i_right - 1
    return torch.cat([-u2, left, torch.zeros_like(u1), right, u2])


def integral(corners: torch.Tensor, project: torch.Tensor, reg_max: int) -> torch.Tensor:
    """Expected edge offsets from per-edge bin distributions: [..., 4 * (reg_max + 1)] -> [..., 4]."""
    shape = corners.shape
    prob = F.softmax(corners.reshape(-1, reg_max + 1), dim=1)
    return F.linear(prob, project.to(prob.dtype)).reshape(*shape[:-1], 4)


def distance2bbox(points: torch.Tensor, distance: torch.Tensor, reg_scale: torch.Tensor) -> torch.Tensor:
    """Reference boxes (cxcywh) + edge distances -> cxcywh boxes."""
    s = reg_scale.abs()
    x1 = points[..., 0] - (0.5 * s + distance[..., 0]) * (points[..., 2] / s)
    y1 = points[..., 1] - (0.5 * s + distance[..., 1]) * (points[..., 3] / s)
    x2 = points[..., 0] + (0.5 * s + distance[..., 2]) * (points[..., 2] / s)
    y2 = points[..., 1] + (0.5 * s + distance[..., 3]) * (points[..., 3] / s)
    return xyxy_to_cxcywh(torch.stack([x1, y1, x2, y2], -1))


def bbox2distance(points: torch.Tensor, boxes_xyxy: torch.Tensor, reg_max: int, reg_scale: torch.Tensor,
                  up: torch.Tensor, eps: float = 0.1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ground-truth edges -> (left bin index, right weight, left weight), each flattened to [N * 4]."""
    s = reg_scale.abs()
    left = (points[:, 0] - boxes_xyxy[:, 0]) / (points[:, 2] / s + 1e-16) - 0.5 * s
    top = (points[:, 1] - boxes_xyxy[:, 1]) / (points[:, 3] / s + 1e-16) - 0.5 * s
    right = (boxes_xyxy[:, 2] - points[:, 0]) / (points[:, 2] / s + 1e-16) - 0.5 * s
    bottom = (boxes_xyxy[:, 3] - points[:, 1]) / (points[:, 3] / s + 1e-16) - 0.5 * s
    gt = torch.stack([left, top, right, bottom], -1).reshape(-1)
    values = weighting_function(reg_max, up, reg_scale)
    idx = ((values.unsqueeze(0) - gt.unsqueeze(1)) <= 0).sum(1) - 1
    idx_f = idx.float()
    w_right = torch.zeros_like(gt)
    w_left = torch.zeros_like(gt)
    valid = (idx >= 0) & (idx < reg_max)
    vi = idx[valid]
    ld = (gt[valid] - values[vi]).abs()
    rd = (values[vi + 1] - gt[valid]).abs()
    w_right[valid] = ld / (ld + rd)
    w_left[valid] = 1.0 - w_right[valid]
    neg, pos = idx < 0, idx >= reg_max
    w_right[neg], w_left[neg] = 0.0, 1.0
    idx_f[neg] = 0.0
    w_right[pos], w_left[pos] = 1.0, 0.0
    idx_f[pos] = reg_max - 0.1
    return idx_f.clamp(min=0, max=reg_max - eps).detach(), w_right.detach(), w_left.detach()


# --------------------------------------------------------------------------- decoder


def deformable_attention_v2(value: torch.Tensor, shapes: list[tuple[int, int]], locations: torch.Tensor,
                            weights: torch.Tensor, points: list[int]) -> torch.Tensor:
    """Deformable attention with a per-level point count.

    value [B, S, heads, c]; locations [B, Q, heads, P, 2] in [0, 1] (points ordered
    level by level); weights [B, Q, heads, P]. Returns [B, Q, heads * c].
    """
    b, _, heads, c = value.shape
    q = locations.shape[1]
    values = value.split([h * w for h, w in shapes], dim=1)
    grids = (2 * locations - 1).permute(0, 2, 1, 3, 4).flatten(0, 1).split(points, dim=-2)
    sampled = []
    for lvl, (h, w) in enumerate(shapes):
        v = values[lvl].permute(0, 2, 3, 1).reshape(b * heads, c, h, w)
        sampled.append(F.grid_sample(v, grids[lvl], mode="bilinear", padding_mode="zeros", align_corners=False))
    weights = weights.permute(0, 2, 1, 3).reshape(b * heads, 1, q, sum(points))
    out = (torch.cat(sampled, dim=-1) * weights).sum(-1).reshape(b, heads * c, q)
    return out.permute(0, 2, 1)


class MSDeformableAttentionV2(nn.Module):
    """Deformable cross-attention without value / output projections (D-FINE)."""

    def __init__(self, dim: int, heads: int, points: list[int], offset_scale: float = 0.5) -> None:
        super().__init__()
        self.heads, self.points, self.offset_scale = heads, list(points), offset_scale
        total = heads * sum(points)
        self.register_buffer("num_points_scale",
                             torch.tensor([1 / n for n in points for _ in range(n)], dtype=torch.float32))
        self.sampling_offsets = nn.Linear(dim, total * 2)
        self.attention_weights = nn.Linear(dim, total)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        init.constant_(self.sampling_offsets.weight, 0)
        thetas = torch.arange(self.heads, dtype=torch.float32) * (2.0 * math.pi / self.heads)
        grid = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid = grid / grid.abs().max(-1, keepdim=True).values
        grid = grid.reshape(self.heads, 1, 2).tile([1, sum(self.points), 1])
        grid *= torch.cat([torch.arange(1, n + 1) for n in self.points]).reshape(1, -1, 1)
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(grid.flatten())
        init.constant_(self.attention_weights.weight, 0)
        init.constant_(self.attention_weights.bias, 0)

    def forward(self, query: torch.Tensor, ref_boxes: torch.Tensor, value: torch.Tensor,
                shapes: list[tuple[int, int]]) -> torch.Tensor:
        """``ref_boxes`` [B, Q, 1, 4] cxcywh; ``value`` [B, S, heads, c]."""
        b, q = query.shape[:2]
        p = sum(self.points)
        offsets = self.sampling_offsets(query).reshape(b, q, self.heads, p, 2)
        weights = self.attention_weights(query).reshape(b, q, self.heads, p).softmax(-1)
        scale = self.num_points_scale.to(query.dtype).unsqueeze(-1)
        loc = ref_boxes[:, :, None, :, :2] + offsets * scale * ref_boxes[:, :, None, :, 2:] * self.offset_scale
        return deformable_attention_v2(value, shapes, loc, weights, self.points)


class Gate(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(2 * dim, 2 * dim)
        init.constant_(self.gate.bias, bias_init_with_prob(0.5))
        init.constant_(self.gate.weight, 0)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        g1, g2 = torch.sigmoid(self.gate(torch.cat([x1, x2], -1))).chunk(2, -1)
        return self.norm(g1 * x1 + g2 * x2)


class DFINEDecoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ffn: int, dropout: float, points: list[int]) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.cross_attn = MSDeformableAttentionV2(dim, heads, points)
        self.dropout2 = nn.Dropout(dropout)
        self.gateway = Gate(dim)
        self.linear1 = nn.Linear(dim, ffn)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(ffn, dim)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(dim)
        init.xavier_uniform_(self.linear1.weight)
        init.xavier_uniform_(self.linear2.weight)

    def forward(self, tgt: torch.Tensor, ref_boxes: torch.Tensor, value: torch.Tensor,
                shapes: list[tuple[int, int]], attn_mask: torch.Tensor | None, pos: torch.Tensor) -> torch.Tensor:
        q = k = tgt + pos
        attn, _ = self.self_attn(q, k, value=tgt, attn_mask=attn_mask, need_weights=False)
        tgt = self.norm1(tgt + self.dropout1(attn))
        tgt = self.gateway(tgt, self.dropout2(self.cross_attn(tgt + pos, ref_boxes, value, shapes)))
        tgt = tgt + self.dropout4(self.linear2(self.dropout3(F.relu(self.linear1(tgt)))))
        return self.norm3(tgt.clamp(min=-65504, max=65504))


class LQE(nn.Module):
    """Location-quality estimator: adds a score from the top-k statistics of the edge distributions."""

    def __init__(self, k: int, hidden: int, num_layers: int, reg_max: int) -> None:
        super().__init__()
        self.k, self.reg_max = k, reg_max
        self.reg_conf = MLP(4 * (k + 1), hidden, 1, num_layers)
        init.constant_(self.reg_conf.layers[-1].bias, 0)
        init.constant_(self.reg_conf.layers[-1].weight, 0)

    def forward(self, scores: torch.Tensor, corners: torch.Tensor) -> torch.Tensor:
        b, q, _ = corners.shape
        prob = F.softmax(corners.reshape(b, q, 4, self.reg_max + 1), dim=-1)
        top, _ = prob.topk(self.k, dim=-1)
        stat = torch.cat([top, top.mean(dim=-1, keepdim=True)], dim=-1)
        return scores + self.reg_conf(stat.reshape(b, q, -1))


class DFINEDecoderArgs(Args):
    num_classes: int = Field(80, ge=1)
    hidden: int = Field(256, ge=8, description="Transformer width")
    num_queries: int = Field(300, ge=1)
    num_layers: int = Field(6, ge=1, description="Decoder layers")
    num_levels: int | None = Field(None, ge=1, description="Feature levels (default: number of inputs)")
    num_points: int | list[int] = Field([3, 6, 3], description="Sampling points per level (one value or one per level)")
    nhead: int = Field(8, ge=1)
    ffn: int = Field(1024, ge=1)
    dropout: float = Field(0.0, ge=0, lt=1)
    num_denoising: int = Field(100, ge=0)
    label_noise_ratio: float = Field(0.5, ge=0, le=1)
    box_noise_scale: float = Field(1.0, ge=0)
    eval_idx: int = Field(-1, description="Decoder layer used at inference (negative counts from the end)")
    eps: float = Field(1e-2, gt=0, lt=0.5, description="Anchors closer than this to the border are invalid")
    reg_max: int = Field(32, ge=4, description="Bins per box edge (even)")
    reg_scale: float = Field(4.0, gt=0, description="Curvature of the bin weighting function")
    aux_loss: bool = True


@MODULES.register("DFINEDecoder", category="head")
class DFINEDecoder(nn.Module):
    """D-FINE decoder: query selection as RT-DETR, then box edges refined layer by layer as
    discrete distributions (FDR) relative to the first layer's boxes.

    Output (dict): ``pred_logits`` [B, Q, C], ``pred_boxes`` [B, Q, 4] cxcywh
    normalised, ``image_size``; in training also corner distributions, reference
    boxes, auxiliary / pre / encoder / denoising outputs for the criterion.
    """

    Args = DFINEDecoderArgs
    ports_in = "*"
    ports_out = 1
    uses_targets = True

    _flatten = RTDETRDecoder._flatten
    _anchors = RTDETRDecoder._anchors
    _normalise_targets = staticmethod(RTDETRDecoder._normalise_targets)

    @staticmethod
    def _points(args: DFINEDecoderArgs, levels: int) -> list[int]:
        pts = args.num_points if isinstance(args.num_points, list) else [args.num_points] * levels
        if len(pts) != levels:
            raise ValueError(f"num_points has {len(pts)} entries for {levels} levels")
        return pts

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: DFINEDecoderArgs) -> list[Shape]:
        RTDETRDecoder.infer_shape(in_shapes, args)  # same stride / width / eval_idx checks
        DFINEDecoder._points(args, args.num_levels or len(in_shapes))
        if args.reg_max % 2:
            raise ValueError("reg_max must be even")
        return [Shape(args.num_classes, in_shapes[0].stride, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: DFINEDecoderArgs):
        super().__init__()
        h = args.hidden
        self.hidden, self.nhead = h, args.nhead
        self.num_classes = args.num_classes
        self.num_queries = args.num_queries
        self.num_levels = args.num_levels or len(in_shapes)
        self.eps = args.eps
        self.num_denoising = args.num_denoising
        self.label_noise_ratio = args.label_noise_ratio
        self.box_noise_scale = args.box_noise_scale
        self.aux_loss = args.aux_loss
        self.eval_idx = args.eval_idx % args.num_layers
        self.reg_max = args.reg_max

        self.input_proj = nn.ModuleList()
        for s in in_shapes:
            self.input_proj.append(nn.Identity() if s.channels == h else nn.Sequential(OrderedDict([
                ("conv", nn.Conv2d(s.channels, h, 1, bias=False)), ("norm", nn.BatchNorm2d(h))])))
        c = in_shapes[-1].channels
        for _ in range(self.num_levels - len(in_shapes)):
            self.input_proj.append(nn.Identity() if c == h else nn.Sequential(OrderedDict([
                ("conv", nn.Conv2d(c, h, 3, 2, padding=1, bias=False)), ("norm", nn.BatchNorm2d(h))])))
            c = h

        self.register_buffer("up", torch.tensor([0.5]))
        self.register_buffer("reg_scale", torch.tensor([args.reg_scale]))
        layer = DFINEDecoderLayer(h, args.nhead, args.ffn, args.dropout, self._points(args, self.num_levels))
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(args.num_layers)])
        self.lqe_layers = nn.ModuleList([LQE(4, 64, 2, args.reg_max) for _ in range(args.num_layers)])
        if args.num_denoising > 0:
            self.denoising_class_embed = nn.Embedding(args.num_classes + 1, h, padding_idx=args.num_classes)
            init.normal_(self.denoising_class_embed.weight[:-1])
        self.query_pos_head = MLP(4, 2 * h, h, num_layers=2)
        self.enc_output = nn.Sequential(OrderedDict([("proj", nn.Linear(h, h)), ("norm", nn.LayerNorm(h))]))
        self.enc_score_head = nn.Linear(h, args.num_classes)
        self.enc_bbox_head = MLP(h, h, 4, num_layers=3)
        self.dec_score_head = nn.ModuleList([nn.Linear(h, args.num_classes) for _ in range(args.num_layers)])
        self.pre_bbox_head = MLP(h, h, 4, num_layers=3)
        self.dec_bbox_head = nn.ModuleList([MLP(h, h, 4 * (args.reg_max + 1), num_layers=3)
                                            for _ in range(args.num_layers)])
        self._anchor_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        bias = bias_init_with_prob(0.01)
        init.constant_(self.enc_score_head.bias, bias)
        for m in (self.enc_bbox_head, self.pre_bbox_head):
            init.constant_(m.layers[-1].weight, 0)
            init.constant_(m.layers[-1].bias, 0)
        for cls_, reg in zip(self.dec_score_head, self.dec_bbox_head):
            init.constant_(cls_.bias, bias)
            init.constant_(reg.layers[-1].weight, 0)
            init.constant_(reg.layers[-1].bias, 0)
        init.xavier_uniform_(self.enc_output[0].weight)
        init.xavier_uniform_(self.query_pos_head.layers[0].weight)
        init.xavier_uniform_(self.query_pos_head.layers[1].weight)
        for m in self.input_proj:
            if isinstance(m, nn.Sequential):
                init.xavier_uniform_(m[0].weight)

    def forward(self, *feats: torch.Tensor, targets: list[dict[str, torch.Tensor]] | None = None,
                image_size: tuple[int, int] | None = None) -> dict[str, Any]:
        if image_size is None:
            raise ValueError("DFINEDecoder needs image_size (GraphModel passes the input size)")
        memory, shapes = self._flatten(list(feats))
        num_queries = min(self.num_queries, memory.shape[1])

        dn = None
        norm_targets = None
        if self.training and targets is not None:
            norm_targets = self._normalise_targets(targets, image_size)
            if self.num_denoising > 0:
                dn = contrastive_denoising_group(norm_targets, self.num_classes, self.denoising_class_embed,
                                                 self.num_denoising, self.label_noise_ratio, self.box_noise_scale,
                                                 num_queries)

        # query selection
        anchors, valid = self._anchors(shapes, memory.device)
        memory = valid.to(memory.dtype) * memory
        out_memory = self.enc_output(memory)
        enc_logits = self.enc_score_head(out_memory)
        _, idx = torch.topk(enc_logits.max(-1).values, num_queries, dim=1)
        topk_memory = out_memory.gather(1, idx.unsqueeze(-1).repeat(1, 1, out_memory.shape[-1]))
        topk_anchors = anchors.expand(memory.shape[0], -1, -1).gather(1, idx.unsqueeze(-1).repeat(1, 1, 4))
        ref_unact = self.enc_bbox_head(topk_memory) + topk_anchors
        enc_topk_boxes = ref_unact.sigmoid()
        enc_topk_logits = enc_logits.gather(1, idx.unsqueeze(-1).repeat(1, 1, enc_logits.shape[-1]))
        target = topk_memory.detach()
        ref_unact = ref_unact.detach()
        attn_mask = None
        if dn is not None:
            dn_embed, dn_box, attn_mask, dn_meta = dn
            target = torch.cat([dn_embed.to(target.dtype), target], 1)
            ref_unact = torch.cat([dn_box.to(ref_unact.dtype), ref_unact], 1)

        # decoder with fine-grained distribution refinement
        value = memory.reshape(memory.shape[0], memory.shape[1], self.nhead, -1)
        project = weighting_function(self.reg_max, self.up, self.reg_scale)
        ref = ref_unact.sigmoid()
        output = target
        output_detach: torch.Tensor | float = 0.0
        corners_prev: torch.Tensor | float = 0.0
        out_boxes, out_logits, out_corners, out_refs = [], [], [], []
        for i, layer in enumerate(self.layers):
            pos = self.query_pos_head(ref).clamp(min=-10, max=10)
            output = layer(output, ref.unsqueeze(2), value, shapes, attn_mask, pos)
            if i == 0:
                pre_boxes = (self.pre_bbox_head(output) + inverse_sigmoid(ref)).sigmoid()
                pre_logits = self.dec_score_head[0](output) if self.training else None
                ref_initial = pre_boxes.detach()
            corners = self.dec_bbox_head[i](output + output_detach) + corners_prev
            inter = distance2bbox(ref_initial, integral(corners, project, self.reg_max), self.reg_scale)
            if self.training or i == self.eval_idx:
                out_logits.append(self.lqe_layers[i](self.dec_score_head[i](output), corners))
                out_boxes.append(inter)
                out_corners.append(corners)
                out_refs.append(ref_initial)
                if not self.training:
                    break
            corners_prev = corners
            ref = inter.detach()
            output_detach = output.detach()

        boxes, logits = torch.stack(out_boxes), torch.stack(out_logits)
        if not self.training:
            return {"pred_logits": logits[-1], "pred_boxes": boxes[-1], "image_size": tuple(image_size)}

        corners_all, refs = torch.stack(out_corners), torch.stack(out_refs)
        if dn is not None:
            split = dn_meta["dn_num_split"]
            dn_pre_logits, pre_logits = torch.split(pre_logits, split, dim=1)
            dn_pre_boxes, pre_boxes = torch.split(pre_boxes, split, dim=1)
            dn_boxes, boxes = torch.split(boxes, split, dim=2)
            dn_logits, logits = torch.split(logits, split, dim=2)
            dn_corners, corners_all = torch.split(corners_all, split, dim=2)
            dn_refs, refs = torch.split(refs, split, dim=2)

        def layers_out(lg, bx, cn, rf):
            return [{"pred_logits": a, "pred_boxes": b, "pred_corners": c, "ref_points": d,
                     "teacher_corners": cn[-1], "teacher_logits": lg[-1]} for a, b, c, d in zip(lg, bx, cn, rf)]

        out: dict[str, Any] = {
            "pred_logits": logits[-1], "pred_boxes": boxes[-1], "pred_corners": corners_all[-1],
            "ref_points": refs[-1], "up": self.up, "reg_scale": self.reg_scale, "reg_max": self.reg_max,
            "image_size": tuple(image_size),
        }
        if self.aux_loss:
            out["aux_outputs"] = layers_out(logits, boxes, corners_all, refs)[:-1]
            out["enc_aux_outputs"] = [{"pred_logits": enc_topk_logits, "pred_boxes": enc_topk_boxes}]
            out["pre_outputs"] = {"pred_logits": pre_logits, "pred_boxes": pre_boxes}
            if dn is not None:
                out["dn_outputs"] = layers_out(dn_logits, dn_boxes, dn_corners, dn_refs)
                out["dn_pre_outputs"] = {"pred_logits": dn_pre_logits, "pred_boxes": dn_pre_boxes}
                out["dn_meta"] = dn_meta
        if norm_targets is not None:
            out["targets"] = norm_targets
        return out

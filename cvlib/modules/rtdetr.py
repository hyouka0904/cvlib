"""RT-DETR components: CSPRepLayer, AIFI (intra-scale transformer encoder) and
the deformable-attention decoder head with contrastive denoising.

Portions of this file are derived from RT-DETR
(https://github.com/lyuwenyu/RT-DETR), Copyright (c) 2023 lyuwenyu,
licensed under the Apache License 2.0, which in turn adapts code from DETR and
Deformable-DETR (Apache License 2.0). Modified for cvlib's graph components:
the hybrid encoder is expressed as graph nodes and deformable attention is
implemented with ``grid_sample`` only (no custom CUDA ops).
"""

from __future__ import annotations

import copy
import math
from collections import OrderedDict
from typing import Any

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn
from torch.nn import init

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args, depth_field, width_field
from cvlib.graph.shapes import Shape
from cvlib.modules.resnet import ConvNormLayer, NormAct, make_act
from cvlib.ops.boxes import cxcywh_to_xyxy, xyxy_to_cxcywh


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.clip(min=0.0, max=1.0)
    return torch.log(x.clip(min=eps) / (1 - x).clip(min=eps))


def bias_init_with_prob(prior_prob: float = 0.01) -> float:
    return float(-math.log((1 - prior_prob) / prior_prob))


# --------------------------------------------------------------------------- CSPRepLayer


class RepVggBlock(nn.Module):
    """3x3 and 1x1 conv branches summed, then activation (re-parameterisable)."""

    def __init__(self, c_in: int, c_out: int, act: str = "relu") -> None:
        super().__init__()
        self.conv1 = ConvNormLayer(c_in, c_out, 3, 1, padding=1)
        self.conv2 = ConvNormLayer(c_in, c_out, 1, 1, padding=0)
        self.act = make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv1(x) + self.conv2(x))


class CSPRepLayerArgs(Args):
    out_ch: int = width_field(description="Output channels")
    n: int = depth_field(3, description="Number of RepVGG blocks")
    expansion: float = Field(1.0, gt=0)
    act: NormAct = "silu"


@MODULES.register("CSPRepLayer", category="neck")
class CSPRepLayer(nn.Module):
    """Cross Stage Partial layer whose bottleneck is a stack of RepVGG blocks."""

    Args = CSPRepLayerArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: CSPRepLayerArgs) -> list[Shape]:
        return [in_shapes[0].with_channels(args.out_ch)]

    def __init__(self, in_shapes: list[Shape], args: CSPRepLayerArgs):
        super().__init__()
        c_in = in_shapes[0].channels
        hidden = int(args.out_ch * args.expansion)
        self.conv1 = ConvNormLayer(c_in, hidden, 1, 1, act=args.act)
        self.conv2 = ConvNormLayer(c_in, hidden, 1, 1, act=args.act)
        self.bottlenecks = nn.Sequential(*[RepVggBlock(hidden, hidden, act=args.act) for _ in range(args.n)])
        self.conv3 = (ConvNormLayer(hidden, args.out_ch, 1, 1, act=args.act)
                      if hidden != args.out_ch else nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv3(self.bottlenecks(self.conv1(x)) + self.conv2(x))


# --------------------------------------------------------------------------- AIFI


def sincos_pos_embed_2d(w: int, h: int, dim: int, temperature: float = 10000.0) -> torch.Tensor:
    """2D sine-cosine position embedding, ``[1, h*w, dim]`` in row-major order."""
    if dim % 4:
        raise ValueError("embedding dimension must be divisible by 4")
    grid_h, grid_w = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32),
                                    indexing="ij")
    pos_dim = dim // 4
    omega = 1.0 / (temperature ** (torch.arange(pos_dim, dtype=torch.float32) / pos_dim))
    out_w = grid_w.flatten()[:, None] @ omega[None]
    out_h = grid_h.flatten()[:, None] @ omega[None]
    return torch.cat([out_h.sin(), out_h.cos(), out_w.sin(), out_w.cos()], dim=1)[None]


class TransformerEncoderLayer(nn.Module):
    """Post-norm transformer encoder layer; position embedding added to queries and keys."""

    def __init__(self, dim: int, nhead: int, ffn: int, dropout: float, act: str) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, nhead, dropout, batch_first=True)
        self.linear1 = nn.Linear(dim, ffn)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(ffn, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = make_act(act)

    def forward(self, src: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        q = k = src + pos
        attn, _ = self.self_attn(q, k, value=src, need_weights=False)
        src = self.norm1(src + self.dropout1(attn))
        ffn = self.linear2(self.dropout(self.activation(self.linear1(src))))
        return self.norm2(src + self.dropout2(ffn))


class AIFIArgs(Args):
    num_layers: int = Field(1, ge=1)
    nhead: int = Field(8, ge=1)
    ffn: int = Field(1024, ge=1, description="Feed-forward hidden size")
    dropout: float = Field(0.0, ge=0, lt=1)
    act: NormAct = "gelu"
    pe_temperature: float = Field(10000.0, gt=0)


@MODULES.register("AIFI", category="neck")
class AIFI(nn.Module):
    """Attention-based intra-scale feature interaction: self-attention over one feature map."""

    Args = AIFIArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: AIFIArgs) -> list[Shape]:
        c = in_shapes[0].channels
        if c % args.nhead:
            raise ValueError(f"channels ({c}) must be divisible by nhead ({args.nhead})")
        if c % 4:
            raise ValueError(f"channels ({c}) must be divisible by 4 for the 2D position embedding")
        return [in_shapes[0]]

    def __init__(self, in_shapes: list[Shape], args: AIFIArgs):
        super().__init__()
        self.dim = in_shapes[0].channels
        self.temperature = args.pe_temperature
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(self.dim, args.nhead, args.ffn, args.dropout, args.act)
            for _ in range(args.num_layers)
        ])
        self._pos_cache: dict[tuple[int, int, str], torch.Tensor] = {}

    def _pos(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        if torch.compiler.is_exporting():  # export must not mutate module attributes
            return sincos_pos_embed_2d(w, h, self.dim, self.temperature).to(device)
        key = (h, w, str(device))
        if key not in self._pos_cache:
            self._pos_cache[key] = sincos_pos_embed_2d(w, h, self.dim, self.temperature).to(device)
        return self._pos_cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        src = x.flatten(2).permute(0, 2, 1)
        pos = self._pos(h, w, x.device).to(src.dtype)
        for layer in self.layers:
            src = layer(src, pos)
        return src.permute(0, 2, 1).reshape(b, c, h, w).contiguous()


# --------------------------------------------------------------------------- decoder


class MLP(nn.Module):
    def __init__(self, c_in: int, hidden: int, c_out: int, num_layers: int) -> None:
        super().__init__()
        dims = [hidden] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip([c_in] + dims, dims + [c_out]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x


def deformable_attention(value: torch.Tensor, shapes: list[tuple[int, int]], locations: torch.Tensor,
                         weights: torch.Tensor) -> torch.Tensor:
    """Multi-scale deformable attention with bilinear ``grid_sample``.

    value [B, S, heads, c]; locations [B, Q, heads, levels, points, 2] in [0, 1];
    weights [B, Q, heads, levels, points]. Returns [B, Q, heads * c].
    """
    b, _, heads, c = value.shape
    _, q, _, levels, points, _ = locations.shape
    values = value.split([h * w for h, w in shapes], dim=1)
    grids = 2 * locations - 1
    sampled = []
    for lvl, (h, w) in enumerate(shapes):
        v = values[lvl].flatten(2).permute(0, 2, 1).reshape(b * heads, c, h, w)
        g = grids[:, :, :, lvl].permute(0, 2, 1, 3, 4).flatten(0, 1)
        sampled.append(F.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False))
    weights = weights.permute(0, 2, 1, 3, 4).reshape(b * heads, 1, q, levels * points)
    out = (torch.stack(sampled, dim=-2).flatten(-2) * weights).sum(-1).reshape(b, heads * c, q)
    return out.permute(0, 2, 1)


class MSDeformableAttention(nn.Module):
    def __init__(self, dim: int, heads: int, levels: int, points: int) -> None:
        super().__init__()
        self.heads, self.levels, self.points = heads, levels, points
        self.head_dim = dim // heads
        total = heads * levels * points
        self.sampling_offsets = nn.Linear(dim, total * 2)
        self.attention_weights = nn.Linear(dim, total)
        self.value_proj = nn.Linear(dim, dim)
        self.output_proj = nn.Linear(dim, dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        init.constant_(self.sampling_offsets.weight, 0)
        thetas = torch.arange(self.heads, dtype=torch.float32) * (2.0 * math.pi / self.heads)
        grid = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid = grid / grid.abs().max(-1, keepdim=True).values
        grid = grid.reshape(self.heads, 1, 1, 2).tile([1, self.levels, self.points, 1])
        grid *= torch.arange(1, self.points + 1, dtype=torch.float32).reshape(1, 1, -1, 1)
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(grid.flatten())
        init.constant_(self.attention_weights.weight, 0)
        init.constant_(self.attention_weights.bias, 0)
        init.xavier_uniform_(self.value_proj.weight)
        init.constant_(self.value_proj.bias, 0)
        init.xavier_uniform_(self.output_proj.weight)
        init.constant_(self.output_proj.bias, 0)

    def forward(self, query: torch.Tensor, ref_boxes: torch.Tensor, value: torch.Tensor,
                shapes: list[tuple[int, int]]) -> torch.Tensor:
        """``ref_boxes``: [B, Q, 1, 4] cxcywh in [0, 1], shared across levels."""
        b, q = query.shape[:2]
        value = self.value_proj(value).reshape(b, value.shape[1], self.heads, self.head_dim)
        offsets = self.sampling_offsets(query).reshape(b, q, self.heads, self.levels, self.points, 2)
        weights = self.attention_weights(query).reshape(b, q, self.heads, self.levels * self.points)
        weights = weights.softmax(-1).reshape(b, q, self.heads, self.levels, self.points)
        locations = (ref_boxes[:, :, None, :, None, :2]
                     + offsets / self.points * ref_boxes[:, :, None, :, None, 2:] * 0.5)
        return self.output_proj(deformable_attention(value, shapes, locations, weights))


class TransformerDecoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ffn: int, dropout: float, levels: int, points: int) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.cross_attn = MSDeformableAttention(dim, heads, levels, points)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, ffn)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(ffn, dim)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(dim)

    def forward(self, tgt: torch.Tensor, ref_boxes: torch.Tensor, memory: torch.Tensor,
                shapes: list[tuple[int, int]], attn_mask: torch.Tensor | None, pos: torch.Tensor) -> torch.Tensor:
        q = k = tgt + pos
        attn, _ = self.self_attn(q, k, value=tgt, attn_mask=attn_mask, need_weights=False)
        tgt = self.norm1(tgt + self.dropout1(attn))
        tgt = self.norm2(tgt + self.dropout2(self.cross_attn(tgt + pos, ref_boxes, memory, shapes)))
        ffn = self.linear2(self.dropout3(F.relu(self.linear1(tgt))))
        tgt = tgt + self.dropout4(ffn)
        return self.norm3(tgt.clamp(min=-65504, max=65504))


def contrastive_denoising_group(
    targets: list[dict[str, torch.Tensor]], num_classes: int, class_embed: nn.Embedding, num_denoising: int,
    label_noise_ratio: float, box_noise_scale: float, num_queries: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]] | None:
    """Build noised positive / negative query groups from ground truth.

    ``targets`` boxes are cxcywh normalised to [0, 1]. Returns
    ``(query_embed, query_box_logits, attn_mask, meta)`` or ``None``.
    """
    if num_denoising <= 0:
        return None
    num_gts = [len(t["labels"]) for t in targets]
    max_gt = max(num_gts) if num_gts else 0
    if max_gt == 0:
        return None
    device = targets[0]["labels"].device
    groups = max(num_denoising // max_gt, 1)
    bs = len(num_gts)
    q_class = torch.full([bs, max_gt], num_classes, dtype=torch.int32, device=device)
    q_box = torch.zeros([bs, max_gt, 4], device=device)
    pad_mask = torch.zeros([bs, max_gt], dtype=torch.bool, device=device)
    for i, n in enumerate(num_gts):
        if n:
            q_class[i, :n] = targets[i]["labels"]
            q_box[i, :n] = targets[i]["boxes"]
            pad_mask[i, :n] = True
    q_class = q_class.tile([1, 2 * groups])
    q_box = q_box.tile([1, 2 * groups, 1])
    pad_mask = pad_mask.tile([1, 2 * groups])
    neg_mask = torch.zeros([bs, max_gt * 2, 1], device=device)
    neg_mask[:, max_gt:] = 1
    neg_mask = neg_mask.tile([1, groups, 1])
    pos_mask = (1 - neg_mask).squeeze(-1) * pad_mask
    pos_idx = torch.nonzero(pos_mask)[:, 1]
    pos_idx = torch.split(pos_idx, [n * groups for n in num_gts])
    total = int(max_gt * 2 * groups)

    if label_noise_ratio > 0:
        mask = torch.rand_like(q_class, dtype=torch.float) < (label_noise_ratio * 0.5)
        new_label = torch.randint_like(mask, 0, num_classes, dtype=q_class.dtype)
        q_class = torch.where(mask & pad_mask, new_label, q_class)
    if box_noise_scale > 0:
        known = cxcywh_to_xyxy(q_box)
        diff = torch.tile(q_box[..., 2:] * 0.5, [1, 1, 2]) * box_noise_scale
        sign = torch.randint_like(q_box, 0, 2) * 2.0 - 1.0
        part = torch.rand_like(q_box)
        part = (part + 1.0) * neg_mask + part * (1 - neg_mask)
        known = (known + part * sign * diff).clip(min=0.0, max=1.0)
        q_box = xyxy_to_cxcywh(known)
    q_box = inverse_sigmoid(q_box)
    q_embed = class_embed(q_class)

    size = total + num_queries
    attn_mask = torch.zeros([size, size], dtype=torch.bool, device=device)
    attn_mask[total:, :total] = True  # matching queries cannot see denoising queries
    g = max_gt * 2
    for i in range(groups):  # denoising groups cannot see each other
        attn_mask[g * i: g * (i + 1), g * (i + 1): total] = True
        attn_mask[g * i: g * (i + 1), : g * i] = True
    meta = {"dn_positive_idx": pos_idx, "dn_num_group": groups, "dn_num_split": [total, num_queries]}
    return q_embed, q_box, attn_mask, meta


class RTDETRDecoderArgs(Args):
    num_classes: int = Field(80, ge=1)
    hidden: int = Field(256, ge=8, description="Transformer width")
    num_queries: int = Field(300, ge=1)
    num_layers: int = Field(6, ge=1, description="Decoder layers")
    num_levels: int | None = Field(None, ge=1, description="Feature levels (default: number of inputs)")
    num_points: int = Field(4, ge=1, description="Sampling points per head and level")
    nhead: int = Field(8, ge=1)
    ffn: int = Field(1024, ge=1)
    dropout: float = Field(0.0, ge=0, lt=1)
    num_denoising: int = Field(100, ge=0)
    label_noise_ratio: float = Field(0.5, ge=0, le=1)
    box_noise_scale: float = Field(1.0, ge=0)
    eval_idx: int = Field(-1, description="Decoder layer used at inference (negative counts from the end)")
    eps: float = Field(1e-2, gt=0, lt=0.5, description="Anchors closer than this to the border are invalid")
    aux_loss: bool = True


@MODULES.register("RTDETRDecoder", category="head")
class RTDETRDecoder(nn.Module):
    """Query selection + deformable-attention decoder (RT-DETR).

    Output (dict): ``pred_logits`` [B, Q, C], ``pred_boxes`` [B, Q, 4] cxcywh
    normalised to the input image, ``image_size`` (H, W); in training also
    ``aux_outputs``, ``dn_aux_outputs`` and ``dn_meta``.
    """

    Args = RTDETRDecoderArgs
    ports_in = "*"
    ports_out = 1
    uses_targets = True  # denoising queries are built from ground truth in training

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: RTDETRDecoderArgs) -> list[Shape]:
        strides = [s.stride for s in in_shapes]
        if strides != sorted(strides) or len(set(strides)) != len(strides):
            raise ValueError("decoder inputs must be ordered from smallest to largest stride, without repeats")
        if args.hidden % args.nhead:
            raise ValueError(f"hidden ({args.hidden}) must be divisible by nhead ({args.nhead})")
        levels = args.num_levels or len(in_shapes)
        if levels < len(in_shapes):
            raise ValueError(f"num_levels ({levels}) is smaller than the number of inputs ({len(in_shapes)})")
        if not -args.num_layers <= args.eval_idx < args.num_layers:
            raise ValueError(f"eval_idx {args.eval_idx} out of range for {args.num_layers} layers")
        return [Shape(args.num_classes, in_shapes[0].stride, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: RTDETRDecoderArgs):
        super().__init__()
        h = args.hidden
        self.num_classes = args.num_classes
        self.num_queries = args.num_queries
        self.num_levels = args.num_levels or len(in_shapes)
        self.eps = args.eps
        self.num_denoising = args.num_denoising
        self.label_noise_ratio = args.label_noise_ratio
        self.box_noise_scale = args.box_noise_scale
        self.aux_loss = args.aux_loss
        self.eval_idx = args.eval_idx % args.num_layers

        self.input_proj = nn.ModuleList()
        for s in in_shapes:
            self.input_proj.append(nn.Sequential(OrderedDict([
                ("conv", nn.Conv2d(s.channels, h, 1, bias=False)), ("norm", nn.BatchNorm2d(h))])))
        c = in_shapes[-1].channels
        for _ in range(self.num_levels - len(in_shapes)):
            self.input_proj.append(nn.Sequential(OrderedDict([
                ("conv", nn.Conv2d(c, h, 3, 2, padding=1, bias=False)), ("norm", nn.BatchNorm2d(h))])))
            c = h

        layer = TransformerDecoderLayer(h, args.nhead, args.ffn, args.dropout, self.num_levels, args.num_points)
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(args.num_layers)])
        if args.num_denoising > 0:
            self.denoising_class_embed = nn.Embedding(args.num_classes + 1, h, padding_idx=args.num_classes)
        self.query_pos_head = MLP(4, 2 * h, h, num_layers=2)
        self.enc_output = nn.Sequential(nn.Linear(h, h), nn.LayerNorm(h))
        self.enc_score_head = nn.Linear(h, args.num_classes)
        self.enc_bbox_head = MLP(h, h, 4, num_layers=3)
        self.dec_score_head = nn.ModuleList([nn.Linear(h, args.num_classes) for _ in range(args.num_layers)])
        self.dec_bbox_head = nn.ModuleList([MLP(h, h, 4, num_layers=3) for _ in range(args.num_layers)])
        self._anchor_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        bias = bias_init_with_prob(0.01)
        init.constant_(self.enc_score_head.bias, bias)
        init.constant_(self.enc_bbox_head.layers[-1].weight, 0)
        init.constant_(self.enc_bbox_head.layers[-1].bias, 0)
        for cls_, reg in zip(self.dec_score_head, self.dec_bbox_head):
            init.constant_(cls_.bias, bias)
            init.constant_(reg.layers[-1].weight, 0)
            init.constant_(reg.layers[-1].bias, 0)
        init.xavier_uniform_(self.enc_output[0].weight)
        init.xavier_uniform_(self.query_pos_head.layers[0].weight)
        init.xavier_uniform_(self.query_pos_head.layers[1].weight)

    # ----------------------------------------------------------------- helpers
    def _flatten(self, feats: list[torch.Tensor]) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        proj = [self.input_proj[i](f) for i, f in enumerate(feats)]
        for i in range(len(feats), self.num_levels):
            proj.append(self.input_proj[i](feats[-1] if i == len(feats) else proj[-1]))
        shapes = [(int(p.shape[2]), int(p.shape[3])) for p in proj]
        return torch.cat([p.flatten(2).permute(0, 2, 1) for p in proj], 1), shapes

    def _anchors(self, shapes: list[tuple[int, int]], device: torch.device,
                 grid_size: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
        key = (tuple(shapes), str(device))
        if key in self._anchor_cache:
            return self._anchor_cache[key]
        anchors = []
        for lvl, (h, w) in enumerate(shapes):
            gy, gx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32),
                                    indexing="ij")
            xy = (torch.stack([gx, gy], -1)[None] + 0.5) / torch.tensor([w, h], dtype=torch.float32)
            wh = torch.ones_like(xy) * grid_size * (2.0 ** lvl)
            anchors.append(torch.cat([xy, wh], -1).reshape(-1, h * w, 4))
        a = torch.cat(anchors, 1)
        valid = ((a > self.eps) & (a < 1 - self.eps)).all(-1, keepdim=True)
        a = torch.where(valid, torch.log(a / (1 - a)), torch.inf)
        self._anchor_cache[key] = (a.to(device), valid.to(device))
        return self._anchor_cache[key]

    @staticmethod
    def _normalise_targets(targets: list[dict[str, torch.Tensor]], size: tuple[int, int]) -> list[dict[str, Any]]:
        h, w = size
        scale = torch.tensor([w, h, w, h], dtype=torch.float32)
        return [{"labels": t["labels"].long(),
                 "boxes": xyxy_to_cxcywh(t["boxes"].float()) / scale.to(t["boxes"].device)} for t in targets]

    # ----------------------------------------------------------------- forward
    def forward(self, *feats: torch.Tensor, targets: list[dict[str, torch.Tensor]] | None = None,
                image_size: tuple[int, int] | None = None) -> dict[str, Any]:
        if image_size is None:
            raise ValueError("RTDETRDecoder needs image_size (GraphModel passes the input size)")
        memory, shapes = self._flatten(list(feats))
        num_queries = min(self.num_queries, memory.shape[1])  # tiny inputs can have fewer tokens than queries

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
        enc_coord_unact = self.enc_bbox_head(out_memory) + anchors
        _, idx = torch.topk(enc_logits.max(-1).values, num_queries, dim=1)
        ref_unact = enc_coord_unact.gather(1, idx.unsqueeze(-1).repeat(1, 1, 4))
        enc_topk_boxes = ref_unact.sigmoid()
        enc_topk_logits = enc_logits.gather(1, idx.unsqueeze(-1).repeat(1, 1, enc_logits.shape[-1]))
        target = out_memory.gather(1, idx.unsqueeze(-1).repeat(1, 1, out_memory.shape[-1])).detach()
        attn_mask = None
        if dn is not None:
            dn_embed, dn_box, attn_mask, dn_meta = dn
            target = torch.cat([dn_embed.to(target.dtype), target], 1)
            ref_unact = torch.cat([dn_box.to(ref_unact.dtype), ref_unact], 1)
        ref_unact = ref_unact.detach()

        # decoder
        out_boxes, out_logits = [], []
        ref = ref_unact.sigmoid()
        ref_grad = None  # undetached reference of the previous layer
        for i, layer in enumerate(self.layers):
            pos = self.query_pos_head(ref)
            target = layer(target, ref.unsqueeze(2), memory, shapes, attn_mask, pos)
            delta = self.dec_bbox_head[i](target)
            inter = (delta + inverse_sigmoid(ref)).sigmoid()
            if self.training:
                out_logits.append(self.dec_score_head[i](target))
                out_boxes.append(inter if i == 0 else (delta + inverse_sigmoid(ref_grad)).sigmoid())
            elif i == self.eval_idx:
                out_logits.append(self.dec_score_head[i](target))
                out_boxes.append(inter)
                break
            ref_grad = inter
            ref = inter.detach() if self.training else inter

        boxes, logits = torch.stack(out_boxes), torch.stack(out_logits)
        if dn is not None:
            dn_boxes, boxes = torch.split(boxes, dn_meta["dn_num_split"], dim=2)
            dn_logits, logits = torch.split(logits, dn_meta["dn_num_split"], dim=2)
        out: dict[str, Any] = {"pred_logits": logits[-1], "pred_boxes": boxes[-1], "image_size": tuple(image_size)}
        if self.training and self.aux_loss:
            out["aux_outputs"] = [{"pred_logits": a, "pred_boxes": b} for a, b in zip(logits[:-1], boxes[:-1])]
            out["aux_outputs"].append({"pred_logits": enc_topk_logits, "pred_boxes": enc_topk_boxes})
            if dn is not None:
                out["dn_aux_outputs"] = [{"pred_logits": a, "pred_boxes": b} for a, b in zip(dn_logits, dn_boxes)]
                out["dn_meta"] = dn_meta
        if norm_targets is not None:
            out["targets"] = norm_targets
        return out

"""FCOS components in the torchvision layout: plain FPN convolutions and the shared GroupNorm head.

The FPN wiring, the P6/P7 extra levels, the head towers and their
initialisation follow torchvision's ``fcos_resnet50_fpn``
(https://github.com/pytorch/vision, BSD 3-Clause License), reimplemented as
cvlib graph components so the torchvision COCO weights can be converted.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args, width_field
from cvlib.graph.shapes import Shape


class ConvBiasArgs(Args):
    out_ch: int = width_field(256, description="Output channels")
    k: int = Field(1, ge=1, description="Kernel size")
    s: int = Field(1, ge=1, description="Stride")
    pre_act: Literal["none", "relu"] = Field("none", description="Activation applied to the input (P7 uses relu)")


@MODULES.register("ConvBias", category="layer")
class ConvBias(nn.Module):
    """Plain convolution with bias and no normalisation (FPN lateral / output / extra-level conv).

    Weights use Kaiming-uniform (a=1) and zero bias, as torchvision's FPN does. Key ``conv``.
    """

    Args = ConvBiasArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: ConvBiasArgs) -> list[Shape]:
        return [Shape(args.out_ch, in_shapes[0].stride * args.s)]

    def __init__(self, in_shapes: list[Shape], args: ConvBiasArgs):
        super().__init__()
        self.conv = nn.Conv2d(in_shapes[0].channels, args.out_ch, args.k, args.s, (args.k - 1) // 2)
        nn.init.kaiming_uniform_(self.conv.weight, a=1)
        nn.init.zeros_(self.conv.bias)
        self.pre_act = args.pre_act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_act == "relu":
            x = F.relu(x)
        return self.conv(x)


class UpsampleAddArgs(Args):
    mode: Literal["nearest"] = "nearest"


@MODULES.register("UpsampleAdd", category="layer")
class UpsampleAdd(nn.Module):
    """FPN top-down merge: resize input 0 to the size of input 1 (nearest) and add them."""

    Args = UpsampleAddArgs
    ports_in = 2
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: UpsampleAddArgs) -> list[Shape]:
        top, lateral = in_shapes
        if top.channels != lateral.channels:
            raise ValueError(f"UpsampleAdd needs equal channels, got {top.channels} and {lateral.channels}")
        if top.stride < lateral.stride:
            raise ValueError("UpsampleAdd: input 0 must be the coarser (top-down) feature")
        return [lateral]

    def __init__(self, in_shapes: list[Shape], args: UpsampleAddArgs):
        super().__init__()
        self.mode = args.mode

    def forward(self, top: torch.Tensor, lateral: torch.Tensor) -> torch.Tensor:
        return lateral + F.interpolate(top, size=lateral.shape[-2:], mode=self.mode)


class FCOSHeadArgs(Args):
    num_classes: int = Field(80, ge=1)
    num_convs: int = Field(4, ge=0, description="Conv + GroupNorm + ReLU layers in each tower")
    gn_groups: int = Field(32, ge=1)
    prior_prob: float = Field(0.01, gt=0, lt=1)
    anchor_scale: float = Field(1.0, gt=0, description="Anchor (point) size as a multiple of the level stride")


def _tower(ch: int, n: int, groups: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for _ in range(n):
        conv = nn.Conv2d(ch, ch, 3, 1, 1)
        nn.init.normal_(conv.weight, std=0.01)
        nn.init.zeros_(conv.bias)
        layers += [conv, nn.GroupNorm(groups, ch), nn.ReLU()]
    return nn.Sequential(*layers)


def _flatten(x: torch.Tensor, k: int) -> torch.Tensor:
    """``[B, k, H, W]`` -> ``[B, H*W, k]`` (row-major locations)."""
    b, _, h, w = x.shape
    return x.view(b, k, h, w).permute(0, 2, 3, 1).reshape(b, h * w, k)


@MODULES.register("FCOSHead", category="head")
class FCOSHead(nn.Module):
    """FCOS head shared across levels: classification tower and regression tower (box + centre-ness).

    Output dict: ``cls_logits`` [B, N, C], ``bbox_regression`` [B, N, 4] (ReLU, in anchor-size units),
    ``bbox_ctrness`` [B, N, 1], ``anchors`` [N, 4] (xyxy pixels), ``num_anchors_per_level`` and
    ``image_size``. Anchor points sit at ``(x * s_w, y * s_h)`` with ``s = input_size // feature_size``
    (torchvision's convention; equal to the level stride when the input is divisible by 128).
    """

    Args = FCOSHeadArgs
    ports_in = "*"
    ports_out = 1
    uses_targets = True  # only to receive the input image size

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: FCOSHeadArgs) -> list[Shape]:
        chans = {s.channels for s in in_shapes}
        if len(chans) != 1:
            raise ValueError(f"FCOSHead inputs must share one channel count, got {sorted(chans)}")
        ch = chans.pop()
        if args.num_convs and ch % args.gn_groups:
            raise ValueError(f"channels {ch} not divisible by gn_groups {args.gn_groups}")
        strides = [s.stride for s in in_shapes]
        if any(s.denominator != 1 for s in strides):
            raise ValueError("head inputs need integer strides")
        if strides != sorted(strides) or len(set(strides)) != len(strides):
            raise ValueError("head inputs must be ordered from smallest to largest stride, without repeats")
        return [Shape(args.num_classes + 5, in_shapes[0].stride, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: FCOSHeadArgs):
        super().__init__()
        ch = in_shapes[0].channels
        self.num_classes = args.num_classes
        self.sizes = [float(s.stride) * args.anchor_scale for s in in_shapes]
        self.cls_tower = _tower(ch, args.num_convs, args.gn_groups)
        self.reg_tower = _tower(ch, args.num_convs, args.gn_groups)
        self.cls_logits = nn.Conv2d(ch, args.num_classes, 3, 1, 1)
        self.bbox_reg = nn.Conv2d(ch, 4, 3, 1, 1)
        self.bbox_ctrness = nn.Conv2d(ch, 1, 3, 1, 1)
        for m in (self.cls_logits, self.bbox_reg, self.bbox_ctrness):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)
        nn.init.constant_(self.cls_logits.bias, -math.log((1 - args.prior_prob) / args.prior_prob))

    def anchors(self, feats: list[torch.Tensor], image_size: tuple[int, int]) -> torch.Tensor:
        out = []
        for f, size in zip(feats, self.sizes):
            h, w = f.shape[-2:]
            sh, sw = image_size[0] // h, image_size[1] // w
            ys = torch.arange(h, device=f.device, dtype=torch.float32) * sh
            xs = torch.arange(w, device=f.device, dtype=torch.float32) * sw
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            c = torch.stack([xx.reshape(-1), yy.reshape(-1)], 1)
            half = float(round(size / 2))
            out.append(torch.cat([c - half, c + half], 1))
        return torch.cat(out, 0)

    def forward(self, *feats: torch.Tensor, targets=None, image_size: tuple[int, int] | None = None) -> dict:
        if image_size is None:
            raise ValueError("FCOSHead needs image_size (GraphModel passes the input size)")
        cls, reg, ctr = [], [], []
        for f in feats:
            c = self.cls_tower(f)
            r = self.reg_tower(f)
            cls.append(_flatten(self.cls_logits(c), self.num_classes))
            reg.append(_flatten(F.relu(self.bbox_reg(r)), 4))
            ctr.append(_flatten(self.bbox_ctrness(r), 1))
        return {
            "cls_logits": torch.cat(cls, 1),
            "bbox_regression": torch.cat(reg, 1),
            "bbox_ctrness": torch.cat(ctr, 1),
            "anchors": self.anchors(list(feats), image_size),
            "num_anchors_per_level": [f.shape[-2] * f.shape[-1] for f in feats],
            "image_size": tuple(image_size),
        }

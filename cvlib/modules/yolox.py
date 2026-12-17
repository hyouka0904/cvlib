"""YOLOX decoupled head.

Portions of this file are derived from YOLOX
(https://github.com/Megvii-BaseDetection/YOLOX), Copyright (c) Megvii Inc.,
licensed under the Apache License 2.0. Modified for cvlib's graph components.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args, width_field
from cvlib.graph.shapes import Shape
from cvlib.modules.layers import Act, BaseConv, conv_block


@dataclass
class DenseHeadOutput:
    """Raw per-level predictions of a dense (anchor-point) head.

    ``preds[i]`` has shape ``[B, 4 + 1 + num_classes, H_i, W_i]`` holding box
    regression, objectness logit and class logits.
    """

    preds: list[torch.Tensor]
    strides: list[int]
    num_classes: int


class YOLOXHeadArgs(Args):
    num_classes: int = Field(80, ge=1)
    hidden: int = width_field(256, description="Channels inside the head")
    depthwise: bool = False
    act: Act = "silu"
    prior_prob: float = Field(0.01, gt=0, lt=1)


@MODULES.register("YOLOXHead", category="head")
class YOLOXHead(nn.Module):
    """Decoupled classification / regression head, one branch per input level."""

    Args = YOLOXHeadArgs
    ports_in = "*"
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: YOLOXHeadArgs) -> list[Shape]:
        for s in in_shapes:
            if s.stride.denominator != 1:
                raise ValueError(f"head inputs need integer strides; got {s}")
        strides = [s.stride for s in in_shapes]
        if strides != sorted(strides) or len(set(strides)) != len(strides):
            raise ValueError("head inputs must be ordered from smallest to largest stride, without repeats")
        return [Shape(4 + 1 + args.num_classes, in_shapes[0].stride, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: YOLOXHeadArgs):
        super().__init__()
        self.num_classes = args.num_classes
        self.strides = [int(s.stride) for s in in_shapes]
        h = args.hidden
        self.stems = nn.ModuleList()
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()
        for s in in_shapes:
            self.stems.append(BaseConv(s.channels, h, 1, 1, act=args.act))
            self.cls_convs.append(nn.Sequential(
                conv_block(h, h, 3, 1, args.depthwise, args.act), conv_block(h, h, 3, 1, args.depthwise, args.act)))
            self.reg_convs.append(nn.Sequential(
                conv_block(h, h, 3, 1, args.depthwise, args.act), conv_block(h, h, 3, 1, args.depthwise, args.act)))
            self.cls_preds.append(nn.Conv2d(h, args.num_classes, 1, 1, 0))
            self.reg_preds.append(nn.Conv2d(h, 4, 1, 1, 0))
            self.obj_preds.append(nn.Conv2d(h, 1, 1, 1, 0))
        bias = -math.log((1 - args.prior_prob) / args.prior_prob)
        for conv in list(self.cls_preds) + list(self.obj_preds):
            nn.init.constant_(conv.bias, bias)

    def forward(self, *feats: torch.Tensor) -> DenseHeadOutput:
        preds = []
        for k, x in enumerate(feats):
            x = self.stems[k](x)
            cls_out = self.cls_preds[k](self.cls_convs[k](x))
            reg_feat = self.reg_convs[k](x)
            preds.append(torch.cat([self.reg_preds[k](reg_feat), self.obj_preds[k](reg_feat), cls_out], dim=1))
        return DenseHeadOutput(preds, self.strides, self.num_classes)

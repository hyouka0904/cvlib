"""RTMDet components: CSPNeXt blocks and the RTMDet head with shared convolutions and per-level BatchNorm.

Portions of this file are derived from MMDetection
(https://github.com/open-mmlab/mmdetection), Copyright (c) OpenMMLab,
licensed under the Apache License 2.0. Modified for cvlib's graph components;
parameter names follow MMDetection so its checkpoints map by prefix.
"""

from __future__ import annotations

import math

import torch
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args, depth_field, width_field
from cvlib.graph.shapes import Shape
from cvlib.modules.layers import Act, BaseConv, BNStyle


class DepthwiseSeparable(nn.Module):
    """Depthwise conv + BN + act, then pointwise conv + BN + act (keys ``depthwise_conv`` / ``pointwise_conv``)."""

    def __init__(self, c_in: int, c_out: int, k: int, act: str, bn: str) -> None:
        super().__init__()
        self.depthwise_conv = BaseConv(c_in, c_in, k, 1, groups=c_in, act=act, bn=bn)
        self.pointwise_conv = BaseConv(c_in, c_out, 1, 1, act=act, bn=bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise_conv(self.depthwise_conv(x))


class CSPNeXtBlock(nn.Module):
    """3x3 conv followed by a large-kernel depthwise separable conv, with an optional identity."""

    def __init__(self, ch: int, add_identity: bool, k: int, act: str, bn: str) -> None:
        super().__init__()
        self.conv1 = BaseConv(ch, ch, 3, 1, act=act, bn=bn)
        self.conv2 = DepthwiseSeparable(ch, ch, k, act, bn)
        self.add_identity = add_identity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        return out + x if self.add_identity else out


class ChannelAttention(nn.Module):
    """Global average pool -> 1x1 conv -> hard sigmoid gate."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.fc = nn.Conv2d(ch, ch, 1, 1, 0, bias=True)
        self.act = nn.Hardsigmoid(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.act(self.fc(x.float().mean((2, 3), keepdim=True)).to(x.dtype))


class CSPNeXtLayerArgs(Args):
    out_ch: int = width_field(description="Output channels")
    n: int = depth_field(1, description="Number of CSPNeXt blocks")
    add_identity: bool = True
    expand_ratio: float = Field(0.5, gt=0, le=1)
    channel_attention: bool = False
    k: int = Field(5, ge=1, description="Kernel size of the depthwise conv in each block")
    act: Act = "silu"
    bn: BNStyle = "torch"


@MODULES.register("CSPNeXtLayer", category="backbone")
class CSPNeXtLayer(nn.Module):
    """CSP layer with CSPNeXt blocks (RTMDet backbone and neck); optional channel attention before the fusion conv."""

    Args = CSPNeXtLayerArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: CSPNeXtLayerArgs) -> list[Shape]:
        if args.k % 2 == 0:
            raise ValueError(f"kernel size {args.k} must be odd")
        return [in_shapes[0].with_channels(args.out_ch)]

    def __init__(self, in_shapes: list[Shape], args: CSPNeXtLayerArgs):
        super().__init__()
        c_in = in_shapes[0].channels
        mid = int(args.out_ch * args.expand_ratio)
        self.main_conv = BaseConv(c_in, mid, 1, 1, act=args.act, bn=args.bn)
        self.short_conv = BaseConv(c_in, mid, 1, 1, act=args.act, bn=args.bn)
        self.final_conv = BaseConv(2 * mid, args.out_ch, 1, 1, act=args.act, bn=args.bn)
        self.blocks = nn.Sequential(*[CSPNeXtBlock(mid, args.add_identity, args.k, args.act, args.bn)
                                      for _ in range(args.n)])
        self.attention = ChannelAttention(2 * mid) if args.channel_attention else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([self.blocks(self.main_conv(x)), self.short_conv(x)], 1)
        if self.attention is not None:
            y = self.attention(y)
        return self.final_conv(y)


class RTMDetHeadArgs(Args):
    num_classes: int = Field(80, ge=1)
    feat: int = width_field(256, description="Channels inside the head")
    stacked_convs: int = Field(2, ge=0)
    share_conv: bool = Field(True, description="Share conv weights across levels (BatchNorm stays per level)")
    exp_on_reg: bool = Field(True, description="Exponentiate box distances (RTMDet-m/l/x); tiny / s regress directly")
    pred_kernel_size: int = Field(1, ge=1)
    prior_prob: float = Field(0.01, gt=0, lt=1)
    act: Act = "silu"
    bn: BNStyle = "torch"


def _flatten(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    return x.permute(0, 2, 3, 1).reshape(b, h * w, c)


@MODULES.register("RTMDetHead", category="head")
class RTMDetHead(nn.Module):
    """RTMDet head ("SepBN"): per-level classification and regression towers whose convolutions are shared
    across levels, with separate BatchNorm per level.

    Output dict: ``cls_logits`` [B, N, C], ``distances`` [B, N, 4] (left, top, right, bottom in pixels),
    ``points`` [N, 2] at ``(x * stride, y * stride)``, ``strides`` [N], ``num_points_per_level``, ``image_size``.
    """

    Args = RTMDetHeadArgs
    ports_in = "*"
    ports_out = 1
    uses_targets = True  # only to receive the input image size

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: RTMDetHeadArgs) -> list[Shape]:
        chans = {s.channels for s in in_shapes}
        if len(chans) != 1:
            raise ValueError(f"RTMDetHead inputs must share one channel count, got {sorted(chans)}")
        strides = [s.stride for s in in_shapes]
        if any(s.denominator != 1 for s in strides):
            raise ValueError("head inputs need integer strides")
        if strides != sorted(strides) or len(set(strides)) != len(strides):
            raise ValueError("head inputs must be ordered from smallest to largest stride, without repeats")
        return [Shape(args.num_classes + 4, in_shapes[0].stride, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: RTMDetHeadArgs):
        super().__init__()
        c_in = in_shapes[0].channels
        self.strides = [int(s.stride) for s in in_shapes]
        self.exp_on_reg = args.exp_on_reg
        k, pad = args.pred_kernel_size, args.pred_kernel_size // 2
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.rtm_cls = nn.ModuleList()
        self.rtm_reg = nn.ModuleList()
        for _ in self.strides:
            cls, reg = nn.ModuleList(), nn.ModuleList()
            for i in range(args.stacked_convs):
                ch = c_in if i == 0 else args.feat
                cls.append(BaseConv(ch, args.feat, 3, 1, act=args.act, bn=args.bn))
                reg.append(BaseConv(ch, args.feat, 3, 1, act=args.act, bn=args.bn))
            self.cls_convs.append(cls)
            self.reg_convs.append(reg)
            self.rtm_cls.append(nn.Conv2d(args.feat, args.num_classes, k, padding=pad))
            self.rtm_reg.append(nn.Conv2d(args.feat, 4, k, padding=pad))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        bias_cls = -math.log((1 - args.prior_prob) / args.prior_prob)
        for m in self.rtm_cls:
            nn.init.constant_(m.bias, bias_cls)
        if args.share_conv:
            for n in range(1, len(self.strides)):
                for i in range(args.stacked_convs):
                    self.cls_convs[n][i].conv = self.cls_convs[0][i].conv
                    self.reg_convs[n][i].conv = self.reg_convs[0][i].conv

    def points(self, feats: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        pts, strides = [], []
        for f, s in zip(feats, self.strides):
            h, w = f.shape[-2:]
            ys = torch.arange(h, device=f.device, dtype=torch.float32) * s
            xs = torch.arange(w, device=f.device, dtype=torch.float32) * s
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            pts.append(torch.stack([xx.reshape(-1), yy.reshape(-1)], 1))
            strides.append(torch.full((h * w,), float(s), device=f.device))
        return torch.cat(pts), torch.cat(strides)

    def forward(self, *feats: torch.Tensor, targets=None, image_size: tuple[int, int] | None = None) -> dict:
        if image_size is None:
            raise ValueError("RTMDetHead needs image_size (GraphModel passes the input size)")
        cls_out, reg_out = [], []
        for i, (x, s) in enumerate(zip(feats, self.strides)):
            c, r = x, x
            for layer in self.cls_convs[i]:
                c = layer(c)
            for layer in self.reg_convs[i]:
                r = layer(r)
            reg = self.rtm_reg[i](r)
            if self.exp_on_reg:
                reg = reg.exp()
            cls_out.append(_flatten(self.rtm_cls[i](c)))
            reg_out.append(_flatten(reg.float() * s))
        points, strides = self.points(list(feats))
        return {
            "cls_logits": torch.cat(cls_out, 1),
            "distances": torch.cat(reg_out, 1),
            "points": points,
            "strides": strides,
            "num_points_per_level": [f.shape[-2] * f.shape[-1] for f in feats],
            "image_size": tuple(image_size),
        }

"""ResNet backbones (including the ``vd`` variant used by RT-DETR).

Portions of this file are derived from RT-DETR
(https://github.com/lyuwenyu/RT-DETR), Copyright (c) 2023 lyuwenyu,
licensed under the Apache License 2.0. Modified for cvlib's graph components:
the backbone is split into a stem node and one node per stage.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args, depth_field, width_field
from cvlib.graph.shapes import Shape

NormAct = Literal["relu", "silu", "gelu", "none"]


def make_act(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "silu":
        return nn.SiLU(inplace=True)
    if name == "gelu":
        return nn.GELU()
    if name == "none":
        return nn.Identity()
    raise ValueError(f"unknown activation '{name}'")


class ConvNormLayer(nn.Module):
    """Conv2d -> BatchNorm (PyTorch defaults) -> activation. Keys ``conv`` / ``norm``."""

    def __init__(self, c_in: int, c_out: int, k: int, s: int, act: str = "none", bias: bool = False,
                 padding: int | None = None) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, (k - 1) // 2 if padding is None else padding, bias=bias)
        self.norm = nn.BatchNorm2d(c_out)
        self.act = make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


# --------------------------------------------------------------------------- ConvNorm


class ConvNormArgs(Args):
    out_ch: int = width_field(description="Output channels")
    k: int = Field(1, ge=1, description="Kernel size")
    s: int = Field(1, ge=1, description="Stride")
    act: NormAct = "none"


@MODULES.register("ConvNorm", category="layer")
class ConvNorm(ConvNormLayer):
    """Convolution + BatchNorm (eps 1e-5) + optional activation."""

    Args = ConvNormArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: ConvNormArgs) -> list[Shape]:
        return [Shape(args.out_ch, in_shapes[0].stride * args.s)]

    def __init__(self, in_shapes: list[Shape], args: ConvNormArgs):
        super().__init__(in_shapes[0].channels, args.out_ch, args.k, args.s, act=args.act)


# --------------------------------------------------------------------------- residual blocks


def _shortcut(c_in: int, c_out: int, stride: int, variant: str) -> nn.Module:
    if variant == "d" and stride == 2:
        return nn.Sequential(OrderedDict([
            ("pool", nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
            ("conv", ConvNormLayer(c_in, c_out, 1, 1)),
        ]))
    return ConvNormLayer(c_in, c_out, 1, stride)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, c_in: int, c_out: int, stride: int, shortcut: bool, act: str, variant: str) -> None:
        super().__init__()
        self.shortcut = shortcut
        if not shortcut:
            self.short = _shortcut(c_in, c_out, stride, variant)
        self.branch2a = ConvNormLayer(c_in, c_out, 3, stride, act=act)
        self.branch2b = ConvNormLayer(c_out, c_out, 3, 1)
        self.act = make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.branch2b(self.branch2a(x))
        return self.act(out + (x if self.shortcut else self.short(x)))


class BottleNeck(nn.Module):
    expansion = 4

    def __init__(self, c_in: int, c_out: int, stride: int, shortcut: bool, act: str, variant: str) -> None:
        super().__init__()
        s1, s2 = (stride, 1) if variant == "a" else (1, stride)
        self.branch2a = ConvNormLayer(c_in, c_out, 1, s1, act=act)
        self.branch2b = ConvNormLayer(c_out, c_out, 3, s2, act=act)
        self.branch2c = ConvNormLayer(c_out, c_out * self.expansion, 1, 1)
        self.shortcut = shortcut
        if not shortcut:
            self.short = _shortcut(c_in, c_out * self.expansion, stride, variant)
        self.act = make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.branch2c(self.branch2b(self.branch2a(x)))
        return self.act(out + (x if self.shortcut else self.short(x)))


BLOCKS = {"basic": BasicBlock, "bottleneck": BottleNeck}


# --------------------------------------------------------------------------- stem


class ResNetStemArgs(Args):
    out_ch: int = Field(64, ge=1)
    deep: bool = Field(True, description="Three 3x3 convs (variants c/d) instead of one 7x7 conv")
    act: NormAct = "relu"


@MODULES.register("ResNetStem", category="backbone")
class ResNetStem(nn.Module):
    """Stride-4 stem: convolution(s) followed by a 3x3 max-pool."""

    Args = ResNetStemArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: ResNetStemArgs) -> list[Shape]:
        return [Shape(args.out_ch, in_shapes[0].stride * 4)]

    def __init__(self, in_shapes: list[Shape], args: ResNetStemArgs):
        super().__init__()
        c_in, c = in_shapes[0].channels, args.out_ch
        if args.deep:
            layers = [(c_in, c // 2, 3, 2, "conv1_1"), (c // 2, c // 2, 3, 1, "conv1_2"), (c // 2, c, 3, 1, "conv1_3")]
        else:
            layers = [(c_in, c, 7, 2, "conv1_1")]
        for ci, co, k, s, name in layers:
            self.add_module(name, ConvNormLayer(ci, co, k, s, act=args.act))
        self._names = [name for *_, name in layers]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for name in self._names:
            x = getattr(self, name)(x)
        return F.max_pool2d(x, kernel_size=3, stride=2, padding=1)


# --------------------------------------------------------------------------- stage


class ResStageArgs(Args):
    block: Literal["basic", "bottleneck"] = "basic"
    width: int = Field(64, ge=1, description="Block width; bottleneck output is 4x this")
    n: int = depth_field(2, description="Number of residual blocks")
    s: int = Field(2, ge=1, le=2, description="Stride of the first block")
    variant: Literal["a", "b", "d"] = "d"
    act: NormAct = "relu"


@MODULES.register("ResStage", category="backbone")
class ResStage(nn.Module):
    """One ResNet stage of ``n`` residual blocks. Keys ``blocks.<i>``."""

    Args = ResStageArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: ResStageArgs) -> list[Shape]:
        return [Shape(args.width * BLOCKS[args.block].expansion, in_shapes[0].stride * args.s)]

    def __init__(self, in_shapes: list[Shape], args: ResStageArgs):
        super().__init__()
        block = BLOCKS[args.block]
        c_in = in_shapes[0].channels
        self.blocks = nn.ModuleList()
        for i in range(args.n):
            self.blocks.append(block(c_in, args.width, args.s if i == 0 else 1, i != 0, args.act, args.variant))
            c_in = args.width * block.expansion

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = b(x)
        return x

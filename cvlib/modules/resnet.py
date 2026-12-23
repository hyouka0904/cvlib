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
from cvlib.modules.layers import check_kernel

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


class FrozenBatchNorm2d(nn.Module):
    """BatchNorm2d with fixed statistics and affine parameters (stored as buffers).

    State-dict keys match ``nn.BatchNorm2d`` (without ``num_batches_tracked``).
    """

    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", torch.ones(num_features))
        self.register_buffer("bias", torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):  # type: ignore[override]
        state_dict.pop(prefix + "num_batches_tracked", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.weight * (self.running_var + self.eps).rsqrt()
        bias = self.bias - self.running_mean * scale
        return x * scale.view(1, -1, 1, 1).to(x.dtype) + bias.view(1, -1, 1, 1).to(x.dtype)


class ConvNormLayer(nn.Module):
    """Conv2d -> BatchNorm (PyTorch defaults) -> activation. Keys ``conv`` / ``norm``."""

    def __init__(self, c_in: int, c_out: int, k: int, s: int, act: str = "none", bias: bool = False,
                 padding: int | None = None, frozen_norm: bool = False, groups: int = 1,
                 dilation: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, (k - 1) // 2 * dilation if padding is None else padding, dilation,
                              groups, bias=bias)
        self.norm = FrozenBatchNorm2d(c_out) if frozen_norm else nn.BatchNorm2d(c_out)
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
        check_kernel(args.k, args.s)
        return [Shape(args.out_ch, in_shapes[0].stride * args.s)]

    def __init__(self, in_shapes: list[Shape], args: ConvNormArgs):
        super().__init__(in_shapes[0].channels, args.out_ch, args.k, args.s, act=args.act)


# --------------------------------------------------------------------------- residual blocks


def _shortcut(c_in: int, c_out: int, stride: int, variant: str, fn: bool) -> nn.Module:
    if variant == "d" and stride == 2:
        return nn.Sequential(OrderedDict([
            ("pool", nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
            ("conv", ConvNormLayer(c_in, c_out, 1, 1, frozen_norm=fn)),
        ]))
    return ConvNormLayer(c_in, c_out, 1, stride, frozen_norm=fn)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, c_in: int, c_out: int, stride: int, shortcut: bool, act: str, variant: str,
                 fn: bool = False, dilation: int = 1) -> None:
        super().__init__()
        self.shortcut = shortcut
        if not shortcut:
            self.short = _shortcut(c_in, c_out, stride, variant, fn)
        self.branch2a = ConvNormLayer(c_in, c_out, 3, stride, act=act, frozen_norm=fn, dilation=dilation)
        self.branch2b = ConvNormLayer(c_out, c_out, 3, 1, frozen_norm=fn, dilation=dilation)
        self.act = make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.branch2b(self.branch2a(x))
        return self.act(out + (x if self.shortcut else self.short(x)))


class BottleNeck(nn.Module):
    expansion = 4

    def __init__(self, c_in: int, c_out: int, stride: int, shortcut: bool, act: str, variant: str,
                 fn: bool = False, dilation: int = 1, widen: int = 1) -> None:
        super().__init__()
        s1, s2 = (stride, 1) if variant == "a" else (1, stride)
        w = c_out * widen
        self.branch2a = ConvNormLayer(c_in, w, 1, s1, act=act, frozen_norm=fn)
        self.branch2b = ConvNormLayer(w, w, 3, s2, act=act, frozen_norm=fn, dilation=dilation)
        self.branch2c = ConvNormLayer(w, c_out * self.expansion, 1, 1, frozen_norm=fn)
        self.shortcut = shortcut
        if not shortcut:
            self.short = _shortcut(c_in, c_out * self.expansion, stride, variant, fn)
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
    freeze_norm: bool = Field(False, description="Use frozen BatchNorm (fixed statistics and affine)")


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
            self.add_module(name, ConvNormLayer(ci, co, k, s, act=args.act, frozen_norm=args.freeze_norm))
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
    freeze_norm: bool = Field(False, description="Use frozen BatchNorm (fixed statistics and affine)")
    identity_first: bool = Field(False, description="Identity shortcut in the first block when its input and "
                                 "output shapes match (torchvision ResNet); off: a 1x1 projection (RT-DETR PResNet)")
    dilation: int = Field(1, ge=1, description="Dilation of the 3x3 convolutions (dilated ResNet for dense "
                          "prediction: stride 1 with dilation 2, 4); the first block uses half of it, at least 1")
    widen: int = Field(1, ge=1, description="Width factor of a bottleneck's inner convolutions (2: Wide ResNet-50-2)")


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
        if args.widen != 1 and args.block != "bottleneck":
            raise ValueError("widen applies to bottleneck blocks only")
        extra = {"widen": args.widen} if args.widen != 1 else {}
        self.blocks = nn.ModuleList()
        for i in range(args.n):
            identity = i != 0 or (args.identity_first and args.s == 1 and c_in == args.width * block.expansion)
            self.blocks.append(block(c_in, args.width, args.s if i == 0 else 1, identity, args.act, args.variant,
                                     args.freeze_norm, args.dilation if i else max(1, args.dilation // 2), **extra))
            c_in = args.width * block.expansion

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = b(x)
        return x

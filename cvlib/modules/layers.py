"""Basic building blocks shared by many detectors.

Portions of this file are derived from YOLOX
(https://github.com/Megvii-BaseDetection/YOLOX), Copyright (c) Megvii Inc.,
licensed under the Apache License 2.0. Modified for cvlib's graph components.
"""

from __future__ import annotations

from typing import Literal

import torch
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args, depth_field, width_field
from cvlib.graph.shapes import Shape

Act = Literal["silu", "relu", "lrelu", "none"]
BNStyle = Literal["yolox", "torch"]

BN_EPS = 1e-3
BN_MOMENTUM = 0.03
# "yolox": eps 1e-3, momentum 0.03 (YOLOX); "torch": PyTorch defaults eps 1e-5, momentum 0.1 (MMDetection SyncBN)
BN_STYLES = {"yolox": (BN_EPS, BN_MOMENTUM), "torch": (1e-5, 0.1)}


def make_bn(channels: int, style: str = "yolox") -> nn.BatchNorm2d:
    eps, momentum = BN_STYLES[style]
    return nn.BatchNorm2d(channels, eps=eps, momentum=momentum)


def make_act(name: str) -> nn.Module:
    if name == "silu":
        return nn.SiLU(inplace=True)
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "lrelu":
        return nn.LeakyReLU(0.1, inplace=True)
    if name == "none":
        return nn.Identity()
    raise ValueError(f"unknown activation '{name}'")


class BaseConv(nn.Module):
    """Conv2d -> BatchNorm -> activation."""

    def __init__(self, c_in: int, c_out: int, k: int, s: int, groups: int = 1, bias: bool = False, act: str = "silu",
                 bn: str = "yolox"):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, (k - 1) // 2, groups=groups, bias=bias)
        self.bn = make_bn(c_out, bn)
        self.act = make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DWConvBlock(nn.Module):
    """Depthwise conv followed by a pointwise conv."""

    def __init__(self, c_in: int, c_out: int, k: int, s: int = 1, act: str = "silu"):
        super().__init__()
        self.dconv = BaseConv(c_in, c_in, k, s, groups=c_in, act=act)
        self.pconv = BaseConv(c_in, c_out, 1, 1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pconv(self.dconv(x))


def conv_block(c_in: int, c_out: int, k: int, s: int, depthwise: bool, act: str) -> nn.Module:
    return DWConvBlock(c_in, c_out, k, s, act) if depthwise else BaseConv(c_in, c_out, k, s, act=act)


class Bottleneck(nn.Module):
    def __init__(self, c_in: int, c_out: int, shortcut: bool = True, expansion: float = 0.5,
                 depthwise: bool = False, act: str = "silu"):
        super().__init__()
        hidden = int(c_out * expansion)
        self.conv1 = BaseConv(c_in, hidden, 1, 1, act=act)
        self.conv2 = conv_block(hidden, c_out, 3, 1, depthwise, act)
        self.use_add = shortcut and c_in == c_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv2(self.conv1(x))
        return y + x if self.use_add else y


def check_kernel(k: int, s: int = 1) -> None:
    """Padding is ``(k - 1) // 2``: at stride 1 an even kernel would lose a row and a column, and the feature
    map would no longer fit the others of its stride."""
    if s == 1 and k % 2 == 0:
        raise ValueError(f"kernel size {k} must be odd at stride 1")


def _single(in_shapes: list[Shape]) -> Shape:
    return in_shapes[0]


# --------------------------------------------------------------------------- Conv


class ConvArgs(Args):
    out_ch: int = width_field(description="Output channels")
    k: int = Field(3, ge=1, description="Kernel size")
    s: int = Field(1, ge=1, description="Stride")
    depthwise: bool = False
    act: Act = "silu"
    bn: BNStyle = Field("yolox", description="BatchNorm eps / momentum: yolox (1e-3, 0.03) or torch (1e-5, 0.1)")


@MODULES.register("Conv", category="layer")
class Conv(nn.Module):
    """Convolution + BatchNorm + activation (optionally depthwise separable)."""

    Args = ConvArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: ConvArgs) -> list[Shape]:
        check_kernel(args.k, args.s)
        return [Shape(args.out_ch, _single(in_shapes).stride * args.s)]

    def __init__(self, in_shapes: list[Shape], args: ConvArgs):
        super().__init__()
        c_in = in_shapes[0].channels
        if args.depthwise:
            self.dconv = BaseConv(c_in, c_in, args.k, args.s, groups=c_in, act=args.act, bn=args.bn)
            self.pconv = BaseConv(c_in, args.out_ch, 1, 1, act=args.act, bn=args.bn)
            self._dw = True
        else:
            self.conv = nn.Conv2d(c_in, args.out_ch, args.k, args.s, (args.k - 1) // 2, bias=False)
            self.bn = make_bn(args.out_ch, args.bn)
            self.act = make_act(args.act)
            self._dw = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._dw:
            return self.pconv(self.dconv(x))
        return self.act(self.bn(self.conv(x)))


# --------------------------------------------------------------------------- Focus


class FocusArgs(Args):
    out_ch: int = width_field()
    k: int = Field(1, ge=1)
    act: Act = "silu"


@MODULES.register("Focus", category="backbone")
class Focus(nn.Module):
    """Space-to-depth (stride 2) followed by a convolution."""

    Args = FocusArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: FocusArgs) -> list[Shape]:
        check_kernel(args.k)
        return [Shape(args.out_ch, _single(in_shapes).stride * 2)]

    def __init__(self, in_shapes: list[Shape], args: FocusArgs):
        super().__init__()
        self.conv = BaseConv(in_shapes[0].channels * 4, args.out_ch, args.k, 1, act=args.act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tl = x[..., ::2, ::2]
        tr = x[..., ::2, 1::2]
        bl = x[..., 1::2, ::2]
        br = x[..., 1::2, 1::2]
        return self.conv(torch.cat((tl, bl, tr, br), dim=1))


# --------------------------------------------------------------------------- CSPLayer


class CSPLayerArgs(Args):
    out_ch: int = width_field()
    n: int = depth_field(1, description="Number of bottlenecks")
    shortcut: bool = True
    expansion: float = Field(0.5, gt=0)
    depthwise: bool = False
    act: Act = "silu"


@MODULES.register("CSPLayer", category="backbone")
class CSPLayer(nn.Module):
    """Cross Stage Partial layer with ``n`` bottlenecks (C3)."""

    Args = CSPLayerArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: CSPLayerArgs) -> list[Shape]:
        return [_single(in_shapes).with_channels(args.out_ch)]

    def __init__(self, in_shapes: list[Shape], args: CSPLayerArgs):
        super().__init__()
        c_in = in_shapes[0].channels
        hidden = int(args.out_ch * args.expansion)
        self.conv1 = BaseConv(c_in, hidden, 1, 1, act=args.act)
        self.conv2 = BaseConv(c_in, hidden, 1, 1, act=args.act)
        self.conv3 = BaseConv(2 * hidden, args.out_ch, 1, 1, act=args.act)
        self.m = nn.Sequential(*[
            Bottleneck(hidden, hidden, args.shortcut, 1.0, args.depthwise, args.act) for _ in range(args.n)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv3(torch.cat((self.m(self.conv1(x)), self.conv2(x)), dim=1))


# --------------------------------------------------------------------------- SPP


class SPPArgs(Args):
    out_ch: int = width_field()
    kernel_sizes: list[int] = Field(default_factory=lambda: [5, 9, 13])
    act: Act = "silu"
    bn: BNStyle = "yolox"


@MODULES.register("SPPBottleneck", category="backbone")
class SPPBottleneck(nn.Module):
    """Spatial pyramid pooling with parallel max-pools (YOLOv3-SPP style)."""

    Args = SPPArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: SPPArgs) -> list[Shape]:
        for k in args.kernel_sizes:
            check_kernel(k)
        return [_single(in_shapes).with_channels(args.out_ch)]

    def __init__(self, in_shapes: list[Shape], args: SPPArgs):
        super().__init__()
        c_in = in_shapes[0].channels
        hidden = c_in // 2
        self.conv1 = BaseConv(c_in, hidden, 1, 1, act=args.act, bn=args.bn)
        self.m = nn.ModuleList([nn.MaxPool2d(k, 1, k // 2) for k in args.kernel_sizes])
        self.conv2 = BaseConv(hidden * (len(args.kernel_sizes) + 1), args.out_ch, 1, 1, act=args.act, bn=args.bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        return self.conv2(torch.cat([x] + [m(x) for m in self.m], dim=1))


# --------------------------------------------------------------------------- Upsample / Concat


class UpsampleArgs(Args):
    scale: int = Field(2, ge=1)
    mode: Literal["nearest", "bilinear"] = "nearest"


@MODULES.register("Upsample", category="layer")
class Upsample(nn.Module):
    Args = UpsampleArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: UpsampleArgs) -> list[Shape]:
        x = _single(in_shapes)
        return [Shape(x.channels, x.stride / args.scale)]

    def __init__(self, in_shapes: list[Shape], args: UpsampleArgs):
        super().__init__()
        self.up = nn.Upsample(scale_factor=args.scale, mode=args.mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(x)


class ConcatArgs(Args):
    pass


class PickArgs(Args):
    index: int = Field(0, ge=0, description="which output, counted from 0")


@MODULES.register("Pick", category="layer")
class Pick(nn.Module):
    """One of the outputs of a component that has several (e.g. an own backbone with a list of feature maps)."""

    Args = PickArgs
    ports_in = 1
    ports_out = 1
    takes_all = True  # its one connection may carry several tensors

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: PickArgs) -> list[Shape]:
        if args.index >= len(in_shapes):
            raise ValueError(f"there is no output {args.index}: the input has {len(in_shapes)} (counted from 0)")
        return [in_shapes[args.index]]

    def __init__(self, in_shapes: list[Shape], args: PickArgs) -> None:
        super().__init__()
        self.index = args.index

    def forward(self, xs: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
        return xs if isinstance(xs, torch.Tensor) else xs[self.index]


@MODULES.register("Concat", category="layer")
class Concat(nn.Module):
    """Concatenate feature maps of the same stride along channels."""

    Args = ConcatArgs
    ports_in = "*"
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: ConcatArgs) -> list[Shape]:
        strides = {s.stride for s in in_shapes}
        if len(strides) != 1:
            detail = ", ".join(str(s) for s in in_shapes)
            raise ValueError(f"inputs must share one stride to concatenate; got {detail}")
        return [Shape(sum(s.channels for s in in_shapes), in_shapes[0].stride)]

    def __init__(self, in_shapes: list[Shape], args: ConcatArgs):
        super().__init__()

    def forward(self, *xs: torch.Tensor) -> torch.Tensor:
        return torch.cat(xs, dim=1)

"""EfficientNet-Lite stages (Tan & Le, 2019; the Lite variants drop squeeze-and-excitation and use ReLU6).

Convolutions pad like TensorFlow's ``SAME`` so that the published weights keep their meaning.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args, depth_field
from cvlib.graph.shapes import Shape


class SameConv2d(nn.Conv2d):
    """Convolution whose output is ``ceil(size / stride)``; an odd padding goes to the bottom and right."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k, s = self.kernel_size[0], self.stride[0]
        if s == 1:
            return F.conv2d(x, self.weight, self.bias, 1, k // 2, 1, self.groups)
        # (the same number either way; the first form keeps a free size out of an exported graph's padding)
        ph, pw = (max(k - s, 0) if n % s == 0 else max((-(-n // s) - 1) * s + k - n, 0) for n in x.shape[-2:])
        x = F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))
        return F.conv2d(x, self.weight, self.bias, s, 0, 1, self.groups)


def _bn(c: int) -> nn.BatchNorm2d:
    return nn.BatchNorm2d(c, eps=1e-3, momentum=0.01)


class MBConv(nn.Module):
    """Inverted residual block; ``conv_pw`` is missing without expansion."""

    def __init__(self, c_in: int, c_out: int, k: int, s: int, expand: int) -> None:
        super().__init__()
        c = c_in * expand
        self.conv_pw = nn.Conv2d(c_in, c, 1, bias=False) if expand != 1 else None
        self.bn_pw = _bn(c) if expand != 1 else None
        self.conv_dw = SameConv2d(c, c, k, s, groups=c, bias=False)
        self.bn_dw = _bn(c)
        self.conv_pwl = nn.Conv2d(c, c_out, 1, bias=False)
        self.bn_pwl = _bn(c_out)
        self.residual = s == 1 and c_in == c_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x if self.conv_pw is None else F.relu6(self.bn_pw(self.conv_pw(x)))
        y = self.bn_pwl(self.conv_pwl(F.relu6(self.bn_dw(self.conv_dw(y)))))
        return x + y if self.residual else y


class LiteStemArgs(Args):
    out_ch: int = Field(32, ge=1)


@MODULES.register("EffNetLiteStem", category="backbone")
class EffNetLiteStem(nn.Module):
    """3x3 convolution with stride 2, batch norm and ReLU6."""

    Args = LiteStemArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: LiteStemArgs) -> list[Shape]:
        return [Shape(args.out_ch, in_shapes[0].stride * 2)]

    def __init__(self, in_shapes: list[Shape], args: LiteStemArgs):
        super().__init__()
        self.conv, self.bn = SameConv2d(in_shapes[0].channels, args.out_ch, 3, 2, bias=False), _bn(args.out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu6(self.bn(self.conv(x)))


class MBStageArgs(Args):
    out_ch: int = Field(32, ge=1)
    n: int = depth_field(2, description="Number of blocks")
    k: int = Field(3, ge=1, description="Kernel size of the depthwise convolutions (odd)")
    s: int = Field(2, ge=1, le=2, description="Stride of the first block")
    expand: int = Field(6, ge=1, description="Expansion factor of the inner width")


@MODULES.register("MBConvStage", category="backbone")
class MBConvStage(nn.Module):
    """``n`` inverted residual blocks of EfficientNet-Lite. Keys ``blocks.<i>``."""

    Args = MBStageArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: MBStageArgs) -> list[Shape]:
        if args.k % 2 == 0:
            raise ValueError("k must be odd")
        return [Shape(args.out_ch, in_shapes[0].stride * args.s)]

    def __init__(self, in_shapes: list[Shape], args: MBStageArgs):
        super().__init__()
        c = in_shapes[0].channels
        self.blocks = nn.Sequential(*(MBConv(c if i == 0 else args.out_ch, args.out_ch, args.k, args.s if i == 0 else 1,
                                             args.expand) for i in range(args.n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)

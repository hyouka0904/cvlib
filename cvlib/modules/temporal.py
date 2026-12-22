"""Components for skeleton sequences ``[B, 3, T, K]`` (x, y, valid; T samples of K keypoints).

:class:`SkeletonEmbed` turns the keypoints of each sample into one feature vector, giving ``[B, C, T, 1]``: an
ordinary feature map with time on the vertical axis. :class:`TemporalConv` convolves along time only, and the
classification components (``GlobalPool``, ``ClassifierHead``) work on the result unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from pydantic import Field, field_validator
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args, width_field
from cvlib.graph.shapes import Shape
from cvlib.modules.layers import make_bn


class SkeletonEmbedArgs(Args):
    num_keypoints: int = Field(17, ge=1, description="Keypoints of the skeleton (set from the dataset by the recipe)")
    out_ch: int = width_field(64, description="Feature channels per sample")
    motion: bool = Field(True, description="Also feed each point's change since the previous sample")


@MODULES.register("SkeletonEmbed", category="layer")
class SkeletonEmbed(nn.Module):
    """Skeleton samples [B, 3, T, K] → per-sample features [B, C, T, 1] (one linear layer over all points)."""

    Args = SkeletonEmbedArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: SkeletonEmbedArgs) -> list[Shape]:
        s = in_shapes[0]
        if s.kind != "feature" or s.channels != 3 or s.stride != 1:
            raise ValueError(f"SkeletonEmbed needs the skeleton input (3 channels: x, y, valid), got {s}")
        return [Shape(args.out_ch, s.stride)]

    def __init__(self, in_shapes: list[Shape], args: SkeletonEmbedArgs):
        super().__init__()
        self.k, self.motion = args.num_keypoints, args.motion
        self.proj = nn.Conv2d(self.k * (5 if self.motion else 3), args.out_ch, 1, bias=False)
        self.bn = make_bn(args.out_ch, "torch")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.k:
            raise ValueError(f"the model expects {self.k} keypoints, the input has {x.shape[-1]}")
        if self.motion:
            xy, valid = x[:, :2], x[:, 2:]
            both = valid[:, :, 1:] * valid[:, :, :-1]  # no change is known when either sample is missing
            x = torch.cat([x, F.pad((xy[:, :, 1:] - xy[:, :, :-1]) * both, (0, 0, 1, 0))], 1)
        b, c, t, k = x.shape
        return F.relu(self.bn(self.proj(x.permute(0, 1, 3, 2).reshape(b, c * k, t, 1))))


class TemporalConvArgs(Args):
    out_ch: int = width_field(64, description="Output channels")
    k: int = Field(5, ge=1, description="Kernel length in samples (odd)")
    s: int = Field(1, ge=1, le=8, description="Stride in time: 2 halves the number of samples")
    dilation: int = Field(1, ge=1, le=64, description="Samples between kernel taps")
    dropout: float = Field(0.0, ge=0.0, lt=1.0, description="Dropout after the activation")
    residual: bool = Field(True, description="Add the input (through a 1x1 convolution when the shape changes)")

    @field_validator("k")
    @classmethod
    def _odd(cls, v: int) -> int:
        if v % 2 == 0:
            raise ValueError(f"kernel length must be odd, got {v}")
        return v


@MODULES.register("TemporalConv", category="layer")
class TemporalConv(nn.Module):
    """1D convolution along time on [B, C, T, 1] features: conv → BatchNorm → ReLU → dropout (+ residual)."""

    Args = TemporalConvArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: TemporalConvArgs) -> list[Shape]:
        if in_shapes[0].kind != "feature":
            raise ValueError(f"TemporalConv needs a feature map, got {in_shapes[0]}")
        return [in_shapes[0].with_channels(args.out_ch).scaled(args.s)]

    def __init__(self, in_shapes: list[Shape], args: TemporalConvArgs):
        super().__init__()
        c, o = in_shapes[0].channels, args.out_ch
        self.conv = nn.Conv2d(c, o, (args.k, 1), (args.s, 1), (args.dilation * (args.k - 1) // 2, 0),
                              (args.dilation, 1), bias=False)
        self.bn = make_bn(o, "torch")
        self.drop = nn.Dropout(args.dropout) if args.dropout else nn.Identity()
        self.residual = args.residual
        self.skip = None
        if args.residual and (c != o or args.s != 1):
            self.skip = nn.Sequential(nn.Conv2d(c, o, 1, (args.s, 1), bias=False), make_bn(o, "torch"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.bn(self.conv(x))
        if self.residual:
            y = y + (x if self.skip is None else self.skip(x))
        return self.drop(F.relu(y))

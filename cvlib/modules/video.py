"""R(2+1)D (Tran et al., "A Closer Look at Spatiotemporal Convolutions for Action Recognition", CVPR 2018).

Clips are ``[B, 3, T, H, W]``. A 3-D convolution is split into a spatial and a temporal one with the number of channels
in between that keeps the parameter count.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args, depth_field
from cvlib.graph.shapes import Shape


class Conv2Plus1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, mid: int, s: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(c_in, mid, (1, 3, 3), (1, s, s), (0, 1, 1), bias=False)
        self.bn1 = nn.BatchNorm3d(mid)
        self.conv2 = nn.Conv3d(mid, c_out, (3, 1, 1), (s, 1, 1), (1, 0, 0), bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(F.relu(self.bn1(self.conv1(x))))


class _Block(nn.Module):
    def __init__(self, c_in: int, c: int, s: int) -> None:
        super().__init__()
        mid = (c_in * c * 27) // (c_in * 9 + 3 * c)
        self.conv1, self.bn1 = Conv2Plus1D(c_in, c, mid, s), nn.BatchNorm3d(c)
        self.conv2, self.bn2 = Conv2Plus1D(c, c, mid), nn.BatchNorm3d(c)
        self.downsample = None
        if s != 1 or c_in != c:
            self.downsample = nn.Sequential(nn.Conv3d(c_in, c, 1, s, bias=False), nn.BatchNorm3d(c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu((x if self.downsample is None else self.downsample(x)) + y)


class ClipStemArgs(Args):
    out_ch: int = Field(64, ge=1)
    mid_ch: int = Field(45, ge=1, description="Channels between the spatial and the temporal convolution")


@MODULES.register("R2Plus1DStem", category="backbone")
class R2Plus1DStem(nn.Module):
    """1x7x7 convolution with spatial stride 2, then a 3x1x1 convolution."""

    Args = ClipStemArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: ClipStemArgs) -> list[Shape]:
        return [Shape(args.out_ch, in_shapes[0].stride * 2, kind="clip")]

    def __init__(self, in_shapes: list[Shape], args: ClipStemArgs):
        super().__init__()
        self.conv1 = nn.Conv3d(in_shapes[0].channels, args.mid_ch, (1, 7, 7), (1, 2, 2), (0, 3, 3), bias=False)
        self.bn1 = nn.BatchNorm3d(args.mid_ch)
        self.conv2 = nn.Conv3d(args.mid_ch, args.out_ch, (3, 1, 1), 1, (1, 0, 0), bias=False)
        self.bn2 = nn.BatchNorm3d(args.out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 5:
            raise ValueError(f"a video model needs clips [B, 3, T, H, W], got {tuple(x.shape)}")
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))))


class ClipStageArgs(Args):
    width: int = Field(64, ge=1)
    n: int = depth_field(2, description="Number of residual blocks")
    s: int = Field(2, ge=1, le=2, description="Stride of the first block in space and time")


@MODULES.register("R2Plus1DStage", category="backbone")
class R2Plus1DStage(nn.Module):
    """``n`` residual blocks of (2+1)-D convolutions. Keys ``blocks.<i>``."""

    Args = ClipStageArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: ClipStageArgs) -> list[Shape]:
        if in_shapes[0].kind != "clip":
            raise ValueError(f"R2Plus1DStage needs clip features, got {in_shapes[0]}")
        return [Shape(args.width, in_shapes[0].stride * args.s, kind="clip")]

    def __init__(self, in_shapes: list[Shape], args: ClipStageArgs):
        super().__init__()
        c = in_shapes[0].channels
        self.blocks = nn.Sequential(*(_Block(c if i == 0 else args.width, args.width, args.s if i == 0 else 1)
                                      for i in range(args.n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


@MODULES.register("ClipPool", category="neck")
class ClipPool(nn.Module):
    """Average over time and space: clip features -> vector [B, C]."""

    Args = Args
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: Args) -> list[Shape]:
        if in_shapes[0].kind != "clip":
            raise ValueError(f"ClipPool needs clip features, got {in_shapes[0]}")
        return [Shape(in_shapes[0].channels, in_shapes[0].stride, kind="vector")]

    def __init__(self, in_shapes: list[Shape], args: Args):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean((2, 3, 4))

"""Decoder of MiDaS (Ranftl et al., "Towards Robust Monocular Depth Estimation", TPAMI 2022)."""

from __future__ import annotations

from fractions import Fraction

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args
from cvlib.graph.shapes import Shape


class _ResidualUnit(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.conv1, self.conv2 = nn.Conv2d(c, c, 3, 1, 1), nn.Conv2d(c, c, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class _Fusion(nn.Module):
    """RefineNet fusion: add the refined skip features, refine, upsample twofold, project."""

    def __init__(self, c: int, c_out: int, skip: bool) -> None:
        super().__init__()
        self.resConfUnit1 = _ResidualUnit(c) if skip else None
        self.resConfUnit2 = _ResidualUnit(c)
        self.out_conv = nn.Conv2d(c, c_out, 1)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        if self.resConfUnit1 is not None:
            if x.shape[-2:] != skip.shape[-2:]:  # odd map sizes: inputs that are no multiple of 32
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=True)
            x = x + self.resConfUnit1(skip)
        return self.out_conv(F.interpolate(self.resConfUnit2(x), scale_factor=2, mode="bilinear", align_corners=True))


class RefineDepthHeadArgs(Args):
    width: int = Field(64, ge=8, description="Channels at the finest map")
    expand: bool = Field(True, description="Double the channels at every coarser map (MiDaS small)")
    positive: bool = Field(True, description="End with a ReLU")


@MODULES.register("RefineDepthHead", category="head")
class RefineDepthHead(nn.Module):
    """Backbone maps, finest first, each half the size of the one before -> relative inverse depth [B, 1, H, W] at twice
    the size of the upsampled finest map. Keys: ``rn.<i>``, ``refine.<i>``, ``out.<0|1|2>``."""

    Args = RefineDepthHeadArgs
    ports_in = "*"
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: RefineDepthHeadArgs) -> list[Shape]:
        if len(in_shapes) < 2 or any(s.kind != "feature" for s in in_shapes):
            raise ValueError("RefineDepthHead needs at least two feature maps")
        if any(b.stride != 2 * a.stride for a, b in zip(in_shapes, in_shapes[1:])):
            raise ValueError("RefineDepthHead needs maps ordered from fine to coarse, each at half the size of the one "
                             "before")
        if in_shapes[0].stride != 4:
            raise ValueError("RefineDepthHead enlarges its first map four times to the size of the image: that map "
                             f"must have stride 4, not {in_shapes[0].stride}")
        return [Shape(1, in_shapes[0].stride * Fraction(1, 4), kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: RefineDepthHeadArgs):
        super().__init__()
        n, w = len(in_shapes), args.width
        c = [w * 2 ** i if args.expand else w for i in range(n)]
        self.rn = nn.ModuleList(nn.Conv2d(s.channels, ci, 3, 1, 1, bias=False) for s, ci in zip(in_shapes, c))
        self.refine = nn.ModuleList(_Fusion(c[i], c[max(i - 1, 0)], i < n - 1) for i in range(n))
        self.out = nn.ModuleList([nn.Conv2d(w, w // 2, 3, 1, 1), nn.Conv2d(w // 2, 32, 3, 1, 1), nn.Conv2d(32, 1, 1)])
        self.positive = args.positive

    def forward(self, *maps: torch.Tensor) -> torch.Tensor:
        skips = [rn(m) for rn, m in zip(self.rn, maps)]
        x = self.refine[-1](skips[-1])
        for i in range(len(skips) - 2, -1, -1):
            x = self.refine[i](x, skips[i])
        x = F.interpolate(self.out[0](x), scale_factor=2, mode="bilinear", align_corners=False)
        x = self.out[2](F.relu(self.out[1](x)))
        return F.relu(x) if self.positive else x

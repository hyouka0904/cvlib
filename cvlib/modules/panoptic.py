"""Atrous spatial pyramid pooling as a component of its own, and the two decoders of Panoptic-DeepLab."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args, width_field
from cvlib.graph.shapes import Shape
from cvlib.modules.segment import _conv_bn_relu


class ASPPArgs(Args):
    out_ch: int = width_field(256, description="Channels of every branch and of the output")
    rates: list[int] = Field([6, 12, 18], min_length=1, description="Dilation rates of the 3x3 branches (6, 12, 18 at "
                             "output stride 16; twice that at 8)")
    dropout: float = Field(0.1, ge=0.0, lt=1.0)


@MODULES.register("ASPP", category="neck")
class ASPP(nn.Module):
    """Atrous spatial pyramid pooling (Chen et al., 2017): 1x1, dilated 3x3 branches and an image-level feature,
    projected to ``out_ch``. Names: ``branches``, ``image_pool``, ``project``."""

    Args = ASPPArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: ASPPArgs) -> list[Shape]:
        return [Shape(args.out_ch, in_shapes[0].stride)]

    def __init__(self, in_shapes: list[Shape], args: ASPPArgs):
        super().__init__()
        c, w = in_shapes[0].channels, args.out_ch
        self.branches = nn.ModuleList([_conv_bn_relu(c, w, 1)] + [nn.Sequential(
            nn.Conv2d(c, w, 3, 1, r, r, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True)) for r in args.rates])
        self.image_pool = nn.Sequential(nn.Conv2d(c, w, 1), nn.ReLU(inplace=True))  # no norm: one value per image
        self.project = nn.Sequential(*_conv_bn_relu(w * (len(args.rates) + 2), w, 1), nn.Dropout(args.dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.image_pool(x.mean((2, 3), keepdim=True)).expand(-1, -1, *x.shape[-2:])
        return self.project(torch.cat([b(x) for b in self.branches] + [pooled], 1))


def _separable(c_in: int, c_out: int, k: int = 5) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_in, k, 1, k // 2, groups=c_in, bias=False), nn.BatchNorm2d(c_in),
                         nn.ReLU(inplace=True), nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out),
                         nn.ReLU(inplace=True))


class _Decoder(nn.Module):
    """ASPP, then twice: upsample, append a projected earlier map, fuse with one 5x5 separable convolution."""

    def __init__(self, deep: Shape, low: list[Shape], aspp: ASPPArgs, project: list[int], width: int) -> None:
        super().__init__()
        self.aspp = ASPP([deep], aspp)
        self.project = nn.ModuleList(_conv_bn_relu(s.channels, p, 1) for s, p in zip(low, project))
        inputs = [aspp.out_ch, width]
        self.fuse = nn.ModuleList(_separable(c + p, width) for c, p in zip(inputs, project))

    def forward(self, deep: torch.Tensor, low: list[torch.Tensor]) -> torch.Tensor:
        x = self.aspp(deep)
        for p, f, y in zip(self.project, self.fuse, low):
            x = f(torch.cat([F.interpolate(x, size=y.shape[-2:], mode="bilinear", align_corners=False), p(y)], 1))
        return x


class PanopticDeepLabHeadArgs(Args):
    num_classes: int = Field(133, ge=1, description="Things and stuff (set from the dataset by the recipe)")
    rates: list[int] = Field([6, 12, 18], min_length=1)
    semantic_width: int = Field(256, ge=8)
    instance_width: int = Field(128, ge=8)


@MODULES.register("PanopticDeepLabHead", category="head")
class PanopticDeepLabHead(nn.Module):
    """Panoptic-DeepLab (Cheng et al., CVPR 2020). Inputs: the maps at strides 4 and 8 and the last one. One decoder
    gives the classes of the pixels, the other the heat map of the object centres and, for every pixel, the way to its
    centre. Output [B, classes + 3, H, W] at the input size: class logits, centre heat, offset y and x in pixels."""

    Args = PanopticDeepLabHeadArgs
    ports_in = 3
    ports_out = 1
    uses_targets = True  # only to receive the input image size

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: PanopticDeepLabHeadArgs) -> list[Shape]:
        s = [x.stride for x in in_shapes]
        if any(x.kind != "feature" for x in in_shapes) or not s[0] < s[1] <= s[2]:
            raise ValueError("PanopticDeepLabHead needs three feature maps, finest first")
        return [Shape(args.num_classes + 3, s[0], kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: PanopticDeepLabHeadArgs):
        super().__init__()
        self.num_classes = args.num_classes
        low, deep = [in_shapes[1], in_shapes[0]], in_shapes[2]
        aspp = ASPPArgs(rates=args.rates)
        self.semantic = _Decoder(deep, low, aspp, [64, 32], args.semantic_width)
        self.instance = _Decoder(deep, low, aspp, [32, 16], args.instance_width)
        self.classes = nn.Sequential(_separable(args.semantic_width, args.semantic_width),
                                     nn.Conv2d(args.semantic_width, args.num_classes, 1))
        self.center = nn.Sequential(_separable(args.instance_width, 32), nn.Conv2d(32, 1, 1))
        self.offset = nn.Sequential(_separable(args.instance_width, 32), nn.Conv2d(32, 2, 1))

    def forward(self, fine: torch.Tensor, middle: torch.Tensor, deep: torch.Tensor, targets: object = None,
                image_size: tuple[int, int] | None = None) -> torch.Tensor:
        s = self.semantic(deep, [middle, fine])
        i = self.instance(deep, [middle, fine])
        out = torch.cat([self.classes(s), self.center(i), self.offset(i)], 1)
        return F.interpolate(out, size=image_size, mode="bilinear", align_corners=False) if image_size else out

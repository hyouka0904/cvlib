"""Semantic segmentation components: decoder heads.

:class:`SegHead` takes one or more backbone feature maps (any order, any strides), projects each to
``width`` channels, merges them top-down (upsample + add, as in FPN), refines the finest map with a
3x3 conv and predicts ``num_classes`` logits per pixel. :class:`FCNSegHead` and :class:`DeepLabV3Head` are the
heads of the FCN and DeepLabV3 papers on a dilated (stride 8) backbone. The logits are resized (bilinear) to the input
image size, so the head's output is ``[B, num_classes, H, W]`` (shape kind ``head_output``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args
from cvlib.graph.shapes import Shape


class SegHeadArgs(Args):
    num_classes: int = Field(21, ge=1, description="Number of classes (set from the dataset by the recipe)")
    width: int = Field(128, ge=8, description="Channels of the merged feature maps")
    dropout: float = Field(0.1, ge=0.0, lt=1.0, description="Dropout before the per-pixel classifier")


def _conv_bn_relu(c_in: int, c_out: int, k: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, k, 1, k // 2, bias=False), nn.BatchNorm2d(c_out),
                         nn.ReLU(inplace=True))


@MODULES.register("SegHead", category="head")
class SegHead(nn.Module):
    """FPN-style decoder: lateral 1x1 convs, top-down upsample-and-add, 3x3 refine, 1x1 classifier,
    then bilinear resize to the input size. Output: per-pixel logits [B, num_classes, H, W].

    Parameter names: ``lateral.<i>`` (one per input, finest first), ``refine``, ``cls``."""

    Args = SegHeadArgs
    ports_in = "*"
    ports_out = 1
    uses_targets = True  # only to receive the input image size

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: SegHeadArgs) -> list[Shape]:
        if not in_shapes:
            raise ValueError("SegHead needs at least one feature map")
        for s in in_shapes:
            if s.kind != "feature":
                raise ValueError(f"SegHead needs feature maps, got {s}")
        return [Shape(args.num_classes, min(s.stride for s in in_shapes), kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: SegHeadArgs):
        super().__init__()
        self.num_classes = args.num_classes
        # finest (smallest stride) first; forward sorts the inputs the same way
        self.order = sorted(range(len(in_shapes)), key=lambda i: in_shapes[i].stride)
        self.lateral = nn.ModuleList(_conv_bn_relu(in_shapes[i].channels, args.width, 1) for i in self.order)
        self.refine = _conv_bn_relu(args.width, args.width, 3)
        self.drop = nn.Dropout2d(args.dropout) if args.dropout else nn.Identity()
        self.cls = nn.Conv2d(args.width, args.num_classes, 1)

    def forward(self, *feats: torch.Tensor, targets: object = None,
                image_size: tuple[int, int] | None = None) -> torch.Tensor:
        xs = [self.lateral[k](feats[i]) for k, i in enumerate(self.order)]
        y = xs[-1]
        for x in reversed(xs[:-1]):  # coarse to fine
            y = x + F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.cls(self.drop(self.refine(y)))
        if image_size is not None and tuple(logits.shape[-2:]) != tuple(image_size):
            logits = F.interpolate(logits, size=image_size, mode="bilinear", align_corners=False)
        return logits


class DilatedHeadArgs(Args):
    num_classes: int = Field(21, ge=1, description="Number of classes (set from the dataset by the recipe)")
    width: int = Field(256, ge=8, description="Channels of the last hidden layer")
    dropout: float = Field(0.1, ge=0.0, lt=1.0, description="Dropout before the per-pixel classifier")


class _DilatedHead(nn.Module):
    """Head on the last backbone map, with an optional auxiliary FCN head on a second, earlier map (training only)."""

    ports_in = "*"
    ports_out = 1
    uses_targets = True  # only to receive the input image size

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: DilatedHeadArgs) -> list[Shape]:
        if len(in_shapes) not in (1, 2) or any(s.kind != "feature" for s in in_shapes):
            raise ValueError("this head needs the last feature map, and optionally an earlier one for the auxiliary "
                             "loss")
        return [Shape(args.num_classes, in_shapes[0].stride, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: DilatedHeadArgs):
        super().__init__()
        self.num_classes = args.num_classes
        self.aux = None
        if len(in_shapes) == 2:
            c = in_shapes[1].channels
            self.aux = _fcn_block(c, c // 4, args.num_classes, args.dropout)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor, early: torch.Tensor | None = None, targets: object = None,
                image_size: tuple[int, int] | None = None) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        def up(y: torch.Tensor) -> torch.Tensor:  # corners aligned, as the published weights were trained
            return F.interpolate(y, size=image_size, mode="bilinear", align_corners=True) if image_size else y

        out = up(self.logits(x))
        if self.training and self.aux is not None and early is not None:
            return out, up(self.aux(early))
        return out


def _fcn_block(c_in: int, width: int, num_classes: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(*_conv_bn_relu(c_in, width, 3), nn.Dropout(dropout), nn.Conv2d(width, num_classes, 1))


class FCNSegHeadArgs(DilatedHeadArgs):
    width: int = Field(512, ge=8, description="Channels of the hidden layer")


@MODULES.register("FCNSegHead", category="head")
class FCNSegHead(_DilatedHead):
    """FCN head (Long et al., 2015; the dilated-ResNet version): 3x3 conv and a per-pixel classifier. A second input
    (an earlier map) gets an auxiliary head whose loss is added in training. Names: ``block``, ``aux``."""

    Args = FCNSegHeadArgs

    def __init__(self, in_shapes: list[Shape], args: FCNSegHeadArgs):
        super().__init__(in_shapes, args)
        self.block = _fcn_block(in_shapes[0].channels, args.width, args.num_classes, args.dropout)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DeepLabV3HeadArgs(DilatedHeadArgs):
    rates: list[int] = Field([12, 24, 36], min_length=1, description="Dilation rates of the atrous branches "
                             "(12, 24, 36 at output stride 8; half of that at 16)")


@MODULES.register("DeepLabV3Head", category="head")
class DeepLabV3Head(_DilatedHead):
    """DeepLabV3 head (Chen et al., 2017): atrous spatial pyramid pooling (1x1, dilated 3x3 branches, image-level
    feature), projection, 3x3 conv and a per-pixel classifier. Names: ``branches``, ``image_pool``, ``project``,
    ``block``, ``aux``."""

    Args = DeepLabV3HeadArgs

    def __init__(self, in_shapes: list[Shape], args: DeepLabV3HeadArgs):
        super().__init__(in_shapes, args)
        c, w = in_shapes[0].channels, args.width
        self.branches = nn.ModuleList([_conv_bn_relu(c, w, 1)] + [nn.Sequential(
            nn.Conv2d(c, w, 3, 1, r, r, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True)) for r in args.rates])
        self.image_pool = _conv_bn_relu(c, w, 1)
        self.project = nn.Sequential(*_conv_bn_relu(w * (len(args.rates) + 2), w, 1), nn.Dropout(0.5))
        self.block = _fcn_block(w, w, args.num_classes, args.dropout)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.image_pool(x.mean((2, 3), keepdim=True)).expand(-1, -1, *x.shape[-2:])
        return self.block(self.project(torch.cat([b(x) for b in self.branches] + [pooled], 1)))

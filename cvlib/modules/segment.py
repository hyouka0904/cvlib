"""Semantic segmentation components: a light FPN decoder head.

:class:`SegHead` takes one or more backbone feature maps (any order, any strides), projects each to
``width`` channels, merges them top-down (upsample + add, as in FPN), refines the finest map with a
3x3 conv and predicts ``num_classes`` logits per pixel. The logits are resized (bilinear) to the input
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

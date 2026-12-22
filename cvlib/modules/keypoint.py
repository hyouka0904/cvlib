"""Keypoint estimation components: a heatmap head.

:class:`KeypointHead` merges one or more backbone feature maps top-down (FPN style, like
:class:`cvlib.modules.segment.SegHead`) to the finest input's stride, refines the result and predicts one heatmap
per keypoint: ``[B, num_keypoints, H / s, W / s]`` with ``s`` the finest input stride (4 for ResNet ``res2``).
Optional ``upsample`` steps (2x bilinear + 3x3 conv) halve the stride each.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args
from cvlib.graph.shapes import Shape


class KeypointHeadArgs(Args):
    num_keypoints: int = Field(17, ge=1, description="Keypoints of the skeleton (set from the dataset by the recipe)")
    width: int = Field(128, ge=8, description="Channels of the merged feature maps")
    upsample: int = Field(0, ge=0, le=3, description="Extra 2x upsampling steps (each halves the heatmap stride)")


def _conv_bn_relu(c_in: int, c_out: int, k: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, k, 1, k // 2, bias=False), nn.BatchNorm2d(c_out),
                         nn.ReLU(inplace=True))


@MODULES.register("KeypointHead", category="head")
class KeypointHead(nn.Module):
    """FPN-style merge of the input maps, 3x3 refine, optional 2x upsampling, 1x1 heatmap predictor.
    Output: heatmaps [B, num_keypoints, H / s, W / s].

    Parameter names: ``lateral.<i>`` (finest first), ``refine``, ``up.<i>``, ``out``."""

    Args = KeypointHeadArgs
    ports_in = "*"
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: KeypointHeadArgs) -> list[Shape]:
        if not in_shapes:
            raise ValueError("KeypointHead needs at least one feature map")
        for s in in_shapes:
            if s.kind != "feature":
                raise ValueError(f"KeypointHead needs feature maps, got {s}")
        stride = min(s.stride for s in in_shapes) / (2 ** args.upsample)
        return [Shape(args.num_keypoints, max(int(stride), 1), kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: KeypointHeadArgs):
        super().__init__()
        self.num_keypoints = args.num_keypoints
        self.order = sorted(range(len(in_shapes)), key=lambda i: in_shapes[i].stride)
        self.lateral = nn.ModuleList(_conv_bn_relu(in_shapes[i].channels, args.width, 1) for i in self.order)
        self.refine = _conv_bn_relu(args.width, args.width, 3)
        self.up = nn.ModuleList(_conv_bn_relu(args.width, args.width, 3) for _ in range(args.upsample))
        self.out = nn.Conv2d(args.width, args.num_keypoints, 1)

    def forward(self, *feats: torch.Tensor) -> torch.Tensor:
        xs = [self.lateral[k](feats[i]) for k, i in enumerate(self.order)]
        y = xs[-1]
        for x in reversed(xs[:-1]):
            y = x + F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        y = self.refine(y)
        for conv in self.up:
            y = conv(F.interpolate(y, scale_factor=2.0, mode="bilinear", align_corners=False))
        return self.out(y)

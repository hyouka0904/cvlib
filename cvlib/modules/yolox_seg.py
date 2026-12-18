"""YOLOX-Seg: the YOLOX head with YOLACT-style prototype masks.

The mask branch follows YOLACT (Bolya et al., "YOLACT: Real-time Instance Segmentation", ICCV 2019):
a small fully convolutional *protonet* predicts ``K`` prototype masks for the whole image, the
detection head predicts ``K`` coefficients per anchor, and an instance's mask is the sigmoid of the
linear combination. Written from the paper for cvlib's graph components.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args, width_field
from cvlib.graph.shapes import Shape
from cvlib.modules.layers import Act, BaseConv
from cvlib.modules.yolox import DenseHeadOutput, YOLOXHead, YOLOXHeadArgs

PROTO_KIND = "proto"


@dataclass
class SegHeadOutput(DenseHeadOutput):
    """:class:`DenseHeadOutput` plus mask coefficients and prototypes.

    ``coefs[i]``: ``[B, K, H_i, W_i]`` (tanh), ``proto``: ``[B, K, Hp, Wp]`` at ``proto_stride``."""

    coefs: list[torch.Tensor]
    proto: torch.Tensor
    proto_stride: int


class MaskProtoArgs(Args):
    hidden: int = width_field(256, description="Channels inside the protonet")
    num_protos: int = Field(32, ge=1, le=256, description="Number of prototype masks (K)")
    act: Act = "silu"


@MODULES.register("MaskProto", category="head")
class MaskProto(nn.Module):
    """YOLACT protonet: three 3x3 convs, 2x upsampling, a 3x3 conv and a 1x1 conv to K prototype masks.

    Takes the finest neck level (stride 8 in YOLOX) and outputs prototypes at half its stride."""

    Args = MaskProtoArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: MaskProtoArgs) -> list[Shape]:
        s = in_shapes[0]
        if s.kind != "feature":
            raise ValueError(f"MaskProto needs a feature map input; got {s}")
        out = s.stride / 2
        if out.denominator != 1:
            raise ValueError(f"MaskProto input stride must be even (prototypes are at half of it); got {s}")
        return [Shape(args.num_protos, out, kind=PROTO_KIND)]

    def __init__(self, in_shapes: list[Shape], args: MaskProtoArgs):
        super().__init__()
        c, h = in_shapes[0].channels, args.hidden
        self.convs = nn.Sequential(
            BaseConv(c, h, 3, 1, act=args.act), BaseConv(h, h, 3, 1, act=args.act), BaseConv(h, h, 3, 1, act=args.act))
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.out = nn.Sequential(BaseConv(h, h, 3, 1, act=args.act), nn.Conv2d(h, args.num_protos, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.up(self.convs(x)))


class YOLOXSegHeadArgs(YOLOXHeadArgs):
    pass


@MODULES.register("YOLOXSegHead", category="head")
class YOLOXSegHead(YOLOXHead):
    """YOLOX decoupled head that also predicts one coefficient per prototype mask for every anchor.

    Inputs: the neck levels from smallest to largest stride, then the :class:`MaskProto` output last."""

    Args = YOLOXSegHeadArgs
    ports_in = "*"
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: YOLOXSegHeadArgs) -> list[Shape]:
        if len(in_shapes) < 2 or in_shapes[-1].kind != PROTO_KIND:
            raise ValueError("YOLOXSegHead needs the neck levels followed by a MaskProto output as its last input")
        if any(s.kind == PROTO_KIND for s in in_shapes[:-1]):
            raise ValueError("YOLOXSegHead takes exactly one MaskProto input, connected last")
        out = YOLOXHead.infer_shape(in_shapes[:-1], args)[0]
        return [Shape(out.channels + in_shapes[-1].channels, out.stride, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: YOLOXSegHeadArgs):
        super().__init__(in_shapes[:-1], args)
        proto = in_shapes[-1]
        self.num_protos = proto.channels
        self.proto_stride = int(proto.stride)
        self.coef_preds = nn.ModuleList(nn.Conv2d(args.hidden, self.num_protos, 1) for _ in in_shapes[:-1])

    def forward(self, *inputs: torch.Tensor) -> SegHeadOutput:
        *feats, proto = inputs
        preds, coefs = [], []
        for k, x in enumerate(feats):
            x = self.stems[k](x)
            cls_out = self.cls_preds[k](self.cls_convs[k](x))
            reg_feat = self.reg_convs[k](x)
            preds.append(torch.cat([self.reg_preds[k](reg_feat), self.obj_preds[k](reg_feat), cls_out], dim=1))
            coefs.append(torch.tanh(self.coef_preds[k](reg_feat)))
        return SegHeadOutput(preds, self.strides, self.num_classes, coefs, proto, self.proto_stride)

"""Head of Rotated FCOS: the FCOS towers with one more regression output, the angle."""

from __future__ import annotations

import math

import torch
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args
from cvlib.graph.shapes import Shape
from cvlib.modules.fcos import FCOSHead, _flatten, _tower


class RotatedFCOSHeadArgs(Args):
    num_classes: int = Field(15, ge=1)
    num_convs: int = Field(4, ge=0, description="Conv + GroupNorm + ReLU layers in each tower")
    gn_groups: int = Field(32, ge=1)
    prior_prob: float = Field(0.01, gt=0, lt=1)


@MODULES.register("RotatedFCOSHead", category="head")
class RotatedFCOSHead(nn.Module):
    """Anchor-free rotated boxes. A point predicts its distances to the four sides **in the frame of the box** and the
    angle. In evaluation the output is [B, N, 5 + classes]: the box (cx, cy, w, h, angle in radians) in input pixels and
    the score of each class (probability times centre-ness). In training it is a dict with ``cls_logits``,
    ``centerness`` (logits), ``boxes``, ``points``, ``strides`` and ``num_per_level``."""

    Args = RotatedFCOSHeadArgs
    ports_in = "*"
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: RotatedFCOSHeadArgs) -> list[Shape]:
        return FCOSHead.infer_shape(in_shapes, args)  # type: ignore[arg-type]

    def __init__(self, in_shapes: list[Shape], args: RotatedFCOSHeadArgs):
        super().__init__()
        ch = in_shapes[0].channels
        self.num_classes = args.num_classes
        self.strides = [float(s.stride) for s in in_shapes]
        self.cls_tower = _tower(ch, args.num_convs, args.gn_groups)
        self.reg_tower = _tower(ch, args.num_convs, args.gn_groups)
        self.cls_logits = nn.Conv2d(ch, args.num_classes, 3, 1, 1)
        self.sides = nn.Conv2d(ch, 4, 3, 1, 1)
        self.angle = nn.Conv2d(ch, 1, 3, 1, 1)
        self.centerness = nn.Conv2d(ch, 1, 3, 1, 1)
        for m in (self.cls_logits, self.sides, self.angle, self.centerness):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)
        nn.init.constant_(self.cls_logits.bias, -math.log((1 - args.prior_prob) / args.prior_prob))
        self.scales = nn.Parameter(torch.ones(len(in_shapes), 2))  # per level: sides, angle

    def forward(self, *feats: torch.Tensor) -> torch.Tensor | dict:
        cls, box, ctr, points, strides = [], [], [], [], []
        for i, (f, s) in enumerate(zip(feats, self.strides)):
            c, r = self.cls_tower(f), self.reg_tower(f)
            cls.append(_flatten(self.cls_logits(c), self.num_classes))
            ctr.append(_flatten(self.centerness(r), 1)[..., 0])
            h, w = f.shape[-2:]
            y, x = torch.meshgrid(torch.arange(h, device=f.device), torch.arange(w, device=f.device), indexing="ij")
            p = (torch.stack([x, y], 2).reshape(-1, 2).float() + 0.5) * s
            left, top, right, bottom = ((_flatten(self.sides(r), 4).float() * self.scales[i, 0]).clamp(-8, 8).exp()
                                        * s).unbind(2)
            a = _flatten(self.angle(r), 1)[..., 0].float() * self.scales[i, 1]
            dx, dy, cos, sin = (right - left) / 2, (bottom - top) / 2, a.cos(), a.sin()
            box.append(torch.stack([p[:, 0] + dx * cos - dy * sin, p[:, 1] + dx * sin + dy * cos, left + right,
                                    top + bottom, a], 2))
            points.append(p)
            strides.append(p.new_full((len(p),), s))
        logits, ctrs, boxes = torch.cat(cls, 1), torch.cat(ctr, 1), torch.cat(box, 1)
        if not self.training:
            return torch.cat([boxes, logits.float().sigmoid() * ctrs.float().sigmoid()[..., None]], 2)
        return {"cls_logits": logits, "centerness": ctrs, "boxes": boxes, "points": torch.cat(points),
                "strides": torch.cat(strides), "num_per_level": [len(p) for p in points]}

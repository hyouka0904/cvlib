"""The network of "A simple yet effective baseline for 3d human pose estimation" (Martinez et al., ICCV 2017)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args
from cvlib.graph.shapes import Shape


class LiftingMLPArgs(Args):
    num_keypoints: int = Field(17, ge=2, description="Keypoints per person (set from the dataset)")
    width: int = Field(1024, ge=8)
    blocks: int = Field(2, ge=1, description="Residual blocks of two linear layers")
    dropout: float = Field(0.5, ge=0.0, lt=1.0)
    max_norm: float = Field(1.0, ge=0.0, description="Largest norm of each weight matrix (0: no limit)")


class _Linear(nn.Linear):
    max_norm = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if self.max_norm:
            w = w * (self.max_norm / w.norm().clamp(min=self.max_norm))
        return F.linear(x, w, self.bias)


@MODULES.register("LiftingMLP", category="head")
class LiftingMLP(nn.Module):
    """2-D keypoints [B, 2, K, 1] -> 3-D keypoints [B, 3, K, 1], both normalised."""

    Args = LiftingMLPArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: LiftingMLPArgs) -> list[Shape]:
        return [Shape(3, in_shapes[0].stride, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: LiftingMLPArgs):
        super().__init__()
        k, w = args.num_keypoints, args.width

        def layer(c_in: int) -> nn.Sequential:
            return nn.Sequential(self._linear(c_in, w, args.max_norm), nn.BatchNorm1d(w), nn.ReLU(True),
                                 nn.Dropout(args.dropout))

        self.stem = layer(2 * k)
        self.blocks = nn.ModuleList(nn.Sequential(layer(w), layer(w)) for _ in range(args.blocks))
        self.out = self._linear(w, 3 * k, args.max_norm)

    @staticmethod
    def _linear(c_in: int, c_out: int, max_norm: float) -> nn.Linear:
        m = _Linear(c_in, c_out)
        m.max_norm = max_norm
        nn.init.kaiming_normal_(m.weight)
        nn.init.zeros_(m.bias)
        return m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.stem(x.flatten(1))
        for b in self.blocks:
            y = y + b(y)
        return self.out(y).view(len(x), 3, -1, 1)

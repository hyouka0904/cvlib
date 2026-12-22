"""Image classification components: global pooling and a linear classifier head.

A classification graph ends in :class:`ClassifierHead`, whose output is a ``[B, num_classes]`` logits
tensor (shape kind ``head_output``). Pooling can be a separate :class:`GlobalPool` node (shape kind
``vector``) or done inside the head, so any backbone feature map can feed the head directly.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args
from cvlib.graph.shapes import Shape

Pool = Literal["avg", "max", "avgmax"]


def _pool(x: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "avg":
        return x.mean((2, 3))
    if kind == "max":
        return x.amax((2, 3))
    return 0.5 * (x.mean((2, 3)) + x.amax((2, 3)))


class GlobalPoolArgs(Args):
    pool: Pool = Field("avg", description="Average, max, or the mean of both over the whole feature map")


@MODULES.register("GlobalPool", category="layer")
class GlobalPool(nn.Module):
    """Global pooling of a feature map ``[B, C, H, W]`` into a vector ``[B, C]``."""

    Args = GlobalPoolArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: GlobalPoolArgs) -> list[Shape]:
        if in_shapes[0].kind != "feature":
            raise ValueError(f"GlobalPool needs a feature map, got {in_shapes[0]}")
        return [Shape(in_shapes[0].channels, in_shapes[0].stride, kind="vector")]

    def __init__(self, in_shapes: list[Shape], args: GlobalPoolArgs):
        super().__init__()
        self.kind = args.pool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _pool(x, self.kind)


class ClassifierHeadArgs(Args):
    num_classes: int = Field(1000, ge=2, description="Number of classes (set from the dataset by the recipe)")
    hidden: int = Field(0, ge=0, description="Width of an extra hidden layer (0: a single linear layer)")
    dropout: float = Field(0.0, ge=0.0, lt=1.0, description="Dropout before the last linear layer")
    pool: Pool = Field("avg", description="Pooling when the input is a feature map (ignored for vectors)")


@MODULES.register("ClassifierHead", category="head")
class ClassifierHead(nn.Module):
    """Linear classifier: (pool) → [hidden layer] → dropout → logits ``[B, num_classes]``.

    Parameter names: ``fc`` (logits), ``hidden`` (optional extra layer)."""

    Args = ClassifierHeadArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: ClassifierHeadArgs) -> list[Shape]:
        if in_shapes[0].kind not in ("feature", "vector"):
            raise ValueError(f"ClassifierHead needs a feature map or a pooled vector, got {in_shapes[0]}")
        return [Shape(args.num_classes, in_shapes[0].stride, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: ClassifierHeadArgs):
        super().__init__()
        self.num_classes = args.num_classes
        self.pool = args.pool
        c = in_shapes[0].channels
        self.hidden = None
        if args.hidden:
            self.hidden = nn.Sequential(nn.Linear(c, args.hidden), nn.ReLU(inplace=True))
            c = args.hidden
        self.drop = nn.Dropout(args.dropout) if args.dropout else nn.Identity()
        self.fc = nn.Linear(c, args.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = _pool(x, self.pool)
        if self.hidden is not None:
            x = self.hidden(x)
        return self.fc(self.drop(x))


def logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
    return F.softmax(logits.float(), dim=-1)

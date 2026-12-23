"""Image embedding for retrieval and metric learning."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args
from cvlib.graph.shapes import Shape


class EmbeddingHeadArgs(Args):
    dim: int = Field(512, ge=2, description="Length of the embedding")
    pool: Literal["avg", "max", "avg+max", "gem"] = Field(
        "avg+max", description="Global pooling; gem: generalised mean with a learned exponent (Radenovic et al., 2018)")
    p: float = Field(3.0, gt=0, description="Initial exponent of gem")


@MODULES.register("EmbeddingHead", category="head")
class EmbeddingHead(nn.Module):
    """Feature map -> global pooling -> linear layer -> embedding [B, dim] of length 1."""

    Args = EmbeddingHeadArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: EmbeddingHeadArgs) -> list[Shape]:
        if in_shapes[0].kind != "feature":
            raise ValueError(f"EmbeddingHead needs a feature map, got {in_shapes[0]}")
        return [Shape(args.dim, in_shapes[0].stride, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: EmbeddingHeadArgs):
        super().__init__()
        self.pool = args.pool
        self.p = nn.Parameter(torch.tensor([float(args.p)])) if args.pool == "gem" else None
        self.embedding = nn.Linear(in_shapes[0].channels, args.dim)
        nn.init.kaiming_normal_(self.embedding.weight, mode="fan_out")
        nn.init.zeros_(self.embedding.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p is not None:
            v = x.float().clamp(min=1e-6).pow(self.p).mean((2, 3)).pow(1 / self.p)
        else:
            v = {"avg": lambda: x.mean((2, 3)), "max": lambda: x.amax((2, 3)),
                 "avg+max": lambda: x.mean((2, 3)) + x.amax((2, 3))}[self.pool]()
        return F.normalize(self.embedding(v).float(), dim=1)

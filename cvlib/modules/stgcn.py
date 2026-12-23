"""ST-GCN (Yan et al., "Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition",
AAAI 2018) for one or more people."""

from __future__ import annotations

import numpy as np
import torch
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args
from cvlib.graph.shapes import Shape

LAYERS = ((1, 1), (1, 1), (1, 1), (1, 1), (2, 2), (2, 1), (2, 1), (4, 2), (4, 1), (4, 1))  # width factor, stride


class STGCNArgs(Args):
    keypoints: int = Field(17, ge=2, description="Keypoints per person (set from the dataset)")
    persons: int = Field(2, ge=1, description="People per sample (set by the task)")
    edges: list[list[int]] = Field(default_factory=list, description="Joined keypoints (set from the dataset)")
    width: int = Field(64, ge=8)
    layers: int = Field(10, ge=1, le=10, description="First layers of the ten in the paper")
    kernel: int = Field(9, ge=1, description="Temporal kernel size (odd)")
    dropout: float = Field(0.0, ge=0.0, lt=1.0)


def hop_distances(k: int, edges: list[list[int]]) -> np.ndarray:
    d = np.full((k, k), np.inf)
    np.fill_diagonal(d, 0)
    for a, b in edges:
        d[a, b] = d[b, a] = 1
    for m in range(k):
        d = np.minimum(d, d[:, m:m + 1] + d[m:m + 1])
    return d


def spatial_partition(k: int, edges: list[list[int]]) -> np.ndarray:
    """Adjacency ``[3, K, K]``, normalised by the degree: a point itself and neighbours as far from the centre of the
    skeleton, neighbours nearer to it, neighbours farther from it. The centre is the point with the smallest largest
    distance to the others."""
    dist = hop_distances(k, edges)
    reach = np.where(np.isfinite(dist), dist, k)
    centre = reach[int(np.lexsort((reach.sum(1), reach.max(1)))[0])]
    adj = (dist <= 1).astype(np.float64)
    adj = adj / adj.sum(0, keepdims=True)
    same, near, far = (np.where(m, adj, 0) for m in (centre[:, None] == centre[None], centre[:, None] < centre[None],
                                                     centre[:, None] > centre[None]))
    return np.stack([same, near, far]).astype(np.float32)


class _Layer(nn.Module):
    def __init__(self, c_in: int, c: int, parts: int, k: int, s: int, residual: bool, drop: float) -> None:
        super().__init__()
        self.gcn = nn.Conv2d(c_in, c * parts, 1)
        self.tcn = nn.Sequential(nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.Conv2d(c, c, (k, 1), (s, 1), (k // 2, 0)),
                                 nn.BatchNorm2d(c), nn.Dropout(drop))
        self.parts, self.keep = parts, residual and c_in == c and s == 1
        self.residual = None
        if residual and not self.keep:
            self.residual = nn.Sequential(nn.Conv2d(c_in, c, 1, (s, 1)), nn.BatchNorm2d(c))

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        n, _, t, v = x.shape
        y = torch.einsum("npctv,pvw->nctw", self.gcn(x).view(n, self.parts, -1, t, v), adj)
        y = self.tcn(y)
        if self.keep:
            y = y + x
        elif self.residual is not None:
            y = y + self.residual(x)
        return torch.relu(y)


@MODULES.register("STGCN", category="backbone")
class STGCN(nn.Module):
    """Sequences [B, C, T, persons * K] -> vector [B, width * 4], averaged over time, keypoints and people, who share
    all weights."""

    Args = STGCNArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: STGCNArgs) -> list[Shape]:
        bad = [e for e in args.edges if len(e) != 2 or not all(0 <= v < args.keypoints for v in e)]
        if bad:
            raise ValueError(f"edge {bad[0]} does not join two of the {args.keypoints} keypoints")
        return [Shape(args.width * LAYERS[args.layers - 1][0], 1, kind="vector")]

    def __init__(self, in_shapes: list[Shape], args: STGCNArgs):
        super().__init__()
        c_in, self.persons, self.k = in_shapes[0].channels, args.persons, args.keypoints
        self.register_buffer("adj", torch.from_numpy(spatial_partition(args.keypoints, args.edges)))
        self.data_bn = nn.BatchNorm1d(c_in * args.keypoints)
        self.layers, c = nn.ModuleList(), c_in
        for i, (f, s) in enumerate(LAYERS[:args.layers]):
            self.layers.append(_Layer(c, args.width * f, 3, args.kernel, s, i > 0, args.dropout))
            c = args.width * f
        self.importance = nn.ParameterList(nn.Parameter(torch.ones_like(self.adj)) for _ in self.layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, _ = x.shape
        x = x.view(b, c, t, self.persons, self.k).permute(0, 3, 1, 4, 2).reshape(b * self.persons, c * self.k, t)
        x = self.data_bn(x).view(b * self.persons, c, self.k, t).transpose(2, 3)
        for layer, w in zip(self.layers, self.importance):
            x = layer(x, self.adj * w)
        return x.mean((2, 3)).view(b, self.persons, -1).mean(1)

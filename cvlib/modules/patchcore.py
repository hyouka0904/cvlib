"""PatchCore (Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022).

Patch features of a pretrained backbone are compared with a memory bank of features from normal images only. Nothing is
trained by gradient descent; :meth:`PatchCoreHead.fit` fills the bank.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args
from cvlib.graph.shapes import Shape


class PatchCoreHeadArgs(Args):
    dim: int = Field(1024, ge=8, description="Length of a patch feature")
    patch: int = Field(3, ge=1, description="Neighbourhood that is pooled around each position (odd)")
    bank_size: int = Field(0, ge=0, description="Features in the memory bank (set when the bank is filled)")


@MODULES.register("PatchCoreHead", category="head")
class PatchCoreHead(nn.Module):
    """Two or more backbone maps -> distance of every patch to the nearest normal patch, [B, 1, H, W] at the
    resolution of the first map. Without a bank the output is the patch features [B, dim, H, W]."""

    Args = PatchCoreHeadArgs
    ports_in = "*"
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: PatchCoreHeadArgs) -> list[Shape]:
        if any(s.kind != "feature" for s in in_shapes):
            raise ValueError("PatchCoreHead needs feature maps")
        if args.patch % 2 == 0:
            raise ValueError("patch must be odd")
        return [Shape(1, in_shapes[0].stride, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: PatchCoreHeadArgs):
        super().__init__()
        self.dim, self.patch = args.dim, args.patch
        self.register_buffer("bank", torch.zeros(args.bank_size, args.dim))

    def _load_from_state_dict(self, state_dict, prefix, *args):  # noqa: ANN001, ANN002, ANN202
        bank = state_dict.get(f"{prefix}bank")
        if bank is not None and bank.ndim == 2 and bank.shape[1] == self.bank.shape[1]:  # a bank has any length
            self.bank = self.bank.new_zeros(bank.shape)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def features(self, maps: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Every patch's neighbourhood, pooled to ``dim`` values per map and then over the maps."""
        b, _, h, w = maps[0].shape
        out = []
        for m in maps:
            u = F.unfold(m.float(), self.patch, padding=self.patch // 2)  # [B, C * patch^2, H * W]
            v = F.adaptive_avg_pool1d(u.transpose(1, 2), self.dim).transpose(1, 2).reshape(b, self.dim, *m.shape[2:])
            if v.shape[2:] != (h, w):
                v = F.interpolate(v, size=(h, w), mode="bilinear", align_corners=False)
            out.append(v)
        stacked = torch.stack(out, 2).permute(0, 3, 4, 1, 2).reshape(b * h * w, 1, -1)  # dim x maps, side by side
        return F.adaptive_avg_pool1d(stacked, self.dim).reshape(b, h, w, self.dim).permute(0, 3, 1, 2)

    def forward(self, *maps: torch.Tensor) -> torch.Tensor:
        f = self.features(maps)
        if not len(self.bank):
            return f
        b, _, h, w = f.shape
        flat = f.permute(0, 2, 3, 1).reshape(-1, self.dim)
        near = [torch.cdist(part, self.bank).amin(1) for part in flat.split(2048)]
        return torch.cat(near).reshape(b, 1, h, w)

    def fit(self, features: torch.Tensor, ratio: float, seed: int = 0) -> None:
        self.bank = coreset(features, max(1, round(len(features) * ratio)), seed)


def coreset(x: torch.Tensor, n: int, seed: int = 0, proj: int = 128, starts: int = 10) -> torch.Tensor:
    """``n`` rows of ``x`` chosen greedily so that every row is near a chosen one (minimax facility location). As in the
    authors' code, distances are measured after a random projection and begin from a few random rows."""
    if n >= len(x):
        return x.clone()
    g = torch.Generator().manual_seed(seed)
    z = x @ (torch.randn(x.shape[1], proj, generator=g).to(x) / proj ** 0.5) if x.shape[1] > proj else x
    first = torch.randperm(len(x), generator=g)[:starts].to(x.device)
    dist = torch.cdist(z, z[first]).mean(1)
    chosen = []
    for _ in range(n):
        i = int(dist.argmax())
        chosen.append(i)
        dist = torch.minimum(dist, (z - z[i]).pow(2).sum(1).sqrt())
    return x[torch.tensor(chosen, device=x.device)].clone()

"""PSNR, SSIM and LPIPS of rendered pictures. For the evaluation, and for the user's own training code."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

BEST_PSNR = 100.0  # of two equal pictures, where the formula gives infinity
LPIPS_NETS = ("alex", "vgg")


def _batch(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    if a.shape != b.shape:
        raise ValueError(f"the pictures have different shapes: {tuple(a.shape)} and {tuple(b.shape)}")
    if a.dim() == 3:
        a, b = a[None], b[None]
    if a.dim() != 4 or a.shape[1] != 3:
        raise ValueError(f"pictures are [B, 3, H, W], not {tuple(a.shape)}")
    return a, b


def psnr(a: Tensor, b: Tensor) -> Tensor:
    """``[B]`` in dB, of pictures ``[B, 3, H, W]`` from 0 to 1."""
    a, b = _batch(a, b)
    mse = ((a - b) ** 2).flatten(1).mean(1)
    return (-10 * torch.log10(mse.clamp(min=1e-20))).clamp(max=BEST_PSNR)


def ssim(a: Tensor, b: Tensor, padded: bool = False) -> Tensor:
    """``[B]``: Wang et al. (2004), Gaussian window of 11 pixels with sigma 1.5, each colour by itself. Only windows
    that lie in the picture count, as in TensorFlow and scikit-image; ``padded``: also those that hang over the edge,
    filled with black, as in the code of 3-D Gaussian Splatting."""
    a, b = _batch(a, b)
    if min(a.shape[-2:]) < 11:
        raise ValueError("SSIM needs pictures of at least 11 x 11 pixels")
    x = torch.arange(11, dtype=a.dtype, device=a.device) - 5
    g = torch.exp(-(x**2) / (2 * 1.5**2))
    g = (g / g.sum()).expand(3, 1, 11)
    pad = 5 if padded else 0

    def blur(t: Tensor) -> Tensor:
        return F.conv2d(F.conv2d(t, g[..., None], padding=(pad, 0), groups=3), g[:, :, None], padding=(0, pad),
                        groups=3)

    ma, mb = blur(a), blur(b)
    va, vb, vab = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * ma * mb + c1) * (2 * vab + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return s.flatten(1).mean(1)


class LPIPS(nn.Module):
    """Zhang et al. (2018), version 0.1. ``net``: ``vgg`` (most papers on new views) or ``alex``. Its weights are
    downloaded at the first use: the network's from torchvision, the linear layers' from the authors (BSD-2-Clause)."""

    CUTS = {"alex": (2, 5, 8, 10, 12), "vgg": (4, 9, 16, 23, 30)}
    CHANNELS = {"alex": (64, 192, 384, 256, 256), "vgg": (64, 128, 256, 512, 512)}

    def __init__(self, net: str = "vgg", weights: bool = True) -> None:
        super().__init__()
        from torchvision.models import alexnet, vgg16

        if net not in LPIPS_NETS:
            raise ValueError(f"LPIPS has the networks {' and '.join(LPIPS_NETS)}, not {net}")
        full = {"alex": alexnet, "vgg": vgg16}[net](weights=None)
        if weights:
            from cvlib.weights.download import fetch
            from cvlib.weights.legacy import read_checkpoint

            full.load_state_dict(read_checkpoint(fetch(f"lpips_{net}_backbone")))
        layers = list(full.features)
        cuts = self.CUTS[net]
        self.slices = nn.ModuleList(nn.Sequential(*layers[i:j]) for i, j in zip((0, *cuts[:-1]), cuts))
        for m in self.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = False
        self.lins = nn.ModuleList(nn.Conv2d(c, 1, 1, bias=False) for c in self.CHANNELS[net])
        if weights:
            self.load_lins(read_checkpoint(fetch(f"lpips_{net}_linear")))
        self.register_buffer("shift", torch.tensor([-0.030, -0.088, -0.188])[None, :, None, None], persistent=False)
        self.register_buffer("scale", torch.tensor([0.458, 0.448, 0.450])[None, :, None, None], persistent=False)
        self.eval().requires_grad_(False)

    def load_lins(self, state: dict[str, Tensor]) -> None:
        self.lins.load_state_dict({f"{i}.weight": state[f"lin{i}.model.1.weight"] for i in range(5)})

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        """``[B]``, of pictures from 0 to 1."""
        a, b = _batch(a, b)
        x, y = (((t * 2 - 1) - self.shift) / self.scale for t in (a, b))
        out = x.new_zeros(len(x))
        for part, lin in zip(self.slices, self.lins):
            x, y = part(x), part(y)
            p, q = (t / (t.pow(2).sum(1, keepdim=True).sqrt() + 1e-10) for t in (x, y))
            out = out + lin((p - q) ** 2).mean((2, 3))[:, 0]
        return out


@lru_cache(maxsize=2)
def kept(net: str, device: str) -> LPIPS:
    return LPIPS(net).to(device)


def lpips(a: Tensor, b: Tensor, net: str = "vgg") -> Tensor:
    """``[B]``: how different two pictures look (0: the same)."""
    return kept(net, str(a.device))(a.float(), b.float())


def to_tensor(image: Any) -> Tensor:
    """RGB bytes ``[H, W, 3]`` to ``[1, 3, H, W]`` from 0 to 1."""
    return torch.from_numpy(image.copy()).permute(2, 0, 1)[None].float() / 255

"""A small NeRF (Mildenhall et al., 2020) for a scene of cvlib: positions are looked up in a pyramid of three planes
instead of a large network, so that a small scene also trains without a GPU. A place to start from, not a baseline to
compare with.

    cvlib scene practice                      # a made-up scene with exact cameras
    cvlib modules add examples/scenes/nerf.py
    cvlib train examples/scenes/nerf.yaml     # or queue it, in the interface or with cvlib queue add
"""

import torch
import torch.nn.functional as F
from torch import nn

from cvlib.scene.experiment import SceneExperiment


class Nerf(SceneExperiment):
    def __init__(self, features=8, width=48, size=96, samples=48, near=0.5, far=8.0, radius=2.5, rays=512):
        """``near``, ``far``: where along a ray something can be; ``radius``: half the side of the box that holds the
        scene around (0, 0, 0); all in the unit of the scene."""
        super().__init__()
        self.samples, self.near, self.far, self.radius, self.count = samples, near, far, radius, rays
        self.planes = nn.ParameterList(nn.Parameter(0.1 * torch.randn(3, features, s, s)) for s in (size // 4, size))
        self.density = nn.Sequential(nn.Linear(2 * features, width), nn.ReLU(), nn.Linear(width, 1 + width))
        self.color = nn.Sequential(nn.Linear(width + 3, width), nn.ReLU(), nn.Linear(width, 3))
        self.background = nn.Parameter(torch.zeros(3))

    def field(self, x, d):
        """Density ``[N]`` and colour ``[N, 3]`` at points seen from a direction."""
        x = x / self.radius
        inside = (x.abs() <= 1).all(-1)
        uv = torch.stack([x[:, [0, 1]], x[:, [0, 2]], x[:, [1, 2]]])[:, None]  # [3, 1, N, 2]
        f = torch.cat([F.grid_sample(p, uv, align_corners=True)[:, :, 0].sum(0)
                       for p in self.planes]).T
        h = self.density(f)
        return F.softplus(h[:, 0] - 1) * inside, torch.sigmoid(self.color(torch.cat([h[:, 1:], d], 1)))

    def render_rays(self, origins, directions):
        n, k = len(origins), self.samples
        edges = torch.linspace(self.near, self.far, k + 1, device=origins.device)
        shift = torch.rand(n, k, device=origins.device) if self.training else 0.5
        t = edges[:-1] + (edges[1:] - edges[:-1]) * shift
        t = t.expand(n, k)
        x = origins[:, None] + t[..., None] * directions[:, None]
        density, color = self.field(x.reshape(-1, 3), directions[:, None].expand(n, k, 3).reshape(-1, 3))
        alpha = 1 - torch.exp(-density.view(n, k) * (self.far - self.near) / k)
        clear = torch.cumprod(1 - alpha + 1e-10, 1)
        weight = alpha * torch.cat([torch.ones_like(clear[:, :1]), clear[:, :-1]], 1)
        return (weight[..., None] * color.view(n, k, 3)).sum(1) + clear[:, -1:] * torch.sigmoid(self.background)

    def training_step(self, batch):
        rays = self.rays(self.count)
        return ((self.render_rays(rays.origins, rays.directions) - rays.colors) ** 2).mean()

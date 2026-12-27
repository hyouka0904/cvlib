"""Own experiments for cvlib: what is no built-in task (docs/en/features/own-training.md).

    cvlib modules add examples/own_training/curves.py
    cvlib train examples/own_training/fit_picture.yaml
"""

import torch
from torch import nn

from cvlib.experiment import Experiment, resize_parameter


def picture(size):
    """The picture to learn: rings on a coloured ground, places ``[N, 2]`` and colours ``[N, 3]``."""
    line = torch.linspace(-1, 1, size)
    y, x = torch.meshgrid(line, line, indexing="ij")
    rings = (torch.sin(12 * (x ** 2 + y ** 2).sqrt()) + 1) / 2
    return torch.stack([x, y], -1).view(-1, 2), torch.stack([rings, (x + 1) / 2, (y + 1) / 2], -1).view(-1, 3)


def psnr(a, b):
    return -10 * torch.log10(((a - b) ** 2).mean())


class FitPicture(Experiment):
    """A small network that turns a place into a colour: a picture as a function, the idea behind NeRF."""

    metrics = {"psnr": "higher"}

    def __init__(self, width=64, waves=6, size=48):
        super().__init__()
        self.waves, self.size = waves, size
        self.net = nn.Sequential(nn.Linear(4 * waves, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, 3), nn.Sigmoid())

    def forward(self, xy):
        waves = [f(2 ** k * xy) for k in range(self.waves) for f in (torch.sin, torch.cos)]
        return self.net(torch.cat(waves, -1))

    def dataset(self, split, data):
        return torch.utils.data.TensorDataset(*picture(self.size if split == "train" else self.size + 13))

    def training_step(self, batch):
        xy, colour = batch
        return ((self(xy) - colour) ** 2).mean()

    def evaluate(self, loader):
        made, true = zip(*[(self(xy), colour) for xy, colour in loader], strict=True)
        made, true = torch.cat(made), torch.cat(true)
        side = round(len(made) ** 0.5)
        both = torch.cat([made.view(side, side, 3), true.view(side, side, 3)], 1)
        return {"psnr": psnr(made, true),
                "images": [{"name": "learned and true", "image": both, "score": psnr(made, true)}]}


class Blobs(Experiment):
    """The same picture as a sum of coloured blobs. Blobs are added where the error is large and removed when they
    fade, the idea behind Gaussian Splatting: the number of parameters changes during the training."""

    metrics = {"psnr": "higher", "blobs": "lower"}

    def __init__(self, blobs=60, most=240, size=32):
        super().__init__()
        self.most, self.size = most, size
        self.place = nn.Parameter(torch.rand(blobs, 2) * 2 - 1)
        self.log_size = nn.Parameter(torch.full((blobs, 1), -1.5))
        self.colour = nn.Parameter(torch.rand(blobs, 3))

    def forward(self, xy):
        distance = ((xy[:, None] - self.place[None]) ** 2).sum(-1)
        return torch.exp(-distance / (2 * self.log_size.exp()[:, 0] ** 2)) @ self.colour

    def optimizers(self):
        return {"places": torch.optim.Adam([self.place, self.log_size], 0.01),
                "colours": torch.optim.Adam([self.colour], 0.02)}

    def training_step(self, batch, optimizer):  # no dataset: the batch is None
        xy, colour = (v.to(self.place.device) for v in picture(self.size))
        return ((self(xy) - colour) ** 2).mean()

    def after_step(self, optimizers):
        if self.run.step % 50 or self.run.progress > 0.8:
            return
        strong = self.colour.abs().amax(1)
        keep = torch.arange(len(strong), device=strong.device)[strong > 0.02]
        grow = strong.topk(min(20, self.most - len(keep))).indices if len(keep) < self.most else keep[:0]
        source = torch.cat([keep, torch.full_like(grow, -1)])
        near = self.place[grow] + 0.1 * torch.randn_like(self.place[grow])
        for name, param, new in (("places", self.place, near), ("places", self.log_size, self.log_size[grow] - 0.5),
                                 ("colours", self.colour, self.colour[grow] * 0.2)):
            resize_parameter(optimizers[name], param, torch.cat([param[keep], new]), source)

    def evaluate(self, loader):
        xy, true = (v.to(self.place.device) for v in picture(self.size))
        made = self(xy)
        return {"psnr": psnr(made, true), "blobs": len(self.place),
                "images": [{"name": "blobs", "image": made.view(self.size, self.size, 3).clamp(0, 1)}],
                "files": {"blobs.csv": "\n".join(",".join(f"{v:.4f}" for v in row) for row in
                                                 torch.cat([self.place, self.colour], 1).tolist()).encode()}}

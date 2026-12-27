"""Own modules for cvlib: plain PyTorch, nothing of cvlib in it (docs/en/features/own-modules.md).

    cvlib modules add examples/own_modules/blocks.py
"""

import torch
from torch import nn


class ChannelGate(nn.Module):
    """Weights every channel by its average over the image."""

    def __init__(self, channels, reduction=16):  # ``channels`` is taken from the input
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.gate = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.ReLU(),
                                  nn.Conv2d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.gate(x.mean((2, 3), keepdim=True))


class DownBlock(nn.Module):
    """Halves the size; ``out_channels`` has to be set in the editor."""

    def __init__(self, in_channels: int, out_channels: int, depth: int = 1):
        super().__init__()
        self.down = nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.body = nn.Sequential(*[
            nn.Sequential(nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU())
            for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(torch.relu(self.norm(self.down(x))))


class Pyramid(nn.Module):
    """A backbone with three outputs; a ``Pick`` component chooses one of them."""

    def __init__(self, in_channels: int, width: int = 16):
        super().__init__()
        self.p1 = DownBlock(in_channels, width)
        self.p2 = DownBlock(width, width * 2)
        self.p3 = DownBlock(width * 2, width * 4)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        a = self.p1(x)
        b = self.p2(a)
        return [a, b, self.p3(b)]


class PoolHead(nn.Module):
    """A classification head: ``[B, num_classes]`` scores, as cvlib's ``ClassifierHead`` gives them."""

    def __init__(self, in_channels: int, num_classes: int = 10):  # ``num_classes`` is set from the dataset
        super().__init__()
        self.fc = nn.Linear(in_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.mean((2, 3)))

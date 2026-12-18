"""Exponential moving average of model weights."""

from __future__ import annotations

import copy
import math

import torch
from torch import nn


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.9999, ramp: float = 2000.0, updates: int = 0) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.ramp = ramp
        self.updates = updates

    def current_decay(self) -> float:
        return self.decay * (1 - math.exp(-self.updates / self.ramp))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.current_decay()
        msd = model.state_dict()
        seen: set[int] = set()  # a tensor shared by several modules appears under several names
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point and v.data_ptr() not in seen:
                seen.add(v.data_ptr())
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)

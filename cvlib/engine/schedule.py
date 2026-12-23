"""Learning-rate schedules, evaluated per optimizer step."""

from __future__ import annotations

import math


class WarmupCosine:
    """Quadratic warmup, cosine decay, then a constant tail at the minimum
    learning rate for the final no-augmentation steps (YOLOX "yoloxwarmcos")."""

    def __init__(self, base_lr: float, total_steps: int, warmup_steps: int, no_aug_steps: int = 0,
                 min_lr_ratio: float = 0.05, warmup_lr_start: float = 0.0) -> None:
        self.base_lr = base_lr
        self.total = max(total_steps, 1)
        self.warmup = warmup_steps
        self.no_aug = no_aug_steps
        self.min_lr = base_lr * min_lr_ratio
        self.warmup_start = warmup_lr_start

    def __call__(self, step: int) -> float:
        if step < self.warmup:
            return (self.base_lr - self.warmup_start) * (step / max(self.warmup, 1)) ** 2 + self.warmup_start
        if step >= self.total - self.no_aug:
            return self.min_lr
        span = max(self.total - self.warmup - self.no_aug, 1)
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * (step - self.warmup) / span))


class WarmupConstant:
    """Linear warmup to ``base_lr`` and then a constant learning rate (RT-DETR v1 recipe)."""

    def __init__(self, base_lr: float, warmup_steps: int = 0) -> None:
        self.base_lr = base_lr
        self.warmup = warmup_steps

    def __call__(self, step: int) -> float:
        if step < self.warmup:
            return self.base_lr * (step + 1) / self.warmup
        return self.base_lr


class ExponentialDecay:
    """``base_lr * gamma ** (step / decay_steps)``."""

    def __init__(self, base_lr: float, gamma: float, decay_steps: int) -> None:
        self.base_lr, self.gamma, self.steps = base_lr, gamma, max(decay_steps, 1)

    def __call__(self, step: int) -> float:
        return self.base_lr * self.gamma ** (step / self.steps)


class WarmupMultiStep:
    """Linear warmup from ``warmup_factor * base_lr``, then multiply by ``gamma`` at each milestone step
    (torchvision / Detectron "steps" schedule)."""

    def __init__(self, base_lr: float, milestones: list[int], gamma: float = 0.1, warmup_steps: int = 0,
                 warmup_factor: float = 0.001) -> None:
        self.base_lr = base_lr
        self.milestones = sorted(int(m) for m in milestones)
        self.gamma = gamma
        self.warmup = warmup_steps
        self.warmup_factor = warmup_factor

    def __call__(self, step: int) -> float:
        lr = self.base_lr * self.gamma ** sum(step >= m for m in self.milestones)
        if step < self.warmup:
            alpha = step / self.warmup
            lr *= self.warmup_factor * (1 - alpha) + alpha
        return lr


class WarmupPoly:
    """Linear warmup from ``warmup_factor * base_lr``, then ``(1 - t) ** power`` down to ``min_lr_ratio * base_lr``
    (DeepLab: power 0.9 without warmup; the one-cycle schedule of RAFT: power 1 after a warmup of 5 %)."""

    def __init__(self, base_lr: float, total_steps: int, power: float = 0.9, warmup_steps: int = 0,
                 warmup_factor: float = 0.04, min_lr_ratio: float = 0.0) -> None:
        self.base_lr, self.total, self.power = base_lr, max(total_steps, 1), power
        self.warmup, self.factor, self.min_ratio = warmup_steps, warmup_factor, min_lr_ratio

    def __call__(self, step: int) -> float:
        if step < self.warmup:
            return self.base_lr * (self.factor + (1 - self.factor) * step / self.warmup)
        t = min(1.0, (step - self.warmup) / max(self.total - self.warmup, 1))
        return self.base_lr * (self.min_ratio + (1 - self.min_ratio) * (1 - t) ** self.power)


class WarmupFlatCosine:
    """Linear warmup from ``warmup_factor * base_lr``, constant until ``flat_steps``, then cosine decay to
    ``min_lr_ratio * base_lr`` at ``total_steps`` (MMDetection's RTMDet schedule: LinearLR + CosineAnnealingLR
    over the second half of training)."""

    def __init__(self, base_lr: float, total_steps: int, flat_steps: int, warmup_steps: int = 0,
                 warmup_factor: float = 1e-5, min_lr_ratio: float = 0.05) -> None:
        self.base_lr = base_lr
        self.total = max(total_steps, 1)
        self.flat = flat_steps
        self.warmup = warmup_steps
        self.warmup_factor = warmup_factor
        self.min_lr = base_lr * min_lr_ratio

    def __call__(self, step: int) -> float:
        if step >= self.flat:
            t = min(step - self.flat, self.total - self.flat) / max(self.total - self.flat, 1)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * t))
        else:
            lr = self.base_lr
        if step < self.warmup:
            lr *= self.warmup_factor + (1 - self.warmup_factor) * step / self.warmup
        return lr

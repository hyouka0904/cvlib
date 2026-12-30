"""Model size and speed measurement.

Rules (docs/en/PLAN.md#metrics): batch 1, the model's own input size (square, 640 by
default; a keypoint crop or an action window is not square), warm-up before
timing, and the postprocess (including NMS) is part of the measured latency so
NMS-free DETRs and NMS-based YOLOs are compared fairly.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch.utils.flop_counter import FlopCounterMode


@dataclass
class SpeedResult:
    device: str
    dtype: str
    size: int | list[int]  # side of a square input, or [width, height]
    warmup: int
    iters: int
    latency_ms: float  # mean, model + postprocess
    latency_p50_ms: float
    latency_p90_ms: float
    model_ms: float  # mean, network only
    fps: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


@torch.no_grad()
def count_flops(detector: torch.nn.Module, size: int | tuple[int, int] | torch.Tensor = 640) -> int:
    """Floating-point operations of one forward pass (multiply-add = 2 FLOPs), batch 1.

    Counted with ``torch.utils.flop_counter`` (convolutions, matrix products,
    attention). Element-wise ops and ``grid_sample`` are not counted, matching
    the usual thop / fvcore convention for detection papers. ``size``: side, (height, width), or an example input
    of a model that does not take one image.
    """
    device = next(detector.parameters()).device
    if isinstance(size, torch.Tensor):
        x = size.to(device)
    else:
        h, w = (size, size) if isinstance(size, int) else size
        x = torch.zeros(1, 3, h, w, device=device)
    was_training = detector.training
    detector.eval()
    # nn.MultiheadAttention takes an uncounted fused fast path in eval mode; switching only the
    # attention modules to train mode computes the same operations through counted kernels
    # (their dropout is 0 here) without touching BatchNorm statistics
    mha = [m for m in detector.modules() if isinstance(m, torch.nn.MultiheadAttention)]
    for m in mha:
        m.train()
    try:
        with FlopCounterMode(display=False) as counter:
            detector.model(detector.normalize(x))
    finally:
        detector.train(was_training)
    return int(counter.get_total_flops())


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def measure_speed(detector: torch.nn.Module, size: int | tuple[int, int] | torch.Tensor = 640, warmup: int = 100,
                  iters: int = 1000, half: bool = False) -> SpeedResult:
    """Batch-1 latency of preprocessing-free inference: normalize + network + postprocess."""
    device = next(detector.parameters()).device
    detector.eval()
    dtype = torch.float16 if half and device.type == "cuda" else torch.float32
    model = detector.half() if dtype == torch.float16 else detector
    if isinstance(size, torch.Tensor):
        x = size.to(device, dtype)
        size = (int(x.shape[-2]), int(x.shape[-1]))
    else:
        h, w = (size, size) if isinstance(size, int) else size
        x = torch.rand(1, 3, h, w, device=device, dtype=dtype) * 255
    post = model.postprocess or (lambda out: out)
    for _ in range(warmup):
        post(model.model(model.normalize(x)))
    _sync(device)
    totals, nets = [], []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = model.model(model.normalize(x))
        _sync(device)
        t1 = time.perf_counter()
        post(out)
        _sync(device)
        t2 = time.perf_counter()
        totals.append((t2 - t0) * 1000)
        nets.append((t1 - t0) * 1000)
    if dtype == torch.float16:
        detector.float()
    ordered = sorted(totals)
    mean = sum(totals) / len(totals)
    return SpeedResult(
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        dtype=str(dtype).replace("torch.", ""), size=size if isinstance(size, int) else [size[1], size[0]],
        warmup=warmup, iters=iters,
        latency_ms=round(mean, 3), latency_p50_ms=round(ordered[len(ordered) // 2], 3),
        latency_p90_ms=round(ordered[math.ceil(len(ordered) * 0.9) - 1], 3),
        model_ms=round(sum(nets) / len(nets), 3), fps=round(1000.0 / mean, 1),
    )

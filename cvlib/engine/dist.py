"""Distributed helpers. Multi-GPU (DDP) is supported on Linux only; Windows runs single-GPU."""

from __future__ import annotations

import os
import sys
from typing import Any

import torch
import torch.distributed as dist


def world_size() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def is_main() -> bool:
    return rank() == 0


def init_from_env() -> tuple[int, int]:
    """Initialise the process group from torchrun's environment, if present.

    Returns ``(rank, local_rank)``. NCCL is used for CUDA on Linux, gloo
    otherwise (CPU, used by tests).
    """
    ws = int(os.environ.get("WORLD_SIZE", "1"))
    if ws <= 1:
        return 0, 0
    use_cuda = torch.cuda.is_available()
    if sys.platform == "win32" and use_cuda:
        raise RuntimeError("multi-GPU training is supported on Linux only; run a single process on Windows")
    backend = "nccl" if use_cuda else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if use_cuda:
        torch.cuda.set_device(local_rank)
    return dist.get_rank(), local_rank


def all_gather_objects(obj: Any) -> list[Any]:
    if world_size() == 1:
        return [obj]
    out: list[Any] = [None] * world_size()
    dist.all_gather_object(out, obj)
    return out


def all_reduce_mean(t: torch.Tensor) -> torch.Tensor:
    if world_size() == 1:
        return t
    t = t.clone()
    dist.all_reduce(t)
    return t / world_size()

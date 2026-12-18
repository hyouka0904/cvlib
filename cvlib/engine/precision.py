"""Automatic mixed-precision selection based on the device."""

from __future__ import annotations

import contextlib

import torch


def resolve_amp(mode: str, device: torch.device) -> torch.dtype | None:
    """Return the autocast dtype for ``mode`` ("auto" | "bf16" | "fp16" | "fp32"), or None for fp32."""
    if mode == "fp32" or device.type != "cuda":
        if mode in ("bf16", "fp16") and device.type != "cuda":
            return None  # mixed precision is only used on CUDA
        return None
    if mode == "bf16":
        return torch.bfloat16
    if mode == "fp16":
        return torch.float16
    if mode == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    raise ValueError(f"unknown amp mode '{mode}'")


def autocast(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)

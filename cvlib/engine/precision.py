"""Automatic mixed-precision selection based on the device."""

from __future__ import annotations

import contextlib

import torch


def resolve_amp(mode: str, device: torch.device) -> torch.dtype | None:
    """Return the autocast dtype for ``mode`` ("auto" | "bf16" | "fp16" | "fp32"), or None for fp32."""
    if mode not in ("auto", "bf16", "fp16", "fp32"):
        raise ValueError(f"unknown amp mode '{mode}' (expected 'auto', 'bf16', 'fp16' or 'fp32')")
    if mode == "fp32" or device.type != "cuda":  # mixed precision is only used on CUDA
        return None
    if mode == "auto":
        mode = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return torch.bfloat16 if mode == "bf16" else torch.float16


def autocast(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)

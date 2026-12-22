"""DataLoader helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler


def _stack(images: list[np.ndarray], metas: list[dict[str, Any]]) -> torch.Tensor:
    """Stack CHW images; images of different sizes are padded bottom-right with each sample's ``pad_value``."""
    shapes = {im.shape for im in images}
    if len(shapes) == 1:
        return torch.from_numpy(np.stack(images))
    h = max(im.shape[1] for im in images)
    w = max(im.shape[2] for im in images)
    out = np.empty((len(images), images[0].shape[0], h, w), dtype=images[0].dtype)
    for i, (im, meta) in enumerate(zip(images, metas)):
        out[i] = np.asarray(meta.get("pad_value", 114.0), dtype=out.dtype).reshape(-1, 1, 1)
        out[i, :, : im.shape[1], : im.shape[2]] = im
    return torch.from_numpy(out)


def collate(batch: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]]):
    images = _stack([b[0] for b in batch], [b[3] for b in batch])
    targets = [{"boxes": torch.from_numpy(np.asarray(b[1], np.float32)).reshape(-1, 4),
                "labels": torch.from_numpy(np.asarray(b[2], np.int64))} for b in batch]
    metas = [b[3] for b in batch]
    if batch and "masks" in metas[0]:  # instance segmentation: masks at 1/mask_stride, padded like the images
        stride = int(metas[0].get("mask_stride", 4))
        hm, wm = -(-images.shape[2] // stride), -(-images.shape[3] // stride)
        for t, meta in zip(targets, metas):
            m = np.asarray(meta.pop("masks"), np.uint8)
            out = np.zeros((m.shape[0], hm, wm), np.uint8)
            out[:, : m.shape[1], : m.shape[2]] = m[:, :hm, :wm]
            t["masks"] = torch.from_numpy(out)
            t["has_mask"] = torch.from_numpy(np.asarray(meta.pop("has_mask"), bool))
    return images, targets, metas


def _seed_worker(worker_id: int) -> None:
    import random

    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def build_loader(dataset: Any, batch_size: int, shuffle: bool, num_workers: int = 2,
                 distributed: bool = False, drop_last: bool = False, seed: int = 0,
                 collate_fn: Callable[[list[Any]], Any] = collate) -> DataLoader:
    """Loader of any task's dataset (``collate_fn``: the task module's ``collate``)."""
    sampler = DistributedSampler(dataset, shuffle=shuffle, seed=seed) if distributed else None
    g = torch.Generator()  # shuffling (one process) and the workers' augmentation seeds: each process has its own
    g.manual_seed(seed + (sampler.rank * 1_000_003 if sampler is not None else 0))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_seed_worker,
        generator=g,
        persistent_workers=num_workers > 0,
    )

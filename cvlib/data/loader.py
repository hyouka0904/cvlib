"""DataLoader helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler


def collate(batch: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]]):
    images = torch.from_numpy(np.stack([b[0] for b in batch]))
    targets = [{"boxes": torch.from_numpy(np.asarray(b[1], np.float32)).reshape(-1, 4),
                "labels": torch.from_numpy(np.asarray(b[2], np.int64))} for b in batch]
    metas = [b[3] for b in batch]
    return images, targets, metas


def _seed_worker(worker_id: int) -> None:
    import random

    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def build_loader(dataset: Any, batch_size: int, shuffle: bool, num_workers: int = 2,
                 distributed: bool = False, drop_last: bool = False, seed: int = 0) -> DataLoader:
    sampler = DistributedSampler(dataset, shuffle=shuffle, seed=seed) if distributed else None
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_seed_worker,
        generator=g,
        persistent_workers=num_workers > 0,
    )

"""Looks into an evaluation while it runs: which samples it takes, what it reads of each, and what a part of the model
gives for it. The analyses of :mod:`cvlib.analysis` are probes; an ordinary evaluation has none."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

from torch import nn


class Probe:
    """Base class; each method leaves the evaluation as it is."""

    def choose(self, dataset: Any) -> list[int] | None:
        """The only samples to evaluate; ``None``: all."""
        return None

    def wants(self, key: str) -> bool | None:
        """Whether the sample with this key (:mod:`cvlib.engine.scores`) is to be drawn; ``None``: the worst ones."""
        return None

    def takes(self, samples: list[Any]) -> bool:
        """Is given the :class:`~cvlib.kits.base.Sample` rows of a report; ``True``: they are not written."""
        return False

    def watch(self, loader: Any, model: nn.Module) -> Any:
        """The loader that the evaluation goes through instead of ``loader``."""
        return loader


def limited(dataset: Any, n: int | None, whole: bool = False) -> tuple[Any, int]:
    """``(dataset, its length)``: cut to the samples of the probe, else to ``n`` spread evenly over it. ``whole``: the
    result of a sample depends on the others, so a probe cannot leave any out."""
    from torch.utils.data import Subset

    chosen = None if whole else current().choose(dataset)
    if chosen is None:
        if not n or n >= len(dataset):
            return dataset, len(dataset)
        chosen = [i * len(dataset) // n for i in range(n)]
    return Subset(dataset, chosen), len(chosen)


_active: list[Probe] = []


def current() -> Probe:
    return _active[-1] if _active else Probe()


@contextlib.contextmanager
def active(probe: Probe) -> Iterator[Probe]:
    _active.append(probe)
    try:
        yield probe
    finally:
        _active.pop()

"""Metric loggers.

Training writes metrics through :class:`MetricLogger`. Built-in loggers write a
JSON-lines file (which the server reads into its database) and, optionally,
TensorBoard event files. External tools (MLflow, W&B, ...) can be added later
as another logger without touching the trainer.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class MetricLogger:
    def log(self, step: int, metrics: dict[str, float], phase: str = "train") -> None:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:
        pass


class JsonlLogger(MetricLogger):
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = path.open("a", encoding="utf-8")

    def log(self, step: int, metrics: dict[str, float], phase: str = "train") -> None:
        rec: dict[str, Any] = {"time": time.time(), "step": step, "phase": phase, **metrics}
        self._f.write(json.dumps(rec) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


class TensorBoardLogger(MetricLogger):
    def __init__(self, log_dir: Path) -> None:
        from torch.utils.tensorboard import SummaryWriter

        self._w = SummaryWriter(str(log_dir))

    def log(self, step: int, metrics: dict[str, float], phase: str = "train") -> None:
        for k, v in metrics.items():
            self._w.add_scalar(f"{phase}/{k}", v, step)

    def close(self) -> None:
        self._w.close()


class MultiLogger(MetricLogger):
    def __init__(self, loggers: list[MetricLogger]) -> None:
        self.loggers = loggers

    def log(self, step: int, metrics: dict[str, float], phase: str = "train") -> None:
        for lg in self.loggers:
            lg.log(step, metrics, phase)

    def close(self) -> None:
        for lg in self.loggers:
            lg.close()


def build_logger(work_dir: Path, tensorboard: bool = True) -> MetricLogger:
    loggers: list[MetricLogger] = [JsonlLogger(work_dir / "metrics.jsonl")]
    if tensorboard:
        try:
            loggers.append(TensorBoardLogger(work_dir / "tb"))
        except ImportError:
            pass
    return MultiLogger(loggers)

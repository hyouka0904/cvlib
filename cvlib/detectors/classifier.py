"""Image classification: cross-entropy criterion, softmax postprocess and the per-image result.

A classifier is a :class:`cvlib.detectors.base.Detector` whose graph ends in a classifier head
(``[B, C]`` logits). Training targets are ``[{"labels": tensor([class index])}, ...]``, one entry per
image; :meth:`Detector.predict` returns one :class:`ClassScores` per image.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from cvlib.core.registry import CRITERIA, POSTPROCESS


@dataclass
class ClassScores:
    """Class probabilities of one image (or one crop). ``probs`` is ``[C]``, indexed by model output index."""

    probs: torch.Tensor

    @property
    def label(self) -> int:
        return int(self.probs.argmax())

    @property
    def score(self) -> float:
        return float(self.probs.max())

    def topk(self, k: int = 5) -> list[tuple[int, float]]:
        k = min(k, int(self.probs.numel()))
        vals, idx = self.probs.topk(k)
        return [(int(i), float(v)) for i, v in zip(idx, vals)]

    def to(self, device: torch.device | str) -> ClassScores:
        return ClassScores(self.probs.to(device))


@CRITERIA.register("ClassificationCriterion")
class ClassificationCriterion(nn.Module):
    """Cross-entropy on logits, with optional label smoothing."""

    def __init__(self, label_smoothing: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: list[dict[str, torch.Tensor]],
                **_: object) -> dict[str, torch.Tensor]:
        if logits.dim() != 2:
            raise ValueError(f"a classification criterion needs [B, C] logits, got {tuple(logits.shape)} "
                             "(is the graph's output a ClassifierHead?)")
        labels = torch.cat([t["labels"].reshape(-1)[:1] for t in targets]).to(logits.device)
        loss = F.cross_entropy(logits.float(), labels, label_smoothing=self.label_smoothing)
        with torch.no_grad():
            acc = (logits.argmax(1) == labels).float().mean()
        return {"loss": loss, "loss_cls": loss.detach(), "acc": acc}


@POSTPROCESS.register("ClassificationPostprocess")
class ClassificationPostprocess:
    """Softmax over the logits; one :class:`ClassScores` per image."""

    deploy_outputs = ["probs"]

    def __init__(self, **_: object) -> None:  # accepts (and ignores) detection keys such as score_thr
        pass

    @staticmethod
    def deploy(logits: torch.Tensor) -> torch.Tensor:
        return F.softmax(logits, dim=-1)

    def __call__(self, logits: torch.Tensor) -> list[ClassScores]:
        probs = F.softmax(logits.float(), dim=-1)
        return [ClassScores(p) for p in probs]

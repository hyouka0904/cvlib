"""Semantic segmentation: per-pixel cross-entropy criterion, softmax postprocess and the per-image result.

A segmenter is a :class:`cvlib.detectors.base.Detector` whose graph ends in a :class:`SegHead`
(``[B, C, H, W]`` logits at the input size). Training targets are ``[{"mask": LongTensor [H, W]}, ...]``
holding model output indices, with :data:`cvlib.data.segmentation.IGNORE_INDEX` (255) for pixels that are
not labelled, padded or invalid. :meth:`Detector.predict` returns one :class:`SegScores` per image.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from cvlib.core.registry import CRITERIA, POSTPROCESS

IGNORE_INDEX = 255


@dataclass
class SegScores:
    """Class probabilities of one image: ``probs`` ``[C, H, W]`` in the coordinates of the tensor it came
    from (network input); :func:`cvlib.data.segmentation.unresize_probs` maps them onto the original image."""

    probs: torch.Tensor

    @property
    def labels(self) -> torch.Tensor:
        """``[H, W]`` model output index of the most likely class."""
        return self.probs.argmax(0)

    @property
    def confidence(self) -> torch.Tensor:
        """``[H, W]`` probability of the most likely class."""
        return self.probs.amax(0)

    def to(self, device: torch.device | str) -> SegScores:
        return SegScores(self.probs.to(device))


@CRITERIA.register("SegmentationCriterion")
class SegmentationCriterion(nn.Module):
    """Cross-entropy over labelled pixels; pixels marked ``ignore_index`` add nothing.

    A batch whose pixels are all ignored gives a zero loss that still has a gradient path (so DDP and the
    optimizer step stay in step), not NaN. A head with an auxiliary output (``(logits, aux)`` in training) adds
    ``aux_weight`` times its cross-entropy."""

    def __init__(self, ignore_index: int = IGNORE_INDEX, label_smoothing: float = 0.0,
                 class_weights: list[float] | None = None, aux_weight: float = 0.4) -> None:
        super().__init__()
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        self.ignore_index = int(ignore_index)
        self.label_smoothing = float(label_smoothing)
        self.class_weights = list(class_weights) if class_weights else None
        self.aux_weight = float(aux_weight)

    def forward(self, logits: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
                targets: list[dict[str, torch.Tensor]], **_: object) -> dict[str, torch.Tensor]:
        if isinstance(logits, tuple):
            out, aux = self.forward(logits[0], targets), self.forward(logits[1], targets)
            return {**out, "loss": out["loss"] + self.aux_weight * aux["loss"], "loss_aux": aux["loss_seg"]}
        if logits.dim() != 4:
            raise ValueError(f"a segmentation criterion needs [B, C, H, W] logits, got {tuple(logits.shape)} "
                             "(is the graph's output a SegHead?)")
        mask = torch.stack([t["mask"] for t in targets]).to(logits.device).long()
        if mask.shape[-2:] != logits.shape[-2:]:
            raise ValueError(f"masks are {tuple(mask.shape[-2:])} but the logits {tuple(logits.shape[-2:])}")
        valid = mask != self.ignore_index
        n_valid = valid.sum()
        weight = (torch.tensor(self.class_weights, device=logits.device, dtype=torch.float32)
                  if self.class_weights else None)
        if weight is not None and weight.numel() != logits.shape[1]:
            raise ValueError(f"class_weights has {weight.numel()} values but the model has {logits.shape[1]} classes")
        if int(n_valid) == 0:
            loss = logits.float().sum() * 0.0
            acc = torch.zeros((), device=logits.device)
        else:
            loss = F.cross_entropy(logits.float(), mask, weight=weight, ignore_index=self.ignore_index,
                                   label_smoothing=self.label_smoothing)
            with torch.no_grad():
                acc = ((logits.argmax(1) == mask) & valid).sum().float() / n_valid
        return {"loss": loss, "loss_seg": loss.detach(), "pixel_acc": acc,
                "labelled": n_valid.float() / valid.numel()}


@POSTPROCESS.register("SegmentationPostprocess")
class SegmentationPostprocess:
    """Softmax over the class channel; one :class:`SegScores` per image."""

    deploy_outputs = ["probs"]

    def __init__(self, **_: object) -> None:  # accepts (and ignores) detection keys such as score_thr
        pass

    @staticmethod
    def deploy(logits: torch.Tensor) -> torch.Tensor:
        return F.softmax(logits, dim=1)

    def __call__(self, logits: torch.Tensor) -> list[SegScores]:
        probs = F.softmax(logits.float(), dim=1)
        return [SegScores(p) for p in probs]

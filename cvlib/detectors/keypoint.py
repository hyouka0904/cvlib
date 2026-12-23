"""Keypoint estimation (top-down): heatmap MSE criterion and the heatmap postprocess.

A keypoint model is a :class:`cvlib.detectors.base.Detector` whose graph ends in a
:class:`cvlib.modules.keypoint.KeypointHead` (``[B, K, Hh, Wh]`` heatmaps of an instance crop). Training targets
are ``[{"heatmaps": [K, Hh, Wh], "weights": [K]}, ...]`` from :class:`cvlib.data.keypoints.KptTransform`.
:meth:`Detector.predict` returns one :class:`KeypointScores` per crop, in *input* (crop) pixels; the predictor
and the evaluator map them back to the image with the crop's inverse transform.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from cvlib.core.registry import CRITERIA, POSTPROCESS


@dataclass
class KeypointScores:
    """Keypoints of one crop: ``points`` ``[K, 2]`` in input pixels, ``confidence`` ``[K]`` (heatmap peak, 0..1)."""

    points: np.ndarray
    confidence: np.ndarray


@CRITERIA.register("KeypointCriterion")
class KeypointCriterion(nn.Module):
    """Mean squared error between predicted and target heatmaps, weighted per keypoint (points that are not
    labelled, ignored as occluded, or outside the crop have weight 0). ``loss_weight`` scales the loss (the
    heatmap MSE is small: SimpleBaseline uses 0.5 x MSE; the default 1000 keeps gradients of the usual size)."""

    def __init__(self, loss_weight: float = 1000.0) -> None:
        super().__init__()
        self.loss_weight = float(loss_weight)

    def forward(self, heat: torch.Tensor, targets: list[dict[str, torch.Tensor]],
                **_: object) -> dict[str, torch.Tensor]:
        if heat.dim() != 4:
            raise ValueError(f"a keypoint criterion needs [B, K, H, W] heatmaps, got {tuple(heat.shape)} (is the "
                             "graph's output a KeypointHead?)")
        target = torch.stack([t["heatmaps"] for t in targets]).to(heat.device).float()
        weight = torch.stack([t["weights"] for t in targets]).to(heat.device).float()
        if target.shape != heat.shape:
            raise ValueError(f"target heatmaps are {tuple(target.shape)} but the model gives {tuple(heat.shape)}; "
                             "data.input_size and the head's stride must agree")
        per = ((heat.float() - target) ** 2).mean((2, 3)) * weight  # [B, K]
        n = weight.sum()
        loss = per.sum() / n.clamp(min=1.0) * self.loss_weight if int(n) else heat.float().sum() * 0.0
        return {"loss": loss, "loss_kpt": loss.detach(), "points": n.detach() / max(weight.shape[0], 1)}


@POSTPROCESS.register("KeypointPostprocess")
class KeypointPostprocess:
    """Heatmap peaks (quarter-cell refined) as :class:`KeypointScores` in input pixels; the stride comes from
    the input and heatmap sizes, so ``__call__`` takes the input size too.

    ``shift`` (input pixels, added to x and y) is for weights trained elsewhere: cvlib's targets put the centre of
    heatmap cell ``u`` at ``(u + 0.5) * stride``; a model that learned another convention needs the difference."""

    deploy_outputs = ["heatmaps"]

    def __init__(self, shift: float = 0.0, **_: object) -> None:
        self.shift = float(shift)

    @staticmethod
    def deploy(heat: torch.Tensor) -> torch.Tensor:
        return heat

    def __call__(self, heat: torch.Tensor, input_size: tuple[int, int] | None = None) -> list[KeypointScores]:
        from cvlib.data.keypoints import decode_heatmaps

        stride = (input_size[0] / heat.shape[-1]) if input_size else 4.0
        pts, conf = decode_heatmaps(heat, stride)
        return [KeypointScores(p + self.shift, c) for p, c in zip(pts, conf)]

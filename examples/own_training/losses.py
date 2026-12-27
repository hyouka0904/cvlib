"""Own losses and metrics for cvlib: plain PyTorch, nothing of cvlib in it (docs/en/features/own-training.md).

    cvlib modules add examples/own_training/losses.py
    cvlib train <recipe> --set "losses=[criterion, {type: losses.dice, weight: 0.5}]"

The first argument is the output of the model. The others are found by their names: a target of the task (``labels`` of
images or boxes, ``mask``, ...), ``targets`` (everything), ``images``, ``step``, ``progress``, ``model`` ...
"""

import torch
import torch.nn.functional as F
from torch import nn


def focal(logits, labels, gamma=2.0):
    """Image classification: cross-entropy that counts easy images less."""
    ce = F.cross_entropy(logits, labels, reduction="none")
    return ((1 - (-ce).exp()) ** gamma * ce).mean()


def dice(logits, mask, ignore=255):
    """Semantic segmentation: one minus the overlap, averaged over the classes. A picture that is 255 has no label."""
    known = mask != ignore
    p = logits.softmax(1) * known[:, None]
    y = F.one_hot(torch.where(known, mask, 0).long(), logits.shape[1]).permute(0, 3, 1, 2) * known[:, None]
    overlap = 2 * (p * y).sum((0, 2, 3)) + 1
    return (1 - overlap / (p.sum((0, 2, 3)) + y.sum((0, 2, 3)) + 1)).mean()


class ObjectCount(nn.Module):
    """Detection with YOLOX: the number of objects that the model expects in a picture should be the true one.

    The raw output of a head has a format of its own (docs/en/features/detectors.md); that of YOLOX has
    ``preds``, a list of maps ``[B, 4 + 1 + classes, H, W]``, one per stride."""

    def __init__(self, scale=0.1):
        super().__init__()
        self.scale = scale

    def forward(self, output, targets):
        expected = sum(m[:, 4].sigmoid().sum((1, 2)) for m in output.preds)
        true = torch.tensor([float(len(t["boxes"])) for t in targets], device=expected.device)
        return {"count": self.scale * F.smooth_l1_loss(expected, true)}


def activity(features):
    """For the output of a node (``node: <id>``): small activations."""
    return features.abs().mean()


def confidence_error(logits, labels):
    """A metric: how far the confidence is from being right, for every image. Lower is better."""
    p, chosen = logits.softmax(1).max(1)
    return (p - (chosen == labels).float()).abs()

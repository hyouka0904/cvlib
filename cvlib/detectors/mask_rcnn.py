"""Mask R-CNN criterion and postprocess (He et al., 2017); the head is :mod:`cvlib.modules.mask_rcnn`."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from cvlib.core.registry import CRITERIA, POSTPROCESS
from cvlib.detectors.base import Detections
from cvlib.modules.mask_rcnn import BOX_STDS, clip_boxes, decode_deltas, encode_deltas, nms_fixed, sample_balanced


@CRITERIA.register("MaskRCNNCriterion")
class MaskRCNNCriterion(nn.Module):
    """RPN (anchors at IoU 0.7 / 0.3, 256 per image), box head (cross-entropy and smooth L1) and mask head (binary
    cross-entropy of the true class's 28x28 mask) losses, summed with weight 1."""

    def __init__(self, rpn_samples: int = 256, rpn_pos_iou: float = 0.7, rpn_neg_iou: float = 0.3,
                 rpn_beta: float = 1 / 9, mask_weight: float = 1.0) -> None:
        super().__init__()
        self.rpn_samples, self.pos_iou, self.neg_iou = rpn_samples, rpn_pos_iou, rpn_neg_iou
        self.rpn_beta, self.mask_weight = rpn_beta, mask_weight

    @torch.no_grad()
    def anchor_labels(self, anchors: torch.Tensor, gt: torch.Tensor,
                      size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        """1 / 0 / -1 (ignored) per anchor and the matched ground truth. The best anchors of a box are positive even
        below the threshold; anchors that leave the image are ignored."""
        inside = (anchors[:, 0] >= 0) & (anchors[:, 1] >= 0) & (anchors[:, 2] < size[1]) & (anchors[:, 3] < size[0])
        lab = torch.full((len(anchors),), -1, dtype=torch.long, device=anchors.device)
        if not len(gt):
            lab[inside] = 0
            return lab, torch.zeros_like(lab)
        iou = torchvision.ops.box_iou(anchors, gt)
        iou[~inside] = -1
        best, m = iou.max(1)
        lab[(best < self.neg_iou) & inside] = 0
        top = iou.max(0).values
        lab[((iou == top) & (top > 0)).any(1)] = 1
        lab[best >= self.pos_iou] = 1
        return lab, m

    def forward(self, out: dict[str, Any], targets: list[dict[str, torch.Tensor]], **_: Any) -> dict[str, torch.Tensor]:
        anchors = out["anchors"]
        obj = out["rpn_scores"].new_zeros((), dtype=torch.float32)
        loc, n_rpn = obj.clone(), 0
        for s, d, t in zip(out["rpn_scores"].float(), out["rpn_deltas"].float(), targets):
            gt = t["boxes"].to(anchors)
            lab, m = self.anchor_labels(anchors, gt, out["image_size"])
            pos, neg = sample_balanced(lab, self.rpn_samples, 0.5)
            idx = torch.cat([pos, neg])
            obj = obj + F.binary_cross_entropy_with_logits(s[idx], (lab[idx] > 0).float(), reduction="sum")
            # without positives this is an empty sum that still keeps the layer in the graph (DDP)
            loc = loc + F.smooth_l1_loss(d[pos], encode_deltas(gt[m[pos]], anchors[pos]), reduction="sum",
                                         beta=self.rpn_beta)
            n_rpn += len(idx)
        labels, pos = out["labels"], out["positive"]
        cls = F.cross_entropy(out["cls"].float(), labels)
        reg = out["reg"].float()[pos, labels[pos] - 1]
        box = F.smooth_l1_loss(reg, out["box_targets"][pos], reduction="sum", beta=1.0) / max(len(labels), 1)
        losses = {"loss_rpn_obj": obj / max(n_rpn, 1), "loss_rpn_box": loc / max(n_rpn, 1), "loss_cls": cls,
                  "loss_box": box, "loss_mask": self.mask_weight * self.mask_loss(out, targets, labels[pos] - 1)}
        losses["loss"] = sum(losses.values())
        losses["num_fg"] = torch.tensor(len(pos) / max(len(targets), 1))
        return losses

    @staticmethod
    def mask_loss(out: dict[str, Any], targets: list[dict[str, torch.Tensor]], classes: torch.Tensor) -> torch.Tensor:
        logits = out["mask_logits"].float()
        goals, keep = [], []
        for rois, m, t in zip(out["mask_rois"], out["matched"], targets):
            if not len(m):
                continue
            has = t.get("has_mask")
            keep.append(has.to(m.device)[m] if has is not None else torch.ones_like(m, dtype=torch.bool))
            masks = t["masks"].to(rois.device)[:, None].float()
            box = torch.cat([m[:, None].to(rois), rois], 1)
            goals.append((torchvision.ops.roi_align(masks, box, 28, 1.0, 1, aligned=True)[:, 0] >= 0.5).float())
        if not goals or not bool(torch.cat(keep).any()):
            return logits.sum() * 0.0  # keeps the mask head in the graph (DDP)
        ok = torch.cat(keep)
        picked = logits[torch.arange(len(classes), device=classes.device), classes]
        return F.binary_cross_entropy_with_logits(picked[ok], torch.cat(goals)[ok])


@POSTPROCESS.register("MaskRCNNPostprocess")
class MaskRCNNPostprocess:
    """Softmax scores above ``score_thr``, class-wise NMS, the best ``max_det`` boxes and then their masks (28x28
    probabilities inside each box, ``Detections.roi_masks``)."""

    deploy_outputs = ["boxes", "scores", "labels", "masks"]
    free_batch = False  # deploy goes through the images one by one
    candidates = 4000  # (box, class) pairs that go into the suppression of an exported file, the best first

    def __init__(self, score_thr: float = 0.01, nms_iou: float = 0.5, max_det: int = 100) -> None:
        self.score_thr, self.nms_iou, self.max_det = score_thr, nms_iou, max_det

    def deploy(self, out: dict[str, Any]) -> tuple[torch.Tensor, ...]:
        """The same with ``max_det`` rows per image, whatever the image shows: rows without an object have score 0."""
        head, feats, size = out["head"], out["feats"], out["image_size"]
        rows = []
        for i in range(len(out["rpn_scores"])):
            maps = tuple(f[i:i + 1] for f in feats)
            prop, real = head.fixed_proposals(out["rpn_scores"][i], out["rpn_deltas"][i], out["anchors"], size)
            cls, reg = head.box_head(head.fixed_roi_features(maps, F.pad(prop, (1, 0))))
            scores = (cls.softmax(1)[:, 1:] * real[:, None]).flatten()
            s, at = scores.topk(min(self.candidates, len(scores)))
            lab = at % head.num_classes
            boxes = clip_boxes(decode_deltas(reg.flatten(0, 1)[at], prop[at // head.num_classes], BOX_STDS), size)
            s = s * (s > self.score_thr)
            apart = lab[:, None] * (max(size) + 1.0)  # boxes of different classes never overlap
            keep, real = nms_fixed(boxes + apart, s, self.nms_iou, self.max_det)
            boxes, s, lab = boxes[keep], s[keep] * real, lab[keep]
            masks = head.mask_head(head.fixed_roi_features(maps, F.pad(boxes, (1, 0)))).sigmoid()
            rows.append((boxes, s, lab, masks[torch.arange(len(lab), device=lab.device), lab]))
        return tuple(torch.stack(x) for x in zip(*rows))

    def __call__(self, out: dict[str, Any]) -> list[Detections]:
        kept = []
        for prop, cls, reg in zip(out["proposals"], out["cls"], out["reg"]):
            scores = cls.float().softmax(1)[:, 1:]
            at, lab = torch.where(scores > self.score_thr)
            boxes = clip_boxes(decode_deltas(reg.float()[at, lab], prop[at], BOX_STDS), out["image_size"])
            s = scores[at, lab]
            k = torchvision.ops.batched_nms(boxes, s, lab, self.nms_iou)[: self.max_det]
            kept.append((boxes[k], s[k], lab[k]))
        masks = out["mask_fn"]([b for b, _, _ in kept], [lab for _, _, lab in kept])
        return [Detections(b, s, lab, masks=m, roi_masks=True) for (b, s, lab), m in zip(kept, masks)]

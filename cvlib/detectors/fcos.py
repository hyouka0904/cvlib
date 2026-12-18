"""FCOS criterion and postprocess (torchvision layout).

Target assignment, losses and post-processing follow torchvision's FCOS
(https://github.com/pytorch/vision, BSD 3-Clause License), reimplemented for
cvlib's graph outputs.
"""

from __future__ import annotations

from typing import Any

import torch
import torchvision
from torch import nn
from torchvision.ops import generalized_box_iou_loss, sigmoid_focal_loss

from cvlib.core.registry import CRITERIA, POSTPROCESS
from cvlib.detectors.base import Detections


def decode(rel: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """Distances to the four sides, in anchor-size units, to xyxy boxes."""
    anchors = anchors.to(rel.dtype)
    ctr = 0.5 * (anchors[..., :2] + anchors[..., 2:])
    wh = anchors[..., 2:] - anchors[..., :2]
    rel = rel * torch.cat([wh, wh], -1)
    return torch.cat([ctr - rel[..., :2], ctr + rel[..., 2:]], -1)


def encode(anchors: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    ctr = 0.5 * (anchors[..., :2] + anchors[..., 2:])
    wh = anchors[..., 2:] - anchors[..., :2]
    return torch.cat([ctr - boxes[..., :2], boxes[..., 2:] - ctr], -1) / torch.cat([wh, wh], -1)


def assign(anchors: torch.Tensor, num_per_level: list[int], gt_boxes: torch.Tensor,
           center_radius: float = 1.5) -> torch.Tensor:
    """Index of the matched gt box per anchor point (``-1`` for background).

    A point is a candidate for a box when it lies inside the box, within ``center_radius``
    anchor sizes of its centre, and its largest side distance fits the level's range
    ``(4 * size, 8 * size)`` (open-ended on the first and last level). Ties go to the smallest box.
    """
    if gt_boxes.numel() == 0:
        return torch.full((anchors.shape[0],), -1, dtype=torch.long, device=anchors.device)
    gt_ctr = (gt_boxes[:, :2] + gt_boxes[:, 2:]) / 2
    ctr = (anchors[:, :2] + anchors[:, 2:]) / 2
    size = anchors[:, 2] - anchors[:, 0]
    match = (ctr[:, None] - gt_ctr[None]).abs().max(2).values < center_radius * size[:, None]
    x, y = ctr[:, 0:1], ctr[:, 1:2]
    dist = torch.stack([x - gt_boxes[None, :, 0], y - gt_boxes[None, :, 1],
                        gt_boxes[None, :, 2] - x, gt_boxes[None, :, 3] - y], 2)
    match &= dist.min(2).values > 0
    lower = size * 4
    lower[: num_per_level[0]] = 0
    upper = size * 8
    upper[-num_per_level[-1]:] = float("inf")
    far = dist.max(2).values
    match &= (far > lower[:, None]) & (far < upper[:, None])
    area = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    score = match.to(torch.float32) * (1e8 - area[None])
    best, idx = score.max(1)
    idx[best < 1e-5] = -1
    return idx


@CRITERIA.register("FCOSCriterion")
class FCOSCriterion(nn.Module):
    """Sigmoid focal loss + GIoU loss + centre-ness BCE, each summed and divided by the number of
    foreground points (per device, like torchvision)."""

    def __init__(self, center_radius: float = 1.5, focal_alpha: float = 0.25, focal_gamma: float = 2.0,
                 weight_cls: float = 1.0, weight_giou: float = 1.0, weight_ctr: float = 1.0) -> None:
        super().__init__()
        self.center_radius = center_radius
        self.alpha = focal_alpha
        self.gamma = focal_gamma
        self.w_cls, self.w_giou, self.w_ctr = weight_cls, weight_giou, weight_ctr

    def forward(self, out: dict[str, Any], targets: list[dict[str, torch.Tensor]], **_: Any) -> dict[str, torch.Tensor]:
        cls_logits = out["cls_logits"].float()
        reg = out["bbox_regression"].float()
        ctr_logit = out["bbox_ctrness"].float().squeeze(2)
        anchors = out["anchors"].float()
        npl = out["num_anchors_per_level"]

        gt_cls, gt_box = [], []
        for t in targets:
            boxes = t["boxes"].to(anchors)
            labels = t["labels"].long()
            idx = assign(anchors, npl, boxes, self.center_radius)
            if labels.numel() == 0:
                c = labels.new_zeros(idx.shape)
                b = boxes.new_zeros((idx.shape[0], 4))
            else:
                c = labels[idx.clamp(min=0)]
                b = boxes[idx.clamp(min=0)]
            c = c.clone()
            c[idx < 0] = -1
            gt_cls.append(c)
            gt_box.append(b)
        gt_cls_t = torch.stack(gt_cls)
        gt_box_t = torch.stack(gt_box)
        fg = gt_cls_t >= 0
        num_fg = max(1, int(fg.sum()))

        onehot = torch.zeros_like(cls_logits)
        onehot[fg, gt_cls_t[fg]] = 1.0
        loss_cls = sigmoid_focal_loss(cls_logits, onehot, self.alpha, self.gamma, reduction="sum")

        anchors_b = anchors.unsqueeze(0).expand(reg.shape[0], -1, -1)
        pred = decode(reg, anchors_b)
        loss_giou = generalized_box_iou_loss(pred[fg], gt_box_t[fg], reduction="sum")

        rel = encode(anchors_b, gt_box_t)
        lr, tb = rel[..., [0, 2]], rel[..., [1, 3]]
        ctr_t = torch.sqrt((lr.min(-1).values / lr.max(-1).values) * (tb.min(-1).values / tb.max(-1).values))
        loss_ctr = nn.functional.binary_cross_entropy_with_logits(ctr_logit[fg], ctr_t[fg], reduction="sum")

        losses = {
            "loss_cls": self.w_cls * loss_cls / num_fg,
            "loss_giou": self.w_giou * loss_giou / num_fg,
            "loss_ctr": self.w_ctr * loss_ctr / num_fg,
        }
        losses["loss"] = sum(losses.values())
        losses["num_fg"] = torch.tensor(float(fg.sum()) / max(len(targets), 1))
        return losses


@POSTPROCESS.register("FCOSPostprocess")
class FCOSPostprocess:
    """Per level: score = sqrt(sigmoid(cls) * sigmoid(ctr)) above ``score_thr``, top ``topk`` candidates;
    then boxes clipped to the input, class-wise NMS and the best ``max_det``."""

    def __init__(self, score_thr: float = 0.2, nms_iou: float = 0.6, topk: int = 1000, max_det: int = 100) -> None:
        self.score_thr = score_thr
        self.nms_iou = nms_iou
        self.topk = topk
        self.max_det = max_det

    deploy_outputs = ["boxes", "scores"]

    @staticmethod
    def deploy(out: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """Export outputs: ``boxes`` [B, N, 4] xyxy pixels and ``scores`` [B, N, C] (before thresholding / NMS)."""
        boxes = decode(out["bbox_regression"], out["anchors"].unsqueeze(0))
        scores = torch.sqrt(out["cls_logits"].sigmoid() * out["bbox_ctrness"].sigmoid())
        return boxes, scores

    def __call__(self, out: dict[str, Any]) -> list[Detections]:
        cls_all = out["cls_logits"].float()
        reg_all = out["bbox_regression"].float()
        ctr_all = out["bbox_ctrness"].float()
        anchors = out["anchors"].float()
        h, w = out["image_size"]
        npl = list(out["num_anchors_per_level"])
        c = cls_all.shape[-1]
        results = []
        for i in range(cls_all.shape[0]):
            boxes_l, scores_l, labels_l = [], [], []
            for cls, reg, ctr, anc in zip(cls_all[i].split(npl), reg_all[i].split(npl), ctr_all[i].split(npl),
                                          anchors.split(npl)):
                scores = torch.sqrt(cls.sigmoid() * ctr.sigmoid()).flatten()
                keep = scores > self.score_thr
                scores = scores[keep]
                idxs = torch.where(keep)[0]
                scores, order = scores.topk(min(self.topk, idxs.numel()))
                idxs = idxs[order]
                a_idx = torch.div(idxs, c, rounding_mode="floor")
                boxes = decode(reg[a_idx], anc[a_idx])
                boxes = torch.stack([boxes[:, 0].clamp(0, w), boxes[:, 1].clamp(0, h),
                                     boxes[:, 2].clamp(0, w), boxes[:, 3].clamp(0, h)], 1)
                boxes_l.append(boxes)
                scores_l.append(scores)
                labels_l.append(idxs % c)
            b, s, lab = torch.cat(boxes_l), torch.cat(scores_l), torch.cat(labels_l)
            k = torchvision.ops.batched_nms(b, s, lab, self.nms_iou)[: self.max_det]
            results.append(Detections(b[k], s[k], lab[k]))
        return results

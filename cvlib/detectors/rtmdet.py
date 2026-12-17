"""RTMDet criterion (dynamic soft-label assignment, quality focal loss, GIoU) and postprocess.

Portions of this file are derived from MMDetection
(https://github.com/open-mmlab/mmdetection), Copyright (c) OpenMMLab,
licensed under the Apache License 2.0. Modified for cvlib's graph outputs.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.ops import box_iou, generalized_box_iou_loss

from cvlib.core.registry import CRITERIA, POSTPROCESS
from cvlib.detectors.base import Detections


def distance2bbox(points: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
    """``points`` [..., 2] and (left, top, right, bottom) ``distances`` [..., 4] to xyxy boxes."""
    return torch.cat([points - distances[..., :2], points + distances[..., 2:]], -1)


def dynamic_soft_label_assign(points: torch.Tensor, strides: torch.Tensor, boxes: torch.Tensor,
                              logits: torch.Tensor, gt_boxes: torch.Tensor, gt_labels: torch.Tensor,
                              soft_center_radius: float = 3.0, topk: int = 13,
                              iou_weight: float = 3.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic soft-label assignment (RTMDet). Returns the matched gt index per point (``-1`` for
    background) and the IoU of each positive with its gt (0 elsewhere)."""
    n = points.shape[0]
    matched = torch.full((n,), -1, dtype=torch.long, device=points.device)
    ious_out = points.new_zeros(n)
    num_gt = gt_boxes.shape[0]
    if num_gt == 0 or n == 0:
        return matched, ious_out
    deltas = torch.cat([points[:, None] - gt_boxes[None, :, :2], gt_boxes[None, :, 2:] - points[:, None]], -1)
    valid = (deltas.min(-1).values > 0).sum(1) > 0
    if not valid.any():
        return matched, ious_out
    v_boxes, v_logits = boxes[valid], logits[valid]
    num_valid = v_boxes.shape[0]
    gt_ctr = (gt_boxes[:, :2] + gt_boxes[:, 2:]) / 2
    distance = (points[valid][:, None] - gt_ctr[None]).pow(2).sum(-1).sqrt() / strides[valid][:, None]
    soft_center_prior = torch.pow(10, distance - soft_center_radius)
    ious = box_iou(v_boxes, gt_boxes)
    iou_cost = -torch.log(ious + 1e-7) * iou_weight
    onehot = F.one_hot(gt_labels.long(), v_logits.shape[-1]).float().unsqueeze(0).expand(num_valid, -1, -1)
    scores = v_logits.unsqueeze(1).expand(-1, num_gt, -1)
    soft_label = onehot * ious[..., None]
    scale = (soft_label - scores.sigmoid()).abs().pow(2.0)
    cls_cost = (F.binary_cross_entropy_with_logits(scores, soft_label, reduction="none") * scale).sum(-1)
    cost = cls_cost + iou_cost + soft_center_prior

    matching = torch.zeros_like(cost, dtype=torch.uint8)
    k = min(topk, num_valid)
    dynamic_ks = torch.clamp(ious.topk(k, dim=0).values.sum(0).int(), min=1).tolist()
    for g in range(num_gt):
        matching[cost[:, g].topk(dynamic_ks[g], largest=False).indices, g] = 1
    multi = matching.sum(1) > 1
    if multi.any():
        best = cost[multi].argmin(1)
        matching[multi] = 0
        matching[multi, best] = 1
    fg = matching.sum(1) > 0
    v_idx = torch.where(valid)[0][fg]
    matched[v_idx] = matching[fg].argmax(1)
    ious_out[v_idx] = (matching * ious).sum(1)[fg]
    return matched, ious_out


def quality_focal_loss(logits: torch.Tensor, labels: torch.Tensor, scores: torch.Tensor,
                       beta: float = 2.0) -> torch.Tensor:
    """QFL summed over all points and classes. ``labels`` is ``-1`` for background; ``scores`` holds IoU targets."""
    p = logits.sigmoid()
    loss = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits), reduction="none") * p.pow(beta)
    pos = torch.where(labels >= 0)[0]
    if pos.numel():
        lab = labels[pos]
        s = scores[pos]
        pos_loss = F.binary_cross_entropy_with_logits(logits[pos, lab], s, reduction="none") \
            * (s - p[pos, lab]).abs().pow(beta)
        loss = loss.index_put((pos, lab), pos_loss)
    return loss.sum()


@CRITERIA.register("RTMDetCriterion")
class RTMDetCriterion(nn.Module):
    """Quality focal loss over all points + IoU-weighted GIoU loss over positives, both normalised by
    the sum of positive IoUs (averaged across processes)."""

    def __init__(self, weight_cls: float = 1.0, weight_bbox: float = 2.0, beta: float = 2.0,
                 soft_center_radius: float = 3.0, topk: int = 13, iou_weight: float = 3.0) -> None:
        super().__init__()
        self.weight_cls, self.weight_bbox, self.beta = weight_cls, weight_bbox, beta
        self.assign_cfg = {"soft_center_radius": soft_center_radius, "topk": topk, "iou_weight": iou_weight}

    def forward(self, out: dict[str, Any], targets: list[dict[str, torch.Tensor]], **_: Any) -> dict[str, torch.Tensor]:
        logits = out["cls_logits"].float()
        points, strides = out["points"], out["strides"]
        boxes = distance2bbox(points.unsqueeze(0), out["distances"].float())
        loss_cls = logits.new_zeros(())
        loss_bbox = logits.new_zeros(())
        metric_sum = logits.new_zeros(())
        num_pos = 0
        for i, t in enumerate(targets):
            gt_boxes = t["boxes"].to(boxes)
            gt_labels = t["labels"].long()
            with torch.no_grad():
                idx, iou = dynamic_soft_label_assign(points, strides, boxes[i].detach(), logits[i].detach(),
                                                     gt_boxes, gt_labels, **self.assign_cfg)
            pos = idx >= 0
            labels = torch.full_like(idx, -1)
            labels[pos] = gt_labels[idx[pos]]
            loss_cls = loss_cls + quality_focal_loss(logits[i], labels, iou, self.beta)
            if pos.any():
                giou = generalized_box_iou_loss(boxes[i][pos], gt_boxes[idx[pos]], reduction="none")
                loss_bbox = loss_bbox + (giou * iou[pos]).sum()
            metric_sum = metric_sum + iou.sum()
            num_pos += int(pos.sum())
        from cvlib.engine.dist import all_reduce_mean  # lazy: cvlib.engine imports the detectors

        norm = all_reduce_mean(metric_sum.detach()).clamp(min=1)
        losses = {"loss_cls": self.weight_cls * loss_cls / norm, "loss_bbox": self.weight_bbox * loss_bbox / norm}
        losses["loss"] = losses["loss_cls"] + losses["loss_bbox"]
        losses["num_fg"] = torch.tensor(num_pos / max(len(targets), 1))
        return losses


@POSTPROCESS.register("RTMDetPostprocess")
class RTMDetPostprocess:
    """Per level: every (point, class) pair above ``score_thr``, top ``nms_pre``; boxes clipped to the input,
    zero-size boxes dropped, class-wise NMS and the best ``max_det``."""

    def __init__(self, score_thr: float = 0.001, nms_iou: float = 0.65, nms_pre: int = 30000,
                 max_det: int = 300) -> None:
        self.score_thr = score_thr
        self.nms_iou = nms_iou
        self.nms_pre = nms_pre
        self.max_det = max_det

    deploy_outputs = ["boxes", "scores"]

    @staticmethod
    def deploy(out: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """Export outputs: ``boxes`` [B, N, 4] xyxy pixels and ``scores`` [B, N, C] (before thresholding / NMS)."""
        return distance2bbox(out["points"].unsqueeze(0), out["distances"]), out["cls_logits"].sigmoid()

    def __call__(self, out: dict[str, Any]) -> list[Detections]:
        scores_all = out["cls_logits"].float().sigmoid()
        boxes_all = distance2bbox(out["points"].unsqueeze(0), out["distances"].float())
        h, w = out["image_size"]
        npl = list(out["num_points_per_level"])
        c = scores_all.shape[-1]
        results = []
        for i in range(scores_all.shape[0]):
            bl, sl, ll = [], [], []
            for sc, bx in zip(scores_all[i].split(npl), boxes_all[i].split(npl)):
                flat = sc.flatten()
                keep = torch.where(flat > self.score_thr)[0]
                s, order = flat[keep].topk(min(self.nms_pre, keep.numel()))
                keep = keep[order]
                bl.append(bx[torch.div(keep, c, rounding_mode="floor")])
                sl.append(s)
                ll.append(keep % c)
            b, s, lab = torch.cat(bl), torch.cat(sl), torch.cat(ll)
            b = torch.stack([b[:, 0].clamp(0, w), b[:, 1].clamp(0, h), b[:, 2].clamp(0, w), b[:, 3].clamp(0, h)], 1)
            ok = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
            b, s, lab = b[ok], s[ok], lab[ok]
            k = torchvision.ops.batched_nms(b, s, lab, self.nms_iou)[: self.max_det]
            results.append(Detections(b[k], s[k], lab[k]))
        return results

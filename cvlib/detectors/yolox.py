"""YOLOX criterion (SimOTA assignment) and postprocess.

Portions of this file are derived from YOLOX
(https://github.com/Megvii-BaseDetection/YOLOX), Copyright (c) Megvii Inc.,
licensed under the Apache License 2.0. Rewritten for cvlib's interfaces.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from cvlib.core.registry import CRITERIA, POSTPROCESS
from cvlib.detectors.base import Detections
from cvlib.modules.yolox import DenseHeadOutput
from cvlib.ops.boxes import cxcywh_to_xyxy, iou_cxcywh, pairwise_iou_cxcywh, xyxy_to_cxcywh


def flatten_dense(out: DenseHeadOutput) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(raw [B,A,5+C], decoded [B,A,5+C], grids [A,2], strides [A])``.

    ``decoded`` holds boxes as cxcywh in input pixels, raw logits otherwise.
    """
    raws, grids, strides = [], [], []
    for pred, stride in zip(out.preds, out.strides):
        b, c, h, w = pred.shape
        yv, xv = torch.meshgrid(
            torch.arange(h, device=pred.device), torch.arange(w, device=pred.device), indexing="ij")
        grids.append(torch.stack((xv, yv), 2).view(-1, 2))
        strides.append(torch.full((h * w,), stride, device=pred.device))
        raws.append(pred.flatten(2).permute(0, 2, 1))
    raw = torch.cat(raws, 1)
    grid = torch.cat(grids, 0).to(raw.dtype)
    stride = torch.cat(strides, 0).to(raw.dtype)
    decoded = raw.clone()
    decoded[..., :2] = (raw[..., :2] + grid) * stride[:, None]
    decoded[..., 2:4] = torch.exp(raw[..., 2:4]) * stride[:, None]
    return raw, decoded, grid, stride


@POSTPROCESS.register("YOLOXPostprocess")
class YOLOXPostprocess:
    def __init__(self, score_thr: float = 0.001, nms_iou: float = 0.65, class_agnostic: bool = False,
                 max_det: int = 300) -> None:
        self.score_thr = score_thr
        self.nms_iou = nms_iou
        self.class_agnostic = class_agnostic
        self.max_det = max_det

    deploy_outputs = ["predictions"]

    @staticmethod
    def deploy(out: DenseHeadOutput) -> torch.Tensor:
        """Export output: ``[B, A, 4 + 1 + C]`` (cxcywh pixels, objectness and class probabilities)."""
        _, dec, _, _ = flatten_dense(out)
        return torch.cat([dec[..., :4], dec[..., 4:].sigmoid()], dim=-1)

    def __call__(self, out: DenseHeadOutput) -> list[Detections]:
        return [Detections(b, s, l) for _, b, s, l in self.select(out)]

    def select(self, out: DenseHeadOutput) -> list[tuple[torch.Tensor, ...]]:
        """Per image ``(anchor indices, boxes, scores, labels)`` of the detections kept after NMS."""
        _, dec, _, _ = flatten_dense(out)
        dec = dec.float()
        boxes = cxcywh_to_xyxy(dec[..., :4])
        obj = dec[..., 4].sigmoid()
        cls = dec[..., 5:].sigmoid()
        results = []
        for i in range(dec.shape[0]):
            cls_conf, cls_idx = cls[i].max(1)
            score = obj[i] * cls_conf
            idx = torch.nonzero(score >= self.score_thr).squeeze(1)
            b, s, l = boxes[i][idx], score[idx], cls_idx[idx]
            if b.numel():
                if self.class_agnostic:
                    k = torchvision.ops.nms(b, s, self.nms_iou)
                else:
                    k = torchvision.ops.batched_nms(b, s, l, self.nms_iou)
                k = k[: self.max_det]
                idx, b, s, l = idx[k], b[k], s[k], l[k]
            results.append((idx, b, s, l))
        return results


@CRITERIA.register("YOLOXCriterion")
class YOLOXCriterion(nn.Module):
    """IoU + objectness + classification losses with SimOTA label assignment.

    Targets: list (one per image) of ``{"boxes": [N,4] xyxy input pixels, "labels": [N]}``.
    """

    def __init__(self, reg_weight: float = 5.0, center_radius: float = 1.5, candidate_topk: int = 10,
                 iou_cost_weight: float = 3.0, use_l1: bool = False) -> None:
        super().__init__()
        self.reg_weight = reg_weight
        self.center_radius = center_radius
        self.candidate_topk = candidate_topk
        self.iou_cost_weight = iou_cost_weight
        self.use_l1 = use_l1  # switched on by the trainer for the final no-augmentation epochs
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, out: DenseHeadOutput, targets: list[dict[str, torch.Tensor]],
                use_l1: bool | None = None) -> dict[str, torch.Tensor]:
        return self.losses_and_assignment(out, targets, use_l1)[0]

    def losses_and_assignment(self, out: DenseHeadOutput, targets: list[dict[str, torch.Tensor]],
                              use_l1: bool | None = None) -> tuple[dict[str, torch.Tensor], list[tuple]]:
        """Losses plus, per image, ``(fg_mask [A], matched_gt [num_fg])`` of the SimOTA assignment
        (reused by heads that add per-instance losses, such as the mask loss of YOLOX-Seg)."""
        use_l1 = self.use_l1 if use_l1 is None else use_l1
        raw, dec, grid, stride = flatten_dense(out)
        num_classes = out.num_classes
        bbox_preds, obj_preds, cls_preds = dec[..., :4], dec[..., 4:5], dec[..., 5:]

        cls_targets, reg_targets, l1_targets, obj_targets, fg_masks = [], [], [], [], []
        assignment: list[tuple] = []
        num_fg = 0.0
        for i, t in enumerate(targets):
            gt_boxes = xyxy_to_cxcywh(t["boxes"].to(dec.dtype))
            gt_classes = t["labels"].long()
            n_anchor = dec.shape[1]
            if gt_boxes.shape[0] == 0:
                cls_targets.append(dec.new_zeros((0, num_classes)))
                reg_targets.append(dec.new_zeros((0, 4)))
                l1_targets.append(dec.new_zeros((0, 4)))
                obj_targets.append(dec.new_zeros((n_anchor, 1)))
                fg_masks.append(torch.zeros(n_anchor, dtype=torch.bool, device=dec.device))
                assignment.append((fg_masks[-1], torch.zeros(0, dtype=torch.long, device=dec.device)))
                continue
            with torch.no_grad():
                fg_mask, matched_cls, matched_iou, matched_gt = self._assign(
                    gt_boxes, gt_classes, bbox_preds[i], cls_preds[i], obj_preds[i], grid, stride, num_classes)
            num_fg += float(fg_mask.sum())
            cls_targets.append(F.one_hot(matched_cls, num_classes).to(dec.dtype) * matched_iou[:, None])
            obj_targets.append(fg_mask[:, None].to(dec.dtype))
            reg_targets.append(gt_boxes[matched_gt])
            fg_masks.append(fg_mask)
            assignment.append((fg_mask, matched_gt))
            if use_l1:
                g = gt_boxes[matched_gt]
                s = stride[fg_mask][:, None]
                l1_targets.append(torch.cat([
                    g[:, :2] / s - grid[fg_mask], torch.log(g[:, 2:] / s + 1e-8)], dim=1))

        cls_t = torch.cat(cls_targets, 0)
        reg_t = torch.cat(reg_targets, 0)
        obj_t = torch.cat(obj_targets, 0)
        fg = torch.cat(fg_masks, 0)
        denom = max(num_fg, 1.0)

        flat_boxes = bbox_preds.reshape(-1, 4)[fg]
        loss_iou = (1 - iou_cxcywh(flat_boxes, reg_t) ** 2).sum() / denom
        loss_obj = self.bce(obj_preds.reshape(-1, 1), obj_t).sum() / denom
        loss_cls = self.bce(cls_preds.reshape(-1, num_classes)[fg], cls_t).sum() / denom
        losses = {"loss_iou": self.reg_weight * loss_iou, "loss_obj": loss_obj, "loss_cls": loss_cls}
        if use_l1:
            l1_t = torch.cat(l1_targets, 0)
            losses["loss_l1"] = F.l1_loss(raw[..., :4].reshape(-1, 4)[fg], l1_t, reduction="sum") / denom
        losses["loss"] = sum(losses.values())
        losses["num_fg"] = torch.tensor(num_fg / max(len(targets), 1))
        return losses, assignment

    def _assign(self, gt_boxes, gt_classes, boxes, cls_logits, obj_logits, grid, stride, num_classes):
        num_gt = gt_boxes.shape[0]
        # Geometry constraint: anchor centers within center_radius * stride of a gt center.
        centers = (grid + 0.5) * stride[:, None]  # [A,2]
        r = self.center_radius * stride[None, :]  # [1,A]
        dl = centers[None, :, 0] - (gt_boxes[:, None, 0] - r)
        dr = (gt_boxes[:, None, 0] + r) - centers[None, :, 0]
        dt = centers[None, :, 1] - (gt_boxes[:, None, 1] - r)
        db = (gt_boxes[:, None, 1] + r) - centers[None, :, 1]
        in_centers = torch.stack([dl, dt, dr, db], 2).min(2).values > 0  # [G,A]
        anchor_filter = in_centers.any(0)
        geometry = in_centers[:, anchor_filter]

        fg_mask = anchor_filter.clone()
        b = boxes[anchor_filter].float()
        n_cand = b.shape[0]
        if n_cand == 0:
            empty = torch.zeros(0, dtype=torch.long, device=boxes.device)
            return fg_mask, empty, b.new_zeros(0), empty
        ious = pairwise_iou_cxcywh(gt_boxes.float(), b)
        iou_cost = -torch.log(ious + 1e-8)
        cls_p = (cls_logits[anchor_filter].float().sigmoid() * obj_logits[anchor_filter].float().sigmoid()).sqrt()
        gt_onehot = F.one_hot(gt_classes, num_classes).float()
        cls_cost = F.binary_cross_entropy(
            cls_p.unsqueeze(0).expand(num_gt, -1, -1), gt_onehot.unsqueeze(1).expand(-1, n_cand, -1),
            reduction="none").sum(-1)
        cost = cls_cost + self.iou_cost_weight * iou_cost + 1e6 * (~geometry).float()

        # SimOTA dynamic-k matching.
        matching = torch.zeros_like(cost, dtype=torch.uint8)
        k = min(self.candidate_topk, n_cand)
        dynamic_ks = torch.clamp(ious.topk(k, dim=1).values.sum(1).int(), min=1).tolist()
        for g in range(num_gt):
            idx = cost[g].topk(dynamic_ks[g], largest=False).indices
            matching[g, idx] = 1
        multi = matching.sum(0) > 1
        if multi.any():
            best = cost[:, multi].argmin(0)
            matching[:, multi] = 0
            matching[best, multi] = 1
        fg_in = matching.sum(0) > 0
        fg_mask[anchor_filter.clone()] = fg_in
        matched_gt = matching[:, fg_in].argmax(0)
        matched_cls = gt_classes[matched_gt]
        matched_iou = (matching * ious).sum(0)[fg_in]
        return fg_mask, matched_cls, matched_iou.to(boxes.dtype), matched_gt

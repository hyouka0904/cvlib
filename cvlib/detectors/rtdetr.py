"""RT-DETR criterion (Hungarian matching, VFL + L1 + GIoU, denoising) and postprocess.

Portions of this file are derived from RT-DETR
(https://github.com/lyuwenyu/RT-DETR), Copyright (c) 2023 lyuwenyu, which
adapts DETR (https://github.com/facebookresearch/detr), Copyright (c) Facebook,
Inc. and its affiliates; both licensed under the Apache License 2.0. Rewritten
for cvlib's interfaces.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

from cvlib.core.registry import CRITERIA, POSTPROCESS
from cvlib.detectors.base import Detections
from cvlib.ops.boxes import cxcywh_to_xyxy, elementwise_generalized_iou, generalized_iou

Indices = list[tuple[torch.Tensor, torch.Tensor]]


class HungarianMatcher(nn.Module):
    """One-to-one assignment minimising focal-class + L1 + GIoU cost."""

    def __init__(self, cost_class: float = 2.0, cost_bbox: float = 5.0, cost_giou: float = 2.0,
                 alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.cost_class, self.cost_bbox, self.cost_giou = cost_class, cost_bbox, cost_giou
        self.alpha, self.gamma = alpha, gamma

    @torch.no_grad()
    def forward(self, logits: torch.Tensor, boxes: torch.Tensor, targets: list[dict[str, torch.Tensor]]) -> Indices:
        bs, nq = logits.shape[:2]
        prob = logits.flatten(0, 1).float().sigmoid()
        out_box = boxes.flatten(0, 1).float()
        tgt_ids = torch.cat([t["labels"] for t in targets])
        tgt_box = torch.cat([t["boxes"] for t in targets])
        prob = prob[:, tgt_ids]
        neg = (1 - self.alpha) * prob ** self.gamma * -(1 - prob + 1e-8).log()
        pos = self.alpha * (1 - prob) ** self.gamma * -(prob + 1e-8).log()
        cost = (self.cost_bbox * torch.cdist(out_box, tgt_box, p=1) + self.cost_class * (pos - neg)
                - self.cost_giou * generalized_iou(cxcywh_to_xyxy(out_box), cxcywh_to_xyxy(tgt_box)))
        cost = cost.view(bs, nq, -1).cpu()
        sizes = [len(t["boxes"]) for t in targets]
        out = []
        for i, c in enumerate(cost.split(sizes, -1)):
            r, k = linear_sum_assignment(c[i].numpy())
            out.append((torch.as_tensor(r, dtype=torch.int64), torch.as_tensor(k, dtype=torch.int64)))
        return out


@CRITERIA.register("RTDETRCriterion")
class RTDETRCriterion(nn.Module):
    """Set-prediction loss applied to the final layer, every auxiliary layer, the
    encoder's top-k proposals and the denoising groups.

    Receives the decoder output dict, whose ``targets`` entry holds the ground
    truth as normalised cxcywh boxes.
    """

    def __init__(self, weight_vfl: float = 1.0, weight_bbox: float = 5.0, weight_giou: float = 2.0,
                 alpha: float = 0.75, gamma: float = 2.0, matcher: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.weights = {"loss_vfl": weight_vfl, "loss_bbox": weight_bbox, "loss_giou": weight_giou}
        self.alpha, self.gamma = alpha, gamma
        self.matcher = HungarianMatcher(**(matcher or {}))

    @staticmethod
    def _src_idx(indices: Indices) -> tuple[torch.Tensor, torch.Tensor]:
        batch = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        return batch, torch.cat([src for src, _ in indices])

    def _losses(self, logits: torch.Tensor, boxes: torch.Tensor, targets: list[dict[str, torch.Tensor]],
                indices: Indices, num_boxes: float) -> dict[str, torch.Tensor]:
        logits, boxes = logits.float(), boxes.float()
        device = logits.device
        b_idx, q_idx = self._src_idx(indices)
        b_idx, q_idx = b_idx.to(device), q_idx.to(device)
        src_boxes = boxes[b_idx, q_idx]
        tgt_boxes = torch.cat([t["boxes"][j.to(device)] for t, (_, j) in zip(targets, indices)], 0)
        tgt_labels = torch.cat([t["labels"][j.to(device)] for t, (_, j) in zip(targets, indices)])
        giou, iou = elementwise_generalized_iou(cxcywh_to_xyxy(src_boxes), cxcywh_to_xyxy(tgt_boxes))

        # varifocal loss: IoU-aware soft target for matched queries
        num_classes = logits.shape[-1]
        classes = torch.full(logits.shape[:2], num_classes, dtype=torch.int64, device=device)
        classes[b_idx, q_idx] = tgt_labels
        onehot = F.one_hot(classes, num_classes + 1)[..., :-1].to(logits.dtype)
        score = torch.zeros(logits.shape[:2], dtype=logits.dtype, device=device)
        score[b_idx, q_idx] = iou.detach()
        target_score = score.unsqueeze(-1) * onehot
        pred = logits.sigmoid().detach()
        weight = self.alpha * pred.pow(self.gamma) * (1 - onehot) + target_score
        vfl = F.binary_cross_entropy_with_logits(logits, target_score, weight=weight, reduction="none")
        return {
            "loss_vfl": vfl.mean(1).sum() * logits.shape[1] / num_boxes,
            "loss_bbox": F.l1_loss(src_boxes, tgt_boxes, reduction="sum") / num_boxes,
            "loss_giou": (1 - giou).sum() / num_boxes,
        }

    @staticmethod
    def _dn_indices(meta: dict[str, Any], targets: list[dict[str, torch.Tensor]]) -> Indices:
        out = []
        for i, t in enumerate(targets):
            n = len(t["labels"])
            if n:
                gt = torch.arange(n, dtype=torch.int64).tile(meta["dn_num_group"])
                out.append((meta["dn_positive_idx"][i].cpu(), gt))
            else:
                out.append((torch.zeros(0, dtype=torch.int64), torch.zeros(0, dtype=torch.int64)))
        return out

    def forward(self, out: dict[str, Any], targets: Any = None, **_: Any) -> dict[str, torch.Tensor]:
        tgts = out["targets"]
        device = out["pred_logits"].device
        n = torch.tensor([float(sum(len(t["labels"]) for t in tgts))], device=device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(n)
            n = n / torch.distributed.get_world_size()
        num_boxes = max(float(n.item()), 1.0)

        totals = {k: torch.zeros((), device=device) for k in self.weights}

        def add(losses: dict[str, torch.Tensor]) -> None:
            for k, v in losses.items():
                totals[k] = totals[k] + v * self.weights[k]

        layers = [{"pred_logits": out["pred_logits"], "pred_boxes": out["pred_boxes"]}] + out.get("aux_outputs", [])
        for o in layers:
            idx = self.matcher(o["pred_logits"], o["pred_boxes"], tgts)
            add(self._losses(o["pred_logits"], o["pred_boxes"], tgts, idx, num_boxes))
        if "dn_aux_outputs" in out:
            idx = self._dn_indices(out["dn_meta"], tgts)
            dn_boxes = num_boxes * out["dn_meta"]["dn_num_group"]
            for o in out["dn_aux_outputs"]:
                add(self._losses(o["pred_logits"], o["pred_boxes"], tgts, idx, dn_boxes))
        return {"loss": sum(totals.values()), **totals}


@POSTPROCESS.register("RTDETRPostprocess")
class RTDETRPostprocess:
    """Top-k over all (query, class) scores; no NMS."""

    def __init__(self, num_top_queries: int = 300, score_thr: float = 0.0) -> None:
        self.num_top_queries = num_top_queries
        self.score_thr = score_thr

    deploy_outputs = ["labels", "boxes", "scores"]

    def deploy(self, out: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Export output: top-k ``labels`` [B, K], ``boxes`` [B, K, 4] (xyxy pixels), ``scores`` [B, K]."""
        logits, boxes = out["pred_logits"].float(), out["pred_boxes"].float()
        h, w = out["image_size"]
        boxes = cxcywh_to_xyxy(boxes) * torch.tensor([w, h, w, h], dtype=boxes.dtype, device=boxes.device)
        num_classes = logits.shape[-1]
        scores, index = torch.topk(logits.sigmoid().flatten(1), min(self.num_top_queries, logits[0].numel()), -1)
        labels = index % num_classes
        query = index // num_classes
        boxes = boxes.gather(1, query.unsqueeze(-1).expand(-1, -1, 4))
        return labels, boxes, scores

    def __call__(self, out: dict[str, Any]) -> list[Detections]:
        labels, boxes, scores = self.deploy(out)
        results = []
        for i in range(labels.shape[0]):
            b, s, lab = boxes[i], scores[i], labels[i]
            if self.score_thr > 0:
                keep = s >= self.score_thr
                b, s, lab = b[keep], s[keep], lab[keep]
            results.append(Detections(b, s, lab))
        return results

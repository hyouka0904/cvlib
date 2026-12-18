"""D-FINE criterion: RT-DETR's set-prediction losses plus Fine-Grained Localization
(FGL) and Decoupled Distillation Focal (DDF, GO-LSD self-distillation) losses.

Portions of this file are derived from D-FINE
(https://github.com/Peterande/D-FINE), Copyright (c) 2024 The D-FINE Authors,
licensed under the Apache License 2.0. Rewritten for cvlib's interfaces.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from cvlib.core.registry import CRITERIA
from cvlib.detectors.rtdetr import HungarianMatcher, Indices, RTDETRCriterion
from cvlib.modules.dfine import bbox2distance
from cvlib.ops.boxes import cxcywh_to_xyxy, elementwise_generalized_iou


def union_indices(indices: Indices, others: list[Indices]) -> Indices:
    """GO-LSD matching union: every (query, target) pair matched by any layer, keeping for
    each query the target it was matched to most often."""
    out = []
    for b, (rows, cols) in enumerate(indices):
        r = torch.cat([rows] + [o[b][0] for o in others])
        c = torch.cat([cols] + [o[b][1] for o in others])
        if not len(r):
            out.append((r.long(), c.long()))
            continue
        pairs, counts = torch.unique(torch.stack([r, c], 1), return_counts=True, dim=0)
        order = torch.argsort(counts, descending=True, stable=True)
        chosen: dict[int, int] = {}
        for q, t in pairs[order].tolist():
            chosen.setdefault(q, t)
        out.append((torch.tensor(list(chosen), dtype=torch.int64),
                    torch.tensor(list(chosen.values()), dtype=torch.int64)))
    return out


@CRITERIA.register("DFINECriterion")
class DFINECriterion(nn.Module):
    """VFL + L1 + GIoU on every layer, the pre-refinement boxes, the encoder proposals and
    the denoising groups; FGL on refined layers; DDF distils the last layer into earlier ones.

    Box and FGL losses use the union of matches across layers (``num_boxes`` is the
    union size); VFL uses each layer's own matching.
    """

    def __init__(self, weight_vfl: float = 1.0, weight_bbox: float = 5.0, weight_giou: float = 2.0,
                 weight_fgl: float = 0.15, weight_ddf: float = 1.5, alpha: float = 0.75, gamma: float = 2.0,
                 temperature: float = 5.0, matcher: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.weights = {"loss_vfl": weight_vfl, "loss_bbox": weight_bbox, "loss_giou": weight_giou,
                        "loss_fgl": weight_fgl, "loss_ddf": weight_ddf}
        self.alpha, self.gamma, self.T = alpha, gamma, temperature
        self.matcher = HungarianMatcher(**(matcher or {}))

    _src_idx = staticmethod(RTDETRCriterion._src_idx)
    _dn_indices = staticmethod(RTDETRCriterion._dn_indices)

    # ------------------------------------------------------------------ pieces
    def _gather(self, o: dict[str, Any], targets: list[dict[str, torch.Tensor]], indices: Indices):
        device = o["pred_logits"].device
        b_idx, q_idx = (t.to(device) for t in self._src_idx(indices))
        tgt_boxes = torch.cat([t["boxes"][j.to(device)] for t, (_, j) in zip(targets, indices)], 0)
        tgt_labels = torch.cat([t["labels"][j.to(device)] for t, (_, j) in zip(targets, indices)])
        return b_idx, q_idx, tgt_boxes, tgt_labels

    def _vfl(self, o, targets, indices, num_boxes) -> torch.Tensor:
        logits = o["pred_logits"].float()
        b_idx, q_idx, tgt_boxes, tgt_labels = self._gather(o, targets, indices)
        _, iou = elementwise_generalized_iou(cxcywh_to_xyxy(o["pred_boxes"][b_idx, q_idx].float()),
                                             cxcywh_to_xyxy(tgt_boxes))
        c = logits.shape[-1]
        classes = torch.full(logits.shape[:2], c, dtype=torch.int64, device=logits.device)
        classes[b_idx, q_idx] = tgt_labels
        onehot = F.one_hot(classes, c + 1)[..., :-1].to(logits.dtype)
        score = torch.zeros(logits.shape[:2], dtype=logits.dtype, device=logits.device)
        score[b_idx, q_idx] = iou.detach()
        target = score.unsqueeze(-1) * onehot
        weight = self.alpha * logits.sigmoid().detach().pow(self.gamma) * (1 - onehot) + target
        loss = F.binary_cross_entropy_with_logits(logits, target, weight=weight, reduction="none")
        return loss.mean(1).sum() * logits.shape[1] / num_boxes

    def _boxes(self, o, targets, indices, num_boxes) -> dict[str, torch.Tensor]:
        b_idx, q_idx, tgt_boxes, _ = self._gather(o, targets, indices)
        src = o["pred_boxes"][b_idx, q_idx].float()
        giou, _ = elementwise_generalized_iou(cxcywh_to_xyxy(src), cxcywh_to_xyxy(tgt_boxes))
        return {"loss_bbox": F.l1_loss(src, tgt_boxes, reduction="sum") / num_boxes,
                "loss_giou": (1 - giou).sum() / num_boxes}

    def _local(self, o, targets, indices, num_boxes, fgl_targets, balance) -> dict[str, torch.Tensor]:
        """FGL on matched queries; DDF (KL to the last layer) on all queries when a teacher is given."""
        reg_max = o["reg_max"]
        b_idx, q_idx, tgt_boxes, _ = self._gather(o, targets, indices)
        corners = o["pred_corners"][b_idx, q_idx].float().reshape(-1, reg_max + 1)
        _, iou = elementwise_generalized_iou(cxcywh_to_xyxy(o["pred_boxes"][b_idx, q_idx].float()),
                                             cxcywh_to_xyxy(tgt_boxes))
        target, w_right, w_left = fgl_targets
        weight = iou.detach().unsqueeze(-1).repeat(1, 4).reshape(-1)
        left = target.long()
        fgl = (F.cross_entropy(corners, left, reduction="none") * w_left
               + F.cross_entropy(corners, left + 1, reduction="none") * w_right)
        losses = {"loss_fgl": (fgl * weight).sum() / num_boxes}

        if "teacher_corners" in o:
            pred = o["pred_corners"].float().reshape(-1, reg_max + 1)
            teacher = o["teacher_corners"].float().reshape(-1, reg_max + 1)
            if torch.equal(pred, teacher):
                losses["loss_ddf"] = pred.sum() * 0
            else:
                w_local = o["teacher_logits"].float().sigmoid().max(dim=-1)[0]
                mask = torch.zeros_like(w_local, dtype=torch.bool)
                mask[b_idx, q_idx] = True
                w_local[b_idx, q_idx] = iou.detach().to(w_local.dtype)
                mask = mask.unsqueeze(-1).repeat(1, 1, 4).reshape(-1)
                w_local = w_local.unsqueeze(-1).repeat(1, 1, 4).reshape(-1).detach()
                kl = F.kl_div(F.log_softmax(pred / self.T, dim=1), F.softmax(teacher.detach() / self.T, dim=1),
                              reduction="none").sum(-1)
                ddf = w_local * (self.T ** 2) * kl
                if balance.get("pos") is None:  # set by the first non-denoising layer, reused for denoising
                    scale = 8 / o["pred_boxes"].shape[0]  # independent of the per-device batch size
                    balance["pos"] = (mask.sum() * scale) ** 0.5
                    balance["neg"] = ((~mask).sum() * scale) ** 0.5
                pos = ddf[mask].mean() if mask.any() else ddf.sum() * 0
                neg = ddf[~mask].mean() if (~mask).any() else ddf.sum() * 0
                losses["loss_ddf"] = (pos * balance["pos"] + neg * balance["neg"]) / (balance["pos"] + balance["neg"])
        return losses

    @staticmethod
    def _mean_count(n: int, device: torch.device) -> float:
        t = torch.tensor([float(n)], device=device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(t)
            t = t / torch.distributed.get_world_size()
        return max(float(t.item()), 1.0)

    # ------------------------------------------------------------------ forward
    def forward(self, out: dict[str, Any], targets: Any = None, **_: Any) -> dict[str, torch.Tensor]:
        tgts = out["targets"]
        device = out["pred_logits"].device
        totals = {k: torch.zeros((), device=device) for k in self.weights}

        def add(losses: dict[str, torch.Tensor]) -> None:
            for k, v in losses.items():
                totals[k] = totals[k] + torch.nan_to_num(v * self.weights[k], nan=0.0)

        def match(o: dict[str, Any]) -> Indices:
            return self.matcher(o["pred_logits"], o["pred_boxes"], tgts)

        num_boxes = self._mean_count(sum(len(t["labels"]) for t in tgts), device)
        indices = match(out)
        aux = out.get("aux_outputs", [])
        pre = out.get("pre_outputs")
        enc = out.get("enc_aux_outputs", [])
        aux_idx = [match(o) for o in aux + ([pre] if pre is not None else [])]
        enc_idx = [match(o) for o in enc]
        go = union_indices(indices, aux_idx + enc_idx)
        num_go = self._mean_count(sum(len(r) for r, _ in go), device)

        reg_max = out["reg_max"]
        b_idx, q_idx, tgt_boxes, _ = self._gather(out, tgts, go)
        fgl = bbox2distance(out["ref_points"][b_idx, q_idx].detach().float(), cxcywh_to_xyxy(tgt_boxes), reg_max,
                            out["reg_scale"], out["up"])
        balance: dict[str, Any] = {}

        add({"loss_vfl": self._vfl(out, tgts, indices, num_boxes)})
        add(self._boxes(out, tgts, go, num_go))
        add(self._local(out, tgts, go, num_go, fgl, balance))
        for o, idx in zip(aux, aux_idx):
            o = {**o, "reg_max": reg_max}
            add({"loss_vfl": self._vfl(o, tgts, idx, num_boxes)})
            add(self._boxes(o, tgts, go, num_go))
            add(self._local(o, tgts, go, num_go, fgl, balance))
        if pre is not None:
            add({"loss_vfl": self._vfl(pre, tgts, aux_idx[-1], num_boxes)})
            add(self._boxes(pre, tgts, go, num_go))
        for o, idx in zip(enc, enc_idx):
            add({"loss_vfl": self._vfl(o, tgts, idx, num_boxes)})
            add(self._boxes(o, tgts, go, num_go))

        if "dn_outputs" in out:
            idx = self._dn_indices(out["dn_meta"], tgts)
            dn_boxes = num_boxes * out["dn_meta"]["dn_num_group"]
            first = out["dn_outputs"][0]
            b_idx, q_idx, tgt_boxes, _ = self._gather(first, tgts, idx)
            dn_fgl = bbox2distance(first["ref_points"][b_idx, q_idx].detach().float(), cxcywh_to_xyxy(tgt_boxes),
                                   reg_max, out["reg_scale"], out["up"])
            for o in out["dn_outputs"]:
                o = {**o, "reg_max": reg_max}
                add({"loss_vfl": self._vfl(o, tgts, idx, dn_boxes)})
                add(self._boxes(o, tgts, idx, dn_boxes))
                add(self._local(o, tgts, idx, dn_boxes, dn_fgl, balance))
            if "dn_pre_outputs" in out:
                o = out["dn_pre_outputs"]
                add({"loss_vfl": self._vfl(o, tgts, idx, dn_boxes)})
                add(self._boxes(o, tgts, idx, dn_boxes))
        return {"loss": sum(totals.values()), **totals}

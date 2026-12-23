"""YOLOX-Seg criterion and postprocess: YOLOX losses / decoding plus YOLACT-style masks.

The mask loss follows YOLACT (Bolya et al., ICCV 2019): per positive anchor, the predicted mask
(sigmoid of coefficients x prototypes) is compared with its assigned ground-truth mask by binary
cross-entropy inside the ground-truth box, normalised by the box area. Written from the paper.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from cvlib.core.registry import CRITERIA, POSTPROCESS
from cvlib.detectors.base import Detections
from cvlib.detectors.yolox import YOLOXCriterion, YOLOXPostprocess
from cvlib.modules.yolox_seg import SegHeadOutput


def flatten_coefs(out: SegHeadOutput) -> torch.Tensor:
    """``[B, A, K]`` coefficients in the anchor order of :func:`cvlib.detectors.yolox.flatten_dense`."""
    return torch.cat([c.flatten(2).permute(0, 2, 1) for c in out.coefs], 1)


def box_crop(boxes: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """``[N, h, w]`` bool: cells of an ``h x w`` grid whose centres lie in ``boxes`` (xyxy, grid units)."""
    ys = torch.arange(h, device=boxes.device, dtype=boxes.dtype)[None, :, None] + 0.5
    xs = torch.arange(w, device=boxes.device, dtype=boxes.dtype)[None, None, :] + 0.5
    b = boxes[:, :, None, None]
    return (xs >= b[:, 0]) & (xs <= b[:, 2]) & (ys >= b[:, 1]) & (ys <= b[:, 3])


@CRITERIA.register("YOLOXSegCriterion")
class YOLOXSegCriterion(YOLOXCriterion):
    """:class:`YOLOXCriterion` plus a mask loss (``loss_mask``).

    Targets additionally carry ``masks`` (``uint8 [N, Hm, Wm]`` at the prototype stride) and
    ``has_mask`` (``bool [N]``). Instances without a mask (box-only annotations) still get the box,
    objectness and class losses but no mask loss."""

    def __init__(self, mask_weight: float = 2.0, max_mask_per_image: int = 100, **kwargs) -> None:
        super().__init__(**kwargs)
        self.mask_weight = mask_weight
        self.max_mask_per_image = max_mask_per_image

    def forward(self, out: SegHeadOutput, targets: list[dict[str, torch.Tensor]],
                use_l1: bool | None = None) -> dict[str, torch.Tensor]:
        losses, assignment = self.losses_and_assignment(out, targets, use_l1)
        coefs = flatten_coefs(out)
        proto = out.proto
        hp, wp = proto.shape[2:]
        stride = float(out.proto_stride)
        total, count = proto.new_zeros(()), 0
        for i, (t, (fg_mask, matched_gt)) in enumerate(zip(targets, assignment)):
            if not len(matched_gt) or "masks" not in t:
                continue
            has_mask = t.get("has_mask")
            keep = has_mask[matched_gt] if has_mask is not None else torch.ones_like(matched_gt, dtype=torch.bool)
            pos = torch.nonzero(fg_mask).squeeze(1)[keep]
            gt_idx = matched_gt[keep]
            if not len(pos):
                continue
            if len(pos) > self.max_mask_per_image:  # bound memory on crowded images, as YOLACT does
                sel = torch.randperm(len(pos), device=pos.device)[: self.max_mask_per_image]
                pos, gt_idx = pos[sel], gt_idx[sel]
            gt = t["masks"][gt_idx, :hp, :wp].to(proto.dtype)
            if gt.shape[1:] != (hp, wp):
                gt = F.pad(gt, (0, wp - gt.shape[2], 0, hp - gt.shape[1]))
            logits = torch.einsum("nk,khw->nhw", coefs[i, pos].to(proto.dtype), proto[i])
            boxes = t["boxes"][gt_idx].to(proto.dtype) / stride
            crop = box_crop(boxes, hp, wp).to(proto.dtype)
            bce = F.binary_cross_entropy_with_logits(logits.float(), gt.float(), reduction="none")
            area = crop.flatten(1).sum(1).clamp(min=1)
            total = total + ((bce * crop).flatten(1).sum(1) / area).sum()
            count += len(pos)
        loss_mask = self.mask_weight * total / max(count, 1)
        losses["loss_mask"] = loss_mask
        losses["loss"] = losses["loss"] + loss_mask
        return losses


@POSTPROCESS.register("YOLOXSegPostprocess")
class YOLOXSegPostprocess(YOLOXPostprocess):
    """:class:`YOLOXPostprocess` plus each detection's mask probabilities at the prototype stride
    (``Detections.masks``); :meth:`Detections.image_masks` maps them onto the original image."""

    deploy_outputs = ["predictions", "coefficients", "prototypes"]

    @staticmethod
    def deploy(out: SegHeadOutput) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # type: ignore[override]
        """YOLOX's ``predictions``, each anchor's mask ``coefficients`` ``[B, A, K]`` and the ``prototypes``
        ``[B, K, Hp, Wp]``; an instance's mask is ``sigmoid(coefficients @ prototypes)``."""
        return YOLOXPostprocess.deploy(out), flatten_coefs(out), out.proto

    def __call__(self, out: SegHeadOutput) -> list[Detections]:
        coefs = flatten_coefs(out)
        results = []
        for i, (idx, b, s, l) in enumerate(self.select(out)):
            masks = torch.einsum("nk,khw->nhw", coefs[i, idx].float(), out.proto[i].float()).sigmoid()
            results.append(Detections(b, s, l, masks=masks, mask_stride=out.proto_stride))
        return results

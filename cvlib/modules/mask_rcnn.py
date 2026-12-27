"""Mask R-CNN head (He et al., 2017) on a feature pyramid: region proposals, box head and mask head.

The layout and the proposal rules follow GluonCV's ``mask_rcnn_fpn_resnet50_v1b_coco`` (Apache-2.0), whose weights load
with the ``mask_rcnn_gluon`` converter: one RPN shared by all levels with one anchor size per level, 14x14 RoI features
that the box head averages to 7x7, and a mask head of four convolutions and a deconvolution (28x28 masks).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
import torchvision
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args
from cvlib.graph.shapes import Shape

BOX_STDS = (0.1, 0.1, 0.2, 0.2)
DELTA_CLIP = 4.42


def decode_deltas(deltas: torch.Tensor, boxes: torch.Tensor, stds: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
                  ) -> torch.Tensor:
    """R-CNN box deltas ``[..., 4]`` relative to ``boxes`` (xyxy) -> xyxy."""
    wh = boxes[..., 2:] - boxes[..., :2]
    ctr = boxes[..., :2] + wh / 2
    d = deltas * deltas.new_tensor(stds)
    c = d[..., :2] * wh + ctr
    half = d[..., 2:].clamp(max=DELTA_CLIP).exp() * wh / 2
    return torch.cat([c - half, c + half], -1)


def encode_deltas(target: torch.Tensor, boxes: torch.Tensor, stds: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
                  ) -> torch.Tensor:
    wh, twh = (boxes[..., 2:] - boxes[..., :2]).clamp(min=1e-3), (target[..., 2:] - target[..., :2]).clamp(min=1e-3)
    ctr, tctr = boxes[..., :2] + wh / 2, target[..., :2] + twh / 2
    return torch.cat([(tctr - ctr) / wh, (twh / wh).log()], -1) / target.new_tensor(stds)


def clip_boxes(boxes: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    h, w = size
    return torch.stack([boxes[..., 0].clamp(0, w - 1), boxes[..., 1].clamp(0, h - 1),
                        boxes[..., 2].clamp(0, w - 1), boxes[..., 3].clamp(0, h - 1)], -1)


def nms_fixed(boxes: torch.Tensor, scores: torch.Tensor, iou: float, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The first ``n`` boxes that suppression keeps, as ``n`` indices, and which of these are not just filling."""
    keep = torchvision.ops.nms(boxes, scores, iou)
    real = torch.cat([torch.ones_like(keep, dtype=torch.bool), keep.new_zeros(n, dtype=torch.bool)])[:n]
    return torch.cat([keep, keep.new_zeros(n)])[:n], real


def base_anchors(size: float, ratios: list[float]) -> torch.Tensor:
    """``[R, 4]`` anchors of the first cell. As in the original R-CNN code they are scaled copies of a 16 px window
    centred at 7.5 with integer sides, on every level."""
    c = 7.5
    out = []
    for r in ratios:
        w = round(math.sqrt(256 / r))
        h = round(w * r)
        w, h = w * size / 16, h * size / 16
        out.append([c - (w - 1) / 2, c - (h - 1) / 2, c + (w - 1) / 2, c + (h - 1) / 2])
    return torch.tensor(out, dtype=torch.float32)


def sample_balanced(labels: torch.Tensor, n: int, positive: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Random indices of at most ``n * positive`` ones (label > 0) and enough zeros (label 0) for ``n``; labels below
    zero are ignored."""
    pos, neg = torch.where(labels > 0)[0], torch.where(labels == 0)[0]
    n_pos = min(len(pos), int(n * positive))
    n_neg = min(len(neg), n - n_pos)
    return (pos[torch.randperm(len(pos), device=pos.device)[:n_pos]],
            neg[torch.randperm(len(neg), device=neg.device)[:n_neg]])


class MaskRCNNHeadArgs(Args):
    num_classes: int = Field(80, ge=1)
    rpn_channels: int = Field(1024, ge=8, description="Channels of the region proposal network")
    box_channels: int = Field(1024, ge=8, description="Width of the box head's two fully connected layers")
    mask_channels: int = Field(256, ge=8, description="Channels of the mask head")
    anchor_scale: float = Field(8.0, gt=0, description="Anchor size as a multiple of the level stride")
    ratios: list[float] = Field([0.5, 1.0, 2.0], min_length=1, description="Anchor aspect ratios (height / width)")
    rpn_nms: float = Field(0.7, gt=0, le=1, description="NMS threshold of the proposals")
    train_proposals: list[int] = Field([12000, 2000], min_length=2, max_length=2,
                                       description="Proposals kept before and after NMS in training")
    test_proposals: list[int] = Field([6000, 1000], min_length=2, max_length=2,
                                      description="Proposals kept before and after NMS in inference")
    roi_samples: int = Field(512, ge=4, description="RoIs per image that train the box head")
    roi_positive: float = Field(0.25, gt=0, lt=1, description="Largest share of positive RoIs among them")


@MODULES.register("MaskRCNNHead", category="head")
class MaskRCNNHead(nn.Module):
    """Mask R-CNN on a pyramid whose last level only proposes regions (P2-P5 and P6). In training the output holds the
    sampled RoIs, their targets and every prediction; in inference the class scores and boxes of the proposals, and
    ``mask_fn(boxes per image)``, which the postprocess calls for the boxes it keeps."""

    Args = MaskRCNNHeadArgs
    ports_in = "*"
    ports_out = 1
    uses_targets = True
    export = False  # the output then holds what MaskRCNNPostprocess.deploy needs

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: MaskRCNNHeadArgs) -> list[Shape]:
        if len(in_shapes) < 2:
            raise ValueError("MaskRCNNHead needs at least two pyramid levels (the last one only proposes regions)")
        if len({s.channels for s in in_shapes}) != 1:
            raise ValueError("MaskRCNNHead inputs must share one channel count")
        strides = [s.stride for s in in_shapes]
        if strides != sorted(set(strides)) or any(s.denominator != 1 for s in strides):
            raise ValueError("MaskRCNNHead inputs must be ordered from smallest to largest integer stride")
        return [Shape(args.num_classes + 1, in_shapes[0].stride, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: MaskRCNNHeadArgs):
        super().__init__()
        self.args = args
        self.num_classes = args.num_classes
        self.strides = [int(s.stride) for s in in_shapes]
        self.proto_stride = 1  # training masks at the network resolution
        ch, a = in_shapes[0].channels, len(args.ratios)
        self.rpn_conv = nn.Conv2d(ch, args.rpn_channels, 3, 1, 1)
        self.rpn_score = nn.Conv2d(args.rpn_channels, a, 1)
        self.rpn_loc = nn.Conv2d(args.rpn_channels, a * 4, 1)
        self.box_fc1 = nn.Linear(ch * 7 * 7, args.box_channels)
        self.box_fc2 = nn.Linear(args.box_channels, args.box_channels)
        self.cls = nn.Linear(args.box_channels, args.num_classes + 1)  # column 0: background
        self.reg = nn.Linear(args.box_channels, args.num_classes * 4)
        self.mask_convs = nn.ModuleList([nn.Conv2d(ch if i == 0 else args.mask_channels, args.mask_channels, 3, 1, 1)
                                         for i in range(4)])
        self.mask_up = nn.ConvTranspose2d(args.mask_channels, args.mask_channels, 2, 2)
        self.mask_out = nn.Conv2d(args.mask_channels, args.num_classes, 1)
        for m in (self.rpn_conv, self.rpn_score, self.rpn_loc, self.box_fc1, self.box_fc2, self.cls):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)
        nn.init.normal_(self.reg.weight, std=0.001)
        nn.init.zeros_(self.reg.bias)
        for m in (*self.mask_convs, self.mask_up, self.mask_out):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(m.bias)
        for i, s in enumerate(self.strides):
            self.register_buffer(f"anchor{i}", base_anchors(s * args.anchor_scale, args.ratios), persistent=False)

    # ------------------------------------------------------------------ parts

    def anchors(self, feats: tuple[torch.Tensor, ...]) -> torch.Tensor:
        out = []
        for i, (f, s) in enumerate(zip(feats, self.strides)):
            base = getattr(self, f"anchor{i}")
            y, x = torch.meshgrid(torch.arange(f.shape[-2], device=f.device) * s,
                                  torch.arange(f.shape[-1], device=f.device) * s, indexing="ij")
            shift = torch.stack([x, y, x, y], -1).reshape(-1, 1, 4)
            out.append((shift + base[None]).reshape(-1, 4))
        return torch.cat(out).float()

    def fixed_proposals(self, scores: torch.Tensor, deltas: torch.Tensor, anchors: torch.Tensor,
                        size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        """:meth:`proposals` of one image with a fixed number of rows, and which of them are proposals (export)."""
        pre, post = self.args.test_proposals
        s, idx = scores.float().topk(min(pre, len(anchors)))
        boxes = clip_boxes(decode_deltas(deltas.float()[idx], anchors[idx]), size)
        ok = ((boxes[:, 2:] - boxes[:, :2]) >= 0).all(1)
        # an impossible box becomes a point with the lowest score
        keep, real = nms_fixed(boxes * ok[:, None], torch.where(ok, s, -1e4), self.args.rpn_nms, post)
        return boxes[keep] * ok[keep][:, None], real & ok[keep]

    @torch.no_grad()
    def proposals(self, scores: torch.Tensor, deltas: torch.Tensor, anchors: torch.Tensor,
                  size: tuple[int, int]) -> list[torch.Tensor]:
        pre, post = self.args.train_proposals if self.training else self.args.test_proposals
        out = []
        for s, d in zip(scores.float(), deltas.float()):
            s, idx = s.topk(min(pre, len(s)))
            boxes = clip_boxes(decode_deltas(d[idx], anchors[idx]), size)
            ok = ((boxes[:, 2:] - boxes[:, :2]) >= 0).all(1)
            boxes, s = boxes[ok], s[ok]
            out.append(boxes[torchvision.ops.nms(boxes, s, self.args.rpn_nms)[:post]])
        return out

    def fixed_roi_features(self, feats: tuple[torch.Tensor, ...], rois: torch.Tensor) -> torch.Tensor:
        """:meth:`roi_features` of ``[N, 5]`` RoIs without choosing rows: every level is read for every box."""
        k = self.level(rois, len(feats) - 1)
        out = [torchvision.ops.roi_align(f, rois, 14, 1 / s, 2, aligned=False) * (k == i)[:, None, None, None]
               for i, (f, s) in enumerate(zip(feats[:-1], self.strides))]
        return torch.stack(out).sum(0)

    def level(self, rois: torch.Tensor, levels: int) -> torch.Tensor:
        """The feature map that fits the size of each box: 224 px belong to stride 16."""
        wh = rois[:, 3:] - rois[:, 1:3] + 1
        k = torch.floor(4 + torch.log2(wh.prod(1).clamp(min=0).sqrt() / 224 + 1e-6))
        first = round(math.log2(self.strides[0]))
        return (k.clamp(first, first + levels - 1) - first).long()

    def roi_features(self, feats: tuple[torch.Tensor, ...], boxes: list[torch.Tensor]) -> torch.Tensor:
        """``[sum N, C, 14, 14]``, each box from the level that fits its size (224 px -> stride 16)."""
        rois = torch.cat([torch.cat([b.new_full((len(b), 1), i), b], 1) for i, b in enumerate(boxes)]).float()
        levels = feats[:-1]
        k = self.level(rois, len(levels))
        out = feats[0].new_zeros((len(rois), feats[0].shape[1], 14, 14))
        for i, f in enumerate(levels):
            at = torch.where(k == i)[0]
            if len(at):
                got = torchvision.ops.roi_align(f, rois[at].to(f.dtype), 14, 1 / self.strides[i], 2, aligned=False)
                out = out.index_put((at,), got.to(out.dtype))
        return out

    def box_head(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Gluon's average pooling: 3x3, stride 2, padding 1, the padded zeros counted
        x = F.avg_pool2d(x, 3, 2, 1).flatten(1)
        x = F.relu(self.box_fc2(F.relu(self.box_fc1(x))))
        return self.cls(x), self.reg(x).view(-1, self.num_classes, 4)

    def mask_head(self, x: torch.Tensor) -> torch.Tensor:
        for conv in self.mask_convs:
            x = F.relu(conv(x))
        return self.mask_out(F.relu(self.mask_up(x)))

    # ------------------------------------------------------------------ training targets

    @torch.no_grad()
    def sample_rois(self, proposals: list[torch.Tensor], targets: list[dict[str, torch.Tensor]],
                    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """RoIs per image, their class (0 = background), box targets and matched ground truth (positives first)."""
        rois, labels, deltas, matched = [], [], [], []
        for p, t in zip(proposals, targets):
            gt = t["boxes"].to(p)
            p = torch.cat([p, gt])
            if len(gt):
                iou, m = torchvision.ops.box_iou(p, gt).max(1)
                lab = torch.where(iou >= 0.5, t["labels"].to(p.device).long()[m] + 1, 0)
            else:
                m = lab = torch.zeros(len(p), dtype=torch.long, device=p.device)
            pos, neg = sample_balanced(lab, self.args.roi_samples, self.args.roi_positive)
            idx = torch.cat([pos, neg])
            rois.append(p[idx])
            labels.append(lab[idx])
            deltas.append(encode_deltas(gt[m[idx]], p[idx], BOX_STDS) if len(gt) else p.new_zeros((len(idx), 4)))
            matched.append(m[pos])
        return rois, torch.cat(labels), torch.cat(deltas), matched

    # ------------------------------------------------------------------ forward

    def forward(self, *feats: torch.Tensor, targets: list[dict[str, torch.Tensor]] | None = None,
                image_size: tuple[int, int] | None = None) -> dict[str, Any]:
        if image_size is None:
            raise ValueError("MaskRCNNHead needs image_size (GraphModel passes the input size)")
        scores, deltas = [], []
        for f in feats:
            x = F.relu(self.rpn_conv(f))
            scores.append(self.rpn_score(x).permute(0, 2, 3, 1).flatten(1))
            deltas.append(self.rpn_loc(x).permute(0, 2, 3, 1).reshape(len(x), -1, 4))
        rpn_scores, rpn_deltas = torch.cat(scores, 1), torch.cat(deltas, 1)
        anchors = self.anchors(feats)
        if self.export:
            return {"feats": feats, "rpn_scores": rpn_scores, "rpn_deltas": rpn_deltas, "anchors": anchors,
                    "image_size": image_size, "head": self}
        boxes = self.proposals(rpn_scores, rpn_deltas, anchors, image_size)
        if self.training and targets is not None:
            rois, labels, box_targets, matched = self.sample_rois(boxes, targets)
            pooled = self.roi_features(feats, rois)
            cls, reg = self.box_head(pooled)
            pos = torch.where(labels > 0)[0]
            return {"rpn_scores": rpn_scores, "rpn_deltas": rpn_deltas, "anchors": anchors, "image_size": image_size,
                    "cls": cls, "reg": reg, "labels": labels, "box_targets": box_targets, "positive": pos,
                    "mask_logits": self.mask_head(pooled[pos]), "matched": matched,
                    "mask_rois": [r[: len(m)] for r, m in zip(rois, matched)]}
        cls, reg = self.box_head(self.roi_features(feats, boxes))
        n = [len(b) for b in boxes]

        def mask_fn(kept: list[torch.Tensor], labels: list[torch.Tensor]) -> list[torch.Tensor]:
            """Mask probabilities ``[N, 28, 28]`` of the given class inside each box."""
            lab = torch.cat(labels)
            logits = self.mask_head(self.roi_features(feats, kept)) if len(lab) else feats[0].new_zeros((0, 1, 28, 28))
            probs = logits.float().sigmoid()[torch.arange(len(lab), device=lab.device), lab]
            return list(probs.split([len(k) for k in kept]))

        return {"proposals": boxes, "cls": list(cls.split(n)), "reg": list(reg.split(n)), "image_size": image_size,
                "mask_fn": mask_fn}

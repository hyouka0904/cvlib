"""COCO-style evaluation with pycocotools."""

from __future__ import annotations

import contextlib
import io
from typing import Any

import torch

from cvlib.engine import dist, scores
from cvlib.engine.precision import autocast

COCO_STAT_NAMES = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
# metric-name prefix per COCO IoU type: box metrics keep the plain names (AP, AP50, ...) so detection
# runs, logs and checkpoints stay as they were; mask metrics are mask_AP, mask_AP50, ...
IOU_PREFIX = {"bbox": "", "segm": "mask_"}


def stat_names(iou_types: tuple[str, ...] | list[str] = ("bbox",)) -> list[str]:
    return [IOU_PREFIX[t] + n for t in iou_types for n in COCO_STAT_NAMES]


def segm_ground_truth(data: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Ground truth for mask evaluation: instances annotated with a box only are turned into crowd
    (``iscrowd=1``) regions shaped like their box, so detections on them are ignored rather than counted
    as false positives, and they are not counted as missed masks. The box is *not* used as a true mask.
    Returns the new data and how many instances were converted."""
    anns, converted = [], 0
    for a in data.get("annotations", []):
        if not a.get("segmentation") and not a.get("iscrowd", 0):
            x, y, w, h = a["bbox"]
            a = {**a, "iscrowd": 1, "segmentation": [[x, y, x + w, y, x + w, y + h, x, y + h]]}
            converted += 1
        anns.append(a)
    return {**data, "annotations": anns}, converted


def merge_ranks(parts: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Join the detections of every rank. A DistributedSampler pads the dataset with repeated images so
    that each rank gets as many; an image's detections are kept from the first rank that saw it, or the
    repeats would count as duplicate false positives."""
    owner: dict[int, int] = {}
    out = []
    for rank, part in enumerate(parts):
        for r in part:
            if owner.setdefault(r["image_id"], rank) == rank:
                out.append(r)
    return out


class COCOEvaluator:
    """COCO evaluation of detections (``iou_types=("bbox",)``) or, for instance segmentation, of boxes and
    masks (``("bbox", "segm")``): detections then carry an RLE ``segmentation`` on the original image."""

    def __init__(self, ann_file: str, cat_ids: list[int], iou_types: tuple[str, ...] | list[str] = ("bbox",)) -> None:
        self.ann_file = ann_file
        self.cat_ids = cat_ids
        self.iou_types = tuple(iou_types)
        unknown = set(self.iou_types) - set(IOU_PREFIX)
        if unknown:
            raise ValueError(f"unknown COCO IoU type(s) {sorted(unknown)}; expected 'bbox' or 'segm'")
        self.image_ids: list[int] | None = None
        self.last_results: list[dict[str, Any]] = []  # detections of the last evaluate(), for errors()
        self.sample_scores: dict[str, Any] | None = None  # of the last score(): cvlib.engine.scores

    @torch.no_grad()
    def predict(self, detector: Any, loader: Any, device: torch.device,
                amp_dtype: torch.dtype | None = None) -> list[dict[str, Any]]:
        detector.eval()
        results: list[dict[str, Any]] = []
        for images, _, metas in loader:
            images = images.to(device, non_blocking=True)
            with autocast(device, amp_dtype):
                dets = detector.predict(images)
            for d, meta in zip(dets, metas):
                d = d.to("cpu").unresize(meta["ratio"])
                if "orig_size" in meta:  # boxes may reach into the padding
                    h, w = meta["orig_size"]
                    b = d.boxes
                    d.boxes = torch.stack([b[:, 0].clamp(0, w), b[:, 1].clamp(0, h),
                                           b[:, 2].clamp(0, w), b[:, 3].clamp(0, h)], 1)
                rles = self._rles(d, meta) if "segm" in self.iou_types else None
                for j, (box, score, label) in enumerate(zip(d.boxes.tolist(), d.scores.tolist(), d.labels.tolist())):
                    x1, y1, x2, y2 = box
                    results.append({
                        "image_id": int(meta["image_id"]),
                        "category_id": int(self.cat_ids[int(label)]),
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": float(score),
                    })
                    if rles is not None:
                        results[-1]["segmentation"] = rles[j]
        return merge_ranks(dist.all_gather_objects(results))

    @staticmethod
    def _rles(d: Any, meta: dict[str, Any]) -> list[dict[str, Any]]:
        """RLE of each detection's mask on the original image (``d`` already unresized)."""
        import numpy as np
        from pycocotools import mask as mask_utils

        if d.masks is None:
            raise ValueError("mask evaluation needs an instance segmentation model (detections have no masks)")
        out: list[dict[str, Any]] = []
        for k in range(0, len(d), 50):  # bounded memory: 50 full-size masks at a time
            part = d.pick(slice(k, k + 50)).image_masks(meta["ratio"], meta["orig_size"])
            arr = np.asfortranarray(part.numpy().transpose(1, 2, 0).astype(np.uint8))
            for rle in mask_utils.encode(arr):
                rle["counts"] = rle["counts"].decode("ascii")
                out.append(rle)
        return out

    def score(self, results: list[dict[str, Any]], image_ids: list[int] | None = None) -> dict[str, float]:
        import json
        from pathlib import Path

        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        self.sample_scores = None
        if not results:
            self.sample_scores = self._nothing_found(image_ids)
            return {k: 0.0 for k in stat_names(self.iou_types)}
        data = json.loads(Path(self.ann_file).read_text(encoding="utf-8"))
        stats: dict[str, Any] = {}
        summary = []
        for iou_type in self.iou_types:
            gt_data, converted = segm_ground_truth(data) if iou_type == "segm" else (data, 0)
            with contextlib.redirect_stdout(io.StringIO()):
                gt = COCO()
                gt.dataset = gt_data
                gt.createIndex()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                # mask results go in without their box, so pycocotools takes area and box from the mask
                dets = ([{k: v for k, v in r.items() if k != "bbox"} for r in results if "segmentation" in r]
                        if iou_type == "segm" else [{k: v for k, v in r.items() if k != "segmentation"}
                                                    for r in results])
                if not dets:
                    raise ValueError("mask evaluation got no masks: is this an instance segmentation model?")
                dt = gt.loadRes(dets)
                ev = COCOeval(gt, dt, iou_type)
                if image_ids is not None:
                    ev.params.imgIds = image_ids
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
            prefix = IOU_PREFIX[iou_type]
            stats.update({prefix + name: float(v) for name, v in zip(COCO_STAT_NAMES, ev.stats)})
            if iou_type == self.iou_types[-1]:  # masks, when there are any
                what = f"{prefix}AP"
                self.sample_scores = scores.make(f"{what} of the image", "higher", *scores.image_ap(ev), what,
                                                 stats[what])
            title = {"bbox": "Box", "segm": "Mask"}[iou_type]
            note = f" ({converted} box-only instances ignored as crowd regions)" if converted else ""
            summary.append(f"{title} AP{note}:\n{buf.getvalue()}" if len(self.iou_types) > 1 else buf.getvalue())
        stats["_summary"] = "".join(summary)
        return stats

    def _nothing_found(self, image_ids: list[int] | None) -> dict[str, Any] | None:
        """The scores of a model without a single detection: 0 for every image with a box to find."""
        import json
        from pathlib import Path

        data = json.loads(Path(self.ann_file).read_text(encoding="utf-8"))
        cats = {c["id"] for c in data["categories"]}
        used = {a["image_id"] for a in data["annotations"] if not a.get("iscrowd") and a["category_id"] in cats}
        ids = [i for i in (image_ids or sorted(im["id"] for im in data["images"])) if i in used]
        names = {im["id"]: im.get("file_name") for im in data["images"]}
        what = f"{IOU_PREFIX[self.iou_types[-1]]}AP"
        return scores.make(f"{what} of the image", "higher", [scores.key(i, names.get(i)) for i in ids],
                           [0.0] * len(ids), what, 0.0)

    def evaluate(self, detector: Any, loader: Any, device: torch.device,
                 amp_dtype: torch.dtype | None = None, image_ids: list[int] | None = None) -> dict[str, float]:
        """``image_ids``: score these images only (the loader covers a part of the annotation file)."""
        results = self.predict(detector, loader, device, amp_dtype)
        if not dist.is_main():
            return {}
        self.last_results, self.image_ids = results, image_ids
        return self.score(results, image_ids)

    def errors(self, results: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Error breakdown (cls / loc / both / dupe / bkg / miss, see cvlib.engine.errors) of the results."""
        import json
        from pathlib import Path

        from cvlib.engine.errors import analyze

        gt = json.loads(Path(self.ann_file).read_text(encoding="utf-8"))
        if self.image_ids is not None:
            keep = set(self.image_ids)
            gt = {**gt, "images": [im for im in gt["images"] if im["id"] in keep],
                  "annotations": [a for a in gt["annotations"] if a["image_id"] in keep]}
        return analyze(gt, self.last_results if results is None else results)

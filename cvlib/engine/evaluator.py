"""COCO-style evaluation with pycocotools."""

from __future__ import annotations

import contextlib
import io
from typing import Any

import torch

from cvlib.engine import dist
from cvlib.engine.precision import autocast

COCO_STAT_NAMES = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]


class COCOEvaluator:
    def __init__(self, ann_file: str, cat_ids: list[int]) -> None:
        self.ann_file = ann_file
        self.cat_ids = cat_ids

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
                for box, score, label in zip(d.boxes.tolist(), d.scores.tolist(), d.labels.tolist()):
                    x1, y1, x2, y2 = box
                    results.append({
                        "image_id": int(meta["image_id"]),
                        "category_id": int(self.cat_ids[int(label)]),
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": float(score),
                    })
        gathered = dist.all_gather_objects(results)
        return [r for part in gathered for r in part]

    def score(self, results: list[dict[str, Any]], image_ids: list[int] | None = None) -> dict[str, float]:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO(self.ann_file)
        if not results:
            return {k: 0.0 for k in COCO_STAT_NAMES}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dt = gt.loadRes(results)
            ev = COCOeval(gt, dt, "bbox")
            if image_ids is not None:
                ev.params.imgIds = image_ids
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        stats = {name: float(v) for name, v in zip(COCO_STAT_NAMES, ev.stats)}
        stats["_summary"] = buf.getvalue()  # type: ignore[assignment]
        return stats

    def evaluate(self, detector: Any, loader: Any, device: torch.device,
                 amp_dtype: torch.dtype | None = None) -> dict[str, float]:
        results = self.predict(detector, loader, device, amp_dtype)
        if not dist.is_main():
            return {}
        return self.score(results)

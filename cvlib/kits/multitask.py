"""Several tasks from one backbone: the class and the distance of every pixel.

**Model.** The set-up of Kendall et al. (*Multi-Task Learning Using Uncertainty to Weigh Losses*, CVPR 2018) for two of
its tasks: a dilated ResNet with atrous pyramid pooling, shared, and a small decoder per task. The first output of the
graph is the segmentation, the second the inverse depth in 1/metres. The weight of each loss is learned.

**Data.** A semantic segmentation dataset (``ann_file`` with ``img_dir`` / ``mask_dir``, or ``root``) plus ``depth_dir``
with a depth map of the same stem for every image, in the formats of :mod:`cvlib.kits.depth`. Images without a map train
the segmentation only.

**Metrics.** ``mIoU`` picks the checkpoint; ``abs_rel``, ``rmse`` (metres) and ``delta1`` of the depth, not aligned.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cvlib.core.registry import CRITERIA
from cvlib.data.segmentation import IGNORE_INDEX, build_dataset, overlay
from cvlib.engine.precision import autocast
from cvlib.engine.segment import confusion, metrics_from_confusion
from cvlib.kits.base import BestSoFar, Kit, Metric, Prediction, Sample, chw, load_image, side_by_side
from cvlib.kits.dense import JointTransform, colorize, resize_multiple
from cvlib.kits.depth import depth_metrics, read_depth


@CRITERIA.register("UncertaintyWeightedLoss")
class UncertaintyWeightedLoss(nn.Module):
    """``exp(-s1) CE + s1 / 2 + exp(-s2) / 2 L1 + s2 / 2`` with learned ``s = log(sigma^2)`` (equation 10 of the
    paper): cross entropy of the classes and L1 error of the inverse depth. ``learned: false`` keeps ``s`` at 0."""

    def __init__(self, learned: bool = True) -> None:
        super().__init__()
        self.log_var = nn.Parameter(torch.zeros(2), requires_grad=bool(learned))

    def forward(self, out: tuple[Any, Any], targets: list[dict[str, torch.Tensor]], **_: object
                ) -> dict[str, torch.Tensor]:
        logits, inverse = (o.float() for o in out)
        mask = torch.stack([t["mask"] for t in targets]).to(logits.device).long()
        depth = torch.stack([t["depth"] for t in targets]).to(logits.device).float()
        labelled, known = mask != IGNORE_INDEX, depth > 0
        ce = F.cross_entropy(logits, mask, ignore_index=IGNORE_INDEX, reduction="sum") / labelled.sum().clamp(min=1)
        l1 = (inverse[:, 0] - 1 / depth.clamp(min=1e-3)).abs()[known].sum() / known.sum().clamp(min=1)
        a, b = self.log_var
        loss = logits.sum() * 0 + inverse.sum() * 0
        if labelled.any():
            loss = loss + (-a).exp() * ce + a / 2
        if known.any():
            loss = loss + (-b).exp() / 2 * l1 + b / 2
        return {"loss": loss, "loss_segmentation": ce.detach(), "loss_depth": l1.detach(),
                "weight_segmentation": (-a).exp().detach(), "weight_depth": (-b).exp().detach() / 2}


class MultiTaskDataset:
    def __init__(self, cfg: dict[str, Any], transform: JointTransform | None, size: tuple[int, int]) -> None:
        self.seg = build_dataset(cfg, keep_all_ignore=True)
        self.classes = self.seg.classes
        d = Path(cfg.get("depth_dir") or "")
        if not cfg.get("depth_dir") or not d.is_dir():
            raise ValueError(f"no depth folder: data needs depth_dir (got {cfg.get('depth_dir')})")
        maps = {p.relative_to(d).with_suffix(""): p for p in d.rglob("*") if p.suffix in (".png", ".npy")}
        self.maps = [maps.get(Path(it["file_name"]).with_suffix("")) for it in self.seg.items]
        if self.maps and not any(self.maps):
            raise ValueError(f"no image has a depth map with the same name in {d}")
        self.scale, self.max_depth = float(cfg.get("depth_scale", 1000)), float(cfg.get("max_depth", 0) or 0)
        self.transform, self.size = transform, size

    def __len__(self) -> int:
        return len(self.seg)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        image, mask, meta = self.seg.load(i)
        depth = read_depth(self.maps[i], self.scale) if self.maps[i] else np.zeros(mask.shape, np.float32)
        if depth.shape != mask.shape:
            raise ValueError(f"{self.maps[i]} has the size {depth.shape[::-1]}, its image {mask.shape[::-1]}")
        if self.max_depth:
            depth[depth > self.max_depth] = 0
        if self.transform:
            image, m, zoom = self.transform(image, {"mask": mask, "depth": depth}, {"mask": IGNORE_INDEX})
            mask, depth = m["mask"], m["depth"] / np.float32(zoom)  # what is enlarged looks nearer
        else:
            image = resize_multiple(image, self.size, 32)
        return (chw(image), {"mask": torch.from_numpy(mask.astype(np.int64)), "depth": torch.from_numpy(depth)},
                {"file": meta["file"]})


class MultiTaskKit(Kit):
    task = "multitask"
    onnx_outputs = ("logits", "inverse_depth")
    free_size = {2: "height", 3: "width"}
    size_step = 32
    best = "mIoU"
    sample_score = ("wrong pixels", "lower")
    metric_info = {"mIoU": Metric(), "pixel_acc": Metric(), "abs_rel": Metric("lower", False),
                   "rmse": Metric("lower", False), "delta1": Metric()}
    default_size = 512

    def dataset(self, cfg: dict[str, Any], train: bool) -> MultiTaskDataset:
        joint = JointTransform(self.size, self.recipe.get("augment")) if train else None
        return MultiTaskDataset(cfg, joint, self.size)

    @staticmethod
    def maps(model: nn.Module, x: torch.Tensor, shape: tuple[int, int], device: torch.device,
             amp: torch.dtype | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Class index and depth in metres of every pixel of one image, at its own size."""
        with autocast(device, amp):
            y = model(x[None].to(device))
        if not isinstance(y, tuple) or len(y) != 2:
            raise ValueError("the model needs two outputs: segmentation and inverse depth")
        seg, inverse = (F.interpolate(v.float().cpu(), size=shape, mode="bilinear", align_corners=False)[0] for v in y)
        return seg.argmax(0).numpy(), 1 / np.clip(inverse[0].numpy(), 1e-3, None)

    def evaluate(self, model, loader, device, amp, out):  # noqa: ANN001
        n = len(self.classes or [])
        cm, depths, worst, count = np.zeros((n, n), np.int64), [], BestSoFar(), 0
        for x, targets, metas in loader:
            for v, t, meta in zip(x, targets, metas):
                mask, depth = t["mask"].numpy(), t["depth"].numpy()
                seg, dist = self.maps(model, v, mask.shape, device, amp)
                one = confusion(mask, seg, n)
                cm += one
                count += 1
                wrong = 1 - float(np.trace(one)) / max(int(one.sum()), 1) if one.sum() else 0.0
                note = f"pixel error {wrong:.3f}"
                if (depth > 0).any():
                    depths.append(depth_metrics(dist, depth))
                    note += f", abs_rel {depths[-1]['abs_rel']:.3f}"
                worst.add(Sample(Path(meta["file"]).name, wrong, wrong,
                                 lambda f=meta["file"], s=seg, d=dist: self.draw(load_image(f), s, d), note,
                                 panels=lambda f=meta["file"], s=seg, d=dist, m=mask, g=depth, t=note: self.panels(
                                     load_image(f), s, d, m, g, t)))
        if not cm.sum():
            raise ValueError("no labelled pixels to evaluate")
        m = metrics_from_confusion(cm)
        metrics = {"mIoU": m["mIoU"], "pixel_acc": m["pixel_acc"],
                   **({k: float(np.mean([d[k] for d in depths])) for k in depths[0]} if depths else {})}
        rows = [[c["name"], m["gt_pixels"][i], m["iou"][i], m["acc"][i]] for i, c in enumerate(self.classes or [])]
        return self.report(metrics, worst, count, out,
                           [{"title": "per_class", "columns": ["class", "pixels", "IoU", "recall"], "rows": rows}])

    def panels(self, image: np.ndarray, seg: np.ndarray, dist: np.ndarray, mask: np.ndarray, depth: np.ndarray,
               note: str) -> tuple[Any, Any, Any]:
        """Classes on the left, depth on the right."""
        truth = image.copy()
        known = mask != IGNORE_INDEX
        truth[known] = self.draw(image, np.where(known, mask, 0), np.ones_like(dist))[:, image.shape[1]:2 *
                                                                                      image.shape[1]][known]
        return image, side_by_side(truth, colorize(1 / np.maximum(depth, 1e-6), depth > 0)), (
            self.draw(image, seg, dist)[:, image.shape[1]:], note)

    def draw(self, image: np.ndarray, seg: np.ndarray, depth: np.ndarray) -> np.ndarray:
        classes = self.classes or []
        ids = np.array([c["id"] for c in classes], np.uint8)[seg]
        return side_by_side(image, overlay(image, ids, classes), colorize(1 / depth))

    def onnx_meta(self, size: tuple[int, int]) -> dict[str, Any]:
        return {"input": {"resize": "multiple", "multiple": 32}}

    def predict(self, model, image, device):  # noqa: ANN001
        seg, depth = self.maps(model, chw(resize_multiple(image, self.size, 32)), image.shape[:2], device)
        if not self.classes:
            n = max(int(self.recipe.get("num_classes") or 0), int(seg.max()) + 1)
            self.classes = [{"id": i + 1, "name": str(i + 1)} for i in range(n)]
        share = np.bincount(seg.ravel(), minlength=len(self.classes)) / seg.size
        found = [{"name": c["name"], "share": round(float(share[i]), 4),
                  "median_depth": round(float(np.median(depth[seg == i])), 3)}
                 for i, c in enumerate(self.classes) if share[i] > 0]
        found.sort(key=lambda s: -s["share"])
        return Prediction({"classes": found}, self.draw(image, seg, depth),
                          [{"title": "segments", "columns": ["class", "share", "depth"],
                            "rows": [[s["name"], s["share"], s["median_depth"]] for s in found[:30]]}],
                          {"class_index": seg.astype(np.uint8), "depth": depth.astype(np.float32)})


__all__ = ["MultiTaskDataset", "MultiTaskKit", "UncertaintyWeightedLoss"]

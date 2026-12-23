"""Semantic segmentation: training, evaluation and the metrics report.

**Metrics** (validation, on the original image size, over labelled pixels only):

* ``val_loss``: cross-entropy over labelled pixels, at the network input size;
* ``pixel_acc``: correctly classified labelled pixels / labelled pixels;
* ``mean_acc``: mean over the classes present in the ground truth of their pixel recall;
* ``mIoU``: mean over the classes of IoU = TP / (TP + FP + FN), taken from the confusion matrix accumulated over
  the whole validation set (not per image). A class that is absent from the ground truth *and* never predicted
  has no IoU (0 / 0) and is left out of the mean; a class absent from the ground truth but predicted somewhere
  has IoU 0 and pulls the mean down. ``per_class[i]["present"]`` says which classes counted.

Ignored pixels (mask value 0, padding, unknown ids) are excluded from every number: predictions there are
neither right nor wrong.

**best.pt** follows ``mIoU``; on a tie the lower ``val_loss`` wins.

The work directory gets the files of a classification run plus ``segmentation.json`` (the last evaluation's
report, with every validation image's scores) and ``seg_preds/<image_id>.png``: the predicted raw-id mask of
each validation image (up to ``train.seg_samples`` images, default 200), for the experiment page's sample viewer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cvlib.data.segmentation import (
    IGNORE_INDEX,
    SegTrainTransform,
    SegValTransform,
    build_dataset,
    check_class_map,
    collate,
    index_to_id,
    seg_resize,
    unresize_probs,
    write_mask,
)
from cvlib.engine import dist
from cvlib.engine.classify import ClassificationTrainer
from cvlib.engine.precision import autocast
from cvlib.engine.report import write_json_atomic

REPORT_NAME = "segmentation.json"
PRED_DIR = "seg_preds"


def describe(classes: list[dict[str, Any]]) -> str:
    return ", ".join(f"{i}: {c['name']} (id {c['id']})" for i, c in enumerate(classes))


# ---------------------------------------------------------------------------- metrics


def confusion(gt: np.ndarray, pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Pixel confusion matrix (rows: true index, columns: predicted index) over pixels with ``gt`` not ignored."""
    valid = gt != IGNORE_INDEX
    g = gt[valid].astype(np.int64)
    p = pred[valid].astype(np.int64)
    if g.size and (g.max() >= num_classes or p.max() >= num_classes):
        raise ValueError(f"an index is outside the {num_classes} classes")
    return np.bincount(g * num_classes + p, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def metrics_from_confusion(cm: np.ndarray) -> dict[str, Any]:
    """mIoU, pixel accuracy, mean accuracy and per-class IoU / accuracy from a pixel confusion matrix."""
    tp = np.diag(cm).astype(float)
    gt = cm.sum(1).astype(float)
    pred = cm.sum(0).astype(float)
    union = gt + pred - tp
    present = union > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(present, tp / union, np.nan)
        acc = np.where(gt > 0, tp / gt, np.nan)
    total = cm.sum()
    return {
        "mIoU": float(np.nanmean(iou)) if present.any() else 0.0,
        "pixel_acc": float(tp.sum() / total) if total else 0.0,
        "mean_acc": float(np.nanmean(acc)) if (gt > 0).any() else 0.0,
        "iou": [None if np.isnan(v) else float(v) for v in iou],
        "acc": [None if np.isnan(v) else float(v) for v in acc],
        "gt_pixels": gt.astype(int).tolist(), "pred_pixels": pred.astype(int).tolist(),
        "present": present.tolist(),
    }


def segmentation_report(cm: np.ndarray, classes: list[dict[str, Any]], loss: float | None = None,
                        samples: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    n = len(classes)
    if cm.shape != (n, n):
        raise ValueError(f"the model gives {cm.shape[0]} classes but the class map has {n}")
    if cm.sum() == 0:
        raise ValueError("no labelled pixels to evaluate")
    m = metrics_from_confusion(cm)
    metrics = {"mIoU": m["mIoU"], "pixel_acc": m["pixel_acc"], "mean_acc": m["mean_acc"]}
    if loss is not None:
        metrics["val_loss"] = float(loss)
    per_class = [{"index": i, "id": c["id"], "name": c["name"], "color": c.get("color"), "iou": m["iou"][i],
                  "acc": m["acc"][i], "gt_pixels": m["gt_pixels"][i], "pred_pixels": m["pred_pixels"][i],
                  "present": m["present"][i]} for i, c in enumerate(classes)]
    return {"task": "semantic_seg", "classes": classes, "metrics": metrics, "per_class": per_class,
            "confusion": cm.tolist(), "num_samples": len(samples or []), "samples": samples or [],
            "best_metric": "mIoU", "ignore_value": 0, "ignore_index": IGNORE_INDEX,
            "miou_rule": "mean IoU over classes present in the ground truth or the predictions"}


def image_scores(gt: np.ndarray, pred: np.ndarray, n: int) -> dict[str, Any]:
    cm = confusion(gt, pred, n)
    m = metrics_from_confusion(cm)
    labelled = int(cm.sum())
    return {"pixel_acc": round(m["pixel_acc"], 5), "mIoU": round(m["mIoU"], 5), "labelled": labelled,
            "errors": labelled - int(np.trace(cm))}


def test_time_settings(recipe: dict[str, Any]) -> dict[str, Any]:
    """``eval.scales`` / ``eval.flip`` of a recipe: published mIoU values are often measured with several image
    scales and mirrored copies averaged. Default: one pass."""
    cfg = recipe.get("eval") or {}
    scales = tuple(float(s) for s in cfg.get("scales") or (1.0,))
    if any(not 0.1 <= s <= 4 for s in scales):
        raise ValueError(f"eval.scales must be between 0.1 and 4, got {list(scales)}")
    return {"scales": scales, "flip": bool(cfg.get("flip", False))}


def segment_logits(det: nn.Module, images: torch.Tensor, scales: tuple[float, ...] = (1.0,),
                   flip: bool = False) -> torch.Tensor:
    """Per-pixel logits ``[B, C, H, W]``; with several scales or ``flip``, the log of the mean probability."""
    def run(x: torch.Tensor) -> torch.Tensor:
        return det.model(det.normalize(x)).float()

    if tuple(scales) == (1.0,) and not flip:
        return run(images)
    size = images.shape[-2:]
    total = None
    for s in scales:
        x = images if s == 1.0 else F.interpolate(images, scale_factor=s, mode="bilinear", align_corners=False,
                                                  antialias=s < 1)
        for mirrored in (False, True)[:2 if flip else 1]:
            p = F.softmax(run(x.flip(-1) if mirrored else x), 1)
            p = F.interpolate(p.flip(-1) if mirrored else p, size=size, mode="bilinear", align_corners=False)
            total = p if total is None else total + p
    return (total / (len(scales) * (2 if flip else 1))).clamp_min(1e-12).log()


@torch.no_grad()
def evaluate_segmenter(model: nn.Module, loader: Any, device: torch.device, classes: list[dict[str, Any]],
                       amp_dtype: torch.dtype | None = None, pred_dir: Path | None = None,
                       max_saved: int = 200, save_all: tuple[Path, dict[Any, str]] | None = None,
                       scales: tuple[float, ...] = (1.0,), flip: bool = False) -> dict[str, Any]:
    """Run ``model`` over a loader made with :class:`SegValTransform` and build the report. Predictions are
    mapped back to each image's original size and compared there with the original mask. ``save_all``: a folder for
    every mask and the image's file name for each id."""
    model.eval()
    n = len(classes)
    det = model.module if hasattr(model, "module") else model
    to_id = index_to_id(classes)
    cm = np.zeros((n, n), np.int64)
    loss_sum, loss_px = 0.0, 0
    samples: list[dict[str, Any]] = []
    for images, targets, metas in loader:
        images = images.to(device, non_blocking=True)
        with autocast(device, amp_dtype):
            logits = segment_logits(det, images, scales, flip)
        logits = logits.float()
        mask = torch.stack([t["mask"] for t in targets]).to(device)
        valid = mask != IGNORE_INDEX
        if valid.any():
            loss_sum += float(F.cross_entropy(logits, mask, ignore_index=IGNORE_INDEX, reduction="sum"))
            loss_px += int(valid.sum())
        probs = F.softmax(logits, 1)
        for p, meta in zip(probs, metas):
            full = unresize_probs(p, meta["orig_size"], meta["ratio"], meta.get("resize", "letterbox"))
            pred = full.argmax(0).cpu().numpy().astype(np.uint8)
            gt = meta["mask_orig"]
            cm += confusion(gt, pred, n)
            rec = {"index": len(samples), "image_id": meta.get("image_id"), "file": meta.get("file"),
                   "mask_file": meta.get("mask_file"), "width": int(gt.shape[1]), "height": int(gt.shape[0]),
                   **image_scores(gt, pred, n)}
            if pred_dir is not None and len(samples) < max_saved:
                name = f"{meta.get('image_id', len(samples))}.png"
                write_mask(pred_dir / name, to_id[pred])
                rec["pred_file"] = f"{PRED_DIR}/{name}"
            if save_all is not None:
                write_mask(save_all[0] / Path(save_all[1][meta["image_id"]]).with_suffix(".png"), to_id[pred])
            samples.append(rec)
    if dist.world_size() > 1:
        parts = dist.all_gather_objects((cm, loss_sum, loss_px, samples))
        cm = sum(p[0] for p in parts)
        loss_sum, loss_px = sum(p[1] for p in parts), sum(p[2] for p in parts)
        seen: set[Any] = set()
        samples = []
        for p in parts:
            for s in p[3]:
                if s["image_id"] not in seen:
                    seen.add(s["image_id"])
                    samples.append(dict(s, index=len(samples)))
    return segmentation_report(cm, classes, loss_sum / max(loss_px, 1) if loss_px else None, samples)


def format_report(report: dict[str, Any]) -> str:
    m = report["metrics"]
    lines = [f"mIoU={m['mIoU']:.4f} pixel_acc={m['pixel_acc']:.4f} mean_acc={m['mean_acc']:.4f}"
             + (f" val_loss={m['val_loss']:.4f}" if "val_loss" in m else ""),
             f"{'class':<20}{'IoU':>8}{'acc':>8}{'gt px':>12}{'pred px':>12}"]
    for c in report["per_class"]:
        iou = "-" if c["iou"] is None else f"{c['iou']:.3f}"
        acc = "-" if c["acc"] is None else f"{c['acc']:.3f}"
        lines.append(f"{c['name'][:19]:<20}{iou:>8}{acc:>8}{c['gt_pixels']:>12}{c['pred_pixels']:>12}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------- training


class SegmentationTrainer(ClassificationTrainer):
    """Semantic segmentation training. Same recipe keys and loop as :class:`ClassificationTrainer`
    (AMP, EMA, accumulation, resume, DDP); augmentation ``augment: {pipeline: semseg, scale, hflip, hsv}``."""

    TASK = "semantic_seg"
    REPORT = REPORT_NAME
    BEST_METRIC = "mIoU"
    COLLATE = staticmethod(collate)

    def _setup_data(self, recipe: dict[str, Any]) -> None:
        dcfg = recipe["data"]
        size = dcfg.get("img_size", 256)
        resize = seg_resize(recipe)
        self.train_set = build_dataset(dcfg["train"], SegTrainTransform.from_cfg(size, recipe.get("augment")))
        self.classes = self.train_set.classes
        self.val_set = build_dataset(dcfg["val"], SegValTransform(size, resize)) if dcfg.get("val") else None
        if self.val_set is not None:
            check_class_map(self.classes, self.val_set.classes, "the training set", "the validation set")
        if len(self.classes) < 2:
            raise ValueError(f"a segmenter needs at least two classes (e.g. background and one object); the training "
                             f"set has {len(self.classes)} [{describe(self.classes)}]")
        if recipe.get("classes"):
            check_class_map(recipe["classes"], self.classes, "the recipe's classes", "the training set")
        if recipe.get("num_classes") is None:
            recipe["num_classes"] = len(self.classes)
        elif int(recipe["num_classes"]) != len(self.classes):
            raise ValueError(f"recipe num_classes={recipe['num_classes']} but the training set has {len(self.classes)} "
                             f"classes [{describe(self.classes)}]; fix num_classes or the dataset")
        recipe["classes"] = self.classes
        recipe["class_names"] = [c["name"] for c in self.classes]
        if len(self.train_set) == 0:
            blank = self.train_set.skipped["all_ignore"]
            raise ValueError(f"the training set has no image with a labelled pixel ({blank} images are all unlabelled)")
        if self.val_set is not None and len(self.val_set) == 0:
            raise ValueError("the validation set has no image with a labelled pixel; label some or remove data.val")
        for split, ds in (("train", self.train_set), ("val", self.val_set)):
            if ds is None:
                continue
            if ds.skipped["all_ignore"]:
                self._print(f"WARNING: {split}: left out {ds.skipped['all_ignore']} images without a labelled pixel")
            if ds.scan.invalid_pixels:
                self._print(f"WARNING: {split}: {ds.scan.invalid_pixels} pixels carry values that are not classes "
                            f"({ds.scan.invalid_values}); they are ignored")
        self.max_saved = int((recipe.get("train") or {}).get("seg_samples", 200))

    def evaluate(self) -> dict[str, Any]:
        pred_dir = self.work_dir / PRED_DIR if dist.is_main() else None
        return evaluate_segmenter(self.eval_model(), self._val_loader(), self.device, self.classes, self.amp_dtype,
                                  pred_dir, self.max_saved, **test_time_settings(self.recipe))

    def _format(self, report: dict[str, Any]) -> str:
        return format_report(report)

    def _write_report(self, report: dict[str, Any]) -> None:
        report["val_scan"] = self.val_set.scan.to_dict() if self.val_set else None
        report["train_scan"] = self.train_set.scan.to_dict()
        write_json_atomic(self.work_dir / self.REPORT, report)  # the GUI reads it during training


# ---------------------------------------------------------------------------- sample views

SAMPLE_KINDS = ("image", "gt", "pred", "error", "overlay")


def render_sample(work_dir: str | Path, report: dict[str, Any], index: int, kind: str) -> np.ndarray:
    """One validation sample of a report as a BGR image: the ``image``, the ``gt`` / ``pred`` class masks in the
    palette (unlabelled pixels black), the ``error`` view (wrong pixels red, correct ones dimmed, unlabelled
    pixels grey) or the prediction ``overlay``. Only files the report lists are read."""
    from cvlib.data.segmentation import IGNORE_VALUE, colorize, overlay, read_mask
    from cvlib.imageio import imread

    if kind not in SAMPLE_KINDS:
        raise ValueError(f"kind must be one of {', '.join(SAMPLE_KINDS)}")
    samples = report.get("samples") or []
    if not 0 <= index < len(samples):
        raise KeyError(f"no sample {index}")
    s = samples[index]
    classes = report["classes"]
    image = imread(str(s.get("file") or ""))
    if image is None:
        raise FileNotFoundError(f"image {Path(str(s.get('file'))).name} is gone")
    if kind == "image":
        return image
    size = image.shape[:2]
    if kind == "gt" or kind == "error":
        gt = read_mask(s["mask_file"], size)
        lut = np.zeros(256, bool)
        lut[[int(c["id"]) for c in classes]] = True
        gt = np.where(lut[gt], gt, IGNORE_VALUE).astype(np.uint8)  # values that are not classes: unlabelled
        if kind == "gt":
            return colorize(gt, classes)
    if not s.get("pred_file"):
        raise FileNotFoundError("this sample's prediction was not saved (train.seg_samples)")
    pred = read_mask(Path(work_dir) / s["pred_file"], size)
    if kind == "pred":
        return colorize(pred, classes)
    if kind == "overlay":
        return overlay(image, pred, classes, 0.5)
    out = (image.astype(np.float32) * 0.35).astype(np.uint8)
    ignored = gt == IGNORE_VALUE
    wrong = ~ignored & (pred != gt)
    out[ignored] = (out[ignored] * 0.5 + 64).astype(np.uint8)
    out[wrong] = (0, 0, 255)
    return out

"""2D keypoint estimation (top-down): training, evaluation and the metrics report.

**Metrics** (validation, in original image pixels, one prediction per ground-truth instance):

* ``PCK`` (= ``PCK@0.1``): share of counted keypoints whose distance to the ground truth is at most
  ``eval.pck_thr`` (default 0.1) times the instance's normaliser, the longer side of its *ground-truth* box
  ``max(w, h)``. Also ``PCK@0.05`` and ``PCK@0.2``, ``PCK_visible`` (visible points only), ``mean_error_px``
  and ``NME`` (mean distance / normaliser), and per keypoint ``PCK`` / ``mean_error_px`` / counted points.
  A point counts when its visibility is 2, or 1 with ``keypoints.use_occluded`` (default true); ``v = 0`` never.
* ``OKS_AP`` / ``OKS_AP50`` / ``OKS_AP75``: COCO keypoint AP (pycocotools), only when the skeleton has OKS
  ``sigmas`` (the COCO person template has them; a custom skeleton needs them set). The area is the
  ground-truth box area; an instance's score is its mean keypoint confidence.
* ``val_loss``: the heatmap loss on the validation crops.

**Boxes.** Training-time evaluation and ``cvlib eval`` crop at the ground-truth boxes (``box_source: "gt"``).
``cvlib eval --det-boxes results.json`` crops at detections instead (``box_source: "detections"``): each ground
truth takes the highest-scoring unused detection of its image with IoU >= 0.5; a ground truth without one is a
miss (every counted point wrong). The normaliser stays the ground-truth box.

**best.pt** follows ``PCK``; on a tie the lower ``val_loss`` wins.

The work directory gets ``keypoints.json``: the last evaluation's report with every validation instance's ground
truth, prediction (x, y, confidence) and per-point error, grouped by image for the experiment page's viewer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from cvlib.data.keypoints import (
    COORDINATES,
    PCK_THRESHOLDS,
    KeypointDataset,
    KptConfig,
    KptTransform,
    Skeleton,
    box_norm,
    build_dataset,
    build_loader,
    check_skeleton,
    decode_heatmaps,
    invert_affine,
    keypoint_errors,
    oks_ap,
    pck_summary,
    transform_points,
)
from cvlib.engine import dist
from cvlib.engine.classify import ClassificationTrainer
from cvlib.engine.precision import autocast
from cvlib.engine.report import write_json_atomic

REPORT_NAME = "keypoints.json"


# ---------------------------------------------------------------------------- report


def keypoint_report(instances: list[dict[str, Any]], skeleton: Skeleton, thr: float = 0.1, use_occluded: bool = True,
                    loss: float | None = None, box_source: str = "gt") -> dict[str, Any]:
    """Metrics and the full report. ``instances``: ``{"image_id", "file", "width", "height", "ann_id", "bbox",
    "gt" [K, 3], "pred" [K, 3] (x, y, confidence) or None (a miss), "crop_box"}`` in original pixels."""
    if not instances:
        raise ValueError("no instance with a labelled keypoint to evaluate")
    k = skeleton.num_keypoints
    errs = np.full((len(instances), k), np.nan)
    norms = np.array([box_norm(it["bbox"]) for it in instances])
    vis_errs = np.full_like(errs, np.nan)
    for n, it in enumerate(instances):
        gt = np.asarray(it["gt"], np.float64)
        if it.get("pred") is None:  # no detection for this instance: every counted point is a miss
            counted = gt[:, 2] >= (1 if use_occluded else 2)
            errs[n] = np.where(counted, np.inf, np.nan)
            vis_errs[n] = np.where(gt[:, 2] == 2, np.inf, np.nan)
        else:
            errs[n] = keypoint_errors(np.asarray(it["pred"]), gt, use_occluded)
            vis_errs[n] = keypoint_errors(np.asarray(it["pred"]), gt, use_occluded=False)
    pck, per, counted = pck_summary(errs, norms, thr)
    metrics: dict[str, float] = {"PCK": pck}
    for t in PCK_THRESHOLDS:
        metrics[f"PCK@{t:g}"] = pck_summary(errs, norms, t)[0]
    metrics["PCK_visible"] = pck_summary(vis_errs, norms, thr)[0]
    finite = np.isfinite(errs)
    metrics["mean_error_px"] = float(errs[finite].mean()) if finite.any() else 0.0
    metrics["NME"] = float((errs / norms[:, None])[finite].mean()) if finite.any() else 0.0
    if skeleton.sigmas:
        rows = [{"image_id": it["image_id"], "gt": it["gt"], "bbox": it["bbox"], "pred": it.get("pred"),
                 "score": float(np.mean(np.asarray(it["pred"])[:, 2])) if it.get("pred") is not None else 0.0}
                for it in instances]
        metrics.update(oks_ap(rows, skeleton.sigmas, use_occluded))
    if loss is not None:
        metrics["val_loss"] = float(loss)
    per_kpt = []
    for j, name in enumerate(skeleton.keypoints):
        col = errs[:, j]
        fin = np.isfinite(col)
        per_kpt.append({"index": j, "name": name, "PCK": per[j], "counted": counted[j],
                        "mean_error_px": float(col[fin].mean()) if fin.any() else None,
                        "visible": int(sum(np.asarray(it["gt"])[j, 2] == 2 for it in instances)),
                        "occluded": int(sum(np.asarray(it["gt"])[j, 2] == 1 for it in instances))})
    # per image, for the viewer
    by_image: dict[Any, dict[str, Any]] = {}
    for n, it in enumerate(instances):
        img = by_image.setdefault(it["image_id"], {"image_id": it["image_id"], "file": it.get("file"),
                                                   "width": it.get("width"), "height": it.get("height"),
                                                   "instances": []})
        e = errs[n]
        ok = [None if np.isnan(v) else bool(v <= thr * norms[n]) for v in e]
        img["instances"].append({
            "ann_id": it.get("ann_id"), "bbox": [round(float(v), 2) for v in it["bbox"]],
            "crop_box": [round(float(v), 2) for v in it.get("crop_box", it["bbox"])],
            "gt": np.round(np.asarray(it["gt"], np.float64), 2).tolist(),
            "pred": None if it.get("pred") is None else np.round(np.asarray(it["pred"], np.float64), 3).tolist(),
            "errors": [None if not np.isfinite(v) else round(float(v), 2) for v in e],
            "correct": ok, "norm": round(float(norms[n]), 2),
            "pck": (sum(1 for v in ok if v) / sum(1 for v in ok if v is not None)) if any(v is not None for v in ok)
            else None})
    samples = []
    for img in by_image.values():
        oks_ = [c for inst in img["instances"] for c in inst["correct"] if c is not None]
        fin = [v for inst in img["instances"] for v in inst["errors"] if v is not None]
        samples.append({**img, "index": len(samples), "pck": (sum(oks_) / len(oks_)) if oks_ else None,
                        "mean_error_px": float(np.mean(fin)) if fin else None,
                        "misses": sum(1 for inst in img["instances"] if inst["pred"] is None)})
    return {"task": "keypoint", "skeleton": skeleton.to_dict(), "metrics": metrics, "per_keypoint": per_kpt,
            "num_instances": len(instances), "num_samples": len(samples), "samples": samples, "best_metric": "PCK",
            "box_source": box_source, "coordinates": COORDINATES,
            "pck_rule": {"thr": thr, "norm": "max(w, h) of the ground-truth box",
                         "counted": "visibility 2 and 1" if use_occluded else "visibility 2 only (occluded ignored)",
                         "misses": "a ground truth without a matched detection counts all its points as wrong"},
            "oks": ({"sigmas": skeleton.sigmas, "keypoints": skeleton.keypoints, "area": "ground-truth box area"}
                    if skeleton.sigmas else None)}


@torch.no_grad()
def predict_crops(det: nn.Module, images: torch.Tensor, device: torch.device,
                  amp_dtype: torch.dtype | None = None) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """``(heatmaps, [N, K, 2] input-space points, [N, K] confidence)`` for a batch of crops."""
    images = images.to(device, non_blocking=True)
    with autocast(device, amp_dtype):
        heat = det.model(det.normalize(images))
    heat = heat.float()
    pts, conf = decode_heatmaps(heat, images.shape[-1] / heat.shape[-1])
    return heat, pts, conf


def to_image(points: np.ndarray, conf: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """``[K, 3]`` (x, y, confidence) in original image pixels from input-space points."""
    xy = transform_points(invert_affine(matrix), points)
    return np.concatenate([xy, np.asarray(conf, np.float64)[:, None]], 1)


@torch.no_grad()
def evaluate_keypoints(model: nn.Module, loader: Any, device: torch.device, skeleton: Skeleton, thr: float = 0.1,
                       use_occluded: bool = True, amp_dtype: torch.dtype | None = None,
                       box_source: str = "gt") -> dict[str, Any]:
    """Run ``model`` over a loader of :class:`KptTransform` (evaluation) crops and build the report."""
    model.eval()
    det = model.module if hasattr(model, "module") else model
    crit = getattr(det, "criterion", None)
    loss_sum, loss_n = 0.0, 0
    instances: list[dict[str, Any]] = []
    for images, targets, metas in loader:
        heat, pts, conf = predict_crops(det, images, device, amp_dtype)
        if crit is not None:
            loss_sum += float(crit(heat, targets)["loss"]) * len(targets)
            loss_n += len(targets)
        for i, meta in enumerate(metas):
            h, w = meta["orig_size"]
            instances.append({"image_id": meta["image_id"], "file": meta["file"], "width": w, "height": h,
                              "ann_id": meta["ann_id"], "bbox": meta["bbox"], "crop_box": meta["crop_box"],
                              "gt": np.asarray(meta["keypoints"], np.float64),
                              "pred": None if meta.get("box_missing") else to_image(pts[i], conf[i], meta["matrix"])})
    if dist.world_size() > 1:
        parts = dist.all_gather_objects((instances, loss_sum, loss_n))
        seen: set[Any] = set()
        instances = []
        for p in parts:
            for it in p[0]:
                if it["ann_id"] not in seen:
                    seen.add(it["ann_id"])
                    instances.append(it)
        loss_sum, loss_n = sum(p[1] for p in parts), sum(p[2] for p in parts)
    return keypoint_report(instances, skeleton, thr, use_occluded, loss_sum / loss_n if loss_n else None, box_source)


def match_detections(gt_file: str | Path, results: list[dict[str, Any]], iou_thr: float = 0.5) -> dict[Any, Any]:
    """``{ann_id: [x, y, w, h] | None}``: per ground-truth instance the highest-scoring unused detection of its
    image with IoU >= ``iou_thr`` (COCO detection results ``[{"image_id", "bbox", "score"}]``).

    Only the keypoint category's non-crowd annotations take detections (another category's box must not use one
    up). When the results carry the keypoint category's id, detections of other categories are ignored; results
    with other ids only (a detector with its own class numbering) are all used."""
    from cvlib.data.keypoints import keypoint_category

    data = json.loads(Path(gt_file).read_text(encoding="utf-8"))
    cat_id = int(keypoint_category(data)["id"])
    if any(r.get("category_id") == cat_id for r in results):
        results = [r for r in results if r.get("category_id", cat_id) == cat_id]
    dets: dict[Any, list[dict[str, Any]]] = {}
    for r in results:
        dets.setdefault(r["image_id"], []).append(r)

    def iou(a: Any, b: Any) -> float:
        ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
        iw = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
        ih = max(0.0, min(ay1, by1) - max(a[1], b[1]))
        inter = iw * ih
        union = a[2] * a[3] + b[2] * b[3] - inter
        return inter / union if union > 0 else 0.0

    out: dict[Any, Any] = {}
    by_image: dict[Any, list[dict[str, Any]]] = {}
    for a in data.get("annotations") or []:
        if int(a.get("category_id", cat_id)) == cat_id and not a.get("iscrowd", 0):
            by_image.setdefault(a.get("image_id"), []).append(a)
    for image_id, anns in by_image.items():
        cand = sorted(dets.get(image_id, []), key=lambda r: -float(r.get("score", 1.0)))
        used: set[int] = set()
        for a in anns:
            best = None
            for j, r in enumerate(cand):  # by descending score: the first unused one over the IoU threshold
                if j not in used and a.get("bbox") and iou(a["bbox"], r["bbox"]) >= iou_thr:
                    best = j
                    break
            if best is not None:
                used.add(best)
            out[a.get("id")] = None if best is None else [float(v) for v in cand[best]["bbox"]]
    return out


def format_report(report: dict[str, Any]) -> str:
    m = report["metrics"]
    head = " ".join(f"{k}={m[k]:.4f}" for k in ("PCK", "PCK@0.05", "PCK@0.2", "PCK_visible", "NME") if k in m)
    head += f" mean_error_px={m['mean_error_px']:.2f}"
    if "OKS_AP" in m:
        head += f" OKS_AP={m['OKS_AP']:.4f} OKS_AP50={m['OKS_AP50']:.4f}"
    if "val_loss" in m:
        head += f" val_loss={m['val_loss']:.4f}"
    lines = [f"boxes: {report.get('box_source', 'gt')}; " + head,
             f"{'keypoint':<20}{'PCK':>8}{'err px':>9}{'counted':>9}"]
    for p in report["per_keypoint"]:
        pck = "-" if p["PCK"] is None else f"{p['PCK']:.3f}"
        err = "-" if p["mean_error_px"] is None else f"{p['mean_error_px']:.2f}"
        lines.append(f"{p['name'][:19]:<20}{pck:>8}{err:>9}{p['counted']:>9}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------- training


def heatmap_size(detector: nn.Module, cfg: KptConfig) -> tuple[int, int]:
    """``(Wh, Hh)`` of the model's heatmaps for the configured input size (one dry run)."""
    was = detector.training
    detector.eval()
    with torch.no_grad():
        dev = next(detector.parameters()).device
        out = detector.model(torch.zeros(1, 3, cfg.input_size[1], cfg.input_size[0], device=dev))
    detector.train(was)
    if out.dim() != 4:
        raise ValueError("a keypoint model must output [B, K, H, W] heatmaps (KeypointHead)")
    return int(out.shape[-1]), int(out.shape[-2])


class KeypointTrainer(ClassificationTrainer):
    """Top-down keypoint training. Same recipe keys and loop as :class:`ClassificationTrainer` (AMP, EMA,
    accumulation, resume, DDP); crops and targets from ``data.input_size`` and ``keypoints: {padding, sigma,
    use_occluded}``; augmentation ``augment: {pipeline: keypoint, scale, rot, rot_prob, shift, hflip, hsv}``."""

    TASK = "keypoint"
    REPORT = REPORT_NAME
    BEST_METRIC = "PCK"

    def _setup_data(self, recipe: dict[str, Any]) -> None:
        dcfg = recipe["data"]
        self.kcfg = KptConfig.from_recipe(recipe)
        self.train_set = build_dataset(dcfg["train"], None, self.kcfg.use_occluded)
        self.skeleton = self.train_set.skeleton
        self.classes = self.train_set.classes
        self.val_set: KeypointDataset | None = (build_dataset(dcfg["val"], None, self.kcfg.use_occluded)
                                                if dcfg.get("val") else None)
        for what, other in (("the validation set", self.val_set.skeleton if self.val_set else None),
                            ("the recipe", recipe.get("skeleton"))):
            if other is not None:
                for w in check_skeleton(other, self.skeleton, what, "the training set"):
                    self._print(f"WARNING: {w}")
        if recipe.get("num_keypoints") is None:
            recipe["num_keypoints"] = self.skeleton.num_keypoints
        elif int(recipe["num_keypoints"]) != self.skeleton.num_keypoints:
            raise ValueError(f"recipe num_keypoints={recipe['num_keypoints']} but the training set's skeleton has "
                             f"{self.skeleton.num_keypoints} keypoints ({', '.join(self.skeleton.keypoints)})")
        recipe["skeleton"] = self.skeleton.to_dict()
        recipe["classes"] = self.classes
        recipe["class_names"] = [c["name"] for c in self.classes]
        recipe.setdefault("keypoints", {}).update({k: v for k, v in self.kcfg.to_dict().items()
                                                   if k in ("padding", "sigma", "use_occluded")})
        if len(self.train_set) == 0:
            raise ValueError(f"the training set has no usable instance (left out: {self.train_set.skipped})")
        if self.val_set is not None and len(self.val_set) == 0:
            raise ValueError(f"the validation set has no usable instance (left out: {self.val_set.skipped}); label "
                             "some or remove data.val")
        for split, ds in (("train", self.train_set), ("val", self.val_set)):
            if ds is not None and any(ds.skipped.values()):
                self._print(f"WARNING: {split}: left out {ds.skipped}")
        self.pck_thr = float((recipe.get("eval") or {}).get("pck_thr", 0.1))

    def _setup_training(self, recipe: dict[str, Any], tcfg: dict[str, Any], resume: Any, logger: Any) -> None:
        super()._setup_training(recipe, tcfg, resume, logger)
        self.heat_size = heatmap_size(self.detector, self.kcfg)
        fill = self.detector.input_spec.pad_pixel() or (124.0, 116.0, 104.0)
        self.train_set.transform = KptTransform.from_cfg(self.kcfg, self.skeleton, self.heat_size,
                                                         recipe.get("augment"), fill)
        if self.val_set is not None:
            self.val_set.transform = KptTransform(self.kcfg, self.skeleton, self.heat_size, train=False, fill=fill)
        self._print(f"skeleton: {', '.join(self.skeleton.keypoints)}; input {self.kcfg.input_size[0]}x"
                    f"{self.kcfg.input_size[1]}, heatmaps {self.heat_size[0]}x{self.heat_size[1]}")

    def checkpoint_state(self) -> dict[str, Any]:
        state = super().checkpoint_state()
        state["skeleton"] = self.skeleton.to_dict()
        state["keypoint_config"] = self.kcfg.to_dict()
        return state

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt.get("skeleton"):
            check_skeleton(ckpt["skeleton"], self.skeleton, f"checkpoint {Path(path).name}", "the training set")
        super().load_checkpoint(path)

    def evaluate(self) -> dict[str, Any]:
        loader = build_loader(self.val_set, self.device_batch, shuffle=False, num_workers=self.num_workers,
                              distributed=self.world > 1)
        return evaluate_keypoints(self.eval_model(), loader, self.device, self.skeleton, self.pck_thr,
                                  self.kcfg.use_occluded, self.amp_dtype)

    def _format(self, report: dict[str, Any]) -> str:
        return format_report(report)

    def _loader(self, dataset: Any, batch: int, **kw: Any) -> Any:
        return build_loader(dataset, batch, **kw)

    def _write_report(self, report: dict[str, Any]) -> None:
        report["keypoint_config"] = self.kcfg.to_dict()
        report["train_scan"] = self.train_set.scan.to_dict()
        report["val_scan"] = self.val_set.scan.to_dict() if self.val_set else None
        write_json_atomic(self.work_dir / self.REPORT, report)  # the GUI reads it during training

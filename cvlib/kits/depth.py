"""Monocular depth: a relative inverse depth map from one image.

**Model.** MiDaS v2.1 small (Ranftl et al., TPAMI 2022): EfficientNet-Lite3 with a RefineNet decoder. The prediction is
known up to a scale and a shift, which is what lets it train on datasets with different units.

**Data.** ``img_dir`` and ``depth_dir`` with files of the same stem, or ``ann_file``, a text file with an image path, a
depth path (relative to ``root``, default: the folder of the file) and anything else per line. A depth map is a PNG
whose values are divided by ``depth_scale`` (1000 for millimetres, 256 for KITTI) or an ``.npy`` file in metres; 0 is
unknown.

**Metrics** follow the paper: the prediction is aligned to the true inverse depth with the least-squares scale and
shift, inverted and compared up to ``max_depth``: ``abs_rel``, ``rmse`` (metres) and ``delta1`` (ratio below 1.25).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cvlib.core.registry import CRITERIA
from cvlib.data.classification import IMAGE_SUFFIXES
from cvlib.kits.base import BestSoFar, Kit, Metric, Prediction, Sample, chw, load_image, load_input, side_by_side
from cvlib.kits.dense import JointTransform, colorize, resize_multiple


@CRITERIA.register("AffineInvariantDepthLoss")
class AffineInvariantDepthLoss(nn.Module):
    """Scale- and shift-invariant trimmed loss in inverse depth plus the multi-scale gradient matching term
    (equations 5 to 11 of the paper): both maps are normalised by their median and mean absolute deviation, and the
    largest ``trim`` share of the residuals of an image is ignored."""

    def __init__(self, alpha: float = 0.5, scales: int = 4, trim: float = 0.2) -> None:
        super().__init__()
        self.alpha, self.scales, self.trim = float(alpha), int(scales), float(trim)

    @staticmethod
    def normalize(v: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
        t = v[ok].median()
        return (v - t) / (v[ok] - t).abs().mean().clamp(min=1e-6)

    def forward(self, pred: torch.Tensor, targets: list[dict[str, torch.Tensor]], **_: object
                ) -> dict[str, torch.Tensor]:
        data, grad, n = pred.sum() * 0.0, pred.sum() * 0.0, 0
        for p, t in zip(pred[:, 0].float(), targets):
            depth = t["depth"].to(p.device).float()
            ok = depth > 0
            if int(ok.sum()) < 16:
                continue
            n += 1
            a = self.normalize(p, ok)
            b = self.normalize(torch.where(ok, 1 / depth.clamp(min=1e-3), torch.zeros_like(depth)), ok)
            res = (a - b)[ok].abs()
            keep = max(1, int(len(res) * (1 - self.trim)))
            data = data + res.topk(keep, largest=False).values.sum() / (2 * len(res))
            diff = torch.where(ok, a - b, torch.zeros_like(a))
            for s in range(self.scales):
                d, m = diff[::2 ** s, ::2 ** s], ok[::2 ** s, ::2 ** s]
                gx = ((d[:, 1:] - d[:, :-1]).abs() * (m[:, 1:] & m[:, :-1])).sum()
                gy = ((d[1:] - d[:-1]).abs() * (m[1:] & m[:-1])).sum()
                grad = grad + (gx + gy) / m.sum().clamp(min=1)
        data, grad = data / max(n, 1), grad / max(n, 1)
        return {"loss": data + self.alpha * grad, "loss_data": data.detach(), "loss_grad": grad.detach()}


def read_depth(path: str | Path, scale: float) -> np.ndarray:
    if Path(path).suffix == ".npy":
        d = np.load(path, allow_pickle=False)
    else:
        d = load_image(path, cv2.IMREAD_UNCHANGED)
    if d.ndim == 3 and 1 in d.shape:
        d = d.squeeze()
    if d.ndim != 2:
        raise ValueError(f"{path} is not a depth map (shape {d.shape})")
    d = d.astype(np.float32) / (1.0 if Path(path).suffix == ".npy" else scale)
    return np.where(np.isfinite(d) & (d > 0), d, 0).astype(np.float32)


def depth_pairs(cfg: dict[str, Any]) -> list[tuple[Path, Path]]:
    if cfg.get("ann_file"):
        lines = Path(cfg["ann_file"]).read_text(encoding="utf-8").splitlines()
        root = Path(cfg.get("root") or Path(cfg["ann_file"]).parent)
        rows = [line.split() for line in lines if line.strip()]
        bad = next((i for i, r in enumerate(rows, 1) if len(r) < 2), None)
        if bad:
            raise ValueError(f"{cfg['ann_file']}: line {bad} needs an image path and a depth path")
        # the lists of KITTI's Eigen split mark a frame without ground truth with "None"
        return [(root / r[0].lstrip("/"), root / r[1].lstrip("/")) for r in rows if r[1] != "None"]
    if not cfg.get("img_dir") or not cfg.get("depth_dir"):
        raise ValueError("a depth dataset needs img_dir and depth_dir, or ann_file")
    img, dep = Path(cfg["img_dir"]), Path(cfg["depth_dir"])
    for d in (img, dep):
        if not d.is_dir():
            raise ValueError(f"no folder {d}")
    maps = {p.relative_to(dep).with_suffix(""): p for p in sorted(dep.rglob("*")) if p.suffix in (".png", ".npy")}
    images = [p for p in sorted(img.rglob("*")) if p.suffix.lower() in IMAGE_SUFFIXES]
    pairs = [(p, maps[p.relative_to(img).with_suffix("")]) for p in images
             if p.relative_to(img).with_suffix("") in maps]
    if images and not pairs:
        raise ValueError(f"no image of {img} has a depth map with the same name in {dep}")
    return pairs


class DepthDataset:
    def __init__(self, cfg: dict[str, Any], transform: Any) -> None:
        self.pairs, self.transform = depth_pairs(cfg), transform
        self.scale, self.max_depth = float(cfg.get("depth_scale", 1000)), float(cfg.get("max_depth", 0) or 0)

    def __len__(self) -> int:
        return len(self.pairs)

    def raw(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        image, depth = load_input(self.pairs[i][0]), read_depth(self.pairs[i][1], self.scale)
        if depth.shape != image.shape[:2]:
            raise ValueError(f"{self.pairs[i][1]} has the size {depth.shape[::-1]}, its image {image.shape[1::-1]}")
        if self.max_depth:
            depth[depth > self.max_depth] = 0
        return image, depth

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        image, depth = self.raw(i)
        x, depth = self.transform(image, depth)
        return chw(x), {"depth": torch.from_numpy(depth)}, {"file": str(self.pairs[i][0]), "index": i}


def align(pred: np.ndarray, depth: np.ndarray, max_depth: float) -> np.ndarray:
    """Depth from a relative inverse depth map, using the scale and shift that fit ``1 / depth`` best."""
    ok = depth > 0
    p, t = pred[ok].astype(np.float64), 1 / depth[ok].astype(np.float64)
    a = np.stack([p, np.ones_like(p)], 1)
    s, b = np.linalg.lstsq(a, t, rcond=None)[0]
    inv = np.maximum(pred * s + b, 1 / max_depth)
    return (1 / inv).astype(np.float32)


def depth_metrics(pred: np.ndarray, depth: np.ndarray) -> dict[str, float]:
    ok = depth > 0
    p, t = pred[ok].astype(np.float64), depth[ok].astype(np.float64)
    ratio = np.maximum(p / t, t / p)
    return {"abs_rel": float(np.mean(np.abs(p - t) / t)), "rmse": float(np.sqrt(np.mean((p - t) ** 2))),
            "delta1": float(np.mean(ratio < 1.25))}


class DepthKit(Kit):
    task = "depth"
    onnx_outputs = ("inverse_depth",)
    free_size = {2: "height", 3: "width"}
    size_step = 32
    best = "abs_rel"
    sample_score = ("abs_rel", "lower")
    metric_info = {"abs_rel": Metric("lower", False), "rmse": Metric("lower", False), "delta1": Metric()}
    default_size = 256
    has_classes = False

    def dataset(self, cfg: dict[str, Any], train: bool) -> DepthDataset:
        if train:
            joint = JointTransform(self.size, self.recipe.get("augment"))

            def transform(image: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                image, maps, _ = joint(image, {"depth": depth})
                return image, maps["depth"]
        else:
            def transform(image: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                return resize_multiple(image, self.size, 32), depth
        return DepthDataset(cfg, transform)

    @staticmethod
    def resized(pred: torch.Tensor, shape: tuple[int, int]) -> np.ndarray:
        return F.interpolate(pred[None], size=shape, mode="bicubic", align_corners=False)[0, 0].numpy()

    def evaluate(self, model, loader, device, amp, out):  # noqa: ANN001
        rows, worst, skipped = [], BestSoFar(), 0
        for x, targets, metas in loader:
            for p, t, meta in zip(self.run(model, x, device, amp), targets, metas):
                depth = t["depth"].numpy()
                if not (depth > 0).any():
                    skipped += 1
                    continue
                pred = align(self.resized(p, depth.shape), depth, float(depth.max()))
                m = depth_metrics(pred, depth)
                rows.append(m)
                worst.add(Sample(Path(meta["file"]).name, m["abs_rel"], m["abs_rel"],
                                 lambda f=meta["file"], q=pred, d=depth: side_by_side(
                                     load_image(f), colorize(1 / q), colorize(1 / np.maximum(d, 1e-6), d > 0)),
                                 f"delta1 {m['delta1']:.3f}",
                                 panels=lambda f=meta["file"], q=pred, d=depth, e=m["abs_rel"]: (
                                     load_image(f), colorize(1 / np.maximum(d, 1e-6), d > 0),
                                     (colorize(1 / q), f"abs_rel {e:.3f}"))))
        if not rows:
            raise ValueError("no validation image has a depth value")
        metrics = {k: float(np.mean([r[k] for r in rows])) for k in self.metric_info}
        return self.report(metrics, worst, len(rows), out, without_depth=skipped)

    def onnx_meta(self, size: tuple[int, int]) -> dict[str, Any]:
        return {"input": {"resize": "multiple", "multiple": 32}}

    def predict(self, model, image, device):  # noqa: ANN001
        p = model(chw(resize_multiple(image, self.size, 32))[None].to(device)).float().cpu()[0]
        inv = np.maximum(self.resized(p, image.shape[:2]), 0).astype(np.float32)  # bicubic overshoot
        return Prediction({"width": image.shape[1], "height": image.shape[0], "min": round(float(inv.min()), 4),
                           "max": round(float(inv.max()), 4)}, side_by_side(image, colorize(inv)), [],
                          {"inverse_depth": inv})

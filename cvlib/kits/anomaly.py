"""Anomaly detection for inspection images: learn from normal images only, find and locate defects.

**Model.** PatchCore (:mod:`cvlib.modules.patchcore`): a memory bank of patch features of the normal images; the score
of a patch is its distance to the nearest entry, the score of an image its largest patch score.

**Data** in the MVTec AD layout::

    root/train/good/*.png                          normal images
    root/test/good/*.png, root/test/<defect>/*.png
    root/ground_truth/<defect>/<name>_mask.png     optional; needed for the pixel AUROC

**Metrics.** ``image_AUROC`` and ``pixel_AUROC``. The threshold stored in the checkpoint is the one with the best image
F1 on the validation set.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cvlib.data.classification import IMAGE_SUFFIXES
from cvlib.engine.precision import autocast
from cvlib.kits.base import BestSoFar, Kit, Metric, Prediction, Sample, chw, load_image, load_input, side_by_side


def auroc(scores: np.ndarray, positive: np.ndarray) -> float | None:
    """Area under the ROC curve (ties count half); ``None`` when one of the two groups is empty."""
    p, n = int(positive.sum()), int((~positive).sum())
    if not p or not n:
        return None
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    ranks = (ends - (counts - 1) / 2)[inverse]
    return float((ranks[positive].sum() - p * (p + 1) / 2) / (p * n))


def best_threshold(scores: np.ndarray, positive: np.ndarray) -> tuple[float, float]:
    """``(threshold, F1)``: a score of at least the threshold counts as an anomaly."""
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], positive[order]
    tp = np.cumsum(y)
    f1 = 2 * tp / (np.arange(1, len(s) + 1) + max(int(y.sum()), 1))
    f1[:-1][s[:-1] == s[1:]] = -1  # equal scores fall on the same side
    k = int(f1.argmax())
    nxt = s[k + 1] if k + 1 < len(s) else s[k]
    return float((s[k] + nxt) / 2), float(f1[k])


class AnomalyDataset:
    def __init__(self, root: str | Path, split: str, size: tuple[int, int], resize: int) -> None:
        self.root, self.size, self.resize = Path(root), size, resize
        base = self.root / split
        if not base.is_dir():
            raise ValueError(f"{base} does not exist (expected the MVTec layout: train/good, test/<defect>, "
                             "ground_truth/<defect>)")
        self.rows: list[tuple[Path, str]] = []
        for d in sorted(p for p in base.iterdir() if p.is_dir()):
            self.rows += [(f, d.name) for f in sorted(d.iterdir()) if f.suffix.lower() in IMAGE_SUFFIXES]
        if split == "train" and any(k != "good" for _, k in self.rows):
            raise ValueError(f"{base} has folders other than 'good': the training images must all be normal")

    def __len__(self) -> int:
        return len(self.rows)

    def mask_path(self, i: int) -> Path | None:
        f, kind = self.rows[i]
        d = self.root / "ground_truth" / kind
        return next((p for p in (d / f"{f.stem}_mask.png", d / f"{f.stem}.png") if p.is_file()), None)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        f, kind = self.rows[i]
        target = {"anomaly": torch.tensor([kind != "good"])}
        p = self.mask_path(i) if kind != "good" else None
        if kind == "good":
            target["mask"] = torch.zeros(self.size, dtype=torch.uint8)
        elif p is not None:
            m = load_image(p, cv2.IMREAD_GRAYSCALE)
            target["mask"] = torch.from_numpy((crop_input(m, self.size, self.resize, cv2.INTER_NEAREST) > 0)
                                              .astype(np.uint8))
        return (chw(crop_input(load_input(f), self.size, self.resize)), target,
                {"file": str(f), "kind": kind, "good": kind == "good"})


def crop_input(image: np.ndarray, size: tuple[int, int], resize: int, interp: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Resize to ``resize`` squared, then cut out the middle ``size``."""
    im = cv2.resize(image, (resize, resize), interpolation=interp)
    y, x = (resize - size[0]) // 2, (resize - size[1]) // 2
    return np.ascontiguousarray(im[y:y + size[0], x:x + size[1]])


class AnomalyKit(Kit):
    task = "anomaly"
    onnx_outputs = ("distances",)
    one_by_one = False  # the threshold comes from all of them
    best = "image_AUROC"
    sample_score = ("right side of the threshold", "higher")
    metric_info = {"image_AUROC": Metric(), "pixel_AUROC": Metric(), "image_F1": Metric(),
                   "threshold": Metric(percent=False)}
    has_classes = False
    trains = False

    def __init__(self, recipe: dict[str, Any]) -> None:
        super().__init__(recipe)
        opts = recipe.get("anomaly") or {}
        self.resize = int(opts.get("resize", max(self.size)))
        self.coreset, self.sigma = float(opts.get("coreset", 0.1)), float(opts.get("sigma", 4.0))
        self.threshold: float | None = None

    @classmethod
    def check(cls, recipe, kind):  # noqa: ANN001
        opts, errors = recipe.get("anomaly") or {}, []
        size = (recipe.get("data") or {}).get("img_size", 224)
        if not 0 < float(opts.get("coreset", 0.1)) <= 1:
            errors.append(f"anomaly.coreset is the share of patches that is kept, in (0, 1], got {opts['coreset']}")
        if int(opts.get("resize", 10 ** 6)) < (size if isinstance(size, int) else max(size)):
            errors.append(f"anomaly.resize ({opts['resize']}) is smaller than data.img_size ({size})")
        return errors, []

    def dataset(self, cfg: dict[str, Any], train: bool) -> AnomalyDataset:
        return AnomalyDataset(cfg["root"], cfg.get("split", "train" if train else "test"), self.size, self.resize)

    def fit(self, model: nn.Module, loader: Any, device: torch.device, log: Any) -> None:
        head = model.model.nodes[model.model.output_ids[0]]
        head.bank = head.bank[:0]
        model.eval()
        feats = []
        with torch.no_grad():
            for x, _, _ in loader:
                f = model(x.to(device))
                feats.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]).float())
        x = torch.cat(feats)
        head.fit(x, self.coreset, int((self.recipe.get("train") or {}).get("seed", 0)))
        log(f"memory bank: {len(head.bank)} of {len(x)} patches")
        self.bank_size = len(head.bank)

    def state(self) -> dict[str, Any]:
        return {"bank_size": getattr(self, "bank_size", 0), "threshold": self.threshold}

    def load_state(self, ckpt: dict[str, Any]) -> None:
        if ckpt.get("bank_size"):
            self.bank_size, self.threshold = int(ckpt["bank_size"]), ckpt.get("threshold")
            self.override("PatchCoreHead", {"bank_size": self.bank_size})

    def score_maps(self, model: nn.Module, x: torch.Tensor, device: torch.device, amp: torch.dtype | None = None
                   ) -> tuple[np.ndarray, np.ndarray]:
        """``(image scores [B], smoothed maps [B, H, W])`` at the input resolution."""
        with autocast(device, amp):
            d = model(x.to(device)).float()
        if d.shape[1] != 1:
            raise ValueError("the model has no memory bank yet: train it on normal images first")
        up = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
        maps = np.stack([cv2.GaussianBlur(m, (0, 0), self.sigma) for m in up])
        return d.flatten(1).amax(1).cpu().numpy(), maps

    def evaluate(self, model, loader, device, amp, out):  # noqa: ANN001
        scores, truth, kinds, items = [], [], [], []
        px_s, px_t = [], []
        for x, targets, metas in loader:
            s, maps = self.score_maps(model, x, device, amp)
            for k, (t, meta) in enumerate(zip(targets, metas)):
                scores.append(float(s[k]))
                truth.append(bool(t["anomaly"][0]))
                kinds.append(meta["kind"])
                items.append((meta["file"], maps[k].astype(np.float16)))
                if "mask" in t:
                    px_s.append(maps[k].astype(np.float32).ravel())
                    px_t.append(t["mask"].numpy().astype(bool).ravel())
        sc, tr = np.asarray(scores), np.asarray(truth)
        area = auroc(sc, tr)
        if area is None:
            raise ValueError("the validation set needs normal images (test/good) and defective ones")
        self.threshold, f1 = best_threshold(sc, tr)
        metrics = {"image_AUROC": area, "image_F1": f1, "threshold": self.threshold}
        pixel = auroc(np.concatenate(px_s), np.concatenate(px_t)) if px_s else None
        if pixel is not None:
            metrics["pixel_AUROC"] = pixel
        good, rows = sc[~tr], []
        for kind in sorted(set(kinds)):
            mine = sc[np.asarray([k == kind for k in kinds])]
            a = None if kind == "good" else auroc(np.concatenate([good, mine]),
                                                  np.r_[np.zeros(len(good), bool), np.ones(len(mine), bool)])
            rows.append([kind, len(mine), a, float(np.mean((mine >= self.threshold) == (kind != "good")))])
        worst = BestSoFar()
        for s, y, kind, (f, m) in zip(scores, truth, kinds, items):
            wrong = (s >= self.threshold) != y
            worst.add(Sample(f"{kind}/{Path(f).name}", s, (1e6 if wrong else 0) + (-s if y else s),
                             lambda f=f, m=m, s=s: self.draw(load_image(f), m.astype(np.float32), s),
                             ("missed" if y else "false alarm") if wrong else "", float(not wrong),
                             panels=lambda f=f, m=m, s=s, k=kind: self.panels(f, m.astype(np.float32), s, k)))
        return self.report(metrics, worst, len(sc), out,
                           [{"title": "per_defect", "columns": ["class", "images", "AUROC", "accuracy"], "rows": rows}])

    def panels(self, file: str, heat: np.ndarray, score: float, kind: str) -> tuple[Any, Any, Any]:
        view = crop_input(load_image(file), self.size, self.resize)
        mask = next((p for p in (Path(file).parents[2] / "ground_truth" / kind / f"{Path(file).stem}{end}.png"
                                 for end in ("_mask", "")) if p.is_file()), None)
        truth = view.copy()
        if mask is not None:
            m = crop_input(load_image(mask, cv2.IMREAD_GRAYSCALE), self.size, self.resize, cv2.INTER_NEAREST) > 0
            truth[m] = (truth[m] * 0.4 + np.float32((60, 60, 230)) * 0.6).astype(np.uint8)
        marked, mixed = np.split(self.draw(load_image(file), heat, score), 2, 1)
        return view, (truth, kind), (mixed if self.threshold is None else np.where(
            (marked != view).any(2, keepdims=True), marked, mixed), f"score {score:.3g}")

    def draw(self, image: np.ndarray, heat: np.ndarray, score: float) -> np.ndarray:
        """The analysed part of the image next to the same with its heat map (red: at or above the threshold)."""
        view = crop_input(image, self.size, self.resize)
        top = 1.5 * self.threshold if self.threshold else max(float(heat.max()), 1e-6)
        color = cv2.applyColorMap(np.clip(heat / top * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        mixed = cv2.addWeighted(view, 0.5, color, 0.5, 0)
        if self.threshold:
            contours, _ = cv2.findContours((heat >= self.threshold).astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            view = cv2.drawContours(view.copy(), contours, -1, (0, 0, 255), 2)
        return side_by_side(view, mixed)

    def onnx_meta(self, size: tuple[int, int]) -> dict[str, Any]:
        if not getattr(self, "bank_size", 0):
            raise ValueError("the model has no memory bank yet: export a checkpoint of a training on normal images")
        return {"input": {"resize": "middle", "resize_to": self.resize}, "sigma": self.sigma,
                "threshold": self.threshold}

    def predict(self, model, image, device):  # noqa: ANN001
        s, maps = self.score_maps(model, chw(crop_input(image, self.size, self.resize))[None], device)
        score = float(s[0])
        data: dict[str, Any] = {"score": round(score, 4), "threshold": self.threshold}
        if self.threshold is not None:
            data["anomaly"] = score >= self.threshold
            data["area"] = round(float((maps[0] >= self.threshold).mean()), 4)
        return Prediction(data, self.draw(image, maps[0], score), [], {"map": maps[0].astype(np.float32)})

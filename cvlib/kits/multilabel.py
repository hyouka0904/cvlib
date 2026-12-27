"""Multi-label image classification: any number of classes per image.

**Data.** A COCO detection file is a multi-label dataset as it is (the usual MS-COCO benchmark): the labels of an image
are the categories of its boxes. Image tags without boxes are annotations without a ``bbox``. An image without any
annotation is a negative for every class.

**Loss.** :class:`AsymmetricLoss` of "Asymmetric Loss For Multi-Label Classification" (Ben-Baruch et al., ICCV 2021).

**Metrics** as in that paper: ``mAP`` (mean over the classes of the average precision; a class without a positive image
is left out), and the per-class (``CF1``) and overall (``OF1``) F1 at a score of 0.5.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from cvlib.core.registry import CRITERIA
from cvlib.data.classification import ClsTrainTransform, ClsValTransform, class_map
from cvlib.engine.precision import autocast
from cvlib.kits.base import BestSoFar, Kit, Metric, Prediction, Sample, load_image, load_input, read_json
from cvlib.viz import _label


@CRITERIA.register("AsymmetricLoss")
class AsymmetricLoss(nn.Module):
    """Focusing with different exponents for positives and negatives; negatives below ``clip`` give no loss. The sum
    over the classes, averaged over the batch. ``gamma_neg = gamma_pos = clip = 0`` is binary cross-entropy."""

    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 0.0, clip: float = 0.05) -> None:
        super().__init__()
        self.gamma_neg, self.gamma_pos, self.clip = float(gamma_neg), float(gamma_pos), float(clip)

    def forward(self, logits: torch.Tensor, targets: list[dict[str, torch.Tensor]], **_: object
                ) -> dict[str, torch.Tensor]:
        y = torch.stack([t["labels"] for t in targets]).to(logits.device).float()
        p = torch.sigmoid(logits.float())
        q = (1 - p + self.clip).clamp(max=1)  # probability of the negative, shifted
        loss = -(y * p.clamp(min=1e-8).log() * (1 - p) ** self.gamma_pos
                 + (1 - y) * q.clamp(min=1e-8).log() * (1 - q) ** self.gamma_neg)
        return {"loss": loss.sum(1).mean()}


def average_precision(scores: np.ndarray, positive: np.ndarray) -> float | None:
    """Mean of the precision at every positive, from the highest score down (``None`` without a positive)."""
    if not positive.any():
        return None
    hit = positive[np.argsort(-scores, kind="stable")]
    precision = np.cumsum(hit) / np.arange(1, len(hit) + 1)
    return float(precision[hit].mean())


def multilabel_metrics(probs: np.ndarray, truth: np.ndarray, thr: float = 0.5
                       ) -> tuple[dict[str, float], list[float | None]]:
    """``(metrics, AP per class)`` of ``probs`` and boolean ``truth``, both ``[N, C]``."""
    ap = [average_precision(probs[:, c], truth[:, c]) for c in range(truth.shape[1])]
    pred = probs >= thr
    tp, n_pred, n_true = (pred & truth).sum(0), pred.sum(0), truth.sum(0)

    def f1(p: float, r: float) -> float:
        return 2 * p * r / (p + r) if p + r else 0.0

    seen = n_true > 0
    cp = float(np.mean(tp[seen] / np.maximum(n_pred[seen], 1))) if seen.any() else 0.0
    cr = float(np.mean(tp[seen] / n_true[seen])) if seen.any() else 0.0
    known = [a for a in ap if a is not None]
    return {"mAP": float(np.mean(known)) if known else 0.0, "CF1": f1(cp, cr),
            "OF1": f1(tp.sum() / max(n_pred.sum(), 1), tp.sum() / max(n_true.sum(), 1))}, ap


class MultiLabelDataset:
    def __init__(self, ann_file: str | Path, img_dir: str | Path | None, transform: Any) -> None:
        data = read_json(ann_file)
        self.classes = class_map(data.get("categories") or [])
        if not self.classes:
            raise ValueError(f"{ann_file} has no categories")
        index = {c["id"]: i for i, c in enumerate(self.classes)}
        rows = {im["id"]: i for i, im in enumerate(data.get("images") or [])}
        self.labels = np.zeros((len(rows), len(index)), bool)
        for a in data.get("annotations") or []:
            if a.get("image_id") not in rows or a.get("category_id") not in index:
                raise ValueError(f"{ann_file}: annotation {a.get('id')} names an image or category that is not in the "
                                 "file")
            self.labels[rows[a["image_id"]], index[a["category_id"]]] = True
        root = Path(img_dir) if img_dir else Path(ann_file).parent
        self.paths = [root / im["file_name"] for im in data.get("images") or []]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        x, _, _ = self.transform(load_input(self.paths[i]), 0, {})
        return torch.from_numpy(x), {"labels": torch.from_numpy(self.labels[i])}, {"file": str(self.paths[i])}


class MultiLabelKit(Kit):
    task = "multilabel"
    onnx_outputs = ("probs",)
    best = "mAP"
    sample_score = ("wrong labels", "lower")
    metric_info = {"mAP": Metric(), "CF1": Metric(), "OF1": Metric()}

    def dataset(self, cfg: dict[str, Any], train: bool) -> MultiLabelDataset:
        t = (ClsTrainTransform.from_cfg(self.size, self.recipe.get("augment")) if train
             else ClsValTransform(self.size, self._resize()))
        return MultiLabelDataset(cfg["ann_file"], cfg.get("img_dir"), t)

    def _resize(self) -> str:
        return (self.recipe.get("input") or {}).get("resize", "stretch")

    def evaluate(self, model, loader, device, amp, out):  # noqa: ANN001
        probs, truth, worst = [], [], BestSoFar()
        names = self.names()
        for x, targets, metas in loader:
            with autocast(device, amp):
                p = torch.sigmoid(model(x.to(device)).float()).cpu().numpy()
            y = np.stack([t["labels"].numpy() for t in targets])
            probs.append(p)
            truth.append(y)
            for pi, yi, meta in zip(p, y, metas):
                wrong = float(np.abs(pi - yi).max())
                missed = [names[c] for c in np.flatnonzero(yi & (pi < 0.5))]
                extra = [names[c] for c in np.flatnonzero(~yi & (pi >= 0.5))]
                note = "; ".join(f"{k}: {', '.join(v)}" for k, v in (("missed", missed), ("extra", extra)) if v)
                worst.add(Sample(Path(meta["file"]).name, wrong, wrong + len(missed) + len(extra),
                                 lambda f=meta["file"], q=pi: self.draw(load_image(f), q), note,
                                 len(missed) + len(extra), panels=lambda f=meta["file"], q=pi, t=yi: (
                                     load_image(f), ", ".join(names[c] for c in np.flatnonzero(t)) or "-",
                                     ", ".join(f"{names[c]} {q[c]:.2f}" for c in np.argsort(-q) if q[c] >= 0.5)
                                     or "-")))
        pr, tr = np.concatenate(probs), np.concatenate(truth)
        metrics, ap = multilabel_metrics(pr, tr)
        rows = [[n, int(tr[:, c].sum()), ap[c]] for c, n in enumerate(names)]
        return self.report(metrics, worst, len(pr), out,
                           [{"title": "per_class", "columns": ["class", "images", "AP"], "rows": rows}])

    def draw(self, image: np.ndarray, probs: np.ndarray, thr: float = 0.5) -> np.ndarray:
        image = image.copy()
        step = max(14, int(0.05 * image.shape[0]))
        for k, c in enumerate([c for c in np.argsort(-probs) if probs[c] >= thr][:12]):
            _label(image, f"{self.names()[c]} {probs[c]:.2f}", 2, (k + 1) * step, (120, 220, 120), step / 32)
        return image

    def deploy(self, y: torch.Tensor) -> torch.Tensor:
        return y.sigmoid()

    def onnx_meta(self, size: tuple[int, int]) -> dict[str, Any]:
        return {"input": {"resize": self._resize(), "crop_ratio": 0.875, "interpolation": "linear"}}

    def predict(self, model, image, device):  # noqa: ANN001
        x, _, _ = ClsValTransform(self.size, self._resize())(image, 0, {})
        p = torch.sigmoid(model(torch.from_numpy(x)[None].to(device)).float())[0].cpu().numpy()
        names = self.names() or [str(i) for i in range(len(p))]
        self.classes = self.classes or [{"id": i, "name": n} for i, n in enumerate(names)]
        order = np.argsort(-p)
        rows = [[names[c], round(float(p[c]), 4)] for c in order[:20]]
        found = [{"name": names[c], "score": round(float(p[c]), 4)} for c in order if p[c] >= self.conf]
        return Prediction({"labels": found}, self.draw(image, p, self.conf),
                          [{"title": "scores", "columns": ["class", "score"], "rows": rows}])


__all__ = ["AsymmetricLoss", "MultiLabelDataset", "MultiLabelKit", "average_precision", "multilabel_metrics"]

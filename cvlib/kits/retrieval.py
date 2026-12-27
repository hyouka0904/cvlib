"""Image retrieval: images of the same class (product, bird species, place) get close embeddings.

**Model and loss** of "Proxy Anchor Loss for Deep Metric Learning" (Kim et al., CVPR 2020): a ResNet with average + max
pooling, a linear layer and one learned proxy per training class.

**Data.** A classification set: a COCO-style file with one class per image, or a folder per class. The classes of the
validation set may be other ones than those trained on (the usual CUB-200, Cars-196 and SOP protocol).

**Metrics.** Every validation image is a query for all others (or for ``data.gallery``): ``R@K``, the share of queries
with an image of their class among the K nearest, and ``mAP`` over the whole ranking. Images that have no partner are
left out.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cvlib.core.registry import CRITERIA
from cvlib.data.classification import ClsTrainTransform, ClsValTransform, build_dataset, cls_crop, cls_resize
from cvlib.data.loader import build_loader
from cvlib.engine.precision import autocast
from cvlib.kits.base import BestSoFar, Kit, Metric, Prediction, Sample, load_image, side_by_side

RECALL_AT = (1, 2, 4, 8)


@CRITERIA.register("ProxyAnchorLoss")
class ProxyAnchorLoss(nn.Module):
    """``alpha`` scales the similarities, ``margin`` is the margin; ``num_classes`` and ``dim`` come from the data and
    the model."""

    def __init__(self, num_classes: int = 2, dim: int = 512, alpha: float = 32.0, margin: float = 0.1) -> None:
        super().__init__()
        self.proxies = nn.Parameter(torch.empty(num_classes, dim))
        nn.init.kaiming_normal_(self.proxies, mode="fan_out")
        self.alpha, self.margin = float(alpha), float(margin)

    def forward(self, emb: torch.Tensor, targets: list[dict[str, torch.Tensor]], **_: object
                ) -> dict[str, torch.Tensor]:
        labels = torch.cat([t["labels"] for t in targets]).to(emb.device)
        cos = F.normalize(emb.float(), dim=1) @ F.normalize(self.proxies.float(), dim=1).T  # [B, C]
        pos = F.one_hot(labels, cos.shape[1]).bool()
        inf = torch.finfo(cos.dtype).min

        def log1pexp(v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:  # log(1 + sum over the batch of exp(v))
            v = v.masked_fill(~mask, inf)
            return torch.logsumexp(torch.cat([v.new_zeros(1, v.shape[1]), v]), 0)

        with_pos = pos.any(0)
        loss_pos = log1pexp(-self.alpha * (cos - self.margin), pos)[with_pos].mean()
        loss_neg = log1pexp(self.alpha * (cos + self.margin), ~pos).mean()
        return {"loss": loss_pos + loss_neg, "loss_pos": loss_pos.detach(), "loss_neg": loss_neg.detach()}


def ranking_metrics(sim: np.ndarray, same: np.ndarray, at: tuple[int, ...] = RECALL_AT) -> tuple[np.ndarray, float]:
    """``(hit within each K, average precision)`` of one query from the similarity to every gallery item and whether it
    has the query's class."""
    order = np.argsort(-sim, kind="stable")
    hit = same[order]
    precision = np.cumsum(hit) / np.arange(1, len(hit) + 1)
    return np.array([hit[:k].any() for k in at]), float(precision[hit].mean())


class _Items:
    """A classification dataset with the kit's item format."""

    def __init__(self, cfg: dict[str, Any], transform: Any) -> None:
        self.set = build_dataset(cfg, transform)
        self.classes, self.paths, self.labels = self.set.classes, self.set.paths, self.set.labels

    def __len__(self) -> int:
        return len(self.set)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        x, y, _ = self.set[i]
        return torch.from_numpy(x), {"labels": torch.tensor([y])}, {"file": str(self.paths[i])}


class RetrievalKit(Kit):
    task = "retrieval"
    onnx_outputs = ("embedding",)
    one_by_one = False  # they search each other
    best = "R@1"
    sample_score = ("R@1", "higher")
    metric_info = {**{f"R@{k}": Metric() for k in RECALL_AT}, "mAP": Metric()}
    has_classes = False  # validation classes may differ from the training classes

    def __init__(self, recipe: dict[str, Any]) -> None:
        super().__init__(recipe)
        self._gallery: tuple[_Items, torch.Tensor] | None = None

    def dataset(self, cfg: dict[str, Any], train: bool) -> _Items:
        t = (ClsTrainTransform.from_cfg(self.size, self.recipe.get("augment")) if train
             else ClsValTransform(self.size, cls_resize(self.recipe), cls_crop(self.recipe)))
        return _Items(cfg, t)

    def adopt(self, train: _Items, val: _Items | None) -> None:
        crit = self.recipe.get("criterion")
        if crit:
            from cvlib.api import graph_spec_from_recipe
            from cvlib.graph.validate import resolve

            spec = graph_spec_from_recipe(self.recipe)
            crit.update(num_classes=len(train.classes),
                        dim=resolve(spec).node(spec.outputs[0]).out_shapes[0].channels)

    def embed(self, model: nn.Module, items: Any, device: torch.device, amp: torch.dtype | None = None,
              loader: Any = None) -> torch.Tensor:
        loader = loader or build_loader(items, 32, False, 0, collate_fn=self.collate)
        out = []
        for x, _, _ in loader:
            with autocast(device, amp):
                out.append(model(x.to(device)).float().cpu())
        return torch.cat(out)

    def evaluate(self, model, loader, device, amp, out):  # noqa: ANN001
        items, index = loader.dataset, None
        if hasattr(items, "indices"):  # --limit: fewer queries, the whole gallery
            items, index = items.dataset, list(items.indices)
        gallery_cfg = (self.recipe.get("data") or {}).get("gallery")
        queries = self.embed(model, None, device, amp, loader)
        q_of = index if index is not None else list(range(len(items)))
        if gallery_cfg:
            gallery = self.dataset(gallery_cfg, False)
            g_emb = self.embed(model, gallery, device, amp)
            g_names = {c["name"]: i for i, c in enumerate(gallery.classes)}
            to_gallery = [g_names.get(c["name"], -1) for c in items.classes]
        else:
            gallery, to_gallery = items, list(range(len(items.classes)))
            g_emb = queries if index is None else self.embed(model, items, device, amp)
        labels = np.asarray(gallery.labels)
        hits, aps, worst, left_out = [], [], BestSoFar(), 0
        per_class: dict[int, list[bool]] = {}
        for row, i in enumerate(q_of):
            sim = (g_emb @ queries[row]).numpy()
            same = labels == to_gallery[items.labels[i]]
            if not gallery_cfg:
                sim, same = np.delete(sim, i), np.delete(same, i)
            if not same.any():
                left_out += 1
                continue
            hit, ap = ranking_metrics(sim, same)
            hits.append(hit)
            aps.append(ap)
            per_class.setdefault(items.labels[i], []).append(bool(hit[0]))
            top = np.argsort(-sim)[:4]
            keep = np.arange(len(labels)) if gallery_cfg else np.delete(np.arange(len(labels)), i)
            files = [str(gallery.paths[keep[k]]) for k in top]
            note = f"{items.classes[items.labels[i]]['name']} -> " + ", ".join(
                gallery.classes[labels[keep[k]]]["name"] for k in top)
            path = str(items.paths[i])
            worst.add(Sample(Path(path).name, ap, 1 - ap + (not hit[0]),
                             lambda q=path, f=files, ok=same[top]: self.montage(load_image(q), f, ok), note, hit[0],
                             panels=lambda q=path, f=files, ok=same[top], c=items.classes[items.labels[i]]["name"]: (
                                 load_image(q), c, self.montage(load_image(q), f, ok))))
        if not hits:
            raise ValueError("no query has another image of its class to find")
        r = np.mean(hits, 0)
        metrics = {**{f"R@{k}": float(v) for k, v in zip(RECALL_AT, r)}, "mAP": float(np.mean(aps))}
        rows = [[items.classes[c]["name"], len(v), float(np.mean(v))] for c, v in sorted(per_class.items())]
        return self.report(metrics, worst, len(hits), out,
                           [{"title": "per_class", "columns": ["class", "images", "R@1"], "rows": rows}],
                           left_out=left_out)

    @staticmethod
    def montage(query: np.ndarray, files: list[str], ok: Any = None, side: int = 160) -> np.ndarray:
        """The query and its nearest images; a green or red frame tells right from wrong."""
        import cv2

        def tile(im: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
            f = (side - 12) / max(im.shape[:2])
            im = cv2.resize(im, (max(1, round(im.shape[1] * f)), max(1, round(im.shape[0] * f))))
            t = np.full((side, side, 3), 32, np.uint8)
            y, x = (side - im.shape[0]) // 2, (side - im.shape[1]) // 2
            t[y:y + im.shape[0], x:x + im.shape[1]] = im
            cv2.rectangle(t, (1, 1), (side - 2, side - 2), color, 3)
            return t

        colors = [(200, 200, 200)] * len(files) if ok is None else [(60, 200, 60) if k else (60, 60, 230) for k in ok]
        return side_by_side(tile(query, (230, 160, 40)), *(tile(load_image(f), c) for f, c in zip(files, colors)))

    def onnx_meta(self, size: tuple[int, int]) -> dict[str, Any]:
        return {"input": {"resize": cls_resize(self.recipe), "crop_ratio": 0.875, "interpolation": "linear",
                          **cls_crop(self.recipe)}}

    def predict(self, model, image, device):  # noqa: ANN001
        if self._gallery is None:
            data = self.recipe.get("data") or {}
            cfg = data.get("gallery") or data.get("val")
            if not cfg:
                raise ValueError("a retrieval model searches images: give the recipe data.gallery (or data.val)")
            try:
                items = self.dataset(cfg, False)
            except (OSError, ValueError) as e:
                raise ValueError(f"cannot read the images to search (data.gallery or data.val): {e}") from None
            if not len(items):
                raise ValueError("the images to search (data.gallery or data.val) are an empty set")
            self._gallery = items, self.embed(model, items, device)
        items, emb = self._gallery
        x, _, _ = ClsValTransform(self.size, cls_resize(self.recipe), cls_crop(self.recipe))(image, 0, {})
        q = model(torch.from_numpy(x)[None].to(device)).float().cpu()[0]
        sim, idx = (emb @ q).topk(min(10, len(emb)))
        found = [{"file": Path(str(items.paths[i])).name, "class": items.classes[items.labels[i]]["name"],
                  "similarity": round(s, 4)} for s, i in zip(sim.tolist(), idx.tolist())]
        table = {"title": "nearest", "columns": ["image", "class", "similarity"],
                 "rows": [[f["file"], f["class"], f["similarity"]] for f in found]}
        return Prediction({"nearest": found, "searched": len(emb)},
                          self.montage(image, [str(items.paths[i]) for i in idx.tolist()[:5]]), [table],
                          {"embedding": q.numpy()})

"""Panoptic segmentation: every pixel gets a class, and the pixels of countable things also an object.

**Model.** Panoptic-DeepLab (Cheng et al., CVPR 2020): class per pixel, a heat map of the object centres and the offset
of every pixel to its centre. Pixels of things go to the nearest predicted centre; an object takes the majority class.

**Data.** The COCO panoptic format: ``ann_file`` (JSON with ``segments_info`` per image and ``isthing`` per category),
``img_dir`` and ``ann_dir`` with one PNG per image whose colour encodes the segment id (R + 256 G + 65536 B). Pixels of
id 0 and crowd regions are ignored.

**Metric.** PQ (Kirillov et al., CVPR 2019), over all classes and for things and stuff, with SQ and RQ.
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
from cvlib.data.classification import class_map
from cvlib.data.segmentation import _bgr, default_color
from cvlib.kits.base import (
    BestSoFar,
    Kit,
    Metric,
    Prediction,
    Sample,
    chw,
    load_image,
    load_input,
    read_json,
    side_by_side,
)
from cvlib.kits.dense import JointTransform, resize_multiple
from cvlib.viz import _label

IGNORE = 255


@CRITERIA.register("PanopticDeepLabCriterion")
class PanopticDeepLabCriterion(nn.Module):
    """Cross entropy over the hardest ``top`` share of the pixels, where the pixels of small objects count
    ``small_weight`` times; squared error of the centre heat map; L1 error of the offsets of thing pixels."""

    def __init__(self, top: float = 0.2, small_weight: float = 3.0, weight_center: float = 200.0,
                 weight_offset: float = 0.01) -> None:
        super().__init__()
        self.top, self.small = float(top), float(small_weight)
        self.w_center, self.w_offset = float(weight_center), float(weight_offset)

    def forward(self, out: torch.Tensor, targets: list[dict[str, torch.Tensor]], **_: object
                ) -> dict[str, torch.Tensor]:
        t = {k: torch.stack([v[k] for v in targets]).to(out.device) for k in targets[0]}
        out = out.float()
        logits, center, offset = out[:, :-3], out[:, -3], out[:, -2:]
        ce = F.cross_entropy(logits, t["semantic"], ignore_index=IGNORE, reduction="none")
        ce = (ce * torch.where(t["small"], self.small, 1.0)).flatten()
        semantic = ce.topk(max(1, int(self.top * len(ce)))).values.mean()
        known, thing = t["known"], t["thing"]
        heat = ((center - t["center"]) ** 2)[known].sum() / known.sum().clamp(min=1)
        shift = (offset - t["offset"]).abs().sum(1)[thing].sum() / thing.sum().clamp(min=1)
        return {"loss": semantic + self.w_center * heat + self.w_offset * shift, "loss_semantic": semantic.detach(),
                "loss_center": (self.w_center * heat).detach(), "loss_offset": (self.w_offset * shift).detach()}


# ---------------------------------------------------------------------------- data


def make_targets(ids: np.ndarray, segments: list[dict[str, Any]], things: set[int], sigma: float = 8.0,
                 small_area: int = 4096) -> dict[str, torch.Tensor]:
    """Training maps from a map of segment numbers (0 unknown, k the k-th of ``segments``)."""
    h, w = ids.shape
    semantic = np.full((h, w), IGNORE, np.int64)
    center, offset = np.zeros((h, w), np.float32), np.zeros((2, h, w), np.float32)
    small, thing, known = (np.zeros((h, w), bool) for _ in range(3))
    r = int(3 * sigma)
    g = np.arange(-r, r + 1)
    blob = np.exp(-(g[:, None] ** 2 + g[None] ** 2) / (2 * sigma ** 2)).astype(np.float32)
    for k, s in enumerate(segments, 1):
        m = ids == k
        n = int(m.sum())
        if not n or s["crowd"]:
            continue
        semantic[m], known[m] = s["class"], True
        if s["class"] not in things:
            continue
        thing |= m
        small |= m & (n < small_area)
        ys, xs = np.nonzero(m)
        cy, cx = ys.mean(), xs.mean()
        offset[0, ys, xs], offset[1, ys, xs] = cy - ys, cx - xs
        iy, ix = round(cy), round(cx)
        y0, y1, x0, x1 = max(iy - r, 0), min(iy + r + 1, h), max(ix - r, 0), min(ix + r + 1, w)
        part = blob[y0 - iy + r:y1 - iy + r, x0 - ix + r:x1 - ix + r]
        center[y0:y1, x0:x1] = np.maximum(center[y0:y1, x0:x1], part)
    maps = {"semantic": semantic, "center": center, "offset": offset, "small": small, "thing": thing, "known": known}
    return {k: torch.from_numpy(v) for k, v in maps.items()}


def hex_color(color: Any, i: int) -> str:
    """The colour of a category (a list in COCO's files) as ``#rrggbb``; without one, the ``i``-th of a palette."""
    if isinstance(color, (list, tuple)) and len(color) == 3:
        return "#{:02x}{:02x}{:02x}".format(*(int(v) & 255 for v in color))
    return str(color) if color else default_color(i + 1)


class PanopticDataset:
    def __init__(self, cfg: dict[str, Any], transform: JointTransform | None, size: tuple[int, int]) -> None:
        for k in ("ann_file", "img_dir", "ann_dir"):
            if not cfg.get(k):
                raise ValueError(f"a panoptic dataset needs {k}")
        data = read_json(cfg["ann_file"])
        cats = data.get("categories") or []
        self.classes = [{**c, "isthing": int(bool(o.get("isthing"))), "color": hex_color(o.get("color"), i)}
                        for i, (c, o) in enumerate(zip(class_map(cats), sorted(cats, key=lambda c: int(c["id"]))))]
        index = {c["id"]: i for i, c in enumerate(self.classes)}
        self.things = {i for i, c in enumerate(self.classes) if c["isthing"]}
        files = {im["id"]: im["file_name"] for im in data.get("images") or []}
        self.rows: list[tuple[Path, Path, list[dict[str, Any]]]] = []
        for a in data.get("annotations") or []:
            if "segments_info" not in a:
                raise ValueError(f"{cfg['ann_file']} is not in the panoptic format (no segments_info)")
            segs = [{"id": int(s["id"]), "class": index[s["category_id"]], "crowd": bool(s.get("iscrowd"))}
                    for s in a["segments_info"]]
            self.rows.append((Path(cfg["img_dir"]) / files[a["image_id"]], Path(cfg["ann_dir"]) / a["file_name"], segs))
        self.transform, self.size = transform, size

    def __len__(self) -> int:
        return len(self.rows)

    def raw(self, i: int) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Image, map of segment numbers and the segments."""
        img, ann, segs = self.rows[i]
        image, rgb = load_input(img), load_image(ann).astype(np.int64)
        if image.shape != rgb.shape:
            raise ValueError(f"{ann} has the size {rgb.shape[1]}x{rgb.shape[0]}, its image "
                             f"{image.shape[1]}x{image.shape[0]}")
        code = rgb[..., 2] + 256 * rgb[..., 1] + 65536 * rgb[..., 0]
        ids = np.zeros(code.shape, np.uint16)
        for k, s in enumerate(segs, 1):
            ids[code == s["id"]] = k
        return image, ids, segs

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        image, ids, segs = self.raw(i)
        meta = {"file": str(self.rows[i][0]), "index": i}
        if self.transform is None:
            return (chw(resize_multiple(image, self.size, 32)), {"ids": torch.from_numpy(ids.astype(np.int64))},
                    {**meta, "segments": segs})
        image, maps, _ = self.transform(image, {"ids": ids})
        return chw(image), make_targets(maps["ids"], segs, self.things), meta


# ---------------------------------------------------------------------------- results


#: How :func:`panoptic_map` puts segments together, unless the recipe's ``panoptic`` says otherwise.
PANOPTIC = {"center_thr": 0.1, "kernel": 7, "topk": 200, "stuff_area": 0}


def panoptic_map(y: torch.Tensor, things: set[int], center_thr: float = 0.1, kernel: int = 7, topk: int = 200,
                 stuff_area: int = 0) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """``(map of segment numbers, segments)`` from the model output [classes + 3, H, W] of one image; 0 is unknown."""
    prob, cls = y[:-3].softmax(0).max(0)
    heat, offset = y[-3], y[-2:]
    peak = F.max_pool2d(heat[None, None], kernel, 1, kernel // 2)[0, 0]
    spots = torch.nonzero((heat == peak) & (heat > center_thr))
    if len(spots) > topk:
        spots = spots[heat[spots[:, 0], spots[:, 1]].topk(topk).indices]
    out, segments = np.zeros(cls.shape, np.int32), []
    is_thing = torch.zeros(y.shape[0] - 3, dtype=torch.bool)
    is_thing[[i for i in things if i < len(is_thing)]] = True
    mask = is_thing[cls]
    if len(spots) and mask.any():
        at = torch.nonzero(mask).float()
        to = at + offset[:, mask].T
        nearest = torch.cat([torch.cdist(p, spots.float()).argmin(1) for p in to.split(65536)])
        pixels, classes, conf = at.long(), cls[mask], prob[mask]
        for k in nearest.unique().tolist():
            mine = nearest == k
            c = int(classes[mine].bincount().argmax())
            segments.append({"class": c, "area": int(mine.sum()), "thing": True, "score": round(float(
                conf[mine].mean() * heat[spots[k, 0], spots[k, 1]].clamp(0, 1)), 4)})
            out[pixels[mine, 0].numpy(), pixels[mine, 1].numpy()] = len(segments)
    for c in cls[~mask].unique().tolist():
        m = cls == c
        if int(m.sum()) >= stuff_area:
            segments.append({"class": c, "area": int(m.sum()), "thing": False,
                             "score": round(float(prob[m].mean()), 4)})
            out[m.numpy()] = len(segments)
    return out, segments


def match_segments(pred: np.ndarray, ps: list[dict[str, Any]], gt: np.ndarray, gs: list[dict[str, Any]], n: int
                   ) -> np.ndarray:
    """``[classes, 4]``: sum of IoU, true positives, false positives and false negatives of one image. A predicted
    segment that lies mostly on unknown or crowd pixels of its class is not counted."""
    out = np.zeros((n, 4))
    inter = np.bincount((gt.astype(np.int64) * (len(ps) + 1) + pred).ravel(),
                        minlength=(len(gs) + 1) * (len(ps) + 1)).reshape(len(gs) + 1, len(ps) + 1)
    area_g, area_p = inter.sum(1), inter.sum(0)
    hit_g, hit_p = set(), set()
    for g, p in zip(*np.nonzero(inter[1:, 1:])):
        a, b = gs[g], ps[p]
        if a["crowd"] or a["class"] != b["class"]:
            continue
        union = area_g[g + 1] + area_p[p + 1] - inter[g + 1, p + 1] - inter[0, p + 1]
        iou = inter[g + 1, p + 1] / union
        if iou > 0.5:
            out[a["class"], 0] += iou
            out[a["class"], 1] += 1
            hit_g.add(g)
            hit_p.add(p)
    for g, a in enumerate(gs):
        if g not in hit_g and not a["crowd"] and area_g[g + 1]:
            out[a["class"], 3] += 1
    for p, b in enumerate(ps):
        if p in hit_p or not area_p[p + 1]:
            continue
        free = inter[0, p + 1] + sum(inter[g + 1, p + 1] for g, a in enumerate(gs)
                                     if a["crowd"] and a["class"] == b["class"])
        if free / area_p[p + 1] <= 0.5:
            out[b["class"], 2] += 1
    return out


def quality(stats: np.ndarray) -> np.ndarray:
    """``[classes, 3]``: PQ, SQ, RQ; NaN for a class that is neither present nor predicted."""
    iou, tp, fp, fn = stats.T
    total = tp + (fp + fn) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        rq = np.where(total > 0, tp / total, np.nan)
        sq = np.where(total > 0, np.where(tp > 0, iou / np.maximum(tp, 1), 0), np.nan)
    return np.stack([sq * rq, sq, rq], 1)


class PanopticKit(Kit):
    task = "panoptic"
    onnx_outputs = ("probs", "centers", "offsets")
    free_size = {2: "height", 3: "width"}
    size_step = 32
    best = "PQ"
    sample_score = ("PQ of the image", "higher")
    metric_info = {"PQ": Metric(), "PQ_things": Metric(), "PQ_stuff": Metric(), "SQ": Metric(), "RQ": Metric()}
    default_size = 640

    @classmethod
    def check(cls, recipe, kind):  # noqa: ANN001
        size = (recipe.get("data") or {}).get("img_size", cls.default_size)
        bad = any(v % 32 for v in ([size] if isinstance(size, int) else size))
        return (["data.img_size has to be a multiple of 32"] if bad else []), []

    def dataset(self, cfg: dict[str, Any], train: bool) -> PanopticDataset:
        return PanopticDataset(cfg, JointTransform(self.size, self.recipe.get("augment")) if train else None, self.size)

    @property
    def things(self) -> set[int]:
        return {i for i, c in enumerate(self.classes or []) if c.get("isthing")}

    def segment(self, y: torch.Tensor, shape: tuple[int, int]) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Segments at the size of the image, from the output at the size of the model."""
        ids, segs = panoptic_map(y, self.things, **(self.recipe.get("panoptic") or {}))
        ids = cv2.resize(ids.astype(np.uint16), shape[::-1], interpolation=cv2.INTER_NEAREST).astype(np.int32)
        areas = np.bincount(ids.ravel(), minlength=len(segs) + 1)
        return ids, [{**s, "area": int(a)} for s, a in zip(segs, areas[1:])]

    def evaluate(self, model, loader, device, amp, out):  # noqa: ANN001
        n = len(self.classes or [])
        stats, worst, count = np.zeros((n, 4)), BestSoFar(), 0
        for x, targets, metas in loader:
            for y, t, meta in zip(self.run(model, x, device, amp), targets, metas):
                gt, gs = t["ids"].numpy(), meta["segments"]
                pred, ps = self.segment(y, gt.shape)
                one = match_segments(pred, ps, gt, gs, n)
                stats += one
                count += 1
                pq = float(np.nan_to_num(np.nanmean(quality(one)[:, 0]))) if one.any() else 1.0
                worst.add(Sample(Path(meta["file"]).name, pq, 1 - pq,
                                 lambda f=meta["file"], p=pred, s=ps, g=gt, h=gs: side_by_side(
                                     self.draw(load_image(f), p, s), self.draw(load_image(f), g, h)),
                                 f"PQ {pq:.3f}",
                                 panels=lambda f=meta["file"], p=pred, s=ps, g=gt, h=gs, v=pq: (
                                     load_image(f), self.draw(load_image(f), g, h),
                                     (self.draw(load_image(f), p, s), f"PQ {v:.3f}"))))
        q = quality(stats)

        def mean(rows: list[int], k: int = 0) -> float:
            v = q[rows, k] if rows else np.array([])
            return float(np.nanmean(v)) if np.isfinite(v).any() else 0.0

        every, things = list(range(n)), sorted(self.things)
        metrics = {"PQ": mean(every), "PQ_things": mean(things),
                   "PQ_stuff": mean([i for i in every if i not in self.things]), "SQ": mean(every, 1),
                   "RQ": mean(every, 2)}
        rows = [[c["name"], "thing" if c["isthing"] else "stuff", *(None if np.isnan(v) else float(v) for v in q[i]),
                 *(int(v) for v in stats[i, 1:])] for i, c in enumerate(self.classes or [])]
        return self.report(metrics, worst, count, out, [
            {"title": "per_class", "columns": ["class", "kind", "PQ", "SQ", "RQ", "TP", "FP", "FN"], "rows": rows}])

    def draw(self, image: np.ndarray, ids: np.ndarray, segments: list[dict[str, Any]]) -> np.ndarray:
        color = np.zeros((len(segments) + 1, 3), np.float32)
        for k, s in enumerate(segments, 1):
            c = (self.classes or [])[s["class"]]
            base = np.float32(_bgr(c.get("color"), c["id"]))
            # objects of one class differ in brightness
            color[k] = np.clip(base * (0.6 + 0.8 * ((k * 0.618) % 1)) + 20, 0, 255) if c.get("isthing") else base
        known = (ids > 0)[..., None]
        out = np.where(known, image * 0.4 + color[ids] * 0.6, image).astype(np.uint8)
        edge = np.zeros(ids.shape, bool)
        edge[:, 1:] |= ids[:, 1:] != ids[:, :-1]
        edge[1:] |= ids[1:] != ids[:-1]
        out[edge] = 255
        for k, s in enumerate(segments, 1):
            ys, xs = np.nonzero(ids == k)
            if len(ys) > ids.size / 400:
                _label(out, (self.classes or [])[s["class"]]["name"], int(np.median(xs)), int(np.median(ys)),
                       (255, 255, 255), max(0.35, image.shape[0] / 1200))
        return out

    def deploy(self, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return y[:, :-3].softmax(1), y[:, -3:-2], y[:, -2:]

    def onnx_meta(self, size: tuple[int, int]) -> dict[str, Any]:
        return {"input": {"resize": "multiple", "multiple": 32}, "things": sorted(self.things),
                "panoptic": {**PANOPTIC, **(self.recipe.get("panoptic") or {})}}

    def predict(self, model, image, device):  # noqa: ANN001
        x = chw(resize_multiple(image, self.size, 32))[None].to(device)
        y = model(x).float().cpu()[0]
        if not self.classes:
            self.classes = [{"id": i + 1, "name": str(i + 1), "isthing": 0} for i in range(len(y) - 3)]
        ids, segs = self.segment(y, image.shape[:2])
        names = self.names()
        found = [{"id": k, "name": names[s["class"]], "thing": s["thing"], "score": s["score"],
                  "share": round(s["area"] / ids.size, 4)} for k, s in enumerate(segs, 1)]
        rows = [[s["name"], "thing" if s["thing"] else "stuff", s["share"], s["score"]]
                for s in sorted(found, key=lambda s: -s["share"])[:30]]
        return Prediction({"segments": found}, self.draw(image, ids, segs),
                          [{"title": "segments", "columns": ["class", "kind", "share", "score"], "rows": rows}],
                          {"segment_ids": ids.astype(np.int32)})

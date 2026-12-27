"""Rotated object detection: boxes with an angle, for aerial images, packages, text lines.

**Model.** Rotated FCOS: FCOS (Tian et al., ICCV 2019) with an angle output, trained with the KLD loss (Yang et al.,
NeurIPS 2021), which compares boxes as 2-D Gaussians.

**Data.** One of

- ``ann_file`` + ``img_dir``: COCO JSON; a box comes from ``obb`` ``[cx, cy, w, h, angle in degrees]``, else from the
  smallest rectangle around the polygon of ``segmentation``, else it is the upright ``bbox``;
- ``ann_dir`` + ``img_dir``: DOTA text files (``x1 y1 x2 y2 x3 y3 x4 y4 class difficult``). Difficult boxes are not
  counted in the evaluation.

``tile: {size, overlap}`` cuts large images into overlapping squares, in training and in evaluation, where the results
of an image are put together again.

**Metric.** AP at a rotated IoU of 0.5 and 0.75; ``eval: {ap: voc07}`` uses the 11-point average of DOTA.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.ops import sigmoid_focal_loss

from cvlib.core.registry import CRITERIA
from cvlib.data.classification import IMAGE_SUFFIXES, class_map
from cvlib.data.transforms import augment_hsv
from cvlib.kits.base import BestSoFar, Kit, Metric, Prediction, Sample, chw, load_image, load_input, read_json
from cvlib.ops.rotated import corners, from_polygon, normalize, rotated_iou, rotated_nms
from cvlib.viz import _color, _label

# ---------------------------------------------------------------------------- loss


def gaussian(boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and covariance of the Gaussian of each box: half the sides are its standard deviations."""
    c, s = boxes[:, 4].cos(), boxes[:, 4].sin()
    r = torch.stack([c, -s, s, c], 1).view(-1, 2, 2)
    d = torch.diag_embed((boxes[:, 2:4] / 2).clamp(min=1e-3) ** 2)
    return boxes[:, :2], r @ d @ r.transpose(1, 2)


def kld_loss(pred: torch.Tensor, target: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """``1 - 1 / (tau + log(1 + KL(pred || target)))`` for every pair of boxes."""
    (mp, sp), (mt, st) = gaussian(pred), gaussian(target)
    det_p, det_t = (s[:, 0, 0] * s[:, 1, 1] - s[:, 0, 1] ** 2 for s in (sp, st))
    inv = torch.stack([st[:, 1, 1], -st[:, 0, 1], -st[:, 1, 0], st[:, 0, 0]], 1).view(-1, 2, 2) / det_t[:, None, None]
    d = (mp - mt)[:, :, None]
    kl = 0.5 * ((d.transpose(1, 2) @ inv @ d)[:, 0, 0] + (inv @ sp).diagonal(dim1=1, dim2=2).sum(1)
                + (det_t / det_p.clamp(min=1e-12)).log()) - 1
    return 1 - 1 / (tau + torch.log1p(kl.clamp(min=0)))


def side_distances(points: torch.Tensor, boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(distances [N, M, 4] to left, top, right, bottom in the frame of each box, offsets [N, M, 2] from its
    centre in that frame)``."""
    d = points[:, None] - boxes[None, :, :2]
    c, s = boxes[:, 4].cos(), boxes[:, 4].sin()
    off = torch.stack([d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c], 2)
    half = boxes[None, :, 2:4] / 2
    return torch.cat([half + off, half - off], 2), off


def assign(points: torch.Tensor, strides: torch.Tensor, num_per_level: list[int], boxes: torch.Tensor,
           radius: float) -> torch.Tensor:
    """Index of the box of each point, -1 for background: the point lies in the box and within ``radius`` strides of its
    centre, and the farthest side fits the level (up to 8 strides, from 4 on every level but the first)."""
    if not len(boxes):
        return torch.full((len(points),), -1, dtype=torch.long, device=points.device)
    dist, off = side_distances(points, boxes)
    far = dist.max(2).values
    low, high = strides * 4, strides * 8
    low[:num_per_level[0]] = -1
    high[-num_per_level[-1]:] = float("inf")
    ok = ((dist.min(2).values > 0) & (off.abs().max(2).values < radius * strides[:, None])
          & (far > low[:, None]) & (far <= high[:, None]))
    area = (boxes[:, 2] * boxes[:, 3])[None].expand_as(far).masked_fill(~ok, float("inf"))
    best, idx = area.min(1)
    return idx.masked_fill(best.isinf(), -1)


@CRITERIA.register("RotatedFCOSCriterion")
class RotatedFCOSCriterion(nn.Module):
    """Focal loss, KLD loss weighted by the centre-ness target, and centre-ness BCE."""

    def __init__(self, center_radius: float = 1.5, focal_alpha: float = 0.25, focal_gamma: float = 2.0,
                 tau: float = 1.0, weight_box: float = 1.0) -> None:
        super().__init__()
        self.radius, self.alpha, self.gamma = float(center_radius), float(focal_alpha), float(focal_gamma)
        self.tau, self.weight_box = float(tau), float(weight_box)

    def forward(self, out: dict[str, Any], targets: list[dict[str, torch.Tensor]], **_: object
                ) -> dict[str, torch.Tensor]:
        logits, points, strides = out["cls_logits"].float(), out["points"], out["strides"]
        onehot = torch.zeros_like(logits)
        pred, true, ctr, ctr_logit = [], [], [], []
        for b, t in enumerate(targets):
            boxes = t["boxes"].to(points)
            idx = assign(points, strides, out["num_per_level"], boxes, self.radius)
            fg = torch.nonzero(idx >= 0)[:, 0]
            if not len(fg):
                continue
            hit = idx[fg]
            onehot[b, fg, t["labels"].to(hit)[hit]] = 1
            dist, _off = side_distances(points[fg], boxes)
            left, top, right, bottom = dist[torch.arange(len(fg), device=hit.device), hit].unbind(1)
            ctr.append(((torch.minimum(left, right) / torch.maximum(left, right))
                        * (torch.minimum(top, bottom) / torch.maximum(top, bottom))).clamp(min=0).sqrt())
            pred.append(out["boxes"][b, fg].float())
            true.append(boxes[hit])
            ctr_logit.append(out["centerness"][b, fg].float())
        n = max(sum(len(p) for p in pred), 1)
        cls = sigmoid_focal_loss(logits, onehot, self.alpha, self.gamma, reduction="sum") / n
        zero = out["boxes"].sum() * 0 + out["centerness"].sum() * 0
        box = center = zero
        if pred:
            w = torch.cat(ctr)
            box = zero + (kld_loss(torch.cat(pred), torch.cat(true), self.tau) * w).sum() / w.sum().clamp(min=1e-6)
            center = nn.functional.binary_cross_entropy_with_logits(torch.cat(ctr_logit), w)
        return {"loss": cls + self.weight_box * box + center, "loss_cls": cls.detach(), "loss_box": box.detach(),
                "loss_ctr": center.detach(), "num_fg": torch.tensor(n / max(len(targets), 1))}


# ---------------------------------------------------------------------------- data


def annotation_box(a: dict[str, Any]) -> np.ndarray:
    if a.get("obb"):
        cx, cy, w, h, deg = a["obb"]
        return normalize(np.array([[cx, cy, w, h, np.deg2rad(deg)]]))[0]
    seg = a.get("segmentation")
    if isinstance(seg, list) and seg and isinstance(seg[0], list):
        pts = np.concatenate([np.asarray(p, np.float32).reshape(-1, 2) for p in seg])
        if len(pts) >= 3:
            return from_polygon(pts)
    x, y, w, h = a["bbox"]
    return normalize(np.array([[x + w / 2, y + h / 2, w, h, 0.0]]))[0]


def read_coco(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = read_json(cfg["ann_file"])
    classes = class_map(data.get("categories") or [])
    index = {c["id"]: i for i, c in enumerate(classes)}
    root = Path(cfg["img_dir"]) if cfg.get("img_dir") else Path(cfg["ann_file"]).parent
    rows = {im["id"]: {"file": root / im["file_name"], "boxes": [], "labels": [], "hard": [],
                       "size": (im["height"], im["width"]) if im.get("height") and im.get("width") else None}
            for im in data.get("images") or []}
    for a in data.get("annotations") or []:
        if a.get("image_id") not in rows or a.get("category_id") not in index:
            raise ValueError(f"{cfg['ann_file']}: annotation {a.get('id')} names an image or category that is not in "
                             "the file")
        r = rows[a["image_id"]]
        r["boxes"].append(annotation_box(a))
        r["labels"].append(index[a["category_id"]])
        r["hard"].append(bool(a.get("iscrowd")))
    return list(rows.values()), classes


def read_dota(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ann, img = Path(cfg["ann_dir"]), Path(cfg["img_dir"])
    for d in (ann, img):
        if not d.is_dir():
            raise ValueError(f"no folder {d}")
    images = {p.stem: p for p in sorted(img.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES}
    rows, names = [], set()
    for f in sorted(ann.glob("*.txt")):
        if f.stem not in images:
            continue
        r: dict[str, Any] = {"file": images[f.stem], "boxes": [], "labels": [], "hard": [], "size": None}
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            v = line.split()
            if len(v) < 9:  # "imagesource:..." and "gsd:..." head the files
                if v and ":" not in v[0]:
                    raise ValueError(f"{f}: line {n} is not 'x1 y1 x2 y2 x3 y3 x4 y4 class difficult'")
                continue
            r["boxes"].append(from_polygon(np.array(v[:8], np.float32).reshape(4, 2)))
            r["labels"].append(v[8])
            r["hard"].append(len(v) > 9 and v[9] != "0")
            names.add(v[8])
        rows.append(r)
    listed = [str(c) for c in cfg.get("classes") or sorted(names)]
    unknown = names - set(listed)
    if unknown:
        raise ValueError(f"{ann}: classes that are not in the recipe's list: {', '.join(sorted(unknown))}")
    for r in rows:
        r["labels"] = [listed.index(v) for v in r["labels"]]
    return rows, [{"id": i + 1, "name": v} for i, v in enumerate(listed)]


def tiles(h: int, w: int, size: int, overlap: int) -> list[tuple[int, int, int, int]]:
    """Windows ``(x0, y0, x1, y1)`` that cover the image; the last ones are moved inward."""
    def starts(n: int) -> list[int]:
        out = list(range(0, max(n - size, 0) + 1, size - overlap))
        return out if out[-1] + size >= n else [*out, n - size]

    return [(x, y, min(x + size, w), min(y + size, h)) for y in starts(h) for x in starts(w)]


def warp(image: np.ndarray, boxes: np.ndarray, m: np.ndarray, size: tuple[int, int], scale: float, turn: float
         ) -> tuple[np.ndarray, np.ndarray]:
    """Image and boxes under a similarity ``m`` (2 x 3) that scales by ``scale`` and turns by ``turn``."""
    out = cv2.warpAffine(image, m, (size[1], size[0]), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
                         borderValue=(114, 114, 114))
    b = boxes.copy()
    if len(b):
        b[:, :2] = boxes[:, :2] @ m[:, :2].T + m[:, 2]
        b[:, 2:4] *= scale
        b[:, 4] += turn
    return out, normalize(b)


def fit(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """The image scaled into the top left corner of ``size``, and the factor."""
    h, w = image.shape[:2]
    f = min(size[0] / h, size[1] / w)
    out = np.full((*size, 3), 114, np.uint8)
    nh, nw = max(1, round(h * f)), max(1, round(w * f))
    out[:nh, :nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    return out, f


class RotatedDataset:
    def __init__(self, cfg: dict[str, Any], size: tuple[int, int], tile: dict[str, Any] | None,
                 augment: dict[str, Any] | None) -> None:
        from cvlib.annotate.store import image_size

        self.images, self.classes = read_coco(cfg) if cfg.get("ann_file") else read_dota(cfg)
        self.size, self.augment = size, augment
        for r in self.images:
            r["boxes"] = np.array(r["boxes"], np.float32).reshape(-1, 5)
            r["labels"], r["hard"] = np.array(r["labels"], int), np.array(r["hard"], bool)
        self.rows: list[tuple[int, tuple[int, int, int, int] | None]] = []
        for i, r in enumerate(self.images):
            if not tile:
                self.rows.append((i, None))
                continue
            h, w = r["size"] or image_size(r["file"])[::-1]
            self.rows += [(i, t) for t in tiles(h, w, int(tile["size"]), int(tile.get("overlap", 200)))]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        n, window = self.rows[i]
        r = self.images[n]
        image, boxes, labels = load_input(r["file"]), r["boxes"], r["labels"]
        x0 = y0 = 0
        if window:
            x0, y0, x1, y1 = window
            image = image[y0:y1, x0:x1]
            boxes = boxes - np.float32([x0, y0, 0, 0, 0])
            seen = visible(boxes, image.shape[:2]) >= 0.7
            boxes, labels = boxes[seen], labels[seen]
        if self.augment is None:
            image, f = fit(image, self.size)
            boxes = boxes * np.float32([f, f, f, f, 1])
        else:
            image, boxes, f = self.random(image, boxes)
        return (chw(image), {"boxes": torch.from_numpy(boxes.copy()), "labels": torch.from_numpy(labels.copy())},
                {"image": n, "file": str(r["file"]), "offset": (x0, y0), "factor": f})

    def random(self, image: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Flips, a rotation around the centre (``rotate``: probability; ``degrees``: largest angle) and colour."""
        cfg = self.augment or {}
        h, w = image.shape[:2]
        f = min(self.size[0] / h, self.size[1] / w)
        a = np.deg2rad(random.uniform(-1, 1) * float(cfg.get("degrees", 180))) if (
            random.random() < float(cfg.get("rotate", 0))) else 0.0
        c, s = np.cos(a) * f, np.sin(a) * f
        # a turned image stays in the middle; an upright one starts in the corner, as in evaluation
        tx, ty = ((self.size[1] - c * w + s * h) / 2, (self.size[0] - s * w - c * h) / 2) if a else (0.0, 0.0)
        image, boxes = warp(image, boxes, np.array([[c, -s, tx], [s, c, ty]]), self.size, f, a)
        if random.random() < float(cfg.get("hflip", 0.5)):
            image, boxes = image[:, ::-1], boxes * np.float32([-1, 1, 1, 1, -1])
            boxes[:, 0] += self.size[1]
        if random.random() < float(cfg.get("vflip", 0.5)):
            image, boxes = image[::-1], boxes * np.float32([1, -1, 1, 1, -1])
            boxes[:, 1] += self.size[0]
        image = np.ascontiguousarray(image)
        if cfg.get("hsv", False):
            augment_hsv(image)
        return image, normalize(boxes), f


def visible(boxes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The share of each box that lies inside an image."""
    h, w = shape
    frame = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return np.array([cv2.intersectConvexConvex(p.astype(np.float32), frame)[0] / max(b[2] * b[3], 1e-6)
                     for p, b in zip(corners(boxes), boxes)])


# ---------------------------------------------------------------------------- metric


def average_precision(tp: np.ndarray, total: int, voc07: bool) -> float:
    """AP of detections in order of their score; ``tp`` holds only what counts."""
    hits = np.cumsum(tp)
    recall, precision = hits / total, hits / np.arange(1, len(tp) + 1)
    if voc07:
        return float(np.mean([precision[recall >= t].max(initial=0) for t in np.linspace(0, 1, 11)]))
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall, prepend=0) * envelope))


def rotated_ap(results: list[dict[str, np.ndarray]], images: list[dict[str, Any]], n: int, thr: float, voc07: bool
               ) -> list[float | None]:
    """AP per class; ``None`` without a ground truth box. Every detection takes the free box it overlaps most."""
    out: list[float | None] = []
    for c in range(n):
        rows, total = [], 0
        for det, im in zip(results, images):
            gt = im["labels"] == c
            boxes, hard = im["boxes"][gt], im["hard"][gt]
            total += int((~hard).sum())
            d = det["labels"] == c
            iou, used = rotated_iou(det["boxes"][d], boxes), np.zeros(len(boxes), bool)
            for s, o in sorted(zip(det["scores"][d], iou), key=lambda v: -v[0]):
                j = int(o.argmax()) if len(o) else -1
                if j < 0 or o[j] < thr:
                    rows.append((s, 0))
                elif not hard[j]:
                    rows.append((s, int(not used[j])))
                    used[j] = True
        rows.sort(key=lambda v: -v[0])
        out.append(average_precision(np.array([r[1] for r in rows]), total, voc07) if total else None)
    return out


# ---------------------------------------------------------------------------- kit


class RotatedKit(Kit):
    task = "rotated"
    onnx_outputs = ("predictions",)
    best = "AP50"
    sample_score = ("missed and extra boxes", "lower")
    metric_info = {"AP50": Metric(), "AP75": Metric()}
    default_size = 1024

    def __init__(self, recipe: dict[str, Any]) -> None:
        super().__init__(recipe)
        post = recipe.get("nms") or {}
        self.score_thr, self.nms_iou = float(post.get("score_thr", 0.05)), float(post.get("iou", 0.1))
        self.topk, self.max_det = int(post.get("topk", 2000)), int(post.get("max_det", 2000))
        self.tile = (recipe.get("data") or {}).get("tile")

    @classmethod
    def check(cls, recipe, kind):  # noqa: ANN001
        errors = []
        data = recipe.get("data") or {}
        size = data.get("img_size", cls.default_size)
        if any(v % 32 for v in ([size] if isinstance(size, int) else size)):
            errors.append("data.img_size has to be a multiple of 32")
        t = data.get("tile")
        if t is not None and (not isinstance(t, dict) or not isinstance(t.get("size"), int)
                              or not 0 <= t.get("overlap", 200) < t["size"]):
            errors.append("data.tile needs size and an overlap (default 200) smaller than it, in pixels")
        return errors, []

    def dataset(self, cfg: dict[str, Any], train: bool) -> RotatedDataset:
        return RotatedDataset(cfg, self.size, self.tile, (self.recipe.get("augment") or {}) if train else None)

    def detections(self, y: torch.Tensor, factor: float, offset: tuple[int, int], thr: float
                   ) -> dict[str, np.ndarray]:
        """Model output of one window -> boxes in the pixels of the image, before suppression."""
        scores, labels = y[:, 5:].max(1)
        keep = torch.nonzero(scores >= thr)[:, 0]
        keep = keep[scores[keep].topk(min(self.topk, len(keep))).indices]
        b = y[keep, :5].numpy()
        b[:, :4] /= factor
        b[:, :2] += np.float32(offset)
        return {"boxes": normalize(b), "scores": scores[keep].numpy(), "labels": labels[keep].numpy()}

    def merge(self, parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        all_ = {k: np.concatenate([p[k] for p in parts]) for k in ("boxes", "scores", "labels")}
        keep = rotated_nms(all_["boxes"], all_["scores"], all_["labels"], self.nms_iou)[:self.max_det]
        return {k: v[keep] for k, v in all_.items()}

    def evaluate(self, model, loader, device, amp, out):  # noqa: ANN001
        ds = loader.dataset
        ds = getattr(ds, "dataset", ds)  # --limit wraps it
        parts: dict[int, list[dict[str, np.ndarray]]] = {}
        for x, _, metas in loader:
            for y, m in zip(self.run(model, x, device, amp), metas):
                parts.setdefault(m["image"], []).append(self.detections(y, m["factor"], m["offset"], self.score_thr))
        images = [ds.images[i] for i in parts]
        results = [self.merge(p) for p in parts.values()]
        names, voc07 = self.names(), (self.recipe.get("eval") or {}).get("ap") == "voc07"
        ap = {t: rotated_ap(results, images, len(names), t, voc07) for t in (0.5, 0.75)}
        metrics = {f"AP{int(t * 100)}": float(np.mean([v for v in a if v is not None] or [0])) for t, a in ap.items()}
        worst = BestSoFar()
        for r, im in zip(results, images):
            shown = {k: v[r["scores"] >= self.conf] for k, v in r.items()}
            iou, same = rotated_iou(shown["boxes"], im["boxes"]), shown["labels"][:, None] == im["labels"][None]
            hit = (iou >= 0.5) & same
            missed = int((~hit.any(0) & ~im["hard"]).sum())
            extra = int((~hit.any(1)).sum())
            worst.add(Sample(im["file"].name, missed + extra, missed + extra,
                             lambda s=shown, i=im: self.draw(load_image(i["file"]), s, i["boxes"]),
                             f"missed {missed}, extra {extra}",
                             panels=lambda s=shown, i=im, t=f"missed {missed}, extra {extra}": (
                                 load_image(i["file"]), self.draw(load_image(i["file"]), {
                                     "boxes": i["boxes"], "labels": i["labels"], "scores": None}),
                                 (self.draw(load_image(i["file"]), s), t))))
        rows = [[n, int(sum(((i["labels"] == c) & ~i["hard"]).sum() for i in images)), ap[0.5][c], ap[0.75][c]]
                for c, n in enumerate(names)]
        return self.report(metrics, worst, len(images), out,
                           [{"title": "per_class", "columns": ["class", "boxes", "AP50", "AP75"], "rows": rows}])

    def draw(self, image: np.ndarray, r: dict[str, np.ndarray], truth: np.ndarray | None = None) -> np.ndarray:
        image, names = image.copy(), self.names()
        width = max(1, round(max(image.shape[:2]) / 600))
        for p in corners(truth) if truth is not None else ():
            cv2.polylines(image, [np.round(p).astype(np.int32)], True, (255, 255, 255), width)
        scores = r["scores"] if r["scores"] is not None else [None] * len(r["boxes"])  # None: the ground truth
        for p, s, c in zip(corners(r["boxes"]), scores, r["labels"]):
            cv2.polylines(image, [np.round(p).astype(np.int32)], True, _color(int(c)), 2 * width)
            x, y = p[p[:, 1].argmin()]
            text = str(names[c] if c < len(names) else c)
            _label(image, text if s is None else f"{text} {s:.2f}", int(x), int(y), _color(int(c)), 0.4 * width)
        return image

    def onnx_meta(self, size: tuple[int, int]) -> dict[str, Any]:
        tile = self.tile and {"size": int(self.tile["size"]), "overlap": int(self.tile.get("overlap", 200))}
        return {"input": {"resize": "fit", "pad": [114, 114, 114]}, "tile": tile or None, "topk": self.topk,
                "nms_iou": self.nms_iou, "max_det": self.max_det}

    def predict(self, model, image, device):  # noqa: ANN001
        h, w = image.shape[:2]
        t = self.tile
        windows = tiles(h, w, int(t["size"]), int(t.get("overlap", 200))) if t else [(0, 0, w, h)]
        parts = []
        for x0, y0, x1, y1 in windows:
            x, f = fit(image[y0:y1, x0:x1], self.size)
            parts.append(self.detections(model(chw(x)[None].to(device)).float().cpu()[0], f, (x0, y0), self.conf))
        r = self.merge(parts)
        names = self.names()
        found = [{"name": names[c] if c < len(names) else str(c), "score": round(float(s), 4),
                  "obb": [*(round(float(v), 2) for v in b[:4]), round(float(np.rad2deg(b[4])), 2)],
                  "polygon": [[round(float(a), 1) for a in q] for q in p]}
                 for b, s, c, p in zip(r["boxes"], r["scores"], r["labels"], corners(r["boxes"]))]
        return Prediction({"detections": found}, self.draw(image, r),
                          [{"title": "scores", "columns": ["class", "score"],
                            "rows": [[d["name"], d["score"]] for d in found[:20]]}])

"""Interaction of two people (shaking hands, pushing, hugging) from their keypoint tracks.

**Model.** ST-GCN (:mod:`cvlib.modules.stgcn`), shared by both people and averaged, as in the two-person classes of
NTU RGB+D.

**Data.** An action snapshot of the GUI (``task: action``). A pair is two tracks of a video that carry the same class
during the same time, so an interaction is labelled by giving both people the same class. Segments without such a
partner are left out and counted.

**Input.** ``[3, window, 2 K]``: x, y and validity of both people, sampled at ``sequence.fps``. Both share one centre
and one scale, so their distance and direction stay visible.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from cvlib.core.registry import CRITERIA
from cvlib.data.action import SequenceConfig, window_starts
from cvlib.data.classification import class_map
from cvlib.data.keypoints import Skeleton, compare_skeletons
from cvlib.kits.base import BestSoFar, Kit, Metric, Prediction, Sample, read_json
from cvlib.kits.clips import class_report
from cvlib.kits.video import ClipCrossEntropy

CRITERIA.register("InteractionCrossEntropy")(type("InteractionCrossEntropy", (ClipCrossEntropy,), {}))


@dataclass
class PairWindow:
    start_frame: int  # both ends belong to the window
    end_frame: int
    valid_ratio: float  # valid points of both people / all points of the window
    distance: float  # smallest distance of the two people, in lengths of the larger one
    x: np.ndarray  # [3, window, 2 K]


def pair_windows(a: dict[str, Any], b: dict[str, Any], k: int, fps: float, cfg: SequenceConfig, step: int = 1,
                 first: int | None = None, last: int | None = None, stride: int | None = None) -> list[PairWindow]:
    """Windows of the time that two tracks (entries of ``read_pose_series``) share."""
    from cvlib.pipeline.pose import series_array

    lo = max(a["frames"][0], b["frames"][0], first if first is not None else 0)
    hi = min(a["frames"][-1], b["frames"][-1], last if last is not None else 10 ** 9)
    if hi <= lo:
        return []
    arr = np.stack([series_array(s, k, lo, hi)[1] for s in (a, b)], 1)  # [T, 2, K, 3]
    ok = np.isfinite(arr).all(3) & (np.nan_to_num(arr[..., 2], nan=-1.0) >= cfg.min_point_score)
    boxes = np.full((hi - lo + 1, 2, 4), np.nan)
    for p, s in enumerate((a, b)):
        for f, box in zip(s["frames"], s["box"]):
            if box is not None and lo <= f <= hi:
                boxes[f - lo, p] = box
    n = int(math.floor((hi - lo) * cfg.fps / fps + 1e-6)) + 1
    pos = np.arange(n) * fps / cfg.fps
    phase = (a["frames"][0] - lo) % step  # only every step-th frame was read
    idx = np.clip(np.round((pos - phase) / step).astype(int) * step + phase, 0, hi - lo)
    xy, valid, bx = np.where(ok[..., None], arr[..., :2], 0.0)[idx], ok[idx], boxes[idx]
    out = []
    for s in window_starts(n, cfg.window, stride or cfg.stride):
        p, v, w = xy[s:s + cfg.window], valid[s:s + cfg.window], bx[s:s + cfg.window]
        if not v.any():
            continue
        both = np.isfinite(w).all((1, 2))
        sizes = w[..., 2:].max(2)  # boxes are x, y, width, height
        spread = p[v].max(0) - p[v].min(0)
        scale = max(float(np.nanmedian(np.nanmax(sizes[both], 1))) if both.any() else float(spread.max()), 1e-3)
        gap = np.linalg.norm(w[both, 0, :2] + w[both, 0, 2:] / 2 - w[both, 1, :2] - w[both, 1, 2:] / 2, axis=1) / scale
        x = np.zeros((3, cfg.window, 2 * k), np.float32)
        m = len(p)
        rel = np.where(v[..., None], (p - p[v].mean(0)) / scale, 0.0).reshape(m, 2 * k, 2)
        x[:2, :m], x[2, :m] = rel.transpose(2, 0, 1), v.reshape(m, 2 * k)
        end = s + m - 1
        out.append(PairWindow(lo + int(round(pos[s])), hi if end == n - 1 else lo + int(round(pos[end])),
                              float(v.sum()) / (cfg.window * 2 * k), float(gap.min()) if len(gap) else math.inf, x))
    return out


def find_pairs(segments: list[dict[str, Any]], min_overlap: float = 0.5) -> tuple[list[dict[str, Any]], int]:
    """``(pairs, segments without a partner)``: two segments of one source and class on different tracks whose shared
    time is at least ``min_overlap`` of the shorter one. A segment belongs to the partner it shares most time with."""
    options = []
    for i, a in enumerate(segments):
        for j in range(i + 1, len(segments)):
            b = segments[j]
            if a["source"] != b["source"] or a["category_id"] != b["category_id"] or a["track_id"] == b["track_id"]:
                continue
            lo, hi = max(a["start_frame"], b["start_frame"]), min(a["end_frame"], b["end_frame"])
            shorter = min(s["end_frame"] - s["start_frame"] + 1 for s in (a, b))
            if hi - lo + 1 >= min_overlap * shorter and hi > lo:
                options.append((hi - lo + 1, i, j, lo, hi))
    used: set[int] = set()
    pairs = []
    for _, i, j, lo, hi in sorted(options, key=lambda o: (-o[0], o[1], o[2])):
        if i in used or j in used:
            continue
        used |= {i, j}
        a, b = segments[i], segments[j]
        pairs.append({"source": a["source"], "tracks": (a["track_id"], b["track_id"]), "category_id": a["category_id"],
                      "start_frame": lo, "end_frame": hi})
    return pairs, len(segments) - len(used)


class InteractionDataset:
    def __init__(self, ann_file: str | Path, cfg: SequenceConfig, augment: dict[str, Any] | None) -> None:
        path = Path(ann_file)
        data = read_json(path, "action")
        self.classes, self.skeleton = class_map(data["categories"]), Skeleton.from_dict(data["skeleton"])
        self.augment = augment
        index = {c["id"]: i for i, c in enumerate(self.classes)}
        sources, k = {s["id"]: s for s in data["sources"]}, self.skeleton.num_keypoints
        pairs, self.alone = find_pairs(data["segments"])
        self.pairs, self.too_little = len(pairs), 0
        self.rows: list[tuple[PairWindow, int, dict[str, Any]]] = []
        series: dict[Any, Any] = {}
        for p in pairs:
            s = sources[p["source"]]
            if s["id"] not in series:
                series[s["id"]] = read_json(path.parent / s["poses"])["tracks"]
            a, b = (series[s["id"]][str(t)] for t in p["tracks"])
            wins = [w for w in pair_windows(a, b, k, float(s["fps"]), cfg, int(s.get("step", 1)), p["start_frame"],
                                            p["end_frame"]) if w.valid_ratio >= cfg.min_valid]
            self.too_little += not wins
            meta = {"video": s["video"], "sequence": s["sequence"], "tracks": list(p["tracks"])}
            self.rows += [(w, index[p["category_id"]], {**meta, "start_frame": w.start_frame,
                                                        "end_frame": w.end_frame}) for w in wins]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        w, label, meta = self.rows[i]
        x = w.x.copy()
        if self.augment is not None:
            x = self.randomize(x)
        return torch.from_numpy(x), {"labels": torch.tensor([label])}, {**meta, "index": i}

    def randomize(self, x: np.ndarray) -> np.ndarray:
        cfg, k = self.augment or {}, self.skeleton.num_keypoints
        if random.random() < 0.5:  # who comes first means nothing
            x = np.concatenate([x[..., k:], x[..., :k]], 2)
        if random.random() < float(cfg.get("hflip", 0.5)):
            flip = np.asarray(self.skeleton.flip_index())
            x = x[..., np.concatenate([flip, flip + k])]
            x[0] *= -1
        x = x.copy()
        x[:2] *= random.uniform(*cfg.get("scale", (0.9, 1.1)))
        x[:2] += np.random.normal(0, float(cfg.get("noise", 0.01)), x[:2].shape).astype(np.float32) * x[2:]
        return x


def draw_pair(x: np.ndarray, edges: list[list[int]], side: int = 220, n: int = 4) -> np.ndarray:
    """Both skeletons at ``n`` moments of a window."""
    k = x.shape[2] // 2
    ok = x[2] > 0
    pts = x[:2].transpose(1, 2, 0)
    lo, hi = pts[ok].min(0), pts[ok].max(0)
    f = (side - 24) / max(float((hi - lo).max()), 1e-3)
    seen = np.flatnonzero(ok.any(1))
    tiles = []
    for t in seen[np.linspace(0, len(seen) - 1, n).round().astype(int)]:
        im = np.full((side, side, 3), 24, np.uint8)
        q = ((pts[t] - lo) * f + 12).round().astype(int)
        for p, color in enumerate(((90, 200, 255), (255, 170, 90))):
            for a, b in edges:
                if ok[t, a + p * k] and ok[t, b + p * k]:
                    cv2.line(im, tuple(map(int, q[a + p * k])), tuple(map(int, q[b + p * k])), color, 2, cv2.LINE_AA)
            for j in range(k):
                if ok[t, j + p * k]:
                    cv2.circle(im, tuple(map(int, q[j + p * k])), 3, color, -1, cv2.LINE_AA)
        tiles.append(im)
    return np.concatenate(tiles, 1)


class InteractionKit(Kit):
    task = "interaction"
    onnx_outputs = ("probs",)
    onnx_input = "skeletons"
    best = "top1"
    sample_score = ("top1", "higher")
    metric_info = {"top1": Metric(), "top5": Metric(), "mean_class": Metric()}
    inputs = "poses"

    def __init__(self, recipe: dict[str, Any]) -> None:
        super().__init__(recipe)
        self.sequence = SequenceConfig.from_recipe(recipe)
        self.skeleton: Skeleton | None = None

    @classmethod
    def check(cls, recipe, kind):  # noqa: ANN001
        if kind == "predict":
            return ["an interaction model runs on the pose tracks of a video, not on images: use a pipeline (template "
                    "recognize-actions) on a finished pose-tracking job"], []
        try:
            SequenceConfig.from_recipe(recipe)
        except ValueError as e:
            return [str(e)], []
        return [], []

    def dataset(self, cfg: dict[str, Any], train: bool) -> InteractionDataset:
        ds = InteractionDataset(cfg["ann_file"], self.sequence, (self.recipe.get("augment") or {}) if train else None)
        if not len(ds):
            raise ValueError(f"{cfg['ann_file']} has no usable pair: label both people of an interaction with the same "
                             f"class ({ds.alone} segments have no partner, {ds.too_little} pairs have too few points)")
        return ds

    def adopt(self, train: InteractionDataset, val: InteractionDataset | None) -> None:
        super().adopt(train, val)
        self.set_skeleton(train.skeleton)
        if val is not None:
            errors, _ = compare_skeletons(train.skeleton, val.skeleton, "the training set", "the validation set")
            if errors:
                raise ValueError("; ".join(errors))

    def set_skeleton(self, skeleton: Skeleton) -> None:
        if self.skeleton is not None:
            errors, _ = compare_skeletons(self.skeleton, skeleton, "the model", "the dataset")
            if errors:
                raise ValueError("; ".join(errors))
        self.skeleton = skeleton
        self.recipe["skeleton"] = skeleton.to_dict()
        self.override("STGCN", {"keypoints": skeleton.num_keypoints, "edges": skeleton.edges, "persons": 2})

    def state(self) -> dict[str, Any]:
        out = {**super().state(), "sequence": self.sequence.to_dict()}
        return {**out, "skeleton": self.skeleton.to_dict()} if self.skeleton else out

    def load_state(self, ckpt: dict[str, Any]) -> None:
        super().load_state(ckpt)
        if ckpt.get("sequence"):
            self.sequence = SequenceConfig.from_dict(ckpt["sequence"])
            self.recipe["sequence"] = self.sequence.to_dict()
        if ckpt.get("skeleton"):
            self.set_skeleton(Skeleton.from_dict(ckpt["skeleton"]))

    def example(self) -> torch.Tensor:
        k = self.skeleton.num_keypoints if self.skeleton else self.node_args("STGCN").get("keypoints", 17)
        return torch.rand(1, 3, self.sequence.window, 2 * k)

    def evaluate(self, model, loader, device, amp, out):  # noqa: ANN001
        data = loader.dataset.dataset if hasattr(loader.dataset, "indices") else loader.dataset
        probs, labels, worst, names = [], [], BestSoFar(), self.names()
        for x, targets, metas in loader:
            for z, t, meta in zip(self.run(model, x, device, amp), targets, metas):
                p, y = z.softmax(0).numpy(), int(t["labels"][0])
                probs.append(p)
                labels.append(y)
                c = int(p.argmax())
                worst.add(Sample(f"{meta['sequence']} {meta['tracks'][0]}+{meta['tracks'][1]} "
                                 f"{meta['start_frame']}-{meta['end_frame']}", float(p[y]),
                                 (c != y) + float(p[c] - p[y]),
                                 lambda i=meta["index"]: draw_pair(data.rows[i][0].x, data.skeleton.edges),
                                 f"{names[y]} -> {names[c]} {p[c]:.2f}", float(c == y),
                                 panels=lambda i=meta["index"], t=names[y], q=f"{names[c]} {p[c]:.2f}": (
                                     draw_pair(data.rows[i][0].x, data.skeleton.edges), t, q)))
        metrics, tables = class_report(np.stack(probs), np.asarray(labels), names)
        return self.report(metrics, worst, len(labels), out, tables, pairs=data.pairs,
                           segments_without_partner=data.alone, pairs_with_too_little_data=data.too_little)

    def deploy(self, y: torch.Tensor) -> torch.Tensor:
        return y.softmax(1)

    def onnx_meta(self, size: tuple[int, int]) -> dict[str, Any]:
        return {"input": {"persons": 2}, "sequence": self.sequence.to_dict(),
                **({"skeleton": self.skeleton.to_dict()} if self.skeleton else {})}

    def predict(self, model, image, device) -> Prediction:  # noqa: ANN001
        raise ValueError("an interaction model runs on pose tracks: use the recognize-actions pipeline")

"""Model pre-labelling and error analysis over a dataset (docs/PLAN.md §8.3.4, §8.3.5).

Predictions are stored as *pending* annotations: the editor shows them for review
and only accepted ones count as labels. In ``analyze`` mode the model runs on
finished items instead and the result marks false positives (stored as pending
boxes flagged ``fp``) and missed boxes (accepted boxes flagged ``fn``).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import update

from cvlib.annotate.db import Item
from cvlib.annotate.store import DONE, AnnotationStore, box_iou, shape_box

MODES = ("unlabeled", "all", "analyze")


def class_mapping(model_names: list[str] | None, labels: list[dict[str, Any]],
                  num_classes: int | None) -> dict[int, int]:
    """Model class index -> project label id: by name (case-insensitive), else by position when the counts match."""
    by_name = {lb["name"].lower(): lb["id"] for lb in labels}
    if model_names:
        out = {i: by_name[n.lower()] for i, n in enumerate(model_names) if n.lower() in by_name}
        if out:
            return out
    n = len(model_names) if model_names else num_classes
    if n == len(labels):
        return {i: lb["id"] for i, lb in enumerate(labels)}
    return {}


def match(preds: list[dict[str, Any]], gts: list[dict[str, Any]], iou_thr: float) -> tuple[set[int], set[int]]:
    """Greedy same-label matching by score. Returns (indices of unmatched predictions, of unmatched ground truth)."""
    order = sorted(range(len(preds)), key=lambda i: -preds[i]["confidence"])
    free = set(range(len(gts)))
    fp: set[int] = set()
    for i in order:
        p = preds[i]
        best, best_iou = None, iou_thr
        for j in free:
            if gts[j]["label_id"] == p["label_id"]:
                iou = box_iou(p["geometry"], gts[j]["geometry"])
                if iou >= best_iou:
                    best, best_iou = j, iou
        if best is None:
            fp.add(i)
        else:
            free.discard(best)
    return fp, free


def prelabel(store: AnnotationStore, dataset_id: int, recipe: str | Path, weights: str | None = None,
             conf: float = 0.3, mode: str = "unlabeled", iou_thr: float = 0.5, device: str | None = None,
             overrides: list[str] | None = None, progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    import cv2

    from cvlib.server.inference import InferenceService

    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    ds = store.get_dataset(dataset_id)
    labels = ds["project"]["labels"]
    if not labels:
        raise ValueError("the project has no labels")
    svc = InferenceService(device=device, cache_size=1)
    loaded = svc.load(Path(recipe), weights, overrides)
    mapping = class_mapping(loaded.names, labels, loaded.num_classes)
    if not mapping:
        raise ValueError("no model class matches a project label; name the labels like the model's classes "
                         f"({', '.join((loaded.names or [])[:10])}...) or use a model trained on this project")

    statuses = {"unlabeled": ("unlabeled",), "all": ("unlabeled", "in_progress"), "analyze": DONE}[mode]
    todo = [it for it, _ in store.iter_annotations(dataset_id, statuses)]
    videos = sum(1 for it in todo if it["kind"] == "video")
    todo = [it for it in todo if it["kind"] != "video"]  # videos are annotated as tracks, by hand for now
    totals = {"items": 0, "predictions": 0, "dropped_classes": 0, "fp": 0, "fn": 0, "unreadable": 0,
              "videos_skipped": videos}
    t0 = time.time()
    for n, it in enumerate(todo):
        img = cv2.imread(it["path"], cv2.IMREAD_COLOR)
        if img is None:
            totals["unreadable"] += 1
        else:
            res = svc.predict(img, Path(recipe), weights, conf, overrides)
            preds = []
            for d in res["detections"]:
                if d["label"] not in mapping:
                    totals["dropped_classes"] += 1
                    continue
                x1, y1, x2, y2 = d["box"]
                if x2 > x1 and y2 > y1:
                    preds.append({"geometry": [x1, y1, x2 - x1, y2 - y1], "label_id": mapping[d["label"]],
                                  "confidence": d["score"], "source": "model", "status": "pending"})
            # keep what people made; replace earlier predictions and flags
            kept = [dict(a, flag="") for a in store.get_annotations(it["id"])
                    if not (a["status"] == "pending" and a["source"] == "model")]
            if mode == "analyze":
                gts = [a for a in kept if a["status"] == "accepted" and shape_box(a) is not None]
                fp, fn = match(preds, [dict(g, geometry=shape_box(g)) for g in gts], iou_thr)
                preds = [dict(preds[i], flag="fp") for i in sorted(fp)]
                for j in fn:
                    gts[j]["flag"] = "fn"
                store.save_annotations(it["id"], kept + preds, status=it["status"])
                with store.Session.begin() as s:
                    s.execute(update(Item).where(Item.id == it["id"]).values({"fp": len(fp), "fn": len(fn)}))
                totals["fp"] += len(fp)
                totals["fn"] += len(fn)
            else:
                store.save_annotations(it["id"], kept + preds, status=it["status"])
            totals["items"] += 1
            totals["predictions"] += len(preds)
        if progress:
            progress(n + 1, len(todo))
    totals.update(mode=mode, conf=conf, seconds=round(time.time() - t0, 1), weights=loaded.weights,
                  total=len(todo), mapped_classes=len(mapping))
    return totals


def progress_writer(path: str | Path | None) -> Callable[[int, int], None] | None:
    """Writes ``progress`` lines to a ``metrics.jsonl`` so the scheduler and the GUI can show them."""
    if path is None:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    last = [-1.0]

    def write(done: int, total: int) -> None:
        frac = done / total if total else 1.0
        if frac - last[0] >= 0.01 or done == total:
            last[0] = frac
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.time(), "step": done, "phase": "prelabel",
                                    "progress": round(frac, 4)}) + "\n")
    return write

"""Pre-labelling of rotated box, text, anomaly, panoptic and video object projects with the models of :mod:`cvlib.kits`.

Predictions are stored for review, as in :mod:`cvlib.annotate.prelabel`: what people made stays, predictions of an
earlier run that nobody reviewed are replaced, and an item that somebody finishes meanwhile is left alone.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from cvlib.annotate.anomaly import GOOD
from cvlib.annotate.shapes import mask_shape, shape_mask
from cvlib.annotate.texts import quad_shape, shape_text, text_quad

KIT_TASKS = ("rotated", "ocr", "anomaly", "panoptic", "vos")
Progress = Callable[[int, int], None] | None


def check_kit_model(project: dict[str, Any], recipe: dict[str, Any], weights: str | None) -> dict[int, int]:
    """Whether a model fits a project of one of :data:`KIT_TASKS`; returns its class numbers as label ids (empty for
    models without classes). ``ValueError`` says what does not fit."""
    from cvlib.annotate.prelabel import class_mapping
    from cvlib.engine.predictor import weights_spec
    from cvlib.kits.run import checkpoint_dict, kit_of
    from cvlib.tasks import recipe_task

    task = recipe_task(recipe)
    if task.name != project["task"]:
        raise ValueError(f"the model is for {task.label.lower()}, the project for {project['task']}")
    spec = weights_spec(weights) if weights else {}
    ckpt = checkpoint_dict(spec.get("path")) if spec.get("path") and not spec.get("converter") else {}
    if not weights and not (task.name == "vos" and (recipe.get("pretrained") or {}).get("source")):
        raise ValueError("pre-labelling needs trained weights: choose a training job or a weights file")
    if task.name == "anomaly" and not ckpt.get("bank_size"):
        raise ValueError("an anomaly model needs a checkpoint of its own training on normal images")
    kit = kit_of(recipe)
    if not kit.has_classes:
        return {}
    kit.load_state(ckpt)
    names = kit.names() or None
    mapping = class_mapping(names, project["labels"], recipe.get("num_classes"))
    if not mapping:
        raise ValueError(f"no class of the model ({', '.join((names or [])[:10]) or 'unknown'}) has the name of a "
                         f"label of the project ({', '.join(lb['name'] for lb in project['labels'])})")
    return mapping


def prelabel_kit(store: Any, dataset_id: int, recipe: str | Path, weights: str | None, conf: float, mode: str,
                 device: str | None, overrides: list[str] | None, progress: Progress, item: int | None = None,
                 frame: int | None = None, direction: str = "forward") -> dict[str, Any]:
    """Pre-label the images (or videos) of a dataset. ``item``, ``frame`` and ``direction`` are for video objects:
    carry the masks of one frame of one video on."""
    import cv2

    from cvlib.annotate.prelabel import _current, _progressed, _without_predictions
    from cvlib.core.config import load_recipe
    from cvlib.imageio import imread
    from cvlib.kits.run import KitModel

    project = store.get_dataset(dataset_id)["project"]
    task = project["task"]
    if mode == "analyze":
        raise ValueError("error analysis compares upright boxes; look at the report of the training job instead")
    if mode not in ("unlabeled", "all"):
        raise ValueError("mode must be unlabeled or all")
    rec = load_recipe(recipe, overrides, weights)
    mapping = check_kit_model(project, rec, weights)
    if not weights:
        weights = rec["pretrained"]["source"]
    model = KitModel(rec, weights, device, conf)
    t0 = time.time()
    if task == "vos":
        out = _propagate_videos(store, dataset_id, model, mode, item, frame, direction, progress)
        return {**out, "seconds": round(time.time() - t0, 1), "weights": weights, "task": task}
    statuses = {"unlabeled": ("unlabeled",), "all": ("unlabeled", "in_progress")}[mode]
    todo = [it for it, _ in store.iter_annotations(dataset_id, statuses)]
    totals = {"items": 0, "predictions": 0, "dropped_classes": 0, "unreadable": 0, "changed": 0}
    fn = {"rotated": _rotated, "ocr": _texts, "anomaly": _anomaly}.get(task)
    for it in _progressed(todo, progress):
        if _current(store, it, statuses) is None:
            totals["changed"] += 1
            continue
        image = imread(it["path"], cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (it["height"], it["width"]):
            totals["unreadable"] += 1
            continue
        if task == "panoptic":
            n = _panoptic(store, it, model, image, project, mapping, conf, statuses, totals)
        else:
            assert fn is not None
            before = store.get_annotations(it["id"])
            kept = _without_predictions([_restored(a) for a in before])
            anns = fn(model, image, kept, project, mapping, totals)
            if _current(store, it, statuses) is None or store.get_annotations(it["id"]) != before:
                totals["changed"] += 1
                continue
            store.save_annotations(it["id"], anns, status=it["status"])
            n = sum(a.get("status") == "pending" for a in anns)
        if n is not None:
            totals["items"] += 1
            totals["predictions"] += n
    return {**totals, "mode": mode, "conf": conf, "seconds": round(time.time() - t0, 1), "weights": weights,
            "total": len(todo), "task": task}


def _restored(a: dict[str, Any]) -> dict[str, Any]:
    """A drawn text box as it was before a model read it."""
    attrs = a.get("attributes") or {}
    if a["status"] != "pending" or not attrs.get("_drawn"):
        return a
    return {**a, "status": "accepted", "confidence": None,
            "attributes": {**{k: v for k, v in attrs.items() if k != "_drawn"}, "text": ""}}


def _pending(**fields: Any) -> dict[str, Any]:
    return {"attributes": {}, "source": "model", "status": "pending", **fields}


def _rotated(model: Any, image: np.ndarray, kept: list[dict[str, Any]], project: dict[str, Any],
             mapping: dict[int, int], totals: dict[str, int]) -> list[dict[str, Any]]:
    names = model.kit.names()
    index = {n: mapping.get(i) for i, n in enumerate(names)} if names else {str(i): v for i, v in mapping.items()}
    out = []
    for d in model.predict(image).data["detections"]:
        if index.get(d["name"]) is None:
            totals["dropped_classes"] += 1
        elif d["obb"][2] > 0 and d["obb"][3] > 0:
            out.append(_pending(shape_type="rotated_box", geometry=d["obb"], label_id=index[d["name"]],
                                confidence=d["score"]))
    return kept + out


def _texts(model: Any, image: np.ndarray, kept: list[dict[str, Any]], project: dict[str, Any],
           mapping: dict[int, int], totals: dict[str, int]) -> list[dict[str, Any]]:
    """Read the boxes that have no text yet; with a detector in the recipe, also find the words nobody has drawn."""
    import torch

    from cvlib.kits.ocr import cut_word

    label = project["labels"][0]["id"]
    h, w = image.shape[:2]
    covered = np.zeros((h, w), bool)
    out = []
    for a in kept:
        q = text_quad(a)
        if q is not None:
            covered |= shape_mask([a], h, w)
        if q is None or shape_text(a):
            out.append(a)
            continue
        with torch.no_grad():
            text, score = model.kit.read(model.det, cut_word(image, q), model.device)
        if not text or score < model.kit.conf:
            out.append(a)
            continue
        out.append({**a, "attributes": {**(a.get("attributes") or {}), "text": text, "_drawn": True},
                    "status": "pending", "confidence": round(score, 4)})
    if model.kit.recipe.get("detector"):
        for word in model.predict(image).data["words"]:
            quad = np.array(word["polygon"], float)
            x, y = (min(max(int(v), 0), n - 1) for v, n in zip(quad.mean(0), (w, h)))
            if not covered[y, x]:
                out.append({**_pending(**quad_shape(quad), label_id=label, confidence=word["score"]),
                            "attributes": {"text": word["text"]}})
    return out


def _anomaly(model: Any, image: np.ndarray, kept: list[dict[str, Any]], project: dict[str, Any],
             mapping: dict[int, int], totals: dict[str, int]) -> list[dict[str, Any]]:
    """Good, or a defect with the outlines of the places above the threshold. The model does not know kinds: a defect
    gets the only label, one that is called defect or anomaly, or the first one, and a person corrects it."""
    if any(a["shape_type"] == "tag" or a["label_id"] in {lb["id"] for lb in project["labels"]} for a in kept):
        return kept  # decided by a person
    p = model.predict(image)
    if p.data["threshold"] is None:
        raise ValueError("the checkpoint has no threshold: train the model with a test set that has defects")
    score = p.data["score"]
    # how clearly the score is on its side of the threshold, 0.5 to 1
    sure = 1 - 0.5 * math.exp(-abs(score - p.data["threshold"]) / max(p.data["threshold"], 1e-6) * 4)
    if not p.data["anomaly"]:
        return [*kept, _pending(shape_type="tag", geometry=[], label_id=GOOD, confidence=round(sure, 4))]
    labels = project["labels"]
    label = next((lb for lb in labels if lb["name"].lower() in ("defect", "anomaly")), labels[0])["id"]
    h, w = image.shape[:2]
    hot = _full_map(p.arrays["map"], model.kit, h, w) >= p.data["threshold"]
    import cv2

    n, parts = cv2.connectedComponents(hot.astype(np.uint8))
    out = []
    for k in range(1, n):
        part = parts == k
        poly = mask_shape(part, "polygon") if part.sum() >= max(16, h * w / 20000) else None
        if poly is not None:
            out.append(_pending(shape_type="polygon", geometry=poly, label_id=label, confidence=round(sure, 4)))
    if not out:
        out = [_pending(shape_type="tag", geometry=[], label_id=label + 1, confidence=round(sure, 4))]
    return kept + out


def _full_map(heat: np.ndarray, kit: Any, h: int, w: int) -> np.ndarray:
    """The heat map of the analysed middle part at the size of the image; 0 outside of it."""
    import cv2

    full = np.zeros((kit.resize, kit.resize), np.float32)
    y, x = (kit.resize - kit.size[0]) // 2, (kit.resize - kit.size[1]) // 2
    full[y:y + kit.size[0], x:x + kit.size[1]] = heat
    return cv2.resize(full, (w, h), interpolation=cv2.INTER_LINEAR)


def _panoptic(store: Any, it: dict[str, Any], model: Any, image: np.ndarray, project: dict[str, Any],
              mapping: dict[int, int], conf: float, statuses: tuple[str, ...], totals: dict[str, int]) -> int | None:
    from cvlib.annotate.panoptic import MAX_SEGMENTS
    from cvlib.annotate.prelabel import _current

    p = model.predict(image)
    names = model.kit.names()
    index = {n: mapping.get(i) for i, n in enumerate(names)}
    now = _current(store, it, statuses)
    if now is None:
        totals["changed"] += 1
        return None
    label, _ = store.panoptic_layers(now)
    segs = store.segments(it["id"])
    there = {int(v) for v in np.unique(label)} - {0}
    table = {k: c for k, c in segs.items() if k in there}
    free = iter([k for k in range(1, MAX_SEGMENTS + 1) if k not in table])
    pending, scores = np.zeros_like(label), {}
    for s in sorted(p.data["segments"], key=lambda s: -s["share"]):  # the largest ones, if there are too many
        if index.get(s["name"]) is None:
            totals["dropped_classes"] += 1
            continue
        where = (p.arrays["segment_ids"] == s["id"]) & (label == 0)
        if s["score"] < conf or not where.any():
            continue
        k = next(free, None)
        if k is None:
            break
        pending[where] = k
        table[k], scores[k] = index[s["name"]], s["score"]
    store.save_segments(it["id"], label, pending, table, now["status"], scores)
    return len(scores)


def _propagate_videos(store: Any, dataset_id: int, model: Any, mode: str, item: int | None, frame: int | None,
                      direction: str, progress: Progress) -> dict[str, Any]:
    """One video from a given frame, or every unfinished one of the dataset from its first confirmed frame on, in both
    directions."""
    from cvlib.annotate.videomask import propagate

    def run() -> Any:
        return model.kit.propagator(model.det, model.device)

    if item is not None:
        it = store.get_item(item)
        if it["dataset_id"] != dataset_id:
            raise ValueError(f"item {item} is not in dataset {dataset_id}")
        if frame is None:
            raise ValueError("give the frame to start from")
        return {"items": 1, "total": 1, **propagate(store, item, frame, run, direction, progress)}
    starts = []
    skipped = 0
    for it, _ in store.iter_annotations(dataset_id, ("unlabeled", "in_progress")):
        frames = store.mask_frames(it["id"])["frames"]
        first = next((f["frame"] for f in frames if f["state"] == "confirmed" and f["objects"]), None)
        if first is None:
            skipped += 1
        else:
            starts.append((it["id"], first))
    if not starts:
        raise ValueError("no video has a frame with objects yet: label one frame of a video first")
    out = {"items": 0, "total": len(starts), "without_objects": skipped, "frames": 0, "kept": 0}
    for n, (iid, first) in enumerate(starts):
        part = (lambda d, t, n=n: progress(int(1000 * (n + d / max(t, 1))), 1000 * len(starts))) if progress else None
        res = propagate(store, iid, first, run, "both", part)
        out["items"] += 1
        out["frames"] += res["frames"]
        out["kept"] += res["kept"]
    return out

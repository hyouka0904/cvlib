"""Model pre-labelling and error analysis over a dataset (docs/en/PLAN.md §8.3.4, §8.3.5).

Predictions are stored as *pending* annotations: the editor shows them for review
and only accepted ones count as labels. Instance segmentation models pre-label still
images with polygons (mask outlines); videos always get boxes. In ``analyze`` mode the model runs on
finished items instead and the result marks false positives (stored as pending
boxes flagged ``fp``) and missed boxes (accepted boxes flagged ``fn``).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import update

from cvlib.annotate.db import Item
from cvlib.annotate.prelabel_kits import prelabel_kit
from cvlib.annotate.store import DONE, AnnotationStore, box_iou, shape_box
from cvlib.annotate.video import LOW_CONF, READER, is_outside, link_tracks, shapes_at, tracks
from cvlib.projects import CLASS_TASKS, KIT_TASKS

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


def _current(store: AnnotationStore, item: dict[str, Any], statuses: tuple[str, ...]) -> dict[str, Any] | None:
    """The item as it is now, or None when it was deleted or its status left ``statuses`` since the run listed it
    (somebody finished it in the editor): a long run must not overwrite what people do meanwhile."""
    try:
        now = store.get_item(item["id"])
    except KeyError:
        return None
    return now if now["status"] in statuses else None


def _unchanged(store: AnnotationStore, item: dict[str, Any], statuses: tuple[str, ...],
               before: list[dict[str, Any]]) -> bool:
    """Whether the item may be saved: still in ``statuses`` and nobody edited it while the model ran."""
    return _current(store, item, statuses) is not None and store.get_annotations(item["id"]) == before


def _progressed(todo: list[dict[str, Any]], progress: Callable[[int, int], None] | None) -> Iterator[dict[str, Any]]:
    """The items of ``todo``; ``progress(done, total)`` is called after each one was handled."""
    for n, it in enumerate(todo):
        yield it
        if progress:
            progress(n + 1, len(todo))


def _without_predictions(anns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What a new run keeps: everything but the model predictions still waiting for review."""
    return [a for a in anns if not (a["status"] == "pending" and a["source"] == "model")]


def prelabel(store: AnnotationStore, dataset_id: int, recipe: str | Path, weights: str | None = None,
             conf: float = 0.3, mode: str = "unlabeled", iou_thr: float = 0.5, device: str | None = None,
             overrides: list[str] | None = None, progress: Callable[[int, int], None] | None = None,
             video_step: int = 5, item: int | None = None, frame: int | None = None,
             direction: str = "forward", stretch: float = 0.0) -> dict[str, Any]:
    """Run a model over a dataset's items. Videos are sampled every ``video_step`` frames: pre-labelling
    links the detections into pending tracks; ``analyze`` compares them with the tracks on those frames
    and on every keyframe. ``item``, ``frame`` and ``direction`` belong to video object projects, see
    :func:`cvlib.annotate.prelabel_kits.prelabel_kit`; ``stretch`` to video classification, see
    :func:`prelabel_classify`."""
    import cv2

    from cvlib.engine.inference import InferenceService
    from cvlib.imageio import imread

    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    ds = store.get_dataset(dataset_id)
    if stretch and ds["project"]["task"] != "video":
        raise ValueError("stretch belongs to video classification projects")
    if ds["project"]["task"] in KIT_TASKS:
        return prelabel_kit(store, dataset_id, recipe, weights, conf, mode, device, overrides, progress, item, frame,
                            direction)
    if ds["project"].get("task") in CLASS_TASKS:
        return prelabel_classify(store, dataset_id, recipe, weights, conf, mode, device, overrides, progress,
                                 stretch=stretch)
    if ds["project"].get("task") == "semantic_seg":
        return prelabel_segment(store, dataset_id, recipe, weights, conf, mode, device, overrides, progress)
    if ds["project"].get("task") == "keypoint":
        return prelabel_keypoints(store, dataset_id, recipe, weights, conf, mode, device, overrides, progress)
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
    totals = {"items": 0, "predictions": 0, "dropped_classes": 0, "fp": 0, "fn": 0, "unreadable": 0,
              "videos": 0, "tracks": 0, "empty_masks": 0, "changed": 0}

    def detect(img: Any, polygons: bool = False, conf: float = conf) -> list[dict[str, Any]]:
        """Pending predictions. With ``polygons`` (still images), an instance segmentation model's
        predictions become polygons: the outline of the largest part of each mask (see
        cvlib.ops.masks.mask_to_polygon); a prediction whose mask is empty is dropped and counted."""
        res = svc.predict(img, Path(recipe), weights, conf, overrides)
        preds = []
        for d in res["detections"]:
            if d["label"] not in mapping:
                totals["dropped_classes"] += 1
                continue
            if polygons and "polygon" in d:
                if d["polygon"] is None:
                    totals["empty_masks"] += 1
                else:
                    preds.append({"shape_type": "polygon", "geometry": d["polygon"],
                                  "label_id": mapping[d["label"]], "attributes": {},
                                  "confidence": d["score"], "source": "model", "status": "pending"})
                continue
            x1, y1, x2, y2 = d["box"]
            if x2 > x1 and y2 > y1:
                preds.append({"shape_type": "bbox", "geometry": [x1, y1, x2 - x1, y2 - y1],
                              "label_id": mapping[d["label"]], "attributes": {},
                              "confidence": d["score"], "source": "model", "status": "pending"})
        return preds

    t0 = time.time()
    for it in _progressed(todo, progress):
        if _current(store, it, statuses) is None:
            totals["changed"] += 1
            continue
        if it["kind"] == "video" and mode == "analyze":
            res = _analyze_video(store, it, detect, max(1, int(video_step)), iou_thr)
            if isinstance(res, str):
                totals[res] += 1
            else:
                totals["videos"] += 1
                totals["fp"] += res[0]
                totals["fn"] += res[1]
            continue
        if it["kind"] == "video":
            per_frame = []
            for f in range(0, max(it["frames"], 1), max(1, int(video_step))):
                img = READER.read(it["path"], f)
                if img is None:
                    break
                per_frame.append((f, detect(img, conf=min(conf, LOW_CONF))))
            if not per_frame:
                totals["unreadable"] += 1
            elif _current(store, it, statuses) is None:
                totals["changed"] += 1
            else:
                kept = _without_predictions(store.get_annotations(it["id"]))
                first = max((a["track_id"] for a in kept if a.get("track_id") is not None), default=0) + 1
                preds = link_tracks(per_frame, first, conf, it.get("fps") or 30.0)
                store.save_annotations(it["id"], kept + preds, status=it["status"])
                totals["videos"] += 1
                totals["tracks"] += len({p["track_id"] for p in preds})
                totals["predictions"] += sum(1 for p in preds if not p["attributes"])
            continue
        img = imread(it["path"], cv2.IMREAD_COLOR)
        preds = detect(img, polygons=True) if img is not None else []
        if img is None:
            totals["unreadable"] += 1
        elif _current(store, it, statuses) is None:  # finished or deleted while the model ran
            totals["changed"] += 1
        else:
            # keep what people made; replace earlier predictions and flags
            kept = [dict(a, flag="") for a in _without_predictions(store.get_annotations(it["id"]))]
            if mode == "analyze":
                gts = [a for a in kept if a["status"] == "accepted" and shape_box(a) is not None]
                fp, fn = match([dict(p, geometry=shape_box(p)) for p in preds],
                               [dict(g, geometry=shape_box(g)) for g in gts], iou_thr)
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
    totals.update(mode=mode, conf=conf, seconds=round(time.time() - t0, 1), weights=loaded.weights,
                  total=len(todo), mapped_classes=len(mapping))
    return totals


def classifier_mapping(model_classes: list[dict[str, Any]] | None, model_names: list[str],
                       project_classes: list[dict[str, Any]], what: str = "classifier") -> dict[int, int]:
    """Model output index -> project class (tag) id.

    A model trained on a snapshot of this project has the same class map (ids and names) and maps one to
    one. Another model maps by class name (case-insensitive). Any model class without a project class is
    an error that names it: predictions of an unknown class cannot become a label."""
    by_id = {c["id"]: c for c in project_classes}
    if model_classes and all(by_id.get(c["id"], {}).get("name") == c["name"] for c in model_classes):
        return {i: c["id"] for i, c in enumerate(model_classes)}
    by_name = {c["name"].lower(): c["id"] for c in project_classes}
    names = [c["name"] for c in model_classes] if model_classes else model_names
    missing = [n for n in names if n.lower() not in by_name]
    if missing:
        raise ValueError(f"the {what}'s classes {missing} are not classes of this project "
                         f"({', '.join(c['name'] for c in project_classes)}); add them to the project or use a "
                         f"{what} trained on it")
    return {i: by_name[n.lower()] for i, n in enumerate(names)}


def prelabel_classify(store: AnnotationStore, dataset_id: int, recipe: str | Path, weights: str | None,
                      conf: float = 0.0, mode: str = "unlabeled", device: str | None = None,
                      overrides: list[str] | None = None, progress: Callable[[int, int], None] | None = None,
                      batch: int = 16, stretch: float = 0.0) -> dict[str, Any]:
    """Pre-label a classification dataset with a classifier: each image gets its predicted class as a
    *pending* image tag (``source: model``) with the confidence and the top-3 classes (``_top``). The videos of a
    video classification dataset get theirs from a video classifier.

    Images that already have an accepted class (manual or reviewed) are never touched; earlier model
    predictions are replaced. ``mode``: ``unlabeled`` (status unlabeled) or ``all`` (unlabeled and in
    progress). A prediction under ``conf`` is not stored (counted as ``low_confidence``). Videos among
    images are skipped.

    ``stretch`` (seconds, videos only): judge a video in pieces of that length instead of as a whole; neighbouring
    pieces of one class become one pending segment."""
    import cv2

    from cvlib.imageio import imread

    if mode == "analyze":
        raise ValueError("error analysis compares boxes; for a classification dataset train and look at the "
                         "experiment's confusion matrix and misclassified images instead")
    if not weights:
        raise ValueError("pre-labelling needs trained classifier weights")
    project = store.get_dataset(dataset_id)["project"]
    classes = project["tags"]
    if len(classes) < 2:
        raise ValueError("the project needs at least two classes")
    pred: Any
    if videos := project["task"] == "video":
        pred, batch = _VideoClassifier(recipe, weights, overrides, device, stretch, conf), 1
    else:
        from cvlib.engine.predictor import ClassifierPredictor

        pred = ClassifierPredictor(recipe, weights, overrides, device)
    mapping = classifier_mapping(pred.classes, pred.names, classes)
    known = {c["id"] for c in classes}  # an accepted tag of a removed class does not label the image any more
    statuses = {"unlabeled": ("unlabeled",), "all": ("unlabeled", "in_progress")}[mode]
    todo = [it for it, _ in store.iter_annotations(dataset_id, statuses)]
    totals = {"items": 0, "predictions": 0, "kept_labeled": 0, "low_confidence": 0, "unreadable": 0, "videos": 0,
              "changed": 0}
    t0 = time.time()
    queue: list[tuple[dict[str, Any], Any]] = []

    def labeled(anns: list[dict[str, Any]]) -> bool:  # a person decided this image's class: leave it
        return any(a["shape_type"] == "tag" and a["status"] == "accepted" and a["label_id"] in known for a in anns)

    def flush() -> None:
        if not queue:
            return
        try:
            scores = pred.classify([img for _, img in queue])
        except (ValueError, OSError):
            if not videos:
                raise
            totals["unreadable"] += 1
            queue.clear()
            return
        for (it, _), sc in zip(queue, scores):
            anns = store.get_annotations(it["id"]) if _current(store, it, statuses) else None
            if anns is None or labeled(anns):  # decided in the editor while the batch filled up
                totals["changed"] += 1
                continue
            totals["items"] += 1
            pieces = sc if stretch else [([], sc)] if sc.score >= conf else []
            new = [{"shape_type": "tag", "geometry": span, "label_id": mapping[one.label],
                    "attributes": {"_top": [[mapping[i], round(v, 5)] for i, v in one.topk(3)]},
                    "confidence": round(one.score, 5), "source": "model", "status": "pending"} for span, one in pieces]
            totals["predictions"] += len(new)
            totals["low_confidence"] += not new
            kept = _without_predictions(anns)
            if stretch:  # what is left are classes the project no longer has, of which a video with segments has none
                kept = [a for a in kept if a["shape_type"] != "tag"]
            store.save_annotations(it["id"], kept + new, status=it["status"])
        queue.clear()

    for it in _progressed(todo, progress):
        if it["kind"] == "video" and not videos:
            totals["videos"] += 1
        elif _current(store, it, statuses) is None:
            totals["changed"] += 1
        elif labeled(store.get_annotations(it["id"])):
            totals["kept_labeled"] += 1
        else:
            img = it["path"] if videos else imread(it["path"], cv2.IMREAD_COLOR)
            if img is None:
                totals["unreadable"] += 1
            else:
                queue.append((it, img))
                if len(queue) >= batch:
                    flush()
    flush()
    totals.update(mode=mode, conf=conf, seconds=round(time.time() - t0, 1), weights=weights, total=len(todo),
                  mapped_classes=len(mapping), task=project["task"])
    return totals


class _VideoClassifier:
    """A video classifier with the methods of ``ClassifierPredictor`` that pre-labelling uses."""

    def __init__(self, recipe: str | Path, weights: str, overrides: list[str] | None, device: str | None,
                 stretch: float = 0.0, conf: float = 0.0) -> None:
        from cvlib.core.config import load_recipe
        from cvlib.kits.run import KitModel
        from cvlib.tasks import recipe_task

        rec = load_recipe(recipe, overrides, weights)
        if (task := recipe_task(rec)).name != "video":
            raise ValueError(f"{recipe} is a {task.label.lower()} recipe, not a video classifier")
        self.model = KitModel(rec, weights, device)
        self.classes, self.names = self.model.kit.classes, self.model.kit.names()
        self.stretch, self.conf = stretch, conf

    def classify(self, paths: list[str]) -> list[Any]:
        """``ClassScores`` of each video, or with ``stretch`` its ``([first, last], ClassScores)``."""
        import torch

        from cvlib.detectors.classifier import ClassScores

        m = self.model
        with torch.inference_mode():
            if self.stretch:
                return [[([a, b], ClassScores(torch.from_numpy(p))) for a, b, p in
                         m.kit.stretches(m.det, path, m.device, self.stretch, self.conf)] for path in paths]
            return [ClassScores(torch.from_numpy(m.kit.classify(m.det, p, m.device))) for p in paths]


def prelabel_segment(store: AnnotationStore, dataset_id: int, recipe: str | Path, weights: str | None,
                     conf: float = 0.5, mode: str = "unlabeled", device: str | None = None,
                     overrides: list[str] | None = None,
                     progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    """Pre-label a semantic segmentation dataset: each image gets the model's per-pixel classes as a
    *pending* mask on its original size.

    Confirmed pixels (manual edits and accepted predictions) are never changed: predictions go only to
    unlabelled pixels, and a rerun replaces the earlier pending mask. Pixels whose confidence (probability
    of the predicted class) is under ``conf`` stay unlabelled. ``mode``: ``unlabeled`` (status unlabeled) or
    ``all`` (unlabeled and in progress); finished images are left alone. Videos are skipped."""
    import cv2

    from cvlib.data.segmentation import IGNORE_VALUE
    from cvlib.engine.predictor import SegmentationPredictor
    from cvlib.imageio import imread

    if mode == "analyze":
        raise ValueError("error analysis compares boxes; for a semantic segmentation dataset train and look at the "
                         "experiment's per-class IoU and error pixels instead")
    if mode not in ("unlabeled", "all"):
        raise ValueError("mode must be unlabeled or all")
    if not weights:
        raise ValueError("pre-labelling needs trained segmenter weights")
    if not 0.0 <= conf <= 1.0:
        raise ValueError("conf must be in [0, 1]")
    project = store.get_dataset(dataset_id)["project"]
    classes = project["labels"]
    if len(classes) < 2:
        raise ValueError("the project needs at least two classes")
    pred = SegmentationPredictor(recipe, weights, overrides, device)
    mapping = classifier_mapping(pred.classes, pred.names, classes, what="segmenter")
    lut = np.zeros(256, np.uint8)
    for i, cid in mapping.items():
        lut[i] = cid
    statuses = {"unlabeled": ("unlabeled",), "all": ("unlabeled", "in_progress")}[mode]
    todo = [it for it, _ in store.iter_annotations(dataset_id, statuses)]
    totals = {"items": 0, "predicted_pixels": 0, "kept_pixels": 0, "low_confidence_pixels": 0, "unreadable": 0,
              "size_changed": 0, "videos": 0, "changed": 0}
    t0 = time.time()
    for it in _progressed(todo, progress):
        if it["kind"] == "video":
            totals["videos"] += 1
        elif _current(store, it, statuses) is None:
            totals["changed"] += 1
        else:
            img = imread(it["path"], cv2.IMREAD_COLOR)
            if img is None or not it["width"]:
                totals["unreadable"] += 1
            elif img.shape[:2] != (it["height"], it["width"]):
                totals["size_changed"] += 1  # the file was replaced since it was added: its masks would not fit
            else:
                idx, confidence = pred.segment(img)
                now = _current(store, it, statuses)
                if now is None:  # finished or deleted while the model ran
                    totals["changed"] += 1
                    continue
                ids = lut[idx]
                low = confidence < conf
                label = store.read_item_mask(it["id"])
                free = np.ones(ids.shape, bool) if label is None else label == IGNORE_VALUE
                pending = np.where(free & ~low, ids, IGNORE_VALUE).astype(np.uint8)
                totals["items"] += 1
                totals["predicted_pixels"] += int(np.count_nonzero(pending))
                totals["kept_pixels"] += int((~free).sum())
                totals["low_confidence_pixels"] += int((free & low).sum())
                store.save_item_mask(it["id"], pending, layer="pending", status=now["status"],
                                     doubt=float(1 - confidence[free].mean()) if free.any() else None)
    totals.update(mode=mode, conf=conf, seconds=round(time.time() - t0, 1), weights=weights, total=len(todo),
                  mapped_classes=len(mapping), task="semantic_seg")
    return totals


def prelabel_keypoints(store: AnnotationStore, dataset_id: int, recipe: str | Path, weights: str | None,
                       conf: float = 0.2, mode: str = "unlabeled", device: str | None = None,
                       overrides: list[str] | None = None,
                       progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    """Pre-label the keypoints of the instance boxes already drawn: each instance is cropped at its box and the
    model's points become *pending* points (visibility 2, confidence in ``kp_conf``).

    Only points that are unlabelled and not rejected, or still pending, are written: confirmed points (drawn,
    imported, accepted) and points the user corrected or rejected survive every rerun. Points under ``conf``
    are left unlabelled. ``mode``: ``unlabeled`` (images without a confirmed point: drawing the boxes put them in
    progress) or ``all`` (also images with some); finished images are left alone. A video is pre-labelled on every
    frame that has an instance.
    The model's skeleton must match the project's (keypoint names, order and flip pairs)."""
    import cv2

    from cvlib.annotate.keypoints import confirmed_keypoints, normalise_instance, project_skeleton
    from cvlib.annotate.posevideo import fill_points
    from cvlib.engine.predictor import KeypointPredictor
    from cvlib.imageio import imread

    if mode == "analyze":
        raise ValueError("error analysis compares boxes; for a keypoint dataset train and look at the experiment's "
                         "per-keypoint PCK and errors instead")
    if mode not in ("unlabeled", "all"):
        raise ValueError("mode must be unlabeled or all")
    if not weights:
        raise ValueError("pre-labelling needs trained keypoint model weights")
    if not 0.0 <= conf <= 1.0:
        raise ValueError("conf must be in [0, 1]")
    project = store.get_dataset(dataset_id)["project"]
    sk = project_skeleton(project)
    k = sk.num_keypoints
    pred = KeypointPredictor(recipe, weights, overrides, device, expected_skeleton=sk)
    statuses = ("unlabeled", "in_progress")

    def begun(anns: list[dict[str, Any]]) -> bool:
        return any(any(confirmed_keypoints(normalise_instance(a.get("attributes") or {}, k), k)[2::3])
                   for a in anns if a["shape_type"] == "keypoints")

    todo = [it for it, anns in store.iter_annotations(dataset_id, statuses) if mode == "all" or not begun(anns)]
    totals = {"items": 0, "instances": 0, "predicted_points": 0, "kept_points": 0, "rejected_points": 0,
              "low_confidence_points": 0, "no_instances": 0, "unreadable": 0, "videos": 0,
              "frames": 0, "changed": 0}
    t0 = time.time()
    for it in _progressed(todo, progress):
        video = it["kind"] == "video"
        if _current(store, it, statuses) is None:
            totals["changed"] += 1
            continue
        everything = store.get_annotations(it["id"])
        frames = sorted({int(a["frame"]) for a in everything}) if video else [0]
        found = False
        for f in frames:
            anns = [a for a in everything if not video or int(a["frame"]) == f]
            inst = [a for a in anns if a["shape_type"] == "keypoints" and not is_outside(a)]
            if not inst:
                continue
            found = True
            img = READER.read(it["path"], f) if video else imread(it["path"], cv2.IMREAD_COLOR)
            if img is None:
                totals["unreadable"] += 1
                continue
            out = pred.predict(img, [a["geometry"] for a in inst])
            if _current(store, it, statuses) is None or \
                    store.get_annotations(it["id"], f if video else None) != anns:
                totals["changed"] += 1  # edited while the model ran: a later run fills it in
                continue
            for a, kp in zip(inst, out):
                attrs = normalise_instance(a.get("attributes") or {}, k)
                for key, n in fill_points(attrs, kp, conf).items():
                    totals[key] += n
                a["attributes"] = attrs
                totals["instances"] += 1
            store.save_annotations(it["id"], anns, status=it["status"], frame=f if video else None)
            totals["frames"] += video
        totals["videos"] += video and found
        totals["items"] += found
        totals["no_instances"] += not found
    totals.update(mode=mode, conf=conf, seconds=round(time.time() - t0, 1), weights=weights, total=len(todo),
                  task="keypoint", warnings=pred.warnings)
    return totals


def _analyze_video(store: AnnotationStore, it: dict[str, Any], detect: Callable[[Any], list[dict[str, Any]]],
                   step: int, iou_thr: float) -> tuple[int, int] | str:
    """Error analysis of one finished video. Predictions no box explains become pending ``fp`` boxes on
    their frame; a missed box is flagged ``fn`` on its keyframe, and a missed interpolated box gets a
    keyframe of its own at the same place (linear interpolation through it is unchanged) to carry the flag.
    Returns ``(fp, fn)``, or the total to count the video in when nothing was saved: ``"unreadable"`` (no frame
    could be read) or ``"changed"`` (somebody edited it meanwhile)."""
    before = store.get_annotations(it["id"])
    kept = [dict(a, flag="") for a in _without_predictions(before)]
    kept = _drop_redundant_pins(kept)
    accepted = [a for a in kept if a["status"] == "accepted" and a["shape_type"] != "tag"]
    by_track = tracks(accepted)
    keyframes = {int(a.get("frame", 0)) for a in accepted if not is_outside(a)}
    frames = sorted(f for f in set(range(0, it["frames"], step)) | keyframes if f < max(it["frames"], 1))
    stored = {id(a) for a in accepted}
    fps: list[dict[str, Any]] = []
    added: list[dict[str, Any]] = []
    n_fn, read = 0, 0
    for f in frames:
        img = READER.read(it["path"], f)
        if img is None:
            continue
        read += 1
        preds = detect(img)
        gts = [a for a in shapes_at(accepted, f, by_track) if shape_box(a) is not None]
        fp, fn = match(preds, [dict(g, geometry=shape_box(g)) for g in gts], iou_thr)
        fps += [dict(preds[i], frame=f, flag="fp") for i in sorted(fp)]
        for j in fn:
            g = gts[j]
            if id(g) in stored:
                g["flag"] = "fn"
            else:  # an interpolated box: pin it with a keyframe that carries the flag
                added.append({k: v for k, v in g.items() if k != "id"} | {"source": "analysis", "flag": "fn"})
        n_fn += len(fn)
    if not read:
        return "unreadable"
    if not _unchanged(store, it, DONE, before):
        return "changed"
    store.save_annotations(it["id"], kept + added + fps, status=it["status"])
    with store.Session.begin() as s:
        s.execute(update(Item).where(Item.id == it["id"]).values({"fp": len(fps), "fn": n_fn}))
    return len(fps), n_fn


def _drop_redundant_pins(anns: list[dict[str, Any]], tol: float = 0.5) -> list[dict[str, Any]]:
    """Remove keyframes an earlier analysis pinned (``source: analysis``) that still lie on the track as
    interpolated without them, i.e. nobody moved them: the new analysis pins again what is still missed,
    so the old pins do not pile up and do not hold a track in place once its neighbours change."""
    out = list(anns)
    for a in [a for a in anns if a.get("source") == "analysis" and a.get("track_id") is not None]:
        rest = [b for b in out if b is not a]
        accepted = [b for b in rest if b.get("status", "accepted") == "accepted"]
        same = [b for b in shapes_at(accepted, int(a.get("frame", 0))) if b.get("track_id") == a["track_id"]]
        if (same and len(same[0]["geometry"]) == len(a["geometry"])
                and all(abs(x - y) <= tol for x, y in zip(same[0]["geometry"], a["geometry"], strict=True))):
            out = rest
    return out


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

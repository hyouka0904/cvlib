"""The score of a recipe's model on its validation set, for every task: ``cvlib eval`` prints it, :mod:`cvlib.analysis`
works with it. :func:`evaluate` prints nothing and raises :class:`EvaluationError` for what cannot be evaluated.

.. code-block:: python

    done = evaluate(Options("recipe.yaml", "best.pt", limit=100, save=Path("out/result.json")))
    done.metrics            # {"mAP": 0.41, ...}
    done.save()             # result.json, the report and the scores of the samples in out/
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn


class EvaluationError(ValueError):
    """Why this cannot be evaluated, in words for the user."""


@dataclass
class Options:
    recipe: str
    weights: str
    overrides: list[str] | None = None
    device: str | None = None
    batch: int = 8
    workers: int = 2
    amp: str = "auto"
    limit: int | None = None  # images or samples, spread over the set
    name: str | None = None  # of the model in the record
    save: Path | None = None  # the record; pictures made during the evaluation go into its folder
    predictions: Path | None = None  # every prediction; semantic segmentation: a folder of masks
    errors: bool = False  # boxes: AP50 broken down into error types
    det_boxes: str | None = None  # keypoints, as the four below
    iou: float = 0.5
    protocol: str = "matched"
    det_recipe: str | None = None
    det_weights: str | None = None

    @property
    def folder(self) -> Path | None:
        return self.save.parent if self.save else None


Say = Callable[[str], None]


@dataclass
class Evaluated:
    options: Options
    recipe: dict[str, Any]
    task: str
    metrics: dict[str, float]
    source: str  # the file or folder of the evaluation set
    samples: int
    size: Callable[[], dict[str, Any]]  # of the model; counting the operations takes a while
    text: str | None = None  # the result as the command line shows it above the numbers
    fields: dict[str, Any] = field(default_factory=dict)  # what only this task writes into the record
    report: dict[str, Any] | None = None
    report_name: str = "report.json"
    scores: dict[str, Any] | None = None  # cvlib.engine.scores
    predictions: dict[str, Any] | None = None  # the file 'cvlib external' reads

    def record(self) -> dict[str, Any]:
        """What ``cvlib report`` and the comparison page read."""
        from cvlib.engine.provenance import provenance

        o = self.options
        boxes = self.task in ("detect", "instance_seg")  # their records name no task
        return {"kind": "eval", **({} if boxes else {"task": self.task}), "name": o.name or Path(o.recipe).stem,
                "recipe": str(o.recipe), "weights": o.weights, "dataset": Path(self.source).stem,
                "images": self.samples, "metrics": self.metrics, "size": self.size(),
                "provenance": provenance(self.recipe, o.recipe), **self.fields}

    def save_report(self) -> None:
        """The report of the task beside ``options.save``, and the predictions."""
        from cvlib.engine.report import write_json_atomic

        o = self.options
        if o.predictions and self.predictions is not None:
            o.predictions.parent.mkdir(parents=True, exist_ok=True)
            o.predictions.write_text(json.dumps(self.predictions), encoding="utf-8")
        if o.save and self.report is not None:
            o.save.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(o.save.with_name(self.report_name), self.report)

    def save(self) -> None:
        """Everything the options name: the record comes last, whoever finds it finds the rest."""
        from cvlib.engine.report import save_record

        self.save_report()
        if self.options.save:
            save_record(self.options.save, self.record(), self.scores)


def evaluate(options: Options, say: Say | None = None, warn: Say | None = None) -> Evaluated:
    """``say`` hears which weights were loaded, ``warn`` what the user should know, both before the long part."""
    from cvlib.core.config import load_recipe
    from cvlib.tasks import check_recipe, recipe_task

    say, warn = say or _ignore, warn or _ignore
    if options.limit is not None and options.limit < 1:
        raise EvaluationError("--limit must be at least 1")
    recipe = load_recipe(options.recipe, options.overrides, options.weights)
    errors, warnings = check_recipe(recipe, "eval", scan_limit=None)  # before anything is loaded
    for w in warnings:
        warn(w)
    if errors:
        raise EvaluationError("; ".join(errors))
    if not recipe.get("experiment") and not (recipe.get("data") or {}).get("val"):
        raise EvaluationError("the recipe has no data.val to evaluate on")
    task = recipe_task(recipe)
    if options.predictions and (task.kit or task.name == "action"):
        raise EvaluationError(f"--predictions does not exist for {task.label.lower()} models")
    if task.kit:
        from cvlib.kits.run import evaluate as run
    else:
        run = {"classify": _classifier, "semantic_seg": _segmenter, "keypoint": _keypoints,
               "action": _actions}.get(task.name, _boxes)
    return run(options, recipe, say, warn)


def _ignore(text: str) -> None:
    pass


def _refuse(e: Exception) -> NoReturn:
    raise EvaluationError(str(e)) from None


def _load(o: Options, recipe: dict[str, Any], say: Say, noun: str | None = None) -> tuple[Any, Any]:
    """``(model, device)`` with the weights; with a ``noun`` they have to fill the whole model."""
    from cvlib.api import detector_from_recipe, load_pretrained
    from cvlib.engine.predictor import check_whole_load, pick_device, weights_spec

    device = pick_device(o.device)
    model = detector_from_recipe(recipe, with_criterion=False).to(device)
    loaded = load_pretrained(model, weights_spec(o.weights))
    say(f"weights: {loaded.summary()}")
    if noun:
        try:
            check_whole_load(loaded, Path(o.recipe).name, noun)
        except ValueError as e:
            _refuse(e)
    return model, device


def _checked_classes(o: Options, recipe: dict[str, Any], dataset: Any, check: Callable[..., None], source: str) -> Any:
    """The classes of the checkpoint (``None``: it names none), which have to be those of the evaluation set."""
    from cvlib.data.classification import ClassMapError
    from cvlib.engine.predictor import resolve_classes

    try:
        classes = resolve_classes(recipe, o.weights)
        check(classes, dataset.classes, "the model", f"the evaluation set ({Path(source).name})")
    except ClassMapError as e:
        _refuse(e)
    return classes


def _params(model: Any, input_size: Any = None, flops: bool = False) -> Callable[[], dict[str, Any]]:
    def size() -> dict[str, Any]:
        from cvlib.engine.bench import count_flops, count_params

        out: dict[str, Any] = {"params": count_params(model.model)}
        if flops:
            out["gflops"] = round(count_flops(model, input_size) / 1e9, 2)
        return out if input_size is None else {**out, "input": input_size}

    return size


# ---------------------------------------------------------------------------------- tasks
def _boxes(o: Options, recipe: dict[str, Any], say: Say, warn: Say) -> Evaluated:
    from cvlib.data import COCODetection, ValTransform, build_loader
    from cvlib.detectors.base import InputSpec
    from cvlib.engine.evaluator import COCOEvaluator
    from cvlib.engine.own_metrics import OwnMetrics
    from cvlib.engine.precision import resolve_amp
    from cvlib.engine.probe import limited
    from cvlib.tasks import recipe_task

    val, size, task = recipe["data"]["val"], recipe["data"].get("img_size", 640), recipe_task(recipe)
    spec = InputSpec.from_cfg(recipe.get("input"))
    dataset = COCODetection(val["ann_file"], val["img_dir"], ValTransform(size, spec.resize, spec.resize_pad_value()))
    recipe.setdefault("num_classes", dataset.num_classes)
    det, device = _load(o, recipe, say)
    subset, n = limited(dataset, o.limit)
    loader = build_loader(subset, o.batch, shuffle=False, num_workers=o.workers)
    evaluator = COCOEvaluator(str(val["ann_file"]), dataset.cat_ids, task.iou_types)
    ids = None if n == len(dataset) else [dataset.images[i]["id"] for i in subset.indices]
    own = OwnMetrics(recipe, det)
    metrics = own.add_to(evaluator.evaluate(det, own.watch(loader), device, resolve_amp(o.amp, device), ids))
    done = Evaluated(o, recipe, task.name, metrics, str(val["ann_file"]), n, _params(det, size, True),
                     metrics.pop("_summary", ""), own.record(), scores=evaluator.sample_scores,
                     predictions={"results": evaluator.last_results,
                                  "images": ids or [im["id"] for im in dataset.images]})
    if o.errors and (errors := evaluator.errors()):
        done.fields["errors"] = errors
    return done


def _classifier(o: Options, recipe: dict[str, Any], say: Say, warn: Say) -> Evaluated:
    from cvlib.data.classification import (
        ClsValTransform,
        build_dataset,
        build_loader,
        check_class_map,
        cls_crop,
        cls_resize,
    )
    from cvlib.engine import scores
    from cvlib.engine.classify import REPORT_NAME, evaluate_classifier, format_report
    from cvlib.engine.own_metrics import OwnMetrics
    from cvlib.engine.precision import resolve_amp
    from cvlib.engine.probe import limited

    val, size = recipe["data"]["val"], recipe["data"].get("img_size", 224)
    source = str(val.get("ann_file") or val.get("root"))
    dataset = build_dataset(val, ClsValTransform(size, cls_resize(recipe), cls_crop(recipe)))
    if len(dataset) == 0:
        raise EvaluationError(f"the evaluation set has no labelled images (left out: {dataset.skipped})")
    classes = _checked_classes(o, recipe, dataset, check_class_map, source) or dataset.classes
    recipe["num_classes"] = len(classes)
    det, device = _load(o, recipe, say, "classifier")
    subset, n = limited(dataset, o.limit)
    loader = build_loader(subset, o.batch, shuffle=False, num_workers=o.workers)
    answers: list[Any] = []
    own = OwnMetrics(recipe, det)
    report = own.add_to_report(evaluate_classifier(det, own.watch(loader), device, classes, resolve_amp(o.amp, device),
                                                   answers))
    predictions = {"classes": [c["name"] for c in classes], "predictions": [
        {"image_id": p["image_id"], "scores": s} for p, s in zip(report["predictions"], answers)]}
    report["val_counts"] = dataset.counts()
    report["skipped"] = dataset.skipped
    return Evaluated(o, recipe, "classify", report["metrics"], source, n, _params(det, size, True),
                     format_report(report), {**own.record(), "classification": report}, report, REPORT_NAME,
                     scores.of_report(report), predictions)


def _segmenter(o: Options, recipe: dict[str, Any], say: Say, warn: Say) -> Evaluated:
    from cvlib.data.segmentation import SegValTransform, build_dataset, build_loader, check_class_map, seg_resize
    from cvlib.engine import scores
    from cvlib.engine.own_metrics import OwnMetrics
    from cvlib.engine.precision import resolve_amp
    from cvlib.engine.probe import limited
    from cvlib.engine.segment import REPORT_NAME, evaluate_segmenter, format_report, test_time_settings

    val, size = recipe["data"]["val"], recipe["data"].get("img_size", 256)
    source = str(val.get("ann_file") or val.get("root"))
    try:
        dataset = build_dataset(val, SegValTransform(size, seg_resize(recipe)))
    except ValueError as e:
        _refuse(e)
    if len(dataset) == 0:
        raise EvaluationError("the evaluation set has no image with a labelled pixel")
    _checked_classes(o, recipe, dataset, check_class_map, source)
    classes = dataset.classes  # same ids and names as the model's (checked), with the dataset's colours
    recipe["num_classes"] = len(classes)
    det, device = _load(o, recipe, say, "segmenter")
    subset, n = limited(dataset, o.limit)
    loader = build_loader(subset, o.batch, shuffle=False, num_workers=o.workers)
    pictures = o.folder / "seg_preds" if o.folder else None
    masks = (o.predictions, {it["id"]: it["file_name"] for it in dataset.items}) if o.predictions else None
    own = OwnMetrics(recipe, det)
    report = own.add_to_report(evaluate_segmenter(det, own.watch(loader), device, classes, resolve_amp(o.amp, device),
                                                  pictures, save_all=masks, **test_time_settings(recipe)))
    report["val_scan"] = dataset.scan.to_dict()
    return Evaluated(o, recipe, "semantic_seg", report["metrics"], source, n, _params(det, size),
                     format_report(report), own.record(), report, REPORT_NAME, scores.of_report(report))


def _keypoints(o: Options, recipe: dict[str, Any], say: Say, warn: Say) -> Evaluated:
    from cvlib.data.keypoints import KptConfig, KptTransform, SkeletonError, build_dataset, build_loader
    from cvlib.engine import scores
    from cvlib.engine.keypoint import REPORT_NAME, evaluate_keypoints, format_report, match_detections
    from cvlib.engine.own_metrics import OwnMetrics
    from cvlib.engine.precision import resolve_amp
    from cvlib.engine.predictor import KeypointPredictor
    from cvlib.engine.probe import limited

    if o.det_recipe or o.protocol == "coco":
        if not (o.det_boxes or (o.det_recipe and o.det_weights)):
            raise EvaluationError("the coco protocol needs person boxes: --det-boxes, or --det-recipe with "
                                  "--det-weights")
        return _coco_topdown(o, recipe, warn)
    val = recipe["data"]["val"]
    boxes, box_source = None, "gt"
    if o.det_boxes:
        boxes, box_source = match_detections(val["ann_file"], _detections(o.det_boxes), o.iou), "detections"
    try:
        dataset = build_dataset(val, None, KptConfig.from_recipe(recipe).use_occluded, boxes)
        pred = KeypointPredictor(o.recipe, o.weights, o.overrides, o.device, expected_skeleton=dataset.skeleton)
    except (ValueError, SkeletonError) as e:
        _refuse(e)
    for w in pred.warnings:
        warn(w)
    say(f"weights: {pred.report.summary()}")
    if len(dataset) == 0:
        raise EvaluationError(f"the evaluation set has no usable instance (left out: {dataset.skipped})")
    dataset.transform = KptTransform(pred.cfg, pred.skeleton, pred.heat_size, train=False, fill=pred.fill)
    subset, n = limited(dataset, o.limit)
    loader = build_loader(subset, o.batch, shuffle=False, num_workers=o.workers)
    thr = float((pred.recipe.get("eval") or {}).get("pck_thr", 0.1))
    own = OwnMetrics(recipe, pred.det)
    report = own.add_to_report(evaluate_keypoints(pred.det, own.watch(loader), pred.device, dataset.skeleton, thr,
                                                  pred.cfg.use_occluded, resolve_amp(o.amp, pred.device), box_source))
    report["val_scan"] = dataset.scan.to_dict()
    report["keypoint_config"] = pred.cfg.to_dict()
    if boxes is not None:
        report["detections"] = {"file": str(o.det_boxes), "iou": o.iou,
                                "matched": sum(1 for v in boxes.values() if v is not None), "instances": len(boxes)}
    predictions = {"results": [{"image_id": im["image_id"], "ann_id": it["ann_id"], "keypoints": it["pred"]}
                               for im in report["samples"] for it in im["instances"]]}
    fields = {"box_source": box_source, "instances": n, "skeleton": pred.skeleton.to_dict(), **own.record()}
    return Evaluated(o, pred.recipe, "keypoint", report["metrics"], str(val.get("ann_file")), report["num_samples"],
                     _params(pred.det, list(pred.cfg.input_size)), format_report(report), fields, report, REPORT_NAME,
                     scores.of_report(report), predictions)


def _detections(path: str) -> list[dict[str, Any]]:
    found = json.loads(Path(path).read_text(encoding="utf-8"))
    return found.get("results", found) if isinstance(found, dict) else found


def _coco_topdown(o: Options, recipe: dict[str, Any], warn: Say) -> Evaluated:
    """Keypoint AP by the papers' protocol: all person detections, flip test, rescoring, OKS suppression."""
    from cvlib.engine.keypoint import evaluate_coco_topdown
    from cvlib.engine.predictor import KeypointPredictor
    from cvlib.engine.probe import limited

    val = recipe["data"]["val"]
    try:
        pred = KeypointPredictor(o.recipe, o.weights, o.overrides, o.device)
    except ValueError as e:
        _refuse(e)
    data = json.loads(Path(val["ann_file"]).read_text(encoding="utf-8"))
    subset, n = limited(sorted(data["images"], key=lambda im: im["id"]), o.limit)
    images = [subset[i] for i in range(n)]
    if o.det_boxes:
        found, source = _detections(o.det_boxes), str(o.det_boxes)
    else:
        found, source = _detect_people(o, val, data, images)
    if recipe.get("metrics"):
        warn("own metrics are not measured with the coco protocol")
    ids = [im["id"] for im in images]
    metrics, people = evaluate_coco_topdown(pred, val["ann_file"], val["img_dir"], found, ids)
    return Evaluated(o, pred.recipe, "keypoint", metrics, str(val["ann_file"]), n,
                     _params(pred.det, list(pred.cfg.input_size)), fields={"protocol": "coco", "detections": source},
                     predictions={"results": people, "images": ids})


def _detect_people(o: Options, val: dict[str, Any], data: dict[str, Any], images: list[dict[str, Any]]
                   ) -> tuple[list[dict[str, Any]], str]:
    from cvlib.engine.predictor import Predictor
    from cvlib.imageio import imread

    det = Predictor(o.det_recipe, o.det_weights, device=o.device, conf=0.05)
    person = (det.names or []).index("person") if "person" in (det.names or []) else 0
    cat = next(int(c["id"]) for c in data["categories"] if c.get("keypoints"))
    found = []
    for im in images:
        image = imread(str(Path(val["img_dir"]) / im["file_name"]))
        if image is None:
            raise EvaluationError(f"cannot read {im['file_name']}")
        d, _ = det(image)
        found += [{"image_id": im["id"], "category_id": cat, "score": s, "bbox": [x1, y1, x2 - x1, y2 - y1]}
                  for (x1, y1, x2, y2), s, label in zip(d.boxes.tolist(), d.scores.tolist(), d.labels.tolist())
                  if label == person]
    return found, f"{Path(str(o.det_recipe)).stem} ({o.det_weights})"


def _actions(o: Options, recipe: dict[str, Any], say: Say, warn: Say) -> Evaluated:
    from cvlib.data.action import ActionDataset, collate
    from cvlib.data.classification import check_class_map
    from cvlib.data.keypoints import check_skeleton
    from cvlib.data.loader import build_loader
    from cvlib.engine import scores
    from cvlib.engine.action import add_data_counts, evaluate_actions, format_report, skipped_text
    from cvlib.engine.classify import REPORT_NAME
    from cvlib.engine.own_metrics import OwnMetrics
    from cvlib.engine.precision import resolve_amp
    from cvlib.engine.predictor import ActionPredictor
    from cvlib.engine.probe import limited

    try:
        val = recipe["data"]["val"]["ann_file"]
        pred = ActionPredictor(o.recipe, o.weights, o.overrides, o.device)
        dataset = ActionDataset(val, pred.sequence)
        what = f"the evaluation set ({Path(str(val)).name})"
        check_class_map(pred.classes, dataset.classes, "the model", what)
        for w in check_skeleton(pred.skeleton, dataset.skeleton, "the model", what):
            warn(w)
        if len(dataset) == 0:
            raise ValueError(f"the evaluation set gives no window: {skipped_text(dataset)}")
    except (ValueError, OSError) as e:
        _refuse(e)
    say(f"weights: {pred.report.summary()}")
    subset, n = limited(dataset, o.limit)
    loader = build_loader(subset, o.batch, shuffle=False, num_workers=o.workers, collate_fn=collate)
    own = OwnMetrics(recipe, pred.det)
    report = add_data_counts(own.add_to_report(evaluate_actions(
        pred.det, own.watch(loader), pred.device, pred.classes, resolve_amp(o.amp, pred.device))), dataset)
    return Evaluated(o, recipe, "action", report["metrics"], str(val), n, _params(pred.det), format_report(report),
                     {**own.record(), "classification": report}, report, REPORT_NAME, scores.of_report(report))

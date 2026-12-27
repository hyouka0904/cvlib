"""``cvlib eval``: the score of a recipe's model on its validation set, for every task, with the record and the report
it writes. :mod:`cvlib.analysis` runs the same evaluation. Outside ``engine``, whose import loads torch: the command
line needs the options at once."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def eval_arguments(e: argparse.ArgumentParser) -> None:
    e.add_argument("recipe")
    e.add_argument("--weights", required=True, help="source name (e.g. yolox_s), cvlib checkpoint, or path:converter")
    e.add_argument("--device")
    e.add_argument("--batch", type=int, default=8)
    e.add_argument("--workers", type=int, default=2)
    e.add_argument("--amp", default="auto")
    e.add_argument("--set", nargs="*")
    e.add_argument("--save", help="write a result record (JSON) here, for `cvlib report`")
    e.add_argument("--name", help="model name in the result record (default: recipe file name)")
    e.add_argument("--predictions", metavar="FILE", help="also write every prediction (semantic segmentation: a folder "
                   "of masks), in the format 'cvlib external' reads")
    e.add_argument("--errors", action="store_true",
                   help="also break AP50 down into error types (cls / loc / both / dupe / bkg / miss)")
    e.add_argument("--limit", type=int, metavar="N", help="use only N images (or samples), spread over the set: a "
                   "trial run, never a benchmark number")
    e.add_argument("--det-boxes", help="keypoint models: crop at these detections (COCO results JSON) instead of "
                   "the ground-truth boxes; each ground truth takes the best detection with IoU >= --iou")
    e.add_argument("--iou", type=float, default=0.5, help="IoU to match --det-boxes to ground truth")
    e.add_argument("--protocol", choices=["matched", "coco"], default="matched", help="keypoint models: 'coco' "
                   "measures AP as papers do (all person detections, flip test, rescoring, OKS suppression)")
    e.add_argument("--det-recipe", help="keypoint models: find the persons with this detector "
                   "(implies --protocol coco)")
    e.add_argument("--det-weights")


def _limited(dataset: Any, n: int | None) -> tuple[Any, int]:
    from cvlib.engine.probe import limited

    return limited(dataset, n)


def _write_predictions(path: str, **content: Any) -> None:
    """The file ``cvlib external`` reads (docs/en/features/external-models.md)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(content), encoding="utf-8")
    print(f"predictions: {out}", file=sys.stderr)


def evaluate_command(args: argparse.Namespace) -> int:
    import torch

    if args.limit is not None and args.limit < 1:
        print("error: --limit must be at least 1", file=sys.stderr)
        return 2

    from cvlib.api import detector_from_recipe, load_pretrained
    from cvlib.core.config import load_recipe
    from cvlib.data import COCODetection, ValTransform, build_loader
    from cvlib.detectors.base import InputSpec
    from cvlib.engine.evaluator import COCOEvaluator
    from cvlib.engine.own_metrics import OwnMetrics
    from cvlib.engine.precision import resolve_amp
    from cvlib.engine.predictor import weights_spec
    from cvlib.tasks import check_recipe, recipe_task

    recipe = load_recipe(args.recipe, args.set, getattr(args, "weights", None))
    errs, warns = check_recipe(recipe, "eval", scan_limit=None)  # before anything is loaded
    for w in warns:
        print(f"WARNING: {w}", file=sys.stderr)
    if errs:
        print("error: " + "; ".join(errs), file=sys.stderr)
        return 2
    if not recipe.get("experiment") and not (recipe.get("data") or {}).get("val"):
        print("error: the recipe has no data.val to evaluate on", file=sys.stderr)
        return 2
    task = recipe_task(recipe)
    if args.predictions and (task.kit or task.name == "action"):
        print(f"error: --predictions does not exist for {task.label.lower()} models", file=sys.stderr)
        return 2
    if task.kit:
        from cvlib.kits.run import evaluate_command

        return evaluate_command(args, recipe)
    other = {"classify": _eval_classifier, "semantic_seg": _eval_segmenter, "keypoint": _eval_keypoints,
             "action": _eval_actions}.get(task.name)
    if other:
        return other(args, recipe)
    val = recipe["data"]["val"]
    spec = InputSpec.from_cfg(recipe.get("input"))
    dataset = COCODetection(val["ann_file"], val["img_dir"],
                            ValTransform(recipe["data"].get("img_size", 640), spec.resize, spec.resize_pad_value()))
    recipe.setdefault("num_classes", dataset.num_classes)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    det = detector_from_recipe(recipe, with_criterion=False).to(device)
    report = load_pretrained(det, weights_spec(args.weights))
    print(f"weights: {report.summary()}")
    subset, n_images = _limited(dataset, args.limit)
    loader = build_loader(subset, args.batch, shuffle=False, num_workers=args.workers)
    amp = resolve_amp(args.amp, device)
    evaluator = COCOEvaluator(str(val["ann_file"]), dataset.cat_ids, task.iou_types)
    ids = None if n_images == len(dataset) else [dataset.images[i]["id"] for i in subset.indices]
    own = OwnMetrics(recipe, det)
    metrics = own.add_to(evaluator.evaluate(det, own.watch(loader), device, amp, ids))
    print(metrics.pop("_summary", ""))
    print(json.dumps(metrics, indent=2))
    if args.predictions:
        _write_predictions(args.predictions, results=evaluator.last_results,
                           images=ids or [im["id"] for im in dataset.images])
    errors = None
    if args.errors:
        from cvlib.engine.errors import format_table

        errors = evaluator.errors()
        print(format_table(errors))
    if args.save:
        from cvlib.engine.bench import count_flops, count_params
        from cvlib.engine.provenance import provenance
        from cvlib.engine.report import save_record

        size = recipe["data"].get("img_size", 640)
        record = {
            "kind": "eval", "name": args.name or Path(args.recipe).stem, "recipe": str(args.recipe),
            "weights": args.weights, "dataset": Path(str(val["ann_file"])).stem, "images": n_images,
            "metrics": metrics,
            "size": {"params": count_params(det.model), "gflops": round(count_flops(det, size) / 1e9, 2),
                     "input": size},
            "provenance": provenance(recipe, args.recipe), **own.record(),
            **({"errors": errors} if errors else {}),
        }
        print(f"saved {save_record(args.save, record, evaluator.sample_scores)}", file=sys.stderr)
    return 0


def _eval_classifier(args: argparse.Namespace, recipe: dict) -> int:
    import torch

    from cvlib.api import detector_from_recipe, load_pretrained
    from cvlib.data.classification import (
        ClassMapError,
        ClsValTransform,
        build_dataset,
        build_loader,
        cls_crop,
        cls_resize,
    )
    from cvlib.data.classification import check_class_map as check_map
    from cvlib.engine.classify import REPORT_NAME, evaluate_classifier, format_report
    from cvlib.engine.own_metrics import OwnMetrics
    from cvlib.engine.precision import resolve_amp
    from cvlib.engine.predictor import check_whole_load, resolve_classes, weights_spec

    val = recipe["data"]["val"]
    resize = cls_resize(recipe)
    dataset = build_dataset(val, ClsValTransform(recipe["data"].get("img_size", 224), resize, cls_crop(recipe)))
    if len(dataset) == 0:
        print(f"error: the evaluation set has no labelled images (left out: {dataset.skipped})", file=sys.stderr)
        return 2
    try:
        classes = resolve_classes(recipe, args.weights) if args.weights else None
        source = Path(str(val.get("ann_file") or val.get("root"))).name
        check_map(classes, dataset.classes, "the model", f"the evaluation set ({source})")
    except ClassMapError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    classes = classes or dataset.classes
    recipe["num_classes"] = len(classes)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    det = detector_from_recipe(recipe, with_criterion=False).to(device)
    rep = load_pretrained(det, weights_spec(args.weights))  # --weights is required
    print(f"weights: {rep.summary()}")
    try:
        check_whole_load(rep, Path(args.recipe).name, "classifier")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    subset, n_images = _limited(dataset, args.limit)
    loader = build_loader(subset, args.batch, shuffle=False, num_workers=args.workers)
    scores: list[Any] = []
    own = OwnMetrics(recipe, det)
    report = own.add_to_report(evaluate_classifier(det, own.watch(loader), device, classes,
                                                   resolve_amp(args.amp, device), scores))
    if args.predictions:
        _write_predictions(args.predictions, classes=[c["name"] for c in classes], predictions=[
            {"image_id": p["image_id"], "scores": s} for p, s in zip(report["predictions"], scores)])
    report["val_counts"] = dataset.counts()
    report["skipped"] = dataset.skipped
    print(format_report(report))
    metrics = report["metrics"]
    print(json.dumps(metrics, indent=2))
    if args.save:
        from cvlib.engine.bench import count_flops, count_params
        from cvlib.engine.provenance import provenance
        from cvlib.engine.report import save_record
        from cvlib.engine.scores import of_report

        size = recipe["data"].get("img_size", 224)
        record = {"kind": "eval", "task": "classify", "name": args.name or Path(args.recipe).stem,
                  "recipe": str(args.recipe), "weights": args.weights,
                  "dataset": Path(str(val.get("ann_file") or val.get("root"))).stem, "images": n_images,
                  "metrics": metrics,
                  "size": {"params": count_params(det.model), "gflops": round(count_flops(det, size) / 1e9, 2),
                           "input": size},
                  "provenance": provenance(recipe, args.recipe), **own.record(), "classification": report}
        saved = save_record(args.save, record, of_report(report))
        Path(saved).with_name(REPORT_NAME).write_text(json.dumps(report), encoding="utf-8")
        print(f"saved {saved}", file=sys.stderr)
    return 0


def _eval_segmenter(args: argparse.Namespace, recipe: dict) -> int:
    import torch

    from cvlib.api import detector_from_recipe, load_pretrained
    from cvlib.data.classification import ClassMapError
    from cvlib.data.segmentation import SegValTransform, build_dataset, build_loader, check_class_map, seg_resize
    from cvlib.engine.own_metrics import OwnMetrics
    from cvlib.engine.precision import resolve_amp
    from cvlib.engine.predictor import check_whole_load, resolve_classes, weights_spec
    from cvlib.engine.segment import REPORT_NAME, evaluate_segmenter, format_report, test_time_settings

    val = recipe["data"]["val"]
    try:
        dataset = build_dataset(val, SegValTransform(recipe["data"].get("img_size", 256), seg_resize(recipe)))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if len(dataset) == 0:
        print("error: the evaluation set has no image with a labelled pixel", file=sys.stderr)
        return 2
    try:
        classes = resolve_classes(recipe, args.weights) if args.weights else None
        source = Path(str(val.get("ann_file") or val.get("root"))).name
        check_class_map(classes, dataset.classes, "the model", f"the evaluation set ({source})")
    except ClassMapError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    classes = dataset.classes  # same ids and names as the model's (checked), with the dataset's colours
    recipe["num_classes"] = len(classes)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    det = detector_from_recipe(recipe, with_criterion=False).to(device)
    rep = load_pretrained(det, weights_spec(args.weights))
    print(f"weights: {rep.summary()}")
    try:
        check_whole_load(rep, Path(args.recipe).name, "segmenter")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    subset, n_images = _limited(dataset, args.limit)
    loader = build_loader(subset, args.batch, shuffle=False, num_workers=args.workers)
    pred_dir = Path(args.save).parent / "seg_preds" if args.save else None
    masks = (Path(args.predictions), {it["id"]: it["file_name"] for it in dataset.items}) if args.predictions else None
    own = OwnMetrics(recipe, det)
    report = own.add_to_report(evaluate_segmenter(det, own.watch(loader), device, classes,
                                                  resolve_amp(args.amp, device), pred_dir, save_all=masks,
                                                  **test_time_settings(recipe)))
    report["val_scan"] = dataset.scan.to_dict()
    print(format_report(report))
    metrics = report["metrics"]
    print(json.dumps(metrics, indent=2))
    if args.save:
        from cvlib.engine.bench import count_params
        from cvlib.engine.provenance import provenance
        from cvlib.engine.report import save_record
        from cvlib.engine.scores import of_report

        record = {"kind": "eval", "task": "semantic_seg", "name": args.name or Path(args.recipe).stem,
                  "recipe": str(args.recipe), "weights": args.weights,
                  "dataset": Path(str(val.get("ann_file") or val.get("root"))).stem, "images": n_images,
                  "metrics": metrics,
                  "size": {"params": count_params(det.model), "input": recipe["data"].get("img_size", 256)},
                  "provenance": provenance(recipe, args.recipe), **own.record()}
        saved = save_record(args.save, record, of_report(report))
        Path(saved).with_name(REPORT_NAME).write_text(json.dumps(report), encoding="utf-8")
        print(f"saved {saved}", file=sys.stderr)
    return 0


def _eval_coco_topdown(args: argparse.Namespace, recipe: dict) -> int:
    """Keypoint AP by the papers' protocol: all person detections, flip test, rescoring, OKS suppression."""
    from cvlib.engine.bench import count_params
    from cvlib.engine.keypoint import evaluate_coco_topdown
    from cvlib.engine.predictor import KeypointPredictor, Predictor
    from cvlib.engine.provenance import provenance
    from cvlib.engine.report import save_record
    from cvlib.imageio import imread

    val = recipe["data"]["val"]
    try:
        pred = KeypointPredictor(args.recipe, args.weights, args.set, args.device)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    data = json.loads(Path(val["ann_file"]).read_text(encoding="utf-8"))
    subset, n_images = _limited(sorted(data["images"], key=lambda im: im["id"]), args.limit)
    images = [subset[i] for i in range(n_images)]
    if args.det_boxes:
        dets = json.loads(Path(args.det_boxes).read_text(encoding="utf-8"))
        dets = dets.get("results", dets) if isinstance(dets, dict) else dets
        source = str(args.det_boxes)
    else:
        det = Predictor(args.det_recipe, args.det_weights, device=args.device, conf=0.05)
        source = f"{Path(args.det_recipe).stem} ({args.det_weights})"
        person = (det.names or []).index("person") if "person" in (det.names or []) else 0
        cat = next(int(c["id"]) for c in data["categories"] if c.get("keypoints"))
        dets = []
        for im in images:
            image = imread(str(Path(val["img_dir"]) / im["file_name"]))
            if image is None:
                print(f"error: cannot read {im['file_name']}", file=sys.stderr)
                return 2
            d, _ = det(image)
            for b, s, lab in zip(d.boxes.tolist(), d.scores.tolist(), d.labels.tolist()):
                if lab == person:
                    dets.append({"image_id": im["id"], "category_id": cat, "score": s,
                                 "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})
    if recipe.get("metrics"):
        print("WARNING: own metrics are not measured with the coco protocol", file=sys.stderr)
    metrics, people = evaluate_coco_topdown(pred, val["ann_file"], val["img_dir"], dets, [im["id"] for im in images])
    print(json.dumps(metrics, indent=2))
    if args.predictions:
        _write_predictions(args.predictions, results=people, images=[im["id"] for im in images])
    if args.save:
        record = {"kind": "eval", "task": "keypoint", "name": args.name or Path(args.recipe).stem,
                  "recipe": str(args.recipe), "weights": args.weights, "protocol": "coco", "detections": source,
                  "dataset": Path(str(val["ann_file"])).stem, "images": n_images, "metrics": metrics,
                  "size": {"params": count_params(pred.det.model), "input": list(pred.cfg.input_size)},
                  "provenance": provenance(pred.recipe, args.recipe)}
        print(f"saved {save_record(args.save, record)}", file=sys.stderr)
    return 0


def _eval_keypoints(args: argparse.Namespace, recipe: dict) -> int:
    from cvlib.data.keypoints import KptConfig, KptTransform, SkeletonError, build_dataset, build_loader
    from cvlib.engine.keypoint import REPORT_NAME, evaluate_keypoints, format_report, match_detections
    from cvlib.engine.own_metrics import OwnMetrics
    from cvlib.engine.precision import resolve_amp
    from cvlib.engine.predictor import KeypointPredictor

    if args.det_recipe or args.protocol == "coco":
        if not (args.det_boxes or (args.det_recipe and args.det_weights)):
            print("error: the coco protocol needs person boxes: --det-boxes, or --det-recipe with --det-weights",
                  file=sys.stderr)
            return 2
        return _eval_coco_topdown(args, recipe)
    val = recipe["data"]["val"]
    boxes, box_source = None, "gt"
    if getattr(args, "det_boxes", None):
        results = json.loads(Path(args.det_boxes).read_text(encoding="utf-8"))
        results = results.get("results", results) if isinstance(results, dict) else results
        boxes, box_source = match_detections(val["ann_file"], results, args.iou), "detections"
    try:
        dataset = build_dataset(val, None, KptConfig.from_recipe(recipe).use_occluded, boxes)
        pred = KeypointPredictor(args.recipe, args.weights, args.set, args.device, expected_skeleton=dataset.skeleton)
    except (ValueError, SkeletonError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for w in pred.warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    print(f"weights: {pred.report.summary()}")
    if len(dataset) == 0:
        print(f"error: the evaluation set has no usable instance (left out: {dataset.skipped})", file=sys.stderr)
        return 2
    dataset.transform = KptTransform(pred.cfg, pred.skeleton, pred.heat_size, train=False, fill=pred.fill)
    subset, n_images = _limited(dataset, args.limit)
    loader = build_loader(subset, args.batch, shuffle=False, num_workers=args.workers)
    thr = float((pred.recipe.get("eval") or {}).get("pck_thr", 0.1))
    own = OwnMetrics(recipe, pred.det)
    report = own.add_to_report(evaluate_keypoints(pred.det, own.watch(loader), pred.device, dataset.skeleton, thr,
                                                  pred.cfg.use_occluded, resolve_amp(args.amp, pred.device),
                                                  box_source))
    report["val_scan"] = dataset.scan.to_dict()
    report["keypoint_config"] = pred.cfg.to_dict()
    if boxes is not None:
        report["detections"] = {"file": str(args.det_boxes), "iou": args.iou,
                                "matched": sum(1 for v in boxes.values() if v is not None), "instances": len(boxes)}
    print(format_report(report))
    metrics = report["metrics"]
    print(json.dumps(metrics, indent=2))
    if args.predictions:
        _write_predictions(args.predictions, results=[
            {"image_id": im["image_id"], "ann_id": it["ann_id"], "keypoints": it["pred"]}
            for im in report["samples"] for it in im["instances"]])
    if args.save:
        from cvlib.engine.bench import count_params
        from cvlib.engine.provenance import provenance
        from cvlib.engine.report import save_record
        from cvlib.engine.scores import of_report

        record = {"kind": "eval", "task": "keypoint", "name": args.name or Path(args.recipe).stem,
                  "recipe": str(args.recipe), "weights": args.weights, "box_source": box_source,
                  "dataset": Path(str(val.get("ann_file"))).stem, "images": report["num_samples"],
                  "instances": n_images, "metrics": metrics,
                  "size": {"params": count_params(pred.det.model), "input": list(pred.cfg.input_size)},
                  "skeleton": pred.skeleton.to_dict(), "provenance": provenance(pred.recipe, args.recipe),
                  **own.record()}
        saved = save_record(args.save, record, of_report(report))
        Path(saved).with_name(REPORT_NAME).write_text(json.dumps(report), encoding="utf-8")
        print(f"saved {saved}", file=sys.stderr)
    return 0


def _eval_actions(args: argparse.Namespace, recipe: dict) -> int:
    from cvlib.data.action import ActionDataset, collate
    from cvlib.data.classification import check_class_map
    from cvlib.data.keypoints import check_skeleton
    from cvlib.data.loader import build_loader
    from cvlib.engine.action import add_data_counts, evaluate_actions, format_report, skipped_text
    from cvlib.engine.classify import REPORT_NAME
    from cvlib.engine.own_metrics import OwnMetrics
    from cvlib.engine.precision import resolve_amp
    from cvlib.engine.predictor import ActionPredictor

    try:
        val = recipe["data"]["val"]["ann_file"]
        pred = ActionPredictor(args.recipe, args.weights, args.set, args.device)
        dataset = ActionDataset(val, pred.sequence)
        what = f"the evaluation set ({Path(str(val)).name})"
        check_class_map(pred.classes, dataset.classes, "the model", what)
        for w in check_skeleton(pred.skeleton, dataset.skeleton, "the model", what):
            print(f"WARNING: {w}", file=sys.stderr)
        if len(dataset) == 0:
            raise ValueError(f"the evaluation set gives no window: {skipped_text(dataset)}")
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"weights: {pred.report.summary()}")
    subset, n_images = _limited(dataset, args.limit)
    loader = build_loader(subset, args.batch, shuffle=False, num_workers=args.workers, collate_fn=collate)
    own = OwnMetrics(recipe, pred.det)
    report = add_data_counts(own.add_to_report(evaluate_actions(
        pred.det, own.watch(loader), pred.device, pred.classes, resolve_amp(args.amp, pred.device))), dataset)
    print(format_report(report))
    print(json.dumps(report["metrics"], indent=2))
    if args.save:
        from cvlib.engine.bench import count_params
        from cvlib.engine.provenance import provenance
        from cvlib.engine.report import save_record
        from cvlib.engine.scores import of_report

        record = {"kind": "eval", "task": "action", "name": args.name or Path(args.recipe).stem,
                  "recipe": str(args.recipe), "weights": args.weights, "dataset": Path(str(val)).stem,
                  "images": n_images,
                  "metrics": report["metrics"], "size": {"params": count_params(pred.det.model)},
                  "provenance": provenance(recipe, args.recipe), **own.record(), "classification": report}
        saved = save_record(args.save, record, of_report(report))
        Path(saved).with_name(REPORT_NAME).write_text(json.dumps(report), encoding="utf-8")
        print(f"saved {saved}", file=sys.stderr)
    return 0

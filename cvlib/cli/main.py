"""Command-line interface: ``cvlib <command> ...``."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cvlib.scheduler import Scheduler
    from cvlib.scheduler.scheduler import SchedulerConfig


def cmd_graph(args: argparse.Namespace) -> int:
    import cvlib.modules  # noqa: F401
    from cvlib.graph import GraphError, build_graph_model, load_graph_spec, resolve

    spec = load_graph_spec(args.model).with_scale(args.scale)
    try:
        graph = resolve(spec)
    except GraphError as e:
        print(e, file=sys.stderr)
        return 1
    if args.summary:
        model = build_graph_model(spec)
        print(f"{spec.name}: {len(graph.order)} nodes")
        for node in graph.order:
            n = sum(p.numel() for p in model.nodes[node.spec.id].parameters())
            outs = ", ".join(str(s) for s in node.out_shapes)
            print(f"  {node.spec.id:<16} {node.spec.type:<14} {outs:<26} params={n:,}")
        total = sum(p.numel() for p in model.parameters())
        print(f"total params: {total / 1e6:.2f}M")
    else:
        print(f"{spec.name}: OK ({len(graph.order)} nodes)")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from cvlib.core.config import load_recipe
    from cvlib.engine.predictor import check_weights
    from cvlib.engine.trial import trainer_class

    recipe = load_recipe(args.recipe, args.set, args.resume)
    if not args.resume and os.environ.get("CVLIB_CODE"):  # own modules as they were when the job was queued
        recipe["_code"] = os.environ["CVLIB_CODE"]
    if args.weights:  # fine-tune from these instead of the recipe's pretrained weights
        recipe["pretrained"] = check_weights(args.weights)
    work_dir = Path(args.work_dir or Path("runs") / Path(args.recipe).stem)
    trainer = trainer_class(recipe)(recipe, work_dir, device=args.device, resume=args.resume)
    metrics = trainer.train()
    if metrics:
        print(json.dumps(metrics, indent=2))
    return 0


def cmd_try(args: argparse.Namespace) -> int:
    """One batch through a training (:mod:`cvlib.engine.trial`)."""
    from cvlib.core.config import load_recipe
    from cvlib.engine.trial import Trial, describe, trial

    out, sys.stdout = sys.stdout, sys.stderr if args.json else sys.stdout  # what the user's code prints is no JSON
    try:
        recipe = load_recipe(args.recipe, args.set)
        if not recipe.get("experiment") and not recipe.get("model"):
            raise ValueError(f"{args.recipe} is no recipe: it names neither a model nor an experiment")
        result = trial(recipe, args.device or "cpu", args.batch)
    except Exception as e:  # noqa: BLE001
        result = Trial(problems=[describe(e)])
    finally:
        sys.stdout = out
    print(json.dumps(result.to_dict()) if args.json else result.text())
    return 0 if result.ok else 1


def cmd_preview(args: argparse.Namespace) -> int:
    """What the training sends into the model (:mod:`cvlib.engine.preview`)."""
    from cvlib.core.config import load_recipe
    from cvlib.custom.errors import Problem
    from cvlib.engine.preview import preview
    from cvlib.engine.trial import describe
    from cvlib.imageio import imwrite

    out, sys.stdout = sys.stdout, sys.stderr
    try:
        recipe = load_recipe(args.recipe, args.set)
        if not recipe.get("experiment") and not recipe.get("model"):
            raise ValueError(f"{args.recipe} is no recipe: it names neither a model nor an experiment")
        result = preview(recipe, args.count)
    except Exception as e:  # noqa: BLE001
        p = describe(e)
        print(json.dumps({"problem": p}) if args.json else f"error: {Problem(p['message'], p['file'], p['line'])}",
              file=out if args.json else sys.stderr)
        return 1
    finally:
        sys.stdout = out
    if not args.json:
        print(f"a batch: {result.batch}")
        for i, t in enumerate(result.tiles, 1):
            print(f"  {i:>2}  {t.text}")
        for n in result.notes:
            print(f"note: {n}")
    sheet = result.sheet()
    if sheet is not None and (args.output or not args.json):
        path = Path(args.output or "preview.png")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not imwrite(path, sheet):
            print(f"error: cannot write {path}", file=sys.stderr)
            return 1
        if not args.json:
            print(path)
    if args.json:
        print(json.dumps(result.to_dict()))
    return 0


def _is_wrong_input(e: Exception) -> bool:
    """Whether cvlib raised the error on purpose, or a file cannot be used. Anything else is a defect and keeps its
    traceback."""
    if isinstance(e, OSError):
        return True
    last = traceback.extract_tb(e.__traceback__)[-1]
    return Path(last.filename).is_relative_to(Path(__file__).parents[1]) and (last.line or "").startswith("raise ")


def _limited(dataset: Any, n: int | None) -> tuple[Any, int]:
    from cvlib.engine.probe import limited

    return limited(dataset, n)


def _write_predictions(path: str, **content: Any) -> None:
    """The file ``cvlib external`` reads (docs/features/external-models.md)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(content), encoding="utf-8")
    print(f"predictions: {out}", file=sys.stderr)


def cmd_eval(args: argparse.Namespace) -> int:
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


# ---------------------------------------------------------------------- external models
EXTERNAL_TASKS = ("detect", "instance_seg", "classify", "semantic_seg", "keypoint", "novel_view", "shape")


def external_spec(args: argparse.Namespace) -> Any:
    """The description from a YAML file, or from the options when a result or model file is given."""
    from cvlib.core.config import parse_overrides, set_by_path
    from cvlib.external import ExternalError, load_spec
    from cvlib.external.spec import parse_spec

    file = Path(args.file)
    if file.suffix.lower() in (".yaml", ".yml"):
        given = [f"--{k}" for k in ("task", "ann", "images", "masks", "root", "scene", "shape") if getattr(args, k)]
        if given:
            raise ExternalError(f"{', '.join(given)}: the description {file.name} says that already; change it with "
                                "--set")
        spec = load_spec(file, args.set)
        return spec.model_copy(update={"name": args.name}) if args.name else spec
    if not args.task:
        raise ExternalError("say which --task this is")
    data: dict[str, Any] = {
        "task": args.task, "name": args.name or file.stem,
        ("onnx" if file.suffix.lower() == ".onnx" else "predictions"): str(file),
        "data": {"ann_file": args.ann, "img_dir": args.images, "mask_dir": args.masks, "root": args.root,
                 "scene": args.scene, "shape": args.shape}}
    for k, v in parse_overrides(args.set):
        set_by_path(data, k, v)
    return parse_spec(data, Path.cwd(), file.name)


def cmd_external(args: argparse.Namespace) -> int:
    from cvlib.external import ExternalError

    if args.action == "template":
        from cvlib.external.spec import template

        print(template(args.task, args.onnx), end="")
        return 0
    from cvlib.external import run

    try:
        spec = external_spec(args)
        if args.action == "check":
            info = run.check(spec, full=True)
            print(json.dumps(info, indent=2, ensure_ascii=False))
            return 0
        if args.limit is not None and args.limit < 1:
            raise ExternalError("--limit must be at least 1")
        save = Path(args.save) if args.save else None
        res = run.evaluate(spec, args.limit, args.device, save.parent if save else None)
    except (ExternalError, ValueError, KeyError) as e:
        print(f"error: {str(e).strip(chr(39))}", file=sys.stderr)
        return 2
    print(res.text)
    if res.errors and args.errors:
        from cvlib.engine.errors import format_table

        print(format_table(res.errors))
    print(json.dumps(res.metrics, indent=2))
    if res.empty:
        print(f"{res.empty} images have no prediction", file=sys.stderr)
    for w in res.warnings:
        print(f"warning: {w}", file=sys.stderr)
    if save:
        yaml_file = str(Path(args.file).resolve()) if Path(args.file).suffix.lower() in (".yaml", ".yml") else None
        record = run.make_record(spec, res, yaml_file, trial=args.limit is not None)
        print(f"saved {run.save(save, record, res)}", file=sys.stderr)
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


def _predict_segmenter(args: argparse.Namespace) -> int:
    from cvlib.data.classification import IMAGE_SUFFIXES
    from cvlib.data.segmentation import overlay, write_mask
    from cvlib.engine.predictor import SegmentationPredictor
    from cvlib.imageio import imread, imwrite

    if not args.weights:
        print("error: a segmenter needs --weights (its class map comes from the checkpoint)", file=sys.stderr)
        return 2
    try:
        pred = SegmentationPredictor(args.recipe, args.weights, args.set, args.device)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"weights: {pred.report.summary()}", file=sys.stderr)
    src = Path(args.source)
    if src.suffix.lower() in VIDEO_SUFFIXES:
        print("error: video segmentation is not supported (still images only)", file=sys.stderr)
        return 2
    files = sorted(f for f in src.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES) if src.is_dir() else [src]
    out = Path(args.output) if args.output else None
    records = []
    used: set[Path] = set()
    for f in files:
        frame = imread(str(f))
        if frame is None:
            print(f"cannot read {f}", file=sys.stderr)
            return 1
        idx, conf = pred.segment(frame)
        ids = pred.to_ids(idx)  # every pixel gets its most likely class (thresholds apply to pre-labelling)
        rec = {"file": str(f), "width": int(frame.shape[1]), "height": int(frame.shape[0]), **pred.describe(ids)}
        if out:  # <out>/masks/<rel>.png (class ids) and <out>/overlay/<rel> (colour preview)
            rel = f.relative_to(src) if src.is_dir() else Path(f.name)
            mrel, n = rel.with_suffix(".png"), 1
            while mrel in used:  # a.jpg and a.png: the second mask is a-2.png, as the pipeline's mask output does
                n += 1
                mrel = rel.with_name(f"{rel.stem}-{n}.png")
            used.add(mrel)
            write_mask(out / "masks" / mrel, ids)
            target = out / "overlay" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            imwrite(str(target), overlay(frame, ids, pred.classes))
            rec["mask"] = str(out / "masks" / mrel)
        records.append(rec)
        if not args.save:
            print(json.dumps(rec))
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "classes.json").write_text(json.dumps({"classes": pred.classes, "ignore_value": 0}, indent=1),
                                          encoding="utf-8")
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps({"source": str(src), "task": "semantic_seg", "classes": pred.classes,
                                               "results": records}), encoding="utf-8")
        print(f"saved {args.save}", file=sys.stderr)
    return 0


def _predict_classifier(args: argparse.Namespace) -> int:
    from cvlib.data.classification import IMAGE_SUFFIXES
    from cvlib.engine.predictor import ClassifierPredictor
    from cvlib.imageio import imread, imwrite

    if not args.weights:
        print("error: a classifier needs --weights (its class map comes from the checkpoint)", file=sys.stderr)
        return 2
    pred = ClassifierPredictor(args.recipe, args.weights, args.set, args.device)
    print(f"weights: {pred.report.summary()}", file=sys.stderr)
    src = Path(args.source)
    if src.suffix.lower() in VIDEO_SUFFIXES:
        print("error: video classification is not supported (static images only); use a pipeline with "
              "image input", file=sys.stderr)
        return 2
    files = sorted(f for f in src.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES) if src.is_dir() else [src]
    out = Path(args.output) if args.output else None
    if out and src.is_dir():
        out.mkdir(parents=True, exist_ok=True)
    records = []
    for f in files:
        frame = imread(str(f))
        if frame is None:
            print(f"cannot read {f}", file=sys.stderr)
            return 1
        rec = {"file": str(f), **pred.describe(pred.classify([frame])[0])}
        records.append(rec)
        if out:
            from cvlib.viz import draw_classification

            target = out / f.relative_to(src) if src.is_dir() else out  # sub-folders may repeat names
            target.parent.mkdir(parents=True, exist_ok=True)
            if not imwrite(str(target), draw_classification(frame, rec)):
                print(f"cannot write {target}", file=sys.stderr)
                return 1
        if not args.save:
            print(json.dumps(rec))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps({"source": str(src), "task": "classify", "classes": pred.classes,
                                               "results": records}), encoding="utf-8")
        print(f"saved {args.save}", file=sys.stderr)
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


def _load_boxes(path: str) -> dict[str, list[list[float]]]:
    """Boxes per image file name from a COCO file (images + annotations), a COCO results list with
    ``file_name``, or ``{file name: [[x, y, w, h], ...]}``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, list[list[float]]] = {}
    if isinstance(data, dict) and "images" in data:
        names = {im["id"]: im["file_name"] for im in data["images"]}
        for a in data.get("annotations") or []:
            if a.get("bbox") and a.get("image_id") in names and not a.get("iscrowd"):
                out.setdefault(Path(names[a["image_id"]]).name, []).append([float(v) for v in a["bbox"]])
    elif isinstance(data, list):
        for r in data:
            out.setdefault(Path(str(r.get("file_name") or r.get("file"))).name, []).append(
                [float(v) for v in r["bbox"]])
    else:
        out = {Path(k).name: [[float(v) for v in b] for b in bs] for k, bs in data.items()}
    bad = 0
    for name, bs in out.items():  # a degenerate box would give meaningless points: leave it out, say so
        ok = [b for b in bs if len(b) == 4 and all(math.isfinite(v) for v in b) and b[2] > 0 and b[3] > 0]
        bad += len(bs) - len(ok)
        out[name] = ok
    if bad:
        print(f"WARNING: {bad} box(es) in {path} are not [x, y, w, h] with finite values and positive width and "
              "height; left out", file=sys.stderr)
    return out


def _predict_keypoints(args: argparse.Namespace) -> int:
    import numpy as np

    from cvlib.data.classification import IMAGE_SUFFIXES
    from cvlib.engine.predictor import KeypointPredictor, Predictor
    from cvlib.imageio import imread, imwrite
    from cvlib.viz import draw_keypoints

    if not args.weights:
        print("error: a keypoint model needs --weights (its skeleton comes from the checkpoint)", file=sys.stderr)
        return 2
    if bool(args.boxes) == bool(args.det_recipe):
        print("error: give the boxes to estimate keypoints in: --boxes FILE (COCO file, results list or "
              "{file: [[x, y, w, h], ...]}) or --det-recipe/--det-weights (a detector)", file=sys.stderr)
        return 2
    src = Path(args.source)
    if src.suffix.lower() in VIDEO_SUFFIXES:
        print("error: keypoint estimation runs on still images; for a video use a pipeline (cvlib pipeline template "
              "track-keypoints)",
              file=sys.stderr)
        return 2
    pred = KeypointPredictor(args.recipe, args.weights, args.set, args.device)
    print(f"weights: {pred.report.summary()}", file=sys.stderr)
    boxes = _load_boxes(args.boxes) if args.boxes else None
    det = Predictor(args.det_recipe, args.det_weights, None, args.device, args.conf) if args.det_recipe else None
    files = sorted(f for f in src.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES) if src.is_dir() else [src]
    out = Path(args.output) if args.output else None
    if out and src.is_dir():
        out.mkdir(parents=True, exist_ok=True)
    records = []
    for f in files:
        frame = imread(str(f))
        if frame is None:
            print(f"cannot read {f}", file=sys.stderr)
            return 1
        if det is not None:
            d, _ = det(frame)
            xyxy = d.boxes.tolist()
            items = [{"index": i, "box": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": float(s),
                      "label": int(lb), "name": det.names[int(lb)] if det.names else str(int(lb))}
                     for i, (b, s, lb) in enumerate(zip(xyxy, d.scores.tolist(), d.labels.tolist()))]
        else:
            items = [{"index": i, "box": b} for i, b in enumerate(boxes.get(f.name, []))]
        valid = [it for it in items if all(np.isfinite(it["box"])) and it["box"][2] > 0 and it["box"][3] > 0]
        kps = pred.predict(frame, [it["box"] for it in valid]) if valid else []
        insts = []
        for it, k in zip(valid, kps):
            insts.append({**it, **pred.describe(k)})
        skipped = [{"index": it["index"], "reason": "invalid box"} for it in items if it not in valid]
        rec = {"file": str(f), "width": frame.shape[1], "height": frame.shape[0], "instances": insts,
               "skipped": skipped}
        records.append(rec)
        if out:
            target = out / f.relative_to(src) if src.is_dir() else out
            target.parent.mkdir(parents=True, exist_ok=True)
            drawn = [{"box": i["box"], "keypoints": [[p["x"], p["y"], p["score"]] for p in i["keypoints"]],
                      "label": f"#{i['index'] + 1}"} for i in insts]
            if not imwrite(str(target), draw_keypoints(frame, drawn, pred.skeleton.edges, args.kpt_conf)):
                print(f"cannot write {target}", file=sys.stderr)
                return 1
        if not args.save:
            print(json.dumps(rec))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps({"source": str(src), "task": "keypoint",
                                               "skeleton": pred.skeleton.to_dict(),
                                               "coordinates": "continuous original-image pixels",
                                               "box_source": "detections" if det else "file", "results": records}),
                                   encoding="utf-8")
        print(f"saved {args.save}", file=sys.stderr)
    return 0


def _model_input(recipe: dict, square: int | None) -> int | tuple[int, int]:
    """The input a model works on, as ``size`` or ``(height, width)``: a keypoint model takes crops of its own shape,
    an action model windows of samples x keypoints."""
    if square:
        return square
    data = recipe.get("data") or {}
    if data.get("input_size"):
        w, h = data["input_size"]
        return int(h), int(w)
    if recipe.get("sequence"):
        from cvlib.data.action import SequenceConfig

        return SequenceConfig.from_recipe(recipe).window, int(recipe.get("num_keypoints") or 17)
    return data.get("img_size", 640)


def cmd_bench(args: argparse.Namespace) -> int:
    import torch

    from cvlib.api import detector_from_recipe, load_pretrained
    from cvlib.core.config import load_recipe
    from cvlib.data.names import fill_num_classes
    from cvlib.engine.bench import count_flops, count_params, measure_speed
    from cvlib.engine.predictor import weights_spec
    from cvlib.engine.provenance import provenance
    from cvlib.engine.report import save_record
    from cvlib.tasks import recipe_task

    recipe = load_recipe(args.recipe, args.set, getattr(args, "weights", None))
    recipe.pop("pretrained", None)
    task = recipe_task(recipe)
    if task.name == "own":
        print("error: the speed of an own experiment cannot be measured", file=sys.stderr)
        return 2
    if not task.kit:
        fill_num_classes(recipe)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    det = detector_from_recipe(recipe, with_criterion=False).to(device).eval()
    if args.weights:  # weights do not change speed, but a real model makes score-dependent NMS realistic
        print(f"weights: {load_pretrained(det, weights_spec(args.weights)).summary()}", file=sys.stderr)
    size: Any = _model_input(recipe, args.size)
    if task.kit:  # its input may be a clip, a pair of images or keypoints
        from cvlib.kits.run import kit_of

        if args.size:
            recipe.setdefault("data", {})["img_size"] = args.size
        size = kit_of(recipe).example()
    gflops = count_flops(det, size) / 1e9
    stats = {"params": count_params(det.model), "gflops": round(gflops, 2 if gflops >= 0.1 else 5),
             "input": (size if isinstance(size, int) else list(size.shape[1:]) if isinstance(size, torch.Tensor)
                       else [size[1], size[0]])}  # width, height
    speed = measure_speed(det, size, args.warmup, args.iters, half=args.half).to_dict() if args.iters > 0 else None
    record = {"kind": "bench", "name": args.name or Path(args.recipe).stem, "recipe": str(args.recipe),
              "weights": args.weights, "size": stats, "speed": speed, "provenance": provenance(recipe, args.recipe)}
    print(json.dumps({"size": stats, "speed": speed}, indent=2))
    if args.save:
        print(f"saved {save_record(args.save, record)}", file=sys.stderr)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from cvlib.core.config import load_recipe
    from cvlib.export.onnx import check_onnx, describe, export_onnx, load_for_export
    from cvlib.tasks import recipe_task

    task = recipe_task(load_recipe(args.recipe, args.set))
    if task.kit:
        raise SystemExit(f"error: ONNX export of the task '{task.name}' is not implemented")
    det, recipe, size, summary = load_for_export(args.recipe, args.weights, args.set)
    if not getattr(det.postprocess, "deploy_outputs", None):
        raise SystemExit(f"error: models with {type(det.postprocess).__name__} cannot be exported to ONNX")
    if args.weights:
        print(f"weights: {summary}", file=sys.stderr)
    else:
        print("warning: no --weights given, exporting random initialisation", file=sys.stderr)
    if args.size:
        if det.model.spec.task in ("keypoint", "action"):
            raise SystemExit("error: --size does not apply: the input size belongs to the trained model")
        size = (args.size, args.size)
    output = args.output or f"{Path(args.recipe).stem}.onnx"
    meta = describe(det, recipe, size)
    try:
        path = export_onnx(det, output, size, args.batch, args.opset, args.dynamic, meta)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    batch = args.batch if args.dynamic == "none" else "any"
    what = "BGR 0-255" if meta["input"]["name"] == "images" else "x, y, known"
    print(f"exported {path} (input {meta['input']['name']} [{batch}, 3, {size[0]}, {size[1]}], {what}; "
          f"dynamic: {args.dynamic})")
    if args.check:
        diffs = check_onnx(det, path, size, image=args.check_image, batch=args.batch)
        if args.dynamic != "none":  # another shape than the one it was traced with
            other = tuple(s + 64 for s in size) if args.dynamic == "size" else size
            for k, v in check_onnx(det, path, other, batch=3).items():
                diffs[f"{k} [3 x {other[0]}x{other[1]}]"] = v
        print("onnxruntime max abs diff: " + ", ".join(f"{k}={v:.3g}" for k, v in diffs.items()))
        if args.save:
            Path(args.save).write_text(json.dumps({
                "task": meta["task"], "recipe": str(args.recipe), "weights": args.weights, "input": meta["input"],
                "outputs": meta["outputs"], "max_abs_diff": diffs}, indent=1), encoding="utf-8")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from cvlib.engine.report import build_tables, load_records

    text = build_tables(load_records(args.paths))
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def cmd_prelabel(args: argparse.Namespace) -> int:
    from cvlib.annotate import AnnotationStore
    from cvlib.annotate.prelabel import prelabel, progress_writer

    store = AnnotationStore(args.db, getattr(args, "files_dir", None))
    out = prelabel(store, args.dataset, args.recipe, args.weights, args.conf, args.mode, args.iou, args.device,
                   args.set, progress_writer(args.progress), video_step=args.video_step, item=args.item,
                   frame=args.frame, direction=args.direction, stretch=args.stretch)
    text = json.dumps(out, indent=2)
    if args.save:
        Path(args.save).write_text(text, encoding="utf-8")
    print(text)
    return 0


def _training_notes(job: Any, snap: dict[str, Any], weights: str | None) -> list[str]:
    """What a training on one's own images starts from, and a batch that does not fit them."""
    from cvlib.compare import PAPER_FILE, published_weights
    from cvlib.core.config import load_recipe

    r = load_recipe(job.recipe, list(job.overrides or []))
    start = r.get("pretrained")
    start = (start.get("source") or start.get("path")) if isinstance(start, dict) else start
    known = published_weights(Path(job.recipe).stem, PAPER_FILE)
    out = []
    if weights or start:
        out.append(f"starts from {weights or start}")
    else:
        out.append("starts from random weights" + (f"; for the published ones add --weights {known}" if known else ""))
    train, val = (Path(snap["path"]) / f"{part}.json" for part in ("train", "val"))
    if train.is_file() and val.is_file() and train.read_bytes() == val.read_bytes():
        out.append("warning: nothing is held out (a single finished file, or --val 0): validation uses the training "
                   "data, so its scores are too high to compare")
    images, batch = (snap.get("counts") or {}).get("train"), (r.get("train") or {}).get("batch")
    images = images.get("images") if isinstance(images, dict) else images
    if isinstance(images, int) and isinstance(batch, int) and 0 < images < batch:
        out.append(f"note: a batch of {batch} is more than the {images} training images; "
                   f"set one with --set train.batch={max(images // 8, 1)}")
    return out


def _print_agreement(rep: dict[str, Any]) -> None:
    def part(v: float | None) -> str:
        return "-" if v is None else f"{v:.3f}"

    print(f"{rep['first']['name']} and {rep['second']['name']}: {rep['items']} files compared"
          + (f", {rep['waiting']} not finished on both sides" if rep["waiting"] else "")
          + (f", {rep['unshared']} without a part that both labelled" if rep["unshared"] else ""))
    if c := rep["classes"]:
        print(f"same class {part(c['same'])}, kappa {part(c['kappa'])}")
    if c := rep["pixels"]:
        print(f"same class of pixels {part(c['same'])}, kappa {part(c['kappa'])}, mIoU {part(c['miou'])}")
    if c := rep["shapes"]:
        print(f"shapes: {c['first']} and {c['second']}, {c['paired']} pairs (IoU {c['iou']:g} or more); "
              f"F1 {part(c['f1'])}, mean IoU of the pairs {part(c['overlap'])}")
        for key, what in (("texts", "same text"), ("points", "keypoints close together")):
            if c[key] is not None:
                print(f"{what} {part(c[key])}")
    if rep["pairs"]:
        print("most frequent differences (first, second; '-': only one side has something there):")
        for p in rep["pairs"][:10]:
            print(f"  {p['first']} / {p['second']}: {p['count']}")
    worst = [f for f in rep["files"] if f["score"] < 1][:10]
    if worst:
        print("files that agree least (score, item of the first, item of the second):")
        for f in worst:
            print(f"  {f['score']:.3f}  {f['first']}  {f['second']}  {f['name']}")


def cmd_annotate(args: argparse.Namespace) -> int:
    from cvlib.annotate import AnnotationStore
    from cvlib.annotate.folders import import_class_folders
    from cvlib.annotate.formats import export, import_annotations, read_bundle
    from cvlib.annotate.store import CLASS_TASKS

    store = AnnotationStore(args.db)
    if args.action == "ls":
        for p in store.list_projects():
            what = f"{len(p['tags'])} classes" if p.get("task") in CLASS_TASKS else f"{len(p['labels'])} labels"
            print(f"project {p['id']}: {p['name']} [{p.get('task', 'detect')}] ({what}, {p['items']} items)")
            for d in p["datasets"]:
                print(f"  dataset {d['id']}: {d['name']}")
    elif args.action == "new":
        sk = args.skeleton
        if sk and Path(sk).is_file():  # a skeleton JSON (cvlib dict or COCO category) instead of a template name
            sk = json.loads(Path(sk).read_text(encoding="utf-8"))
        if args.task in ("detect", "classify", "semantic_seg", "keypoint", "action", "rotated", "panoptic",
                         "video") and not (
                args.labels or args.stuff):
            raise ValueError(f"a project of the task {args.task} needs --labels")
        if args.stuff and args.task != "panoptic":
            raise ValueError("--stuff is for --task panoptic")
        labels = args.labels
        if args.task == "panoptic":
            labels = [{"name": n, "isthing": n in args.labels} for n in dict.fromkeys([*args.labels, *args.stuff])]
        p = store.create_project(args.name, labels, task=args.task, skeleton=sk)
        d = store.create_dataset(p["id"], args.dataset)
        print(f"project {p['id']}, dataset {d['id']}")
    elif args.action == "add-images":
        print(f"added {store.import_folder(args.dataset, args.folder)} images and videos")
    elif args.action == "import" and args.format == "pose":
        from cvlib.pipeline.pose import open_poses

        print(json.dumps(store.import_poses(args.dataset, open_poses(args.path), args.conf), indent=2))
    elif args.action == "import":
        mode = "append" if args.append else "replace"
        if args.format == "folders" and Path(args.path).is_dir():  # the pictures stay where they are
            res = import_class_folders(store, args.dataset, args.path, mode)
        else:
            res = import_annotations(store, args.dataset, args.format, read_bundle(args.path), mode=mode,
                                     polygons=args.polygons)
        if res.get("added"):
            print(f"added {res['added']} images and videos")
        print(f"imported {res['annotations']} annotations of {res['items']} items")
        if n := res.get("unmatched_count") or len(res.get("unmatched") or []):
            print(f"warning: {n} files of the annotations are not in the dataset, for example "
                  f"{', '.join(res['unmatched'][:3])}")
    elif args.action == "export":
        data, _ = export(store, args.dataset, args.format, None if args.all else ("done", "reviewed"), args.pending,
                         frame_step=args.frame_step)
        Path(args.output).write_bytes(data)
        print(f"wrote {args.output}")
    elif args.action == "snapshot":
        snap = store.snapshot(args.dataset, args.name, args.val, args.seed, args.frame_step, test_fraction=args.test,
                              group_by=args.group_by, also=args.also or ())
        print(json.dumps(snap, indent=2))
        print("train on it with: --set " + " ".join(store.snapshot_overrides(snap["id"])))
    elif args.action == "split":
        if args.part is not None or args.group is not None:
            part = "" if args.part == "auto" else args.part
            print(f"set {store.set_split(args.dataset, part, args.group, args.name)} items")
        info = store.split_info(args.dataset, args.group_by)
        print(", ".join(f"{k} {info[k]}" for k in ("train", "val", "test", "auto")) + f"; {info['groups']} groups")
        for g in info["largest"]:
            print(f"  {g['name']}: {g['items']} items")
    elif args.action == "assign":
        if args.names:
            names = [""] if args.names == ["-"] else args.names
            for who, n in store.assign(args.dataset, names, args.name, args.status, only_free=args.free).items():
                print(f"{who or 'nobody'}: {n} items")
        else:
            print(f"{'name':<24}{'assigned':>9}{'finished':>9}{'labelled':>9}{'reviewed':>9}")
            for p in store.people(args.dataset):
                print(f"{p['name'] or '(nobody)':<24}{p['assigned']:>9}{p['finished']:>9}{p['labeled']:>9}"
                      f"{p['reviewed']:>9}")
    elif args.action == "second":
        d = store.second_dataset(args.dataset, args.share, args.to, args.name, args.status, args.seed)
        print(f"dataset {d['id']}: {d['name']}, {d['items']} files without labels")
        print(f"compare when both are finished: cvlib annotate agree {args.dataset} {d['id']}")
    elif args.action == "agree":
        from cvlib.annotate.agreement import agreement

        rep = agreement(store, args.first, args.second, args.iou)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            _print_agreement(rep)
    elif args.action == "settle":
        from cvlib.annotate.agreement import agreement
        from cvlib.annotate.people import person

        files = [f for f in agreement(store, args.first, args.second)["files"]
                 if f["differs"] and not f["settled"] and (args.name or "") in f["name"]]
        for f in files:
            if args.take:
                if "job" in f:  # a video of an action project
                    store.settle_source(f["first"], f["second"], args.take, person(args.by))
                else:
                    store.settle(f["first"], f["second"], args.take)
                    store.sign([f["first"]], args.by, [])
            print(f"  {f['score']:6.1%}  {f['name']}")
        print(f"{len(files)} files settled with the labels of the {args.take}" if args.take else
              f"{len(files)} files are open; decide them one by one on the dataset page, or all with --take")
    elif args.action == "test":
        from cvlib.annotate.holdout import queue_test
        from cvlib.scheduler import Scheduler

        sch = Scheduler(args.db)
        job = queue_test(sch, sch.get(args.job))
        print(f"queued job {job.id}: {job.name}")
    elif args.action == "practice":
        from cvlib.annotate.practice import RECIPE, practice_dataset

        d = practice_dataset(store)
        print(f"dataset {d['id']}: {d['project']['name']}, {d['items']} images\n"
              f"train on it: cvlib annotate train {d['id']} {RECIPE}")
    elif args.action == "train":
        from cvlib.catalog import find_recipe
        from cvlib.scheduler import Scheduler

        recipe = find_recipe(args.recipe)
        if recipe is None:
            raise ValueError(f"no recipe {args.recipe}")
        snap = store.snapshot(args.dataset, args.name, args.val, args.seed, args.frame_step, test_fraction=args.test,
                              group_by=args.group_by, also=args.also or ())
        job = Scheduler(args.db).add(recipe, name=args.name or store.training_name(snap["id"], recipe), overrides=[
            *store.snapshot_overrides(snap["id"]), *(args.set or [])],
            extra_args=["--weights", args.weights] if args.weights else [])
        print(f"queued job {job.id}: {job.name} (snapshot {snap['id']})")
        for x in _training_notes(job, snap, args.weights):
            print(x)
        for w in getattr(job, "warnings", []):
            print(f"warning: {w}", file=sys.stderr)
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    import cv2
    import torch

    from cvlib.api import detector_from_recipe, load_pretrained
    from cvlib.core.config import load_recipe
    from cvlib.data.names import fill_num_classes, recipe_class_names
    from cvlib.data.transforms import resize_image
    from cvlib.engine.predictor import input_size, weights_spec
    from cvlib.imageio import imread, imwrite
    from cvlib.server.inference import detection_polygons
    from cvlib.tasks import recipe_task
    from cvlib.viz import draw_detections, video_writer

    recipe = load_recipe(args.recipe, args.set, getattr(args, "weights", None))
    if recipe_task(recipe).kit:
        from cvlib.kits.run import predict_command

        return predict_command(args, recipe)
    if recipe_task(recipe).sequence:
        print("error: an action model runs on the pose tracks of a video, not on images: use "
              "`cvlib pipeline template recognize-actions` and `cvlib pipeline run`", file=sys.stderr)
        return 2
    other = {"classify": _predict_classifier, "semantic_seg": _predict_segmenter,
             "keypoint": _predict_keypoints}.get(recipe_task(recipe).name)
    if other:
        return other(args)
    if args.num_classes is not None:
        recipe.setdefault("num_classes", args.num_classes)
    fill_num_classes(recipe)
    recipe["postprocess"] = {**recipe.get("postprocess", {}), "score_thr": args.conf}
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    det = detector_from_recipe(recipe, with_criterion=False).to(device).eval()
    if args.weights:
        print(f"weights: {load_pretrained(det, weights_spec(args.weights)).summary()}", file=sys.stderr)
    else:
        print("warning: no --weights given, the model is randomly initialised", file=sys.stderr)
    names = recipe_class_names(recipe)
    size = input_size(recipe)

    @torch.inference_mode()
    def run(frame):
        img, r = resize_image(frame, size, det.input_spec.resize, det.input_spec.resize_pad_value())
        x = torch.from_numpy(img).permute(2, 0, 1).float()[None].to(device)
        d = det.predict(x)[0].to("cpu").unresize(r)
        return d, detection_polygons(d, r, frame.shape[:2])

    src = Path(args.source)
    out = Path(args.output) if args.output else None
    records: list[dict] = []
    if src.suffix.lower() in VIDEO_SUFFIXES:
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            print(f"cannot read {src}", file=sys.stderr)
            return 1
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        writer = None
        idx, t0 = 0, time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            d, polys = run(frame)
            if out:
                if writer is None:
                    writer = video_writer(out, fps, (frame.shape[1], frame.shape[0]))
                writer.write(draw_detections(frame, d, names, polys))
            rec = {"frame": idx, "time": round(idx / fps, 3), "detections": _det_json(d, names, polys)}
            records.append(rec)
            if not args.save:
                print(json.dumps(rec))
            idx += 1
            if idx % 50 == 0 or idx == total:
                print(f"frame {idx}/{total or '?'} ({idx / (time.time() - t0):.1f} fps)", file=sys.stderr, flush=True)
        cap.release()
        if writer:
            writer.release()
    else:
        frame = imread(str(src))
        if frame is None:
            print(f"cannot read {src}", file=sys.stderr)
            return 1
        d, polys = run(frame)
        if out and not imwrite(str(out), draw_detections(frame, d, names, polys)):
            print(f"cannot write {out}", file=sys.stderr)
            return 1
        records.append({"detections": _det_json(d, names, polys)})
        print(json.dumps(records[0], indent=2))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps({"source": str(src), "class_names": names, "results": records}),
                                   encoding="utf-8")
        print(f"saved {args.save}", file=sys.stderr)
    return 0


def _det_json(d, names: list[str] | None = None, polygons: list | None = None) -> list[dict]:
    out = []
    for i, (b, s, lab) in enumerate(zip(d.boxes.tolist(), d.scores.tolist(), d.labels.tolist())):
        rec = {"box": [round(v, 1) for v in b], "score": round(s, 4), "label": int(lab)}
        if names and 0 <= int(lab) < len(names):
            rec["name"] = names[int(lab)]
        if polygons is not None:
            rec["polygon"] = polygons[i]
        out.append(rec)
    return out


def cmd_stream(args: argparse.Namespace) -> int:
    from cvlib.server.inference import InferenceService
    from cvlib.stream import LiveStream, VideoRecorder, source_kind

    if source_kind(args.source) == "file" and not Path(args.source).is_file():
        raise ValueError(f"no video file {args.source}")
    render = InferenceService(args.device).renderer(Path(args.recipe), args.weights, args.conf, args.set)
    video = VideoRecorder(args.output) if args.output else None
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    lines = open(args.save, "w", encoding="utf-8") if args.save else None  # noqa: SIM115  (closed below)
    start = 0.0

    def keep(n: int, at: float, image: Any, result: dict[str, Any]) -> None:
        nonlocal start
        start = start or at
        if video:
            video.add(at, image)
        if lines:
            lines.write(json.dumps({"frame": n, "time": round(at - start, 3), **result}) + "\n")
        if args.frames and s.frames >= args.frames:
            s.stop()

    s = LiveStream(args.source, lambda: render, {"recipe": args.recipe, "weights": args.weights}, args.loop, keep,
                   encode=False)
    t0 = shown = time.monotonic()
    s.start()
    try:
        while s.active:
            s.join(0.1)
            now = time.monotonic()
            if args.seconds and now - t0 >= args.seconds:
                s.stop()
            elif now - shown >= 2:
                shown, st = now, s.status()
                print(f"{st['state']}: {st['frames']} frames, {st.get('fps', 0)} fps, "
                      f"{(st.get('latency_ms') or {}).get('mean', '-')} ms, {st['skipped']} skipped", file=sys.stderr,
                      flush=True)
    except KeyboardInterrupt:
        s.stop()
    s.join(15)
    if video:
        video.close()
    if lines:
        lines.close()
    st = s.status()
    print(json.dumps(st, indent=2))
    if s.state == "failed":
        print(f"error: {s.error}", file=sys.stderr)
        return 1
    return 0


def cmd_weights(args: argparse.Namespace) -> int:
    from cvlib.weights.download import SOURCES, fetch

    if args.output and args.action != "merge":
        print(f"error: `cvlib weights {args.action}` writes no file of your choice", file=sys.stderr)
        return 2
    if args.action == "list":
        width = max(len(n) for n in SOURCES)
        for s in SOURCES.values():
            print(f"{s.name:<{width}} {s.license:<12} {s.url}")
        return 0
    if args.action == "merge":
        return _merge_weights(args)
    if args.name not in SOURCES:
        print(f"error: unknown weights '{args.name or ''}'; `cvlib weights list` shows the names", file=sys.stderr)
        return 2
    print(fetch(args.name))
    return 0


def _merge_weights(args: argparse.Namespace) -> int:
    """A checkpoint of a LoRA training as one with ordinary weights, for use outside cvlib."""
    import torch

    from cvlib.weights.convert import read_state_dict
    from cvlib.weights.legacy import read_checkpoint
    from cvlib.weights.lora import has_lora

    if not args.name or not args.output:
        print("error: cvlib weights merge RUN/best.pt MERGED.pt", file=sys.stderr)
        return 2
    path, out = Path(args.name), Path(args.output)
    if not path.is_file():
        print(f"error: there is no file {path}", file=sys.stderr)
        return 2
    if out.exists():
        print(f"error: {out} exists already", file=sys.stderr)
        return 2
    ckpt = read_checkpoint(path)
    if not isinstance(ckpt, dict) or not any(has_lora(s) for s in (ckpt, ckpt.get("model") or {})):
        print(f"error: {path} holds no LoRA layers: there is nothing to merge", file=sys.stderr)
        return 1
    state = read_state_dict(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state}, out)
    print(f"{out}: {len(state)} tensors, LoRA added to the weights")
    return 0


def cmd_modules(args: argparse.Namespace) -> int:
    from cvlib.custom.report import run

    lines, code = run(args)
    print("\n".join(lines))
    return code


def cmd_compare(args: argparse.Namespace) -> int:
    """Jobs and published models side by side: ``/compare`` of the terminal interface as text."""
    from cvlib.compare import Results
    from cvlib.fairness import markdown, report, write
    from cvlib.scheduler import Scheduler

    results = Results(Scheduler())
    papers = [m for m in args.model if m in results.paper]
    ids = []
    for m in args.model:
        if m not in papers:
            if not m.isdigit():
                raise ValueError(f"'{m}' is neither the number of a job nor a published model (benchmarks/paper.yaml)")
            results.sch.get(int(m))
            ids.append(int(m))
    rep = report(results, list(dict.fromkeys(ids)), list(dict.fromkeys(papers)), args.lang)
    print(write(rep, args.export).resolve() if args.export else markdown(rep))
    return 0


def cmd_study(args: argparse.Namespace) -> int:
    from cvlib.cli.study import run

    try:
        lines, code = run(args)
    except (KeyError, ValueError, OSError) as e:
        print(f"error: {e.args[0] if isinstance(e, KeyError) and e.args else e}", file=sys.stderr)
        return 2
    print("\n".join(lines))
    return code


def cmd_analyze(args: argparse.Namespace) -> int:
    from cvlib.cli.analyze import run

    print("\n".join(run(args, say=lambda text: print(text, flush=True))))
    return 0


def cmd_scene(args: argparse.Namespace) -> int:
    from cvlib.cli.scene import run

    print("\n".join(run(args, say=lambda text: print(text, flush=True))))
    return 0


def _fmt_time(t: float | None) -> str:
    return time.strftime("%m-%d %H:%M", time.localtime(t)) if t else "-"


def _parse_grid(entries: list[str]) -> dict[str, list[str]]:
    grid: dict[str, list[str]] = {}
    for e in entries:
        key, sep, values = e.partition("=")
        if not sep or not values:
            raise SystemExit(f"--grid expects key=v1,v2,...; got '{e}'")
        grid[key] = values.split(",")
    return grid


def cmd_queue(args: argparse.Namespace) -> int:
    from cvlib.scheduler import Scheduler

    cfg = _scheduler_config(args)
    sch = Scheduler(args.db, cfg)
    try:
        return _queue_action(args, sch, cfg)
    except (KeyError, ValueError, FileNotFoundError) as e:  # an unknown job, a refused job or grid
        print(f"error: {e.args[0] if isinstance(e, KeyError) and e.args else e}", file=sys.stderr)
        return 2


def _queue_action(args: argparse.Namespace, sch: Scheduler, cfg: SchedulerConfig) -> int:
    act = args.action
    if act == "add":
        if args.try_first:
            from cvlib.engine.trial import trial_apart

            if args.kind != "train":
                raise ValueError("--try goes with a training")
            result = trial_apart(args.recipe, args.set)
            for n in result["notes"]:
                print(f"note: {n}", file=sys.stderr)
            if not result["ok"]:
                raise ValueError(f"not queued, one batch did not go through: {result['problems'][0]['message']}")
        job = sch.add(args.recipe, kind=args.kind, name=args.name, gpus=args.gpus, priority=args.priority,
                      overrides=args.set, extra_args=args.extra, work_dir=args.work_dir)
        print(f"queued job {job.id} ({job.kind}, {job.gpus} GPU) -> {job.work_dir}")
        for w in getattr(job, "warnings", []):
            print(f"warning: {w}", file=sys.stderr)
    elif act == "sweep":
        sweep, jobs = sch.add_sweep(args.recipe, _parse_grid(args.grid), name=args.name, kind=args.kind,
                                    gpus=args.gpus, priority=args.priority, overrides=args.set,
                                    extra_args=args.extra)
        print(f"sweep {sweep.id}: queued {len(jobs)} jobs ({jobs[0].id}-{jobs[-1].id})")
    elif act == "ls":
        statuses = None if args.all else ("queued", "running", "pausing", "cancelling", "paused")
        jobs = sch.list(statuses)
        print(f"{'id':>5}  {'status':<10} {'kind':<7} {'gpu':<5} {'pri':>3}  {'created':<11} {'started':<11} name")
        for j in jobs:
            gpu = ",".join(map(str, j.gpu_ids)) if j.gpu_ids else str(j.gpus)
            print(f"{j.id:>5}  {j.status:<10} {j.kind:<7} {gpu:<5} {j.priority:>3}  {_fmt_time(j.created_at):<11} "
                  f"{_fmt_time(j.started_at):<11} {j.name}")
    elif act == "show":
        job = sch.get(args.job)
        print(json.dumps(job.to_dict(), indent=2, default=str))
        print("command:", " ".join(sch.command(job)))
    elif act == "log":
        path = Path(sch.get(args.job).work_dir) / "job.log"
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else []
        print("\n".join(lines[-args.lines:]))
    elif act in ("cancel", "pause", "resume"):
        job = getattr(sch, act)(args.job)
        print(f"job {job.id}: {job.status}")
    elif act == "priority":
        job = sch.set_priority(args.job, args.priority)
        print(f"job {job.id}: priority {job.priority}")
    elif act == "run":
        from cvlib.scheduler.service import SchedulerLock

        lock = SchedulerLock(args.db, "queue", _scheduler_settings(cfg))
        if not lock.acquire(wait=1.0):
            return _queue_is_run(args.db)
        print(f"scheduler: GPUs {cfg.gpus or 'none'} (reserved {cfg.reserved_gpus or 'none'}), "
              f"max CPU jobs {cfg.max_cpu_jobs}; Ctrl+C stops the scheduler, running jobs keep going")
        try:
            if args.once:
                sch.tick()
            else:
                while True:
                    sch.tick()
                    if args.exit_when_idle and not sch.list(("queued", "running", "pausing", "cancelling")):
                        break
                    time.sleep(args.interval)
        except KeyboardInterrupt:
            pass
        finally:
            lock.release()
    return 0


def _scheduler_config(args: argparse.Namespace) -> SchedulerConfig:
    from cvlib.scheduler.scheduler import SchedulerConfig, detect_gpus

    limit = None if args.ignore_others else args.others_mb
    return SchedulerConfig(gpus=detect_gpus(), reserved_gpus=[int(g) for g in (args.reserve or [])],
                           max_cpu_jobs=args.max_cpu_jobs, shared_gpu_mb=limit)


def _scheduler_settings(cfg: SchedulerConfig) -> dict[str, Any]:
    return {"gpus": cfg.gpus, "reserved": cfg.reserved_gpus, "max_cpu_jobs": cfg.max_cpu_jobs}


def _queue_is_run(db: str | None) -> int:
    from cvlib.scheduler.service import describe, status

    print(f"error: the queue is already run by {describe(status(db) or {})}", file=sys.stderr)
    return 2


def _warn_shared_home() -> None:
    from cvlib.home import cvlib_home, home_is_shared

    if home_is_shared():
        print(f"note: other users of this machine can read {cvlib_home()}; `chmod 700` keeps it to yourself",
              file=sys.stderr)


def cmd_daemon(args: argparse.Namespace) -> int:
    """The scheduler as a background service: it outlives the terminal that started it."""
    from cvlib.scheduler import service

    try:
        if args.action == "start":
            before = service.status(args.db)
            rest = [*(["--reserve", *args.reserve] if args.reserve else []), "--max-cpu-jobs", str(args.max_cpu_jobs),
                    *(["--ignore-others"] if args.ignore_others else []), "--others-mb", str(args.others_mb),
                    "--interval", str(args.interval)]
            info = before or service.start(args.db, rest)
            print(f"the queue is {'already ' if before else ''}run by {service.describe(info)}")
            _warn_shared_home()
            if service.logout_kills():
                print(f"note: {service.LOGOUT_HINT}", file=sys.stderr)
            return 0
        if args.action == "stop":
            print("stopped; running jobs keep going" if service.stop(args.db) else "no background service is running")
            return 0
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.action == "status":
        from cvlib.scheduler import Scheduler
        from cvlib.scheduler.scheduler import SchedulerConfig

        info = service.status(args.db)
        if info is None:
            print("nobody runs the queue; `cvlib daemon start` does")
        else:
            print(f"the queue is run by {service.describe(info)}, GPUs {info.get('gpus') or 'none'}"
                  + (f" (reserved {info['reserved']})" if info.get("reserved") else ""))
        counts = Scheduler(args.db, SchedulerConfig(gpus=[])).counts()
        print(", ".join(f"{n} {k}" for k, n in sorted(counts.items())) or "no jobs")
        return 0 if info else 3
    return _run_daemon(args)


def _run_daemon(args: argparse.Namespace) -> int:
    import signal

    from cvlib.scheduler import Scheduler
    from cvlib.scheduler.service import SchedulerLock, stop_requested

    cfg = _scheduler_config(args)
    lock = SchedulerLock(args.db, "daemon", _scheduler_settings(cfg))
    if not lock.acquire(wait=1.0):
        return _queue_is_run(args.db)
    ended = False

    def end(*_: Any) -> None:
        nonlocal ended
        ended = True

    signal.signal(signal.SIGTERM, end)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)  # the terminal it was started from closes
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} running the queue: GPUs {cfg.gpus or 'none'}, "
          f"max CPU jobs {cfg.max_cpu_jobs}", flush=True)
    try:
        sch, failed = Scheduler(args.db, cfg), ""
        while not ended and not stop_requested(args.db):
            try:
                sch.tick()
                failed = ""
            except Exception as e:  # noqa: BLE001  (one bad round, e.g. a full disk, must not end the service)
                if repr(e) != failed:  # not the same line every second
                    failed = repr(e)
                    with contextlib.suppress(OSError):  # its terminal may be gone
                        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} a round failed: {failed}", flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        lock.release()
    return 0


def cmd_tui(args: argparse.Namespace) -> int:
    try:
        from cvlib.tui import run
    except ImportError as e:
        if (e.name or "").split(".")[0] not in ("textual", "rich", "psutil"):
            raise
        print("the terminal interface needs the 'tui' extra (pip install -e \".[tui]\"): "
              f"{e}\n`cvlib --help` lists the commands", file=sys.stderr)
        return 1
    return run(args.db)


def _only_this_machine(host: str) -> bool:
    import ipaddress

    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def cmd_app(args: argparse.Namespace) -> int:
    from cvlib.app.hosts import AppError

    try:
        from cvlib.app.window import run

        return run(args.host, args.command or "", args.local)
    except AppError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def cmd_serve(args: argparse.Namespace) -> int:
    if args.for_app:
        from cvlib.app.server import serve_for_app

        return serve_for_app(args.port, args.db)
    print("starting cvlib (the first start can take some seconds)", file=sys.stderr, flush=True)
    try:
        import uvicorn

        from cvlib.server import ServerConfig, create_app
    except ImportError as e:
        print(f"the server needs the 'server' extra (pip install -e \".[server]\"): {e}", file=sys.stderr)
        return 1
    from cvlib.server.auth import server_token

    token = None if args.no_token else server_token()
    cfg = ServerConfig(db=args.db, scheduler=_scheduler_config(args), token=token, run_scheduler=not args.no_scheduler,
                       own_modules=args.own_modules or _only_this_machine(args.host),
                       browse_files=token is not None or _only_this_machine(args.host),
                       infer_device=args.infer_device, sam_variant=args.sam, sam_weights=args.sam_weights)
    if not cfg.own_modules:
        print("your own modules are off, because other machines can reach this server (--own-modules allows them)",
              file=sys.stderr)
    if token is None:
        print(f"warning: --no-token: everyone who can reach {args.host}:{args.port}, also other users of this machine, "
              "can start jobs", file=sys.stderr)
    _warn_shared_home()
    host = f"[{args.host}]" if ":" in args.host else "127.0.0.1" if args.host == "0.0.0.0" else args.host
    print(f"cvlib server on http://{host}:{args.port}/{f'?token={token}' if token else ''}\n"
          f"(API docs at /docs{'; the address holds your key: do not share it' if token else ''})", file=sys.stderr)
    app = create_app(cfg)

    class Server(uvicorn.Server):
        def handle_exit(self, sig: int, frame: Any) -> None:
            app.state.streams.stop_all()  # an open live picture would keep the server from ending
            super().handle_exit(sig, frame)

    Server(uvicorn.Config(app, host=args.host, port=args.port, log_level=args.log_level,
                          timeout_graceful_shutdown=5)).run()
    return 0


# ---------------------------------------------------------------------- pipelines and tracking
def _print_issues(issues) -> None:
    for i in issues:
        print(str(i), file=sys.stderr)


def cmd_pipeline(args: argparse.Namespace) -> int:
    from cvlib.pipeline.spec import PipelineError, PipelineSpec, validate

    if args.action == "nodes":
        import cvlib.pipeline.nodes  # noqa: F401
        from cvlib.core.registry import PIPELINE_NODES

        for e in PIPELINE_NODES:
            cls = e.obj
            ins = ", ".join(f"{k}:{p.type}{'' if p.required else '?'}" for k, p in cls.inputs.items())
            outs = ", ".join(f"{k}:{t}" for k, t in cls.outputs.items())
            print(f"{cls.type:20s} {cls.category:13s} in({ins}) out({outs})")
        return 0
    if args.action == "template":
        from cvlib.pipeline.templates import TEMPLATES, template

        if not args.name:
            for name, t in TEMPLATES.items():
                print(f"{name:18s} {t['description']}")
            return 0
        spec = template(args.name, video=args.video, images=args.images, recipe=args.recipe, weights=args.weights,
                        classifier_recipe=args.classifier_recipe, classifier_weights=args.classifier_weights,
                        keypoint_recipe=args.keypoint_recipe, keypoint_weights=args.keypoint_weights,
                        pose_path=args.poses, pose_job=args.pose_job, action_recipe=args.action_recipe,
                        action_weights=args.action_weights, tracker=args.tracker, ground_truth=args.ground_truth)
        text = spec.to_yaml()
        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")
            print(f"wrote {args.output}", file=sys.stderr)
        else:
            print(text)
        return 0
    try:
        spec = PipelineSpec.load(args.file, args.set)
    except PipelineError as e:
        _print_issues(e.issues)
        return 2
    if args.action == "validate":
        issues = validate(spec, deep=not args.shallow)
        _print_issues(issues)
        errors = [i for i in issues if i.level == "error"]
        print("valid" if not errors else f"{len(errors)} error(s)", file=sys.stderr)
        return 1 if errors else 0
    from cvlib.pipeline.runner import run_pipeline

    out = Path(args.out or Path("runs") / f"pipeline-{spec.name}")
    try:
        res = run_pipeline(spec, out, device=args.device, progress=args.progress, use_cache=not args.no_cache,
                           log=lambda m: print(m, file=sys.stderr, flush=True), source_file=args.file)
    except PipelineError as e:
        _print_issues(e.issues)
        return 2
    _print_run_summary(res)
    if args.save:
        Path(args.save).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return 0


def _print_run_summary(res: dict) -> None:
    g = res["timing"]["groups"]
    parts = [f"{k} {v['ms_per_frame']} ms/frame" for k, v in g.items() if v.get("ms_per_frame") is not None]
    print(f"{res['frames']} frames, {res['fps']} fps end to end; " + ", ".join(parts), file=sys.stderr)
    for nid, s in res["nodes"].items():
        ev = s.get("evaluation") if isinstance(s, dict) else None
        if ev:
            a = ev["all"]
            print(f"[{nid}] HOTA {a['HOTA']:.3f}  DetA {a['DetA']:.3f}  AssA {a['AssA']:.3f}  MOTA {a['MOTA']:.3f}  "
                  f"IDF1 {a['IDF1']:.3f}  IDSW {int(a['IDSW'])}  FP {int(a['CLR_FP'])}  FN {int(a['CLR_FN'])}  "
                  f"Frag {int(a['Frag'])}", file=sys.stderr)


def _tracker_params(items: list[str] | None) -> dict:
    from cvlib.core.config import parse_overrides

    return dict(parse_overrides(items))


def _mot_inputs(path: Path, kind: str) -> dict[str, Path]:
    """A MOT file, or a folder: ``<seq>/gt/gt.txt`` (ground truth) or ``<seq>.txt`` (predictions)."""
    if path.is_file():
        return {path.parent.parent.name if kind == "gt" and path.parent.name == "gt" else path.stem: path}
    out = {}
    for f in sorted(path.glob("*/gt/gt.txt")):
        out[f.parent.parent.name] = f
    if not out:
        out = {f.stem: f for f in sorted(path.glob("*.txt")) if not f.name.endswith(".errors.txt")}
    return out


def cmd_track(args: argparse.Namespace) -> int:
    if args.action == "synth":
        from cvlib.tracking.synthetic import SyntheticSequence, write_detection_dataset

        for seed in args.seeds:
            seq = SyntheticSequence(seed, frames=args.frames, width=args.width, height=args.height, fps=args.fps)
            video = seq.write(args.out, images=args.images)
            print(f"{video}  ({len(seq)} frames, {len(seq.objects)} objects; ground truth in "
                  f"{Path(args.out) / seq.name / 'gt' / 'gt.txt'})")
        if args.detection_dataset:
            for split, seeds in (("train", args.train_seeds), ("val", args.val_seeds)):
                ann = write_detection_dataset(Path(args.detection_dataset) / split, seeds, every=args.every,
                                              frames=args.frames, width=args.width, height=args.height)
                print(f"detection {split} set: {ann}")
        return 0
    if args.action == "eval":
        from cvlib.tracking.errors import analyze
        from cvlib.tracking.metrics import SUMMARY, evaluate
        from cvlib.tracking.mot import read_mot

        for what, path in (("ground truth", args.gt), ("predictions", args.pred)):
            if not Path(path).exists():
                print(f"no {what} at {path}", file=sys.stderr)
                return 1
        gts, preds = _mot_inputs(Path(args.gt), "gt"), _mot_inputs(Path(args.pred), "pred")
        if len(gts) == 1 and len(preds) == 1:
            preds = {next(iter(gts)): next(iter(preds.values()))}
        missing = [n for n in gts if n not in preds]
        if missing:
            print(f"no predictions for: {', '.join(missing)} (counted as all missed)", file=sys.stderr)
        if not gts:
            print("no ground truth found", file=sys.stderr)
            return 1
        g_list, p_list = [], []
        errors = {}
        from cvlib.tracking.mot import SequenceTracks

        for n in gts:
            g = read_mot(gts[n])
            p = read_mot(preds[n], g.frames) if n in preds else SequenceTracks(g.frames)
            g_list.append(g)
            p_list.append(p)
            errors[n] = analyze(g, p, class_names=args.classes)
        res = evaluate(g_list, p_list, args.classes)
        res["sequences"] = list(gts)
        a = res["all"]
        print("  ".join(f"{k} {a[k]:.4f}" if a[k] % 1 else f"{k} {int(a[k])}" for k in SUMMARY[:14]))
        for n, e in errors.items():
            print(f"{n}: " + ", ".join(f"{k} {v}" for k, v in e["counts"].items()))
        if args.save:
            Path(args.save).parent.mkdir(parents=True, exist_ok=True)
            Path(args.save).write_text(json.dumps({**res, "errors": errors}, indent=1), encoding="utf-8")
            print(f"saved {args.save}", file=sys.stderr)
        return 0
    from cvlib.pipeline.runner import run_pipeline
    from cvlib.pipeline.spec import PipelineError
    from cvlib.pipeline.templates import template

    if args.action == "run":
        spec = template("track-video-seg" if args.seg else "track-video", video=args.video, recipe=args.recipe,
                        weights=args.weights, job=args.job, conf=args.conf, tracker=args.tracker,
                        tracker_params=_tracker_params(args.param), ground_truth=args.gt, class_names=args.classes)
        if args.save_pipeline:
            spec.save(args.save_pipeline)
        out = Path(args.out or Path("runs") / f"track-{Path(args.video).stem}-{args.tracker}")
        try:
            res = run_pipeline(spec, out, device=args.device, use_cache=not args.no_cache, progress=args.progress,
                               log=lambda m: print(m, file=sys.stderr, flush=True))
        except PipelineError as e:
            _print_issues(e.issues)
            return 2
        _print_run_summary(res)
        print(f"outputs in {out / 'outputs'}", file=sys.stderr)
        return 0
    # compare: every detector x tracker combination on the same video (detections are cached)
    rows = []
    stems = [Path(m.partition("=")[0]).stem for m in args.model]
    for model in args.model:
        recipe, _, weights = model.partition("=")
        # one recipe with two checkpoints must not share an output folder or a row name
        name = Path(recipe).stem if stems.count(Path(recipe).stem) == 1 else f"{Path(recipe).stem}@{Path(weights).stem}"
        for tracker in args.tracker:
            spec = template("track-video-seg" if args.seg else "track-video", video=args.video, recipe=recipe,
                            weights=weights, conf=args.conf, tracker=tracker, ground_truth=args.gt,
                            class_names=args.classes)
            del spec.nodes["viz"], spec.nodes["video_out"]
            out = Path(args.out) / f"{name}-{tracker}"
            try:
                res = run_pipeline(spec, out, device=args.device, use_cache=not args.no_cache, log=lambda m: None)
            except PipelineError as e:
                _print_issues(e.issues)
                return 2
            ev = (res["nodes"]["mot"].get("evaluation") or {}).get("all", {})
            g = res["timing"]["groups"]
            rows.append({"model": name, "tracker": tracker, **{k: ev.get(k) for k in (
                "HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "CLR_FP", "CLR_FN", "Frag")},
                "detector_ms": (g.get("detector") or {}).get("ms_per_model_frame"),
                "tracker_ms": (g.get("tracker") or {}).get("ms_per_frame"), "fps": res["fps"],
                "cached": (g.get("detector") or {}).get("frames_cached", 0) > 0})
    keys = list(rows[0])
    print(" | ".join(keys))
    for r in rows:
        print(" | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values()))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "comparison.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


# the same lists as in cvlib.annotate, whose import takes a second (a test compares them)
PROJECT_TASKS = ("detect", "classify", "semantic_seg", "keypoint", "action", "rotated", "ocr", "anomaly", "panoptic",
                 "vos", "video")
FORMATS = ("coco", "yolo", "voc", "mot", "masks", "dota", "icdar", "mvtec", "davis", "folders")


def cmd_self(args: argparse.Namespace) -> int:
    from cvlib import __version__
    from cvlib import selfinstall as inst
    from cvlib.home import cvlib_home

    root = inst.current_root()
    state = inst.read_state(root) if root else None
    if args.self_cmd in (None, "info"):
        print(f"cvlib {__version__}\nprogram: {root or Path(sys.prefix)}\ndata:    {cvlib_home()}")
        if state:
            print(f"extras:  {', '.join(state.extras)}\nadded:   {', '.join(state.packages) or '-'}")
        else:
            print("Not set up by the installer: update it with the tool you installed it with.")
        return 0
    if root is None or state is None:
        print("error: this cvlib was not set up by the installer; use git, uv or pip to change it", file=sys.stderr)
        return 2
    try:
        if args.self_cmd == "add":
            inst.add(root, state, args.packages)
            print(f"added: {', '.join(args.packages)}")
        elif args.self_cmd == "remove":
            inst.drop(root, state, args.packages)
            print(f"removed: {', '.join(args.packages)}")
        elif args.self_cmd == "uninstall":
            return _uninstall(root, args.yes)
        elif args.self_cmd == "repair":
            if args.app is not None:
                state.extras = [e for e in state.extras if e != "app"] + (["app"] if args.app else [])
            state.torch = args.torch or state.torch
            kept = inst.kept_wheel(root, state.version)
            inst.update(root, state, version=state.version, wheel=str(kept) if kept else None)
            print(f"cvlib {state.version} is installed anew")
        elif inst.update(root, state, args.version, args.wheel):
            print(f"cvlib {state.version} is installed")
            _restart_service(root, state)
        else:
            print(f"cvlib {state.version} is the newest version")
    except inst.InstallError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _restart_service(root: Path, state: Any) -> None:
    """Hand the queue over to the new version. Running jobs go on with the files they started with."""
    import subprocess

    from cvlib.scheduler import service
    from cvlib.selfinstall import env_python

    info = service.status()
    if not info:
        return
    if info.get("kind") != "daemon":
        print(f"Restart {service.describe(info)} to use it.")
        return
    try:
        service.stop()
        subprocess.run([str(env_python(root, state.env)), "-m", "cvlib", "daemon", "start"], check=True,
                       stdin=subprocess.DEVNULL)
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        print(f"The background service could not be restarted ({e}); run: cvlib daemon start", file=sys.stderr)


def _uninstall(root: Path, yes: bool) -> int:
    from cvlib import selfinstall as inst
    from cvlib.home import cvlib_home
    from cvlib.scheduler import service

    home = cvlib_home().resolve()
    if home.is_relative_to(root.resolve()):
        raise ValueError(f"your data is inside the program's folder: move {home} away first")
    if info := service.status():
        from cvlib.scheduler import Scheduler

        busy = len(Scheduler().list(("running", "pausing", "cancelling"), limit=1000))
        if busy or info.get("kind") != "daemon":
            raise ValueError(f"{service.describe(info)} is at work ({busy} running jobs); stop it first")
    print(f"This removes {root}\nYour data stays: {home}")
    if not yes and input("Remove cvlib? [y/N] ").strip().lower() not in ("y", "yes"):
        print("nothing was removed")
        return 1
    service.stop()
    end = time.monotonic() + 5  # the service needs a moment to end
    while inst.in_use(root / "envs", others=True):
        if time.monotonic() > end:
            raise ValueError("cvlib is still open in another window; close it first")
        time.sleep(.2)
    if left := inst.uninstall(root):
        print("still in use, delete later: " + ", ".join(left), file=sys.stderr)
        return 1
    print(f"cvlib is removed. To delete the data as well, delete {home}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    from cvlib.scheduler.scheduler import JOB_KINDS

    p = argparse.ArgumentParser(prog="cvlib", description="Object detection reproduction and benchmark toolkit")
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("graph", help="validate a model graph and print its structure")
    g.add_argument("model")
    g.add_argument("--scale", default=None, help="scale preset, e.g. s / m / l")
    g.add_argument("--summary", action="store_true")
    g.set_defaults(func=cmd_graph)

    t = sub.add_parser("train", help="train from a recipe")
    t.add_argument("recipe")
    t.add_argument("--work-dir")
    t.add_argument("--weights", help="fine-tune from these instead of the recipe's pretrained weights: source name, "
                   "cvlib checkpoint, or path:converter")
    t.add_argument("--device")
    t.add_argument("--resume")
    t.add_argument("--set", nargs="*", help="override recipe values, e.g. train.batch=16")
    t.set_defaults(func=cmd_train)

    ty = sub.add_parser("try", help="send one batch through a training: wrong shapes, NaN and missing gradients")
    ty.add_argument("recipe")
    ty.add_argument("--set", nargs="+", default=[], metavar="key.path=value")
    ty.add_argument("--device", help="default: the CPU, so that no GPU is taken")
    ty.add_argument("--batch", type=int, help="samples (default 2; of an own experiment: as in the recipe)")
    ty.add_argument("--json", action="store_true", help="the result as JSON")
    ty.set_defaults(func=cmd_try)

    pv = sub.add_parser("preview", help="the pictures and labels that a training sends into the model")
    pv.add_argument("recipe")
    pv.add_argument("--set", nargs="+", default=[], metavar="key.path=value")
    pv.add_argument("--count", type=int, default=8, help="how many samples (default 8)")
    pv.add_argument("--output", help="one picture with all samples (default preview.png)")
    pv.add_argument("--json", action="store_true", help="the result as JSON, with the pictures in base64")
    pv.set_defaults(func=cmd_preview)

    e = sub.add_parser("eval", help="evaluate weights on the recipe's validation set")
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
    e.set_defaults(func=cmd_eval)

    ex = sub.add_parser("external", help="evaluate a model from outside cvlib: its predictions or its ONNX file")
    exs = ex.add_subparsers(dest="action", required=True)
    for action, what in (("run", "evaluate"), ("check", "only check the files, without a score")):
        a = exs.add_parser(action, help=what)
        a.add_argument("file", help="a description (.yaml), a result file or an .onnx file")
        a.add_argument("--task", choices=EXTERNAL_TASKS)
        a.add_argument("--scene", help="novel_view: the scene by name, or the scene.json of a snapshot")
        a.add_argument("--shape", help="shape: the real surface, or a folder of them")
        a.add_argument("--ann", help="annotation file of the evaluation data")
        a.add_argument("--images", help="its image folder")
        a.add_argument("--masks", help="its mask folder (semantic segmentation)")
        a.add_argument("--root", help="evaluation data as a folder instead (classification, semantic segmentation)")
        a.add_argument("--name", help="name of the model in the record")
        a.add_argument("--set", nargs="*", help="further values of the description, e.g. labels=index")
        if action == "run":
            a.add_argument("--save", help="write a result record (JSON) here; it is marked as external")
            a.add_argument("--errors", action="store_true", help="print the error types of detections")
            a.add_argument("--limit", type=int, metavar="N", help="ONNX: a trial on N images")
            a.add_argument("--device", help="ONNX: cpu or cuda (default: the GPU if onnxruntime can use it)")
    a = exs.add_parser("template", help="print an example description")
    a.add_argument("task", choices=EXTERNAL_TASKS)
    a.add_argument("--onnx", action="store_true", help="for an ONNX file instead of predictions")
    ex.set_defaults(func=cmd_external)

    b = sub.add_parser("bench", help="measure parameters, GFLOPs and batch-1 latency (postprocess included)")
    b.add_argument("recipe")
    b.add_argument("--weights", help="optional weights; speed does not depend on them")
    b.add_argument("--size", type=int, help="square input size (default: recipe data.img_size)")
    b.add_argument("--device")
    b.add_argument("--half", action="store_true", help="FP16 on CUDA")
    b.add_argument("--warmup", type=int, default=100)
    b.add_argument("--iters", type=int, default=1000, help="timed iterations; 0 measures size only")
    b.add_argument("--save")
    b.add_argument("--name")
    b.add_argument("--set", nargs="*")
    b.set_defaults(func=cmd_bench)

    x = sub.add_parser("export", help="export a model to ONNX (needs the 'export' extra)")
    x.add_argument("recipe")
    x.add_argument("--weights")
    x.add_argument("--output", "-o", help="output .onnx path (default: <recipe>.onnx)")
    x.add_argument("--size", type=int, help="square input size (default: the recipe's)")
    x.add_argument("--batch", type=int, default=1)
    x.add_argument("--opset", type=int, default=18)
    x.add_argument("--dynamic", choices=["none", "batch", "size"], default="none",
                   help="input dimensions left free: batch, or size (batch, height and width)")
    x.add_argument("--check", action="store_true", help="compare onnxruntime against PyTorch")
    x.add_argument("--save", help="write the --check result as JSON")
    x.add_argument("--check-image", help="image for --check (default: noise; use an image for top-k detectors)")
    x.add_argument("--set", nargs="*")
    x.set_defaults(func=cmd_export)

    rp = sub.add_parser("report", help="build benchmark tables (Markdown) from result records")
    rp.add_argument("paths", nargs="+", help="result JSON files or directories")
    rp.add_argument("--output")
    rp.set_defaults(func=cmd_report)

    pr = sub.add_parser("predict", help="run inference on an image or video")
    pr.add_argument("recipe")
    pr.add_argument("source")
    pr.add_argument("--weights", help="source name, checkpoint or path:converter (default: random initialisation)")
    pr.add_argument("--output", help="annotated image / video")
    pr.add_argument("--save", help="write all detections (JSON) here instead of printing per-frame lines")
    pr.add_argument("--conf", type=float, default=0.3)
    pr.add_argument("--num-classes", type=int, help="if the recipe names none (default: as its data, else 80)")
    pr.add_argument("--boxes", help="keypoint models: boxes per image (COCO file, results list or {file: boxes})")
    pr.add_argument("--det-recipe", help="keypoint models: detector recipe that finds the boxes")
    pr.add_argument("--det-weights", help="keypoint models: detector weights")
    pr.add_argument("--kpt-conf", type=float, default=0.0, help="keypoint models: hide points below this confidence")
    pr.add_argument("--second", help="optical flow: the second image")
    pr.add_argument("--mask", help="video object segmentation: mask of the first frame (PNG, one value per object)")
    pr.add_argument("--device")
    pr.add_argument("--set", nargs="*")
    pr.set_defaults(func=cmd_predict)

    st = sub.add_parser("stream", help="run a model on a camera, a network stream or a video file as it plays")
    st.add_argument("source", help="camera number, rtsp:// or http:// address, or a video file")
    st.add_argument("recipe")
    st.add_argument("--weights", help="source name, checkpoint or path:converter (default: random initialisation)")
    st.add_argument("--conf", type=float, default=0.3)
    st.add_argument("--output", help="annotated video")
    st.add_argument("--save", help="results, one JSON object per line and picture")
    st.add_argument("--seconds", type=float, help="stop after this time")
    st.add_argument("--frames", type=int, help="stop after this many processed pictures")
    st.add_argument("--loop", action="store_true", help="start a video file over when it ends")
    st.add_argument("--device")
    st.add_argument("--set", nargs="*")
    st.set_defaults(func=cmd_stream)

    pl = sub.add_parser("prelabel", help="pre-label a dataset with a model, or analyse its errors")
    pl.add_argument("recipe")
    pl.add_argument("--dataset", type=int, required=True)
    pl.add_argument("--db", help="database file or SQLAlchemy URL (default $CVLIB_HOME/cvlib.db)")
    pl.add_argument("--files-dir", help="the annotation files folder (masks, uploads) of the server that queued the "
                                        "job (default: the one of the database)")
    pl.add_argument("--weights")
    pl.add_argument("--conf", type=float, default=0.3)
    pl.add_argument("--mode", default="unlabeled", choices=["unlabeled", "all", "analyze"],
                    help="unlabeled / all unfinished items get pending boxes; analyze marks FP / FN on finished items")
    pl.add_argument("--iou", type=float, default=0.5, help="IoU for matching in analyze mode")
    pl.add_argument("--video-step", type=int, default=5, help="videos: run the model every n-th frame")
    pl.add_argument("--stretch", type=float, default=0.0, metavar="SECONDS",
                    help="video classification: judge pieces of this length and suggest segments, not one class")
    pl.add_argument("--item", type=int, help="video objects: only this video; its masks are carried on from --frame")
    pl.add_argument("--frame", type=int, help="video objects: a confirmed frame of --item, counted from 0")
    pl.add_argument("--direction", choices=["forward", "backward", "both"], default="forward",
                    help="video objects: from --frame to the end, to the beginning, or both")
    pl.add_argument("--device")
    pl.add_argument("--progress", help="append progress lines to this metrics.jsonl")
    pl.add_argument("--save", help="write the summary (JSON) here")
    pl.add_argument("--set", nargs="*")
    pl.set_defaults(func=cmd_prelabel)

    an = sub.add_parser("annotate", help="annotation projects from the command line")
    ans = an.add_subparsers(dest="action", required=True)
    an.add_argument("--db", help="database file or SQLAlchemy URL (default $CVLIB_HOME/cvlib.db)")
    ans.add_parser("ls", help="list projects and datasets")
    a = ans.add_parser("new", help="create a project with a first dataset")
    a.add_argument("name")
    a.add_argument("--labels", nargs="+", default=[],
                   help="box labels, or the classes with --task classify / video / semantic_seg / panoptic, the kinds "
                        "of defects with anomaly, or the one object category with keypoint; ocr and vos need none")
    a.add_argument("--stuff", nargs="+", default=[],
                   help="panoptic: classes without single objects (sky, road); --labels are the countable things")
    a.add_argument("--task", default="detect", choices=PROJECT_TASKS,
                   help="classify: one class per image (the labels become the project's image classes); "
                        "semantic_seg: one class per pixel (paint 'background' as a class of its own); "
                        "keypoint: boxed instances with the keypoints of --skeleton; "
                        "action: time segments of pose tracks (labelled in the GUI on a tracking job); "
                        "rotated: boxes with an angle; ocr: boxes with a text; anomaly: good and defective "
                        "images; panoptic: a class and an object per pixel; vos: masks of objects in videos; "
                        "video: one class per video")
    a.add_argument("--skeleton", help="keypoint projects: a template (coco_person, kite5) or a skeleton JSON file")
    a.add_argument("--dataset", default="default")
    a = ans.add_parser("add-images", help="register the images and videos of a folder (files are not copied)")
    a.add_argument("dataset", type=int)
    a.add_argument("folder")
    a = ans.add_parser("import", help="import annotations from files into existing items")
    a.add_argument("dataset", type=int)
    a.add_argument("path", help="file, folder or zip")
    a.add_argument("--format", required=True, choices=[*FORMATS, "pose"],
                   help="pose: the poses.jsonl of a track-keypoints run, as points to review in a keypoint dataset")
    a.add_argument("--conf", type=float, default=0.2, help="pose: points below this score stay unlabelled")
    a.add_argument("--append", action="store_true")
    a.add_argument("--polygons", action="store_true", help="COCO: keep single-polygon segmentations as polygons")
    a = ans.add_parser("export", help="export finished items")
    a.add_argument("dataset", type=int)
    a.add_argument("output")
    a.add_argument("--format", default="coco", choices=[*FORMATS, "pose"],
                   help="mot: MOTChallenge ground truth of the video tracks; pose: a zip with the poses.jsonl of "
                        "corrected videos, for recognize-actions --poses")
    a.add_argument("--pending", action="store_true", help="also predictions nobody reviewed yet")
    a.add_argument("--all", action="store_true", help="every item, not only done / reviewed ones")
    a.add_argument("--frame-step", type=int, default=1, help="videos: every n-th frame a track covers")
    a = ans.add_parser("snapshot", help="freeze finished items into train / val COCO files")
    a.add_argument("dataset", type=int)
    a.add_argument("--also", type=int, nargs="+", metavar="DATASET", help="further datasets of the same project")
    a.add_argument("--name")
    a.add_argument("--val", type=float, default=0.2)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--frame-step", type=int, default=5, help="videos: every n-th frame a track covers")
    a.add_argument("--test", type=float, default=0.0, help="share held out for the test, which no training sees")
    a.add_argument("--group-by", choices=["folder", "name"], default="",
                   help="keep the files of a folder, or of names that differ only in the number at the end, together")
    a = ans.add_parser("split", help="show or fix which items are for training, validation and test")
    a.add_argument("dataset", type=int)
    a.add_argument("part", nargs="?", choices=["train", "val", "test", "auto"], help="auto: snapshots decide")
    a.add_argument("--name", help="only the items whose name contains this")
    a.add_argument("--group", help="keep the items together under this name; '' takes them out of their group")
    a.add_argument("--group-by", choices=["folder", "name"], default="", help="show the groups this makes")
    a = ans.add_parser("assign", help="show who labels what, or give the items to people")
    a.add_argument("dataset", type=int)
    a.add_argument("names", nargs="*", help="several people get equal shares; '-' takes the items from everyone")
    a.add_argument("--name", help="only the items whose name contains this")
    a.add_argument("--status", help="only items with one of these statuses, comma-separated: unlabeled,in_progress")
    a.add_argument("--free", action="store_true", help="only items that nobody has yet")
    a = ans.add_parser("second", help="make a dataset with some of the files, unlabelled, for a second person")
    a.add_argument("dataset", type=int)
    a.add_argument("--share", type=float, default=0.1, help="share of the files, drawn at random")
    a.add_argument("--to", default="", help="who labels it")
    a.add_argument("--name", help="name of the new dataset")
    a.add_argument("--status", help="only items with one of these statuses, comma-separated: done,reviewed")
    a.add_argument("--seed", type=int, default=0)
    a = ans.add_parser("agree", help="how well two datasets of the same files agree")
    a.add_argument("first", type=int)
    a.add_argument("second", type=int)
    a.add_argument("--iou", type=float, default=0.5, help="overlap from which two shapes are the same object")
    a.add_argument("--json", action="store_true")
    a = ans.add_parser("settle", help="one version out of two people's labels, written into the first dataset")
    a.add_argument("first", type=int)
    a.add_argument("second", type=int)
    a.add_argument("--take", choices=["first", "second"], help="whose labels count for all files that differ")
    a.add_argument("--name", help="only files whose name contains this")
    a.add_argument("--by", help="your name, written down as the reviewer")
    a = ans.add_parser("test", help="score a finished training on the test part of its snapshot")
    a.add_argument("job", type=int)
    ans.add_parser("practice", help="make a small labelled dataset of coloured shapes to try things with")
    a = ans.add_parser("train", help="freeze finished items and queue a training on them")
    a.add_argument("dataset", type=int)
    a.add_argument("recipe", help="name or file of a recipe; its data paths and classes are replaced")
    a.add_argument("--also", type=int, nargs="+", metavar="DATASET", help="further datasets of the same project")
    a.add_argument("--name")
    a.add_argument("--val", type=float, default=0.2, help="share of the images kept for validation")
    a.add_argument("--test", type=float, default=0.0, help="share held out for the test; see 'annotate test'")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--group-by", choices=["folder", "name"], default="",
                   help="keep the files of a folder, or of names that differ only in the number at the end, together")
    a.add_argument("--weights", help="start weights")
    a.add_argument("--frame-step", type=int, default=5, help="videos: every n-th frame a track covers")
    a.add_argument("--set", nargs="*", help="override recipe values, e.g. schedule.epochs=20")
    an.set_defaults(func=cmd_annotate)

    w = sub.add_parser("weights", help="list or download official weights; merge the LoRA layers of a checkpoint")
    w.add_argument("action", choices=["list", "fetch", "merge"])
    w.add_argument("name", nargs="?", help="fetch: a name of the list; merge: a checkpoint")
    w.add_argument("output", nargs="?", help="merge: the file to write")
    w.set_defaults(func=cmd_weights)

    from cvlib.custom.report import add_arguments

    own = sub.add_parser("modules", help="your own nn.Module classes as components: ls / add / rm / check / trust")
    add_arguments(own)
    own.set_defaults(func=cmd_modules)

    from cvlib.cli.study import add_arguments as study_arguments

    st = sub.add_parser("study", help="several seeds, ablations and their tables: ls / parts / check / add / show / "
                                      "table")
    study_arguments(st)
    st.set_defaults(func=cmd_study)

    cp = sub.add_parser("compare", help="finished jobs and published models side by side, and what differs")
    cp.add_argument("model", nargs="+", help="the number of a job, or a published model such as yolox_s_coco")
    cp.add_argument("--export", metavar="FILE", help="write it as .md or .csv instead of printing it")
    cp.add_argument("--lang", choices=["en", "zh-TW"], default="en")
    cp.set_defaults(func=cmd_compare)

    from cvlib.cli.analyze import add_arguments as analyze_arguments

    an = sub.add_parser("analyze", help="how models behave and what is in the data: robust / features / pictures / "
                                        "compare / explain / figure / explore / profile")
    analyze_arguments(an)
    an.set_defaults(func=cmd_analyze)

    from cvlib.cli.scene import add_arguments as scene_arguments

    sn = sub.add_parser("scene", help="photos with cameras (NeRF, Gaussian Splatting): ls / import / estimate / "
                                      "check / split / assign / second / agree / snapshot / export / show / rm")
    scene_arguments(sn)
    sn.set_defaults(func=cmd_scene)

    def others(a: argparse.ArgumentParser) -> None:
        a.add_argument("--others-mb", type=float, default=1000.0, metavar="MB",
                       help="a GPU on which programs outside cvlib hold more memory gets no job (default 1000)")
        a.add_argument("--ignore-others", action="store_true", help="give jobs also to GPUs that others use")

    q = sub.add_parser("queue", help="experiment queue: add / sweep / ls / show / log / cancel / pause / resume / "
                                        "priority / run",
                       epilog="add / sweep: arguments after `--` go to the job's cvlib command, e.g. "
                              "`cvlib queue add r.yaml --kind eval -- --weights yolox_s`")
    q.add_argument("--db", help="database file or SQLAlchemy URL (default $CVLIB_HOME/cvlib.db)")
    q.add_argument("--reserve", nargs="*", help="GPU ids the scheduler leaves free (run)")
    q.add_argument("--max-cpu-jobs", type=int, default=1, help="concurrent jobs without a GPU (run)")
    others(q)
    qs = q.add_subparsers(dest="action", required=True)
    for name in ("add", "sweep"):
        a = qs.add_parser(name, help="queue a job" if name == "add" else "queue one job per grid point")
        a.add_argument("recipe")
        a.add_argument("--kind", default="train", choices=list(JOB_KINDS))
        a.add_argument("--name")
        a.add_argument("--gpus", type=int, help="GPUs for the job (default 1 if the machine has any, else 0)")
        a.add_argument("--priority", type=int, help="higher runs first (default: train 0, others 10)")
        a.add_argument("--set", nargs="*", help="recipe overrides, e.g. train.batch=16")
        if name == "add":
            a.add_argument("--try", dest="try_first", action="store_true",
                           help="send one batch through the training before it is queued")
            a.add_argument("--work-dir")
        else:
            a.add_argument("--grid", nargs="+", required=True, help="key=v1,v2 ... (cartesian product)")
    ls = qs.add_parser("ls", help="list jobs (active ones unless --all)")
    ls.add_argument("--all", action="store_true", help="finished jobs too, not only waiting and running ones")
    for name in ("show", "log", "cancel", "pause", "resume"):
        a = qs.add_parser(name)
        a.add_argument("job", type=int)
        if name == "log":
            a.add_argument("-n", "--lines", type=int, default=50)
    a = qs.add_parser("priority", help="move a waiting job")
    a.add_argument("job", type=int)
    a.add_argument("priority", type=int, help="higher runs first")
    r = qs.add_parser("run", help="run the scheduler loop")
    r.add_argument("--interval", type=float, default=5.0)
    r.add_argument("--once", action="store_true", help="one scheduling round, then exit")
    r.add_argument("--exit-when-idle", action="store_true", help="stop when nothing is queued or running")
    q.set_defaults(func=cmd_queue)

    pp = sub.add_parser("pipeline", help="inference pipelines: run / validate / template / nodes")
    pps = pp.add_subparsers(dest="action", required=True)
    for name in ("run", "validate"):
        a = pps.add_parser(name)
        a.add_argument("file")
        a.add_argument("--set", nargs="*", help="overrides, e.g. nodes.tracker.params.track_thresh=0.6")
        if name == "run":
            a.add_argument("--out", help="run folder (default runs/pipeline-<name>)")
            a.add_argument("--device")
            a.add_argument("--progress", help="write progress lines (JSON) to this file")
            a.add_argument("--no-cache", action="store_true", help="do not read or write the detection cache")
            a.add_argument("--save", help="also write the run record to this file")
        else:
            a.add_argument("--shallow", action="store_true", help="do not open files or load checkpoints")
    a = pps.add_parser("template", help="list templates, or print one")
    a.add_argument("name", nargs="?")
    a.add_argument("-o", "--output")
    a.add_argument("--video")
    a.add_argument("--images", help="image file, folder or glob (image templates)")
    a.add_argument("--recipe", help="the model's recipe (the detector, when the template also classifies)")
    a.add_argument("--weights")
    a.add_argument("--classifier-recipe", help="detect-classify: the classifier's recipe")
    a.add_argument("--classifier-weights", help="detect-classify: the classifier's checkpoint")
    a.add_argument("--keypoint-recipe", help="detect-keypoints, track-keypoints: the keypoint model's recipe")
    a.add_argument("--keypoint-weights", help="detect-keypoints, track-keypoints: the keypoint model's checkpoint")
    a.add_argument("--poses", help="recognize-actions: the poses.jsonl of a finished track-keypoints run")
    a.add_argument("--pose-job", type=int, help="recognize-actions: the job that wrote the poses (instead of --poses)")
    a.add_argument("--action-recipe", help="recognize-actions: the action model's recipe")
    a.add_argument("--action-weights", help="recognize-actions: the action model's checkpoint")
    a.add_argument("--tracker", help="video templates: the tracker node type (bytetrack, sort)")
    a.add_argument("--ground-truth", help="video templates: a MOTChallenge gt.txt for the MOT output's metrics")
    pps.add_parser("nodes", help="list node types with their ports")
    pp.set_defaults(func=cmd_pipeline)

    tk = sub.add_parser("track", help="multi-object tracking: run / eval / compare / synth")
    tks = tk.add_subparsers(dest="action", required=True)
    for name in ("run", "compare"):
        a = tks.add_parser(name, help="track a video" if name == "run" else
                           "every detector x tracker combination on one video, with ground truth")
        a.add_argument("video")
        if name == "run":
            a.add_argument("--recipe")
            a.add_argument("--weights")
            a.add_argument("--job", type=int, help="use a finished training job's recipe and best.pt")
            a.add_argument("--tracker", default="bytetrack")
            a.add_argument("--param", nargs="*", help="tracker parameters, e.g. track_thresh=0.6")
            a.add_argument("--out")
            a.add_argument("--progress")
            a.add_argument("--save-pipeline", help="also save the pipeline it runs as YAML")
            a.add_argument("--gt", help="MOTChallenge ground truth, to evaluate")
        else:
            a.add_argument("--model", nargs="+", required=True, help="recipe=weights pairs")
            a.add_argument("--tracker", nargs="+", default=["sort", "bytetrack"])
            a.add_argument("--gt", required=True)
            a.add_argument("--out", required=True)
        a.add_argument("--seg", action="store_true", help="the model is an instance segmentation model")
        a.add_argument("--conf", type=float, help="detection confidence floor (default 0.05)")
        a.add_argument("--classes", nargs="*", help="class names (for reports)")
        a.add_argument("--device")
        a.add_argument("--no-cache", action="store_true")
    a = tks.add_parser("eval", help="evaluate MOTChallenge predictions against ground truth")
    a.add_argument("gt", help="gt.txt, or a folder with <seq>/gt/gt.txt")
    a.add_argument("pred", help="a prediction file, or a folder with <seq>.txt")
    a.add_argument("--classes", nargs="*")
    a.add_argument("--save")
    a = tks.add_parser("synth", help="write synthetic tracking videos with ground truth")
    a.add_argument("out")
    a.add_argument("--seeds", type=int, nargs="+", default=[0])
    a.add_argument("--frames", type=int, default=240)
    a.add_argument("--width", type=int, default=320)
    a.add_argument("--height", type=int, default=240)
    a.add_argument("--fps", type=float, default=25.0)
    a.add_argument("--images", action="store_true", help="also write img1/ frames")
    a.add_argument("--detection-dataset", help="also write a COCO detection training set here")
    a.add_argument("--train-seeds", type=int, nargs="+", default=list(range(100, 110)))
    a.add_argument("--val-seeds", type=int, nargs="+", default=[110, 111])
    a.add_argument("--every", type=int, default=4, help="every n-th frame goes into the training set")
    tk.set_defaults(func=cmd_track)

    dm = sub.add_parser("daemon", help="the queue as a background service: start / stop / status / run")
    dm.add_argument("--db", help="database file or SQLAlchemy URL (default $CVLIB_HOME/cvlib.db)")
    dms = dm.add_subparsers(dest="action", required=True)
    for name, text in (("start", "start it and return; it outlives this terminal"),
                       ("run", "the service itself, in the foreground")):
        a = dms.add_parser(name, help=text)
        a.add_argument("--reserve", nargs="*", help="GPU ids the scheduler leaves free")
        a.add_argument("--max-cpu-jobs", type=int, default=1, help="concurrent jobs without a GPU")
        others(a)
        a.add_argument("--interval", type=float, default=1.0, help="seconds between scheduling rounds")
    dms.add_parser("stop", help="end it; running jobs keep going and the next scheduler takes them over")
    dms.add_parser("status", help="who runs the queue, and the number of jobs (exit code 3: nobody)")
    dm.set_defaults(func=cmd_daemon)

    ui = sub.add_parser("ui", help="the terminal interface (also: `cvlib` alone)")
    ui.add_argument("--db", help="database file or SQLAlchemy URL (default $CVLIB_HOME/cvlib.db)")
    ui.set_defaults(func=cmd_tui)

    me = sub.add_parser("self", help="this installation: info / update / add / remove / repair / uninstall")
    mes = me.add_subparsers(dest="self_cmd")
    mes.add_parser("info", help="version, folders and packages")
    a = mes.add_parser("update", help="install the newest release beside this one, then switch to it")
    a.add_argument("--version", help="this release instead of the newest")
    a.add_argument("--wheel", help="this wheel file instead of a release")
    a = mes.add_parser("add", help="add Python packages for your own modules, e.g. timm; an update keeps them")
    a.add_argument("packages", nargs="+")
    a = mes.add_parser("remove", help="remove packages that you added")
    a.add_argument("packages", nargs="+")
    a = mes.add_parser("repair", help="build the environment anew with the same version and packages")
    a.add_argument("--app", action=argparse.BooleanOptionalAction, help="with or without the desktop app")
    a.add_argument("--torch", metavar="BACKEND", help="another PyTorch build: auto, cpu, cu126, ...")
    a = mes.add_parser("uninstall", help="remove cvlib; your data, runs and weights stay")
    a.add_argument("--yes", action="store_true", help="do not ask")
    me.set_defaults(func=cmd_self)

    ap = sub.add_parser("app", help="open the graphical interface in a window, for this computer or another one (SSH)")
    ap.add_argument("host", nargs="?", help="user@host, user@host:port or a name from ~/.ssh/config")
    ap.add_argument("--command", metavar="CMD", help="how cvlib is started there, e.g. '~/cvlib/.venv/bin/cvlib'")
    ap.add_argument("--local", action="store_true", help="this computer, without the start page")
    ap.set_defaults(func=cmd_app)

    sv = sub.add_parser("serve", help="start the web server (API + GUI) with the scheduler")
    sv.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach it from other machines")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--db", help="database file or SQLAlchemy URL (default $CVLIB_HOME/cvlib.db)")
    sv.add_argument("--reserve", nargs="*", help="GPU ids the scheduler leaves free for GUI inference")
    sv.add_argument("--max-cpu-jobs", type=int, default=1)
    others(sv)
    sv.add_argument("--no-token", action="store_true", help="answer everyone who can reach the port, without a key")
    sv.add_argument("--own-modules", action="store_true",
                    help="run your own modules also when --host lets other machines in: whoever has the key can then "
                         "run any Python file of this machine")
    sv.add_argument("--for-app", action="store_true", help=argparse.SUPPRESS)  # started by `cvlib app`
    sv.add_argument("--no-scheduler", action="store_true", help="serve the API without starting jobs")
    sv.add_argument("--infer-device", help="device for GUI inference (default: cuda if available)")
    sv.add_argument("--sam", default="sam_vit_b", choices=["sam_vit_b", "sam_vit_l", "sam_vit_h"],
                    help="Segment Anything model of the mask editor's smart selection")
    sv.add_argument("--sam-weights", help="its official checkpoint file (default: ViT-B is downloaded on first use)")
    sv.add_argument("--log-level", default="info")
    sv.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    from cvlib.selfinstall import any_letters

    any_letters()
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if argv[:1] == ["queue"] and "--" in argv:  # `cvlib queue add ... -- <args for the job's command>`
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    if not argv and sys.stdin.isatty() and sys.stdout.isatty():
        argv = ["ui"]
    elif not argv:
        build_parser().print_help()
        return 0
    args = build_parser().parse_args(argv)
    args.extra = extra
    try:
        return int(args.func(args) or 0)
    except (ValueError, KeyError, FileNotFoundError, FileExistsError, NotADirectoryError, IsADirectoryError,
            PermissionError) as e:
        if not _is_wrong_input(e):
            raise
        print(f"error: {e.args[0] if isinstance(e, KeyError) and e.args else e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line interface: ``cvlib <command> ...``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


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
    from cvlib.engine.trainer import Trainer

    recipe = load_recipe(args.recipe, args.set)
    work_dir = Path(args.work_dir or Path("runs") / Path(args.recipe).stem)
    trainer = Trainer(recipe, work_dir, device=args.device, resume=args.resume)
    metrics = trainer.train()
    if metrics:
        print(json.dumps(metrics, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    import torch

    from cvlib.api import detector_from_recipe, load_pretrained
    from cvlib.core.config import load_recipe
    from cvlib.data import COCODetection, ValTransform, build_loader
    from cvlib.engine.evaluator import COCOEvaluator
    from cvlib.engine.precision import resolve_amp

    recipe = load_recipe(args.recipe, args.set)
    val = recipe["data"]["val"]
    from cvlib.detectors.base import InputSpec

    spec = InputSpec.from_cfg(recipe.get("input"))
    dataset = COCODetection(val["ann_file"], val["img_dir"],
                            ValTransform(recipe["data"].get("img_size", 640), spec.resize, spec.resize_pad_value()))
    recipe.setdefault("num_classes", dataset.num_classes)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    det = detector_from_recipe(recipe, with_criterion=False).to(device)
    report = load_pretrained(det, _weights_arg(args.weights))
    print(f"weights: {report.summary()}")
    loader = build_loader(dataset, args.batch, shuffle=False, num_workers=args.workers)
    amp = resolve_amp(args.amp, device)
    from cvlib.tasks import check_recipe, recipe_task

    errs, warns = check_recipe(recipe, "eval", scan_limit=None)
    for w in warns:
        print(f"WARNING: {w}", file=sys.stderr)
    if errs:
        print("error: " + "; ".join(errs), file=sys.stderr)
        return 2
    evaluator = COCOEvaluator(str(val["ann_file"]), dataset.cat_ids, recipe_task(recipe).iou_types)
    metrics = evaluator.evaluate(det, loader, device, amp)
    print(metrics.pop("_summary", ""))
    print(json.dumps(metrics, indent=2))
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
            "weights": args.weights, "dataset": Path(str(val["ann_file"])).stem, "metrics": metrics,
            "size": {"params": count_params(det.model), "gflops": round(count_flops(det, size) / 1e9, 2),
                     "input": size},
            "provenance": provenance(recipe, args.recipe),
            **({"errors": errors} if errors else {}),
        }
        print(f"saved {save_record(args.save, record)}", file=sys.stderr)
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    import torch

    from cvlib.api import detector_from_recipe, load_pretrained
    from cvlib.core.config import load_recipe
    from cvlib.engine.bench import count_flops, count_params, measure_speed
    from cvlib.engine.provenance import provenance
    from cvlib.engine.report import save_record

    recipe = load_recipe(args.recipe, args.set)
    recipe.pop("pretrained", None)
    recipe.setdefault("num_classes", 80)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    det = detector_from_recipe(recipe, with_criterion=False).to(device).eval()
    if args.weights:  # weights do not change speed, but a real model makes score-dependent NMS realistic
        print(f"weights: {load_pretrained(det, _weights_arg(args.weights)).summary()}", file=sys.stderr)
    size = args.size or (recipe.get("data") or {}).get("img_size", 640)
    stats = {"params": count_params(det.model), "gflops": round(count_flops(det, size) / 1e9, 2), "input": size}
    speed = measure_speed(det, size, args.warmup, args.iters, half=args.half).to_dict() if args.iters > 0 else None
    record = {"kind": "bench", "name": args.name or Path(args.recipe).stem, "recipe": str(args.recipe),
              "weights": args.weights, "size": stats, "speed": speed, "provenance": provenance(recipe, args.recipe)}
    print(json.dumps({"size": stats, "speed": speed}, indent=2))
    if args.save:
        print(f"saved {save_record(args.save, record)}", file=sys.stderr)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from cvlib.api import detector_from_recipe, load_pretrained
    from cvlib.core.config import load_recipe
    from cvlib.export.onnx import check_onnx, export_onnx

    recipe = load_recipe(args.recipe, args.set)
    recipe.pop("pretrained", None)
    det = detector_from_recipe(recipe, with_criterion=False).eval()
    if args.weights:
        print(f"weights: {load_pretrained(det, _weights_arg(args.weights)).summary()}", file=sys.stderr)
    else:
        print("warning: no --weights given, exporting random initialisation", file=sys.stderr)
    size = args.size or (recipe.get("data") or {}).get("img_size", 640)
    output = args.output or f"{Path(args.recipe).stem}.onnx"
    path = export_onnx(det, output, size, batch=args.batch, opset=args.opset)
    print(f"exported {path} (input images [{args.batch}, 3, {size}, {size}], BGR 0-255)")
    if args.check:
        diffs = check_onnx(det, path, size, image=args.check_image)
        print("onnxruntime max abs diff: " + ", ".join(f"{k}={v:.3g}" for k, v in diffs.items()))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from cvlib.engine.report import build_tables, load_records

    text = build_tables(load_records(args.paths))
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


def _weights_arg(value: str) -> dict:
    from cvlib.weights.convert import CONVERTERS
    from cvlib.weights.download import SOURCES

    if value in SOURCES:
        return {"source": value}
    # path:converter, but only for a known converter: a Windows path ("C:\\w\\x.pt") has a colon too
    path, _, converter = value.rpartition(":")
    if path and converter in CONVERTERS and not Path(value).exists():
        return {"path": path, "converter": converter}
    return {"path": value}


VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def _video_writer(path: Path, fps: float, size: tuple[int, int]):
    """H.264 when OpenCV has it (plays in browsers), else MPEG-4 Part 2."""
    import cv2

    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"cannot write video {path}")


def cmd_prelabel(args: argparse.Namespace) -> int:
    from cvlib.annotate import AnnotationStore
    from cvlib.annotate.prelabel import prelabel, progress_writer

    store = AnnotationStore(args.db)
    out = prelabel(store, args.dataset, args.recipe, args.weights, args.conf, args.mode, args.iou, args.device,
                   args.set, progress_writer(args.progress), video_step=args.video_step)
    text = json.dumps(out, indent=2)
    if args.save:
        Path(args.save).write_text(text, encoding="utf-8")
    print(text)
    return 0


def cmd_annotate(args: argparse.Namespace) -> int:
    from cvlib.annotate import AnnotationStore
    from cvlib.annotate.formats import export, import_annotations, read_bundle

    store = AnnotationStore(args.db)
    if args.action == "ls":
        for p in store.list_projects():
            print(f"project {p['id']}: {p['name']} ({len(p['labels'])} labels, {p['items']} items)")
            for d in p["datasets"]:
                print(f"  dataset {d['id']}: {d['name']}")
    elif args.action == "new":
        p = store.create_project(args.name, args.labels)
        d = store.create_dataset(p["id"], args.dataset)
        print(f"project {p['id']}, dataset {d['id']}")
    elif args.action == "add-images":
        print(f"added {store.import_folder(args.dataset, args.folder)} images and videos")
    elif args.action == "import":
        res = import_annotations(store, args.dataset, args.format, read_bundle(args.path),
                                 mode="append" if args.append else "replace", polygons=args.polygons)
        print(json.dumps(res, indent=2))
    elif args.action == "export":
        data, _ = export(store, args.dataset, args.format, statuses=None if args.all else ("done", "reviewed"),
                         frame_step=args.frame_step)
        Path(args.output).write_bytes(data)
        print(f"wrote {args.output}")
    elif args.action == "snapshot":
        snap = store.snapshot(args.dataset, args.name, args.val, args.seed, args.frame_step)
        print(json.dumps(snap, indent=2))
        print("train on it with: --set " + " ".join(store.snapshot_overrides(snap["id"])))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    import time

    import cv2
    import torch

    from cvlib.api import detector_from_recipe, load_pretrained
    from cvlib.core.config import load_recipe
    from cvlib.data.names import recipe_class_names
    from cvlib.data.transforms import resize_image
    from cvlib.server.inference import detection_polygons
    from cvlib.viz import draw_detections

    recipe = load_recipe(args.recipe, args.set)
    recipe.setdefault("num_classes", args.num_classes)
    recipe["postprocess"] = {**recipe.get("postprocess", {}), "score_thr": args.conf}
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    det = detector_from_recipe(recipe, with_criterion=False).to(device).eval()
    if args.weights:
        print(f"weights: {load_pretrained(det, _weights_arg(args.weights)).summary()}", file=sys.stderr)
    else:
        print("warning: no --weights given, the model is randomly initialised", file=sys.stderr)
    names = recipe_class_names(recipe)
    size = recipe["data"].get("img_size", 640) if "data" in recipe else 640
    size = (size, size) if isinstance(size, int) else tuple(size)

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
                    writer = _video_writer(out, fps, (frame.shape[1], frame.shape[0]))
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
        frame = cv2.imread(str(src))
        if frame is None:
            print(f"cannot read {src}", file=sys.stderr)
            return 1
        d, polys = run(frame)
        if out and not cv2.imwrite(str(out), draw_detections(frame, d, names, polys)):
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


def cmd_weights(args: argparse.Namespace) -> int:
    from cvlib.weights.download import SOURCES, fetch

    if args.action == "list":
        width = max(len(n) for n in SOURCES)
        for s in SOURCES.values():
            print(f"{s.name:<{width}} {s.license:<12} {s.url}")
        return 0
    print(fetch(args.name))
    return 0


def _fmt_time(t: float | None) -> str:
    import time as _time

    return _time.strftime("%m-%d %H:%M", _time.localtime(t)) if t else "-"


def _parse_grid(entries: list[str]) -> dict[str, list[str]]:
    grid: dict[str, list[str]] = {}
    for e in entries:
        key, sep, values = e.partition("=")
        if not sep or not values:
            raise SystemExit(f"--grid expects key=v1,v2,...; got '{e}'")
        grid[key] = values.split(",")
    return grid


def cmd_queue(args: argparse.Namespace) -> int:
    import time as _time

    from cvlib.scheduler import Scheduler
    from cvlib.scheduler.scheduler import SchedulerConfig, detect_gpus

    cfg = SchedulerConfig(gpus=detect_gpus(), reserved_gpus=[int(g) for g in (args.reserve or [])],
                          max_cpu_jobs=args.max_cpu_jobs)
    sch = Scheduler(args.db, cfg)
    act = args.action
    if act == "add":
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
    elif act == "run":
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
                    _time.sleep(args.interval)
        except KeyboardInterrupt:
            pass
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from cvlib.server import ServerConfig, create_app
    except ImportError as e:
        print(f"the server needs the 'server' extra (pip install -e \".[server]\"): {e}", file=sys.stderr)
        return 1
    from cvlib.scheduler.scheduler import SchedulerConfig, detect_gpus

    sched = SchedulerConfig(gpus=detect_gpus(), reserved_gpus=[int(g) for g in (args.reserve or [])],
                            max_cpu_jobs=args.max_cpu_jobs)
    cfg = ServerConfig(db=args.db, scheduler=sched, run_scheduler=not args.no_scheduler,
                       infer_device=args.infer_device)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("warning: the server has no authentication yet; anyone who can reach "
              f"{args.host}:{args.port} can start jobs", file=sys.stderr)
    print(f"cvlib server on http://{args.host}:{args.port} (API docs at /docs)", file=sys.stderr)
    uvicorn.run(create_app(cfg), host=args.host, port=args.port, log_level=args.log_level)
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
    t.add_argument("--device")
    t.add_argument("--resume")
    t.add_argument("--set", nargs="*", help="override recipe values, e.g. train.batch=16")
    t.set_defaults(func=cmd_train)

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
    e.add_argument("--errors", action="store_true",
                   help="also break AP50 down into error types (cls / loc / both / dupe / bkg / miss)")
    e.set_defaults(func=cmd_eval)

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

    x = sub.add_parser("export", help="export a detector to ONNX (needs the 'export' extra)")
    x.add_argument("recipe")
    x.add_argument("--weights")
    x.add_argument("--output", "-o", help="output .onnx path (default: <recipe>.onnx)")
    x.add_argument("--size", type=int, help="square input size (default: recipe data.img_size)")
    x.add_argument("--batch", type=int, default=1)
    x.add_argument("--opset", type=int, default=18)
    x.add_argument("--check", action="store_true", help="compare onnxruntime against PyTorch")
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
    pr.add_argument("--num-classes", type=int, default=80)
    pr.add_argument("--device")
    pr.add_argument("--set", nargs="*")
    pr.set_defaults(func=cmd_predict)

    pl = sub.add_parser("prelabel", help="pre-label a dataset with a model, or analyse its errors")
    pl.add_argument("recipe")
    pl.add_argument("--dataset", type=int, required=True)
    pl.add_argument("--db", help="database file or SQLAlchemy URL (default $CVLIB_HOME/cvlib.db)")
    pl.add_argument("--weights")
    pl.add_argument("--conf", type=float, default=0.3)
    pl.add_argument("--mode", default="unlabeled", choices=["unlabeled", "all", "analyze"],
                    help="unlabeled / all unfinished items get pending boxes; analyze marks FP / FN on finished items")
    pl.add_argument("--iou", type=float, default=0.5, help="IoU for matching in analyze mode")
    pl.add_argument("--video-step", type=int, default=5, help="videos: run the model every n-th frame")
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
    a.add_argument("--labels", nargs="+", required=True)
    a.add_argument("--dataset", default="default")
    a = ans.add_parser("add-images", help="register the images and videos of a folder (files are not copied)")
    a.add_argument("dataset", type=int)
    a.add_argument("folder")
    a = ans.add_parser("import", help="import COCO / YOLO / VOC annotations into existing items")
    a.add_argument("dataset", type=int)
    a.add_argument("path", help="file, folder or zip")
    a.add_argument("--format", required=True, choices=["coco", "yolo", "voc"])
    a.add_argument("--append", action="store_true")
    a.add_argument("--polygons", action="store_true", help="COCO: keep single-polygon segmentations as polygons")
    a = ans.add_parser("export", help="export finished items")
    a.add_argument("dataset", type=int)
    a.add_argument("output")
    a.add_argument("--format", default="coco", choices=["coco", "yolo", "voc", "mot"],
                   help="mot: MOTChallenge ground truth of the video tracks")
    a.add_argument("--all", action="store_true", help="every item, not only done / reviewed ones")
    a.add_argument("--frame-step", type=int, default=1, help="videos: every n-th frame a track covers")
    a = ans.add_parser("snapshot", help="freeze finished items into train / val COCO files")
    a.add_argument("dataset", type=int)
    a.add_argument("--name")
    a.add_argument("--val", type=float, default=0.2)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--frame-step", type=int, default=5, help="videos: every n-th frame a track covers")
    an.set_defaults(func=cmd_annotate)

    w = sub.add_parser("weights", help="list or download official weights")
    w.add_argument("action", choices=["list", "fetch"])
    w.add_argument("name", nargs="?")
    w.set_defaults(func=cmd_weights)

    q = sub.add_parser("queue", help="experiment queue: add / sweep / ls / show / log / cancel / pause / resume / run",
                       epilog="add / sweep: arguments after `--` go to the job's cvlib command, e.g. "
                              "`cvlib queue add r.yaml --kind eval -- --weights yolox_s`")
    q.add_argument("--db", help="database file or SQLAlchemy URL (default $CVLIB_HOME/cvlib.db)")
    q.add_argument("--reserve", nargs="*", help="GPU ids the scheduler leaves free (run)")
    q.add_argument("--max-cpu-jobs", type=int, default=1, help="concurrent jobs without a GPU (run)")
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
            a.add_argument("--work-dir")
        else:
            a.add_argument("--grid", nargs="+", required=True, help="key=v1,v2 ... (cartesian product)")
    ls = qs.add_parser("ls", help="list jobs (active ones unless --all)")
    ls.add_argument("--all", action="store_true")
    for name in ("show", "log", "cancel", "pause", "resume"):
        a = qs.add_parser(name)
        a.add_argument("job", type=int)
        if name == "log":
            a.add_argument("-n", "--lines", type=int, default=50)
    r = qs.add_parser("run", help="run the scheduler loop")
    r.add_argument("--interval", type=float, default=5.0)
    r.add_argument("--once", action="store_true", help="one scheduling round, then exit")
    r.add_argument("--exit-when-idle", action="store_true", help="stop when nothing is queued or running")
    q.set_defaults(func=cmd_queue)

    sv = sub.add_parser("serve", help="start the web server (API + GUI) with the scheduler")
    sv.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach it from other machines (no login yet)")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--db", help="database file or SQLAlchemy URL (default $CVLIB_HOME/cvlib.db)")
    sv.add_argument("--reserve", nargs="*", help="GPU ids the scheduler leaves free for GUI inference")
    sv.add_argument("--max-cpu-jobs", type=int, default=1)
    sv.add_argument("--no-scheduler", action="store_true", help="serve the API without starting jobs")
    sv.add_argument("--infer-device", help="device for GUI inference (default: cuda if available)")
    sv.add_argument("--log-level", default="info")
    sv.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if argv[:1] == ["queue"] and "--" in argv:  # `cvlib queue add ... -- <args for the job's command>`
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    args = build_parser().parse_args(argv)
    args.extra = extra
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

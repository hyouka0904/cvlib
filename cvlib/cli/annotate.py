"""``cvlib annotate`` and ``/data``: annotation projects without the pages."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cvlib.projects import CLASS_TASKS, EXPORT_FORMATS, PROJECT_TASKS

if TYPE_CHECKING:
    from cvlib.scheduler import Scheduler


@dataclass(frozen=True)
class Answer:
    lines: list[str]
    warnings: list[str] = field(default_factory=list)  # about the queued job
    job: int | None = None  # the job that was queued


def add_arguments(an: argparse.ArgumentParser) -> None:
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
    a.add_argument("--format", required=True, choices=EXPORT_FORMATS,
                   help="pose: the poses.jsonl of a track-keypoints run, as points to review in a keypoint dataset")
    a.add_argument("--conf", type=float, default=0.2, help="pose: points below this score stay unlabelled")
    a.add_argument("--append", action="store_true")
    a.add_argument("--polygons", action="store_true", help="COCO: keep single-polygon segmentations as polygons")
    a = ans.add_parser("export", help="export finished items")
    a.add_argument("dataset", type=int)
    a.add_argument("output")
    a.add_argument("--format", default="coco", choices=EXPORT_FORMATS,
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


def _json(value: Any) -> list[str]:
    return json.dumps(value, indent=2).splitlines()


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


def _agreement(rep: dict[str, Any]) -> list[str]:
    def part(v: float | None) -> str:
        return "-" if v is None else f"{v:.3f}"

    out = [f"{rep['first']['name']} and {rep['second']['name']}: {rep['items']} files compared"
           + (f", {rep['waiting']} not finished on both sides" if rep["waiting"] else "")
           + (f", {rep['unshared']} without a part that both labelled" if rep["unshared"] else "")]
    if c := rep["classes"]:
        out.append(f"same class {part(c['same'])}, kappa {part(c['kappa'])}")
    if c := rep["pixels"]:
        out.append(f"same class of pixels {part(c['same'])}, kappa {part(c['kappa'])}, mIoU {part(c['miou'])}")
    if c := rep["shapes"]:
        out.append(f"shapes: {c['first']} and {c['second']}, {c['paired']} pairs (IoU {c['iou']:g} or more); "
                   f"F1 {part(c['f1'])}, mean IoU of the pairs {part(c['overlap'])}")
        for key, what in (("texts", "same text"), ("points", "keypoints close together")):
            if c[key] is not None:
                out.append(f"{what} {part(c[key])}")
    if rep["pairs"]:
        out.append("most frequent differences (first, second; '-': only one side has something there):")
        for p in rep["pairs"][:10]:
            out.append(f"  {p['first']} / {p['second']}: {p['count']}")
    worst = [f for f in rep["files"] if f["score"] < 1][:10]
    if worst:
        out.append("files that agree least (score, item of the first, item of the second):")
        for f in worst:
            out.append(f"  {f['score']:.3f}  {f['first']}  {f['second']}  {f['name']}")
    return out


def run(args: argparse.Namespace, sch: Scheduler | None = None) -> Answer:
    """Do ``args.action``; ``ValueError`` and ``KeyError`` for what the user can put right. ``sch``: the queue for its
    jobs (default: that of ``args.db``)."""
    from cvlib.annotate import AnnotationStore
    from cvlib.annotate.folders import import_class_folders
    from cvlib.annotate.formats import export, import_annotations, read_bundle

    store = AnnotationStore(args.db)
    out: list[str] = []
    warnings: list[str] = []
    job = None
    if args.action == "ls":
        for p in store.list_projects():
            what = f"{len(p['tags'])} classes" if p.get("task") in CLASS_TASKS else f"{len(p['labels'])} labels"
            out.append(f"project {p['id']}: {p['name']} [{p.get('task', 'detect')}] ({what}, {p['items']} items)")
            for d in p["datasets"]:
                out.append(f"  dataset {d['id']}: {d['name']}")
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
        out.append(f"project {p['id']}, dataset {d['id']}")
    elif args.action == "add-images":
        out.append(f"added {store.import_folder(args.dataset, args.folder)} images and videos")
    elif args.action == "import" and args.format == "pose":
        from cvlib.pipeline.pose import open_poses

        out += _json(store.import_poses(args.dataset, open_poses(args.path), args.conf))
    elif args.action == "import":
        mode = "append" if args.append else "replace"
        if args.format == "folders" and Path(args.path).is_dir():  # the pictures stay where they are
            res = import_class_folders(store, args.dataset, args.path, mode)
        else:
            res = import_annotations(store, args.dataset, args.format, read_bundle(args.path), mode=mode,
                                     polygons=args.polygons)
        if res.get("added"):
            out.append(f"added {res['added']} images and videos")
        out.append(f"imported {res['annotations']} annotations of {res['items']} items")
        if n := res.get("unmatched_count") or len(res.get("unmatched") or []):
            out.append(f"warning: {n} files of the annotations are not in the dataset, for example "
                       f"{', '.join(res['unmatched'][:3])}")
    elif args.action == "export":
        data, _ = export(store, args.dataset, args.format, None if args.all else ("done", "reviewed"), args.pending,
                         frame_step=args.frame_step)
        Path(args.output).write_bytes(data)
        out.append(f"wrote {args.output}")
    elif args.action == "snapshot":
        snap = store.snapshot(args.dataset, args.name, args.val, args.seed, args.frame_step, test_fraction=args.test,
                              group_by=args.group_by, also=args.also or ())
        out += _json(snap)
        out.append("train on it with: --set " + " ".join(store.snapshot_overrides(snap["id"])))
    elif args.action == "split":
        if args.part is not None or args.group is not None:
            part = "" if args.part == "auto" else args.part
            out.append(f"set {store.set_split(args.dataset, part, args.group, args.name)} items")
        info = store.split_info(args.dataset, args.group_by)
        out.append(", ".join(f"{k} {info[k]}" for k in ("train", "val", "test", "auto")) + f"; {info['groups']} groups")
        for g in info["largest"]:
            out.append(f"  {g['name']}: {g['items']} items")
    elif args.action == "assign":
        if args.names:
            names = [""] if args.names == ["-"] else args.names
            for who, n in store.assign(args.dataset, names, args.name, args.status, only_free=args.free).items():
                out.append(f"{who or 'nobody'}: {n} items")
        else:
            out.append(f"{'name':<24}{'assigned':>9}{'finished':>9}{'labelled':>9}{'reviewed':>9}")
            for p in store.people(args.dataset):
                out.append(f"{p['name'] or '(nobody)':<24}{p['assigned']:>9}{p['finished']:>9}{p['labeled']:>9}"
                           f"{p['reviewed']:>9}")
    elif args.action == "second":
        d = store.second_dataset(args.dataset, args.share, args.to, args.name, args.status, args.seed)
        out.append(f"dataset {d['id']}: {d['name']}, {d['items']} files without labels")
        out.append(f"compare when both are finished: cvlib annotate agree {args.dataset} {d['id']}")
    elif args.action == "agree":
        from cvlib.annotate.agreement import agreement

        rep = agreement(store, args.first, args.second, args.iou)
        if args.json:
            out += _json(rep)
        else:
            out += _agreement(rep)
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
                    store.signed([f["first"]], args.by,
                                 lambda f=f: store.settle(f["first"], f["second"], args.take))
            out.append(f"  {f['score']:6.1%}  {f['name']}")
        out.append(f"{len(files)} files settled with the labels of the {args.take}" if args.take else
                   f"{len(files)} files are open; decide them one by one on the dataset page, or all with --take")
    elif args.action == "test":
        from cvlib.annotate.holdout import queue_test
        from cvlib.scheduler import Scheduler

        sch = sch or Scheduler(args.db)
        job = queue_test(sch, sch.get(args.job))
        out.append(f"queued job {job.id}: {job.name}")
    elif args.action == "practice":
        from cvlib.annotate.practice import practice_dataset
        from cvlib.projects import PRACTICE_RECIPE

        d = practice_dataset(store)
        out += [f"dataset {d['id']}: {d['project']['name']}, {d['items']} images",
                f"train on it: cvlib annotate train {d['id']} {PRACTICE_RECIPE}"]
    elif args.action == "train":
        from cvlib.annotate.queue import queue_training
        from cvlib.catalog import find_recipe
        from cvlib.scheduler import Scheduler

        recipe = find_recipe(args.recipe)
        if recipe is None:
            raise ValueError(f"no recipe {args.recipe}")
        snap = store.snapshot(args.dataset, args.name, args.val, args.seed, args.frame_step, test_fraction=args.test,
                              group_by=args.group_by, also=args.also or ())
        job = queue_training(store, sch or Scheduler(args.db), snap["id"], recipe, args.name, overrides=args.set,
                             weights=args.weights)
        out.append(f"queued job {job.id}: {job.name} (snapshot {snap['id']})")
        out += _training_notes(job, snap, args.weights)
        warnings = list(getattr(job, "warnings", []))
    return Answer(out, warnings, job.id if job else None)

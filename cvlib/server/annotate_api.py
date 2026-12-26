"""REST endpoints of the annotation tool, under ``/api/annotate``."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote, unquote

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from cvlib.annotate import AnnotationStore
from cvlib.annotate.agreement import agreement
from cvlib.annotate.folders import import_class_folders
from cvlib.annotate.formats import FORMATS, bundle_from_bytes, export, import_annotations
from cvlib.annotate.people import person
from cvlib.annotate.prelabel import MODES
from cvlib.annotate.prelabel_kits import KIT_TASKS, check_kit_model
from cvlib.annotate.shapes import mask_shape
from cvlib.annotate.store import CLASS_TASKS, ORDERS, cache_key
from cvlib.annotate.versions import Conflict, Watch
from cvlib.annotate.video import READER
from cvlib.engine.predictor import check_weights

THUMB_SIZES = (128, 256, 512)


class ProjectIn(BaseModel):
    name: str
    labels: list[dict[str, Any] | str] = Field(default_factory=list)
    tags: list[dict[str, Any] | str] = Field(default_factory=list)
    # "detect" (boxes, polygons, tracks), "classify" (one class per image; classes = tags) or "semantic_seg"
    # (a class mask per image; classes = labels)
    # or "keypoint" (boxed instances with the keypoints of the one label's skeleton)
    # or "action" (time segments of the tracks of pose-tracking jobs; classes = labels)
    # or "rotated" (boxes with an angle), "ocr" (boxes with a text), "anomaly" (labels = kinds of defects),
    # "panoptic" (labels with "isthing"), "vos" (object masks in videos, no labels) or "video" (one class per video;
    # classes = tags)
    task: str = "detect"
    skeleton: dict[str, Any] | str | None = None  # keypoint projects: a template name or a skeleton
    dataset: str | None = "default"  # create a first dataset with this name


class ProjectPatch(BaseModel):
    name: str | None = None
    labels: list[dict[str, Any]] | None = None
    tags: list[dict[str, Any]] | None = None


class NameIn(BaseModel):
    name: str


class FolderIn(BaseModel):
    path: str
    recursive: bool = True
    classes: bool = False  # of a classification project: the folder a picture or video lies in is its class


class SaveIn(BaseModel):
    annotations: list[dict[str, Any]]
    status: str | None = None


class PosesIn(BaseModel):
    job_id: int = Field(description="a finished pose-tracking job")
    node: str | None = Field(None, description="its keypoint output (default: the first)")
    sequences: list[str] | None = Field(None, description="only these videos (default: every one)")
    conf: float = Field(0.2, ge=0.0, le=1.0, description="points below stay unlabelled")


class TrackIn(BaseModel):
    track_id: int
    to: int = Field(ge=0)
    start: int = Field(0, ge=0, description="first frame of the change")
    end: int | None = Field(None, ge=0, description="last frame (default: the end of the video)")


class StatusIn(BaseModel):
    ids: list[int]
    status: str


class IdsIn(BaseModel):
    ids: list[int]


class PendingIn(BaseModel):
    accept: bool
    min_confidence: float = 0.0
    label_ids: list[int] | None = None
    item_ids: list[int] | None = None  # semantic segmentation: only these images


class AssistIn(BaseModel):
    """Prompts for SAM in image pixels: clicks ``[x, y, 1 = part of the object | 0 = not]`` and / or a box."""

    points: list[tuple[float, float, int]] = Field(default_factory=list, max_length=200)
    box: tuple[float, float, float, float] | None = None  # xyxy
    # "mask": the pixels; otherwise the object as a shape to edit, {"geometry": [...] or null, "score"}
    shape: Literal["mask", "bbox", "polygon", "rotated_box"] = "mask"
    frame: int = Field(0, ge=0)  # videos: which frame


class ResolveFramesIn(BaseModel):
    accept: bool
    start: int = Field(0, ge=0)
    end: int | None = Field(None, ge=0)  # the last frame, included; default: the end of the video


class SnapshotIn(BaseModel):
    name: str | None = None
    val_fraction: float = Field(0.2, ge=0.0, lt=1.0)
    seed: int = 0
    frame_step: int = Field(5, ge=1, le=10000)  # videos: every n-th frame a track covers
    include_partial: bool = False  # semantic segmentation: also images not done that have labelled pixels
    test_fraction: float = Field(0.0, ge=0.0, lt=1.0)  # held out from training and from the choice of best.pt
    group_by: str = ""  # "folder" | "name": what stays in one part
    also: list[int] = Field(default_factory=list, description="further datasets of the project that go into it")


class SettleIn(BaseModel):
    """Whose labels count for a file: all of one side, or the shapes with these ids of each."""

    other: int  # the item of the same file in the other dataset
    take: Literal["first", "second"] | dict[Literal["first", "second"], list[int]]


class SplitIn(BaseModel):
    """What to fix, for the items whose name contains ``q`` (or those of ``ids``)."""

    split: str | None = None  # train | val | test | "" (snapshots decide)
    group: str | None = None  # "" takes them out of their group
    q: str | None = None
    status: str | None = None
    ids: list[int] | None = None


class AssignIn(BaseModel):
    """Who shall label the items whose name contains ``q`` (or those of ``ids``); several names share them."""

    names: list[str] = Field(description="[\"\"] takes the items from everyone")
    q: str | None = None
    status: str | None = None
    ids: list[int] | None = None
    only_free: bool = Field(False, description="leave out items that are assigned already")


class SecondIn(BaseModel):
    """A share of the files, without labels, for a second person."""

    share: float = Field(0.1, gt=0, le=1)
    assignee: str = ""
    name: str | None = None
    status: str | None = Field(None, description="only items with one of these statuses, comma-separated")
    seed: int = 0


class TrainIn(BaseModel):
    recipe: str
    name: str | None = None
    gpus: int | None = Field(None, ge=0)
    overrides: list[str] = Field(default_factory=list)
    weights: str | None = None  # initial weights (fine-tuning), passed as --weights


class SegmentIn(BaseModel):
    track_id: int
    start_frame: int = Field(ge=0, description="0-based video frame; belongs to the segment")
    end_frame: int = Field(ge=0, description="0-based video frame; belongs to the segment")
    label_id: int


class NewSegmentIn(SegmentIn):
    job_id: int = Field(description="the finished pose-tracking job")
    node: str | None = Field(None, description="its keypoint output (default: the first)")
    sequence: str


class SourcePatch(BaseModel):
    group: str | None = Field(None, description="videos with the same text are one recording (one side of the split)")
    accept: bool = Field(False, description="keep the labels on the job's changed result")
    finished: bool | None = Field(None, description="whether every action of the video is labelled")


class SourcesIn(BaseModel):
    job_id: int
    node: str | None = None
    sequences: list[str] | None = None  # None: every video of the job


class PrelabelIn(BaseModel):
    recipe: str | None = None
    weights: str | None = None
    job_id: int | None = None  # use a finished train job: its recipe, overrides and best.pt
    conf: float = Field(0.3, ge=0.0, le=1.0)
    mode: str = "unlabeled"
    gpus: int | None = Field(None, ge=0)
    video_step: int = Field(5, ge=1)
    stretch: float = Field(0.0, ge=0.0, le=3600.0)  # video classification: judge pieces of so many seconds; 0 = whole
    # video objects: carry the masks of a confirmed frame of one video on; without a recipe with the published model
    item_id: int | None = None
    frame: int | None = Field(None, ge=0)
    direction: Literal["forward", "backward", "both"] = "forward"


def _safe_name(name: str | None) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(name or "file").name)[-80:] or "file"


def _check_outlines(counts: dict[str, Any], recipe: Path) -> None:
    """An instance segmentation model learns nothing about masks from boxes."""
    from cvlib.core.config import load_recipe
    from cvlib.tasks import recipe_task

    parts = [p for p in counts.values() if isinstance(p, dict) and "polygons" in p]
    if parts and not any(p["polygons"] for p in parts) and recipe_task(load_recipe(recipe)).name == "instance_seg":
        raise ValueError(f"'{recipe.stem}' learns the outlines of objects, and this snapshot has only boxes: draw "
                         "polygons, or import the labels again and keep their outlines")


def _check_prelabel_model(project: dict[str, Any], recipe: Path, overrides: list[str], weights: str | None) -> None:
    """Refuse, before queueing, a model that cannot pre-label this project: a detector for a classification
    project or the reverse, a classifier without weights, or a classifier whose classes the project lacks."""
    from cvlib.annotate.prelabel import classifier_mapping
    from cvlib.core.config import load_recipe
    from cvlib.data.classification import ClassMapError
    from cvlib.engine.predictor import resolve_classes
    from cvlib.tasks import recipe_task

    try:
        rec = load_recipe(recipe, overrides)
        task = recipe_task(rec)
    except Exception as e:  # noqa: BLE001  (the job would fail the same way: say it now)
        raise HTTPException(422, f"cannot read recipe {recipe}: {e}") from None
    if project["task"] in KIT_TASKS:
        try:
            check_kit_model(project, rec, weights)
        except (ValueError, FileNotFoundError) as e:
            raise HTTPException(422, f"'{recipe.stem}' cannot pre-label this project: {e}") from None
        return
    video = project["task"] == "video"
    if video and task.name != "video":
        raise HTTPException(422, f"'{recipe.stem}' is a {task.label.lower()} model; a video classification project is "
                                 "pre-labelled with a video classifier")
    if task.kit and not video:
        raise HTTPException(422, f"a {task.label.lower()} model ('{recipe.stem}') cannot pre-label a project")
    if project.get("task") == "keypoint" or task.name == "keypoint":
        if project.get("task") != "keypoint":
            raise HTTPException(422, f"'{recipe.stem}' is a keypoint model; this project labels "
                                     f"{'image classes' if project.get('task') == 'classify' else 'other shapes'}")
        if task.name != "keypoint":
            raise HTTPException(422, f"'{recipe.stem}' is a {task.label.lower()} model; a keypoint project is "
                                     "pre-labelled with a keypoint model (it fills the instance boxes you drew)")
        if not weights:
            raise HTTPException(422, "pre-labelling needs trained keypoint model weights (choose a training job)")
        from cvlib.annotate.keypoints import project_skeleton
        from cvlib.data.keypoints import SkeletonError, check_skeleton, checkpoint_skeleton

        try:
            model_sk = checkpoint_skeleton(weights) or (rec.get("skeleton") and rec["skeleton"])
            if not model_sk:
                raise ValueError("the checkpoint has no skeleton; use a checkpoint from cvlib training")
            check_skeleton(model_sk, project_skeleton(project), "the keypoint model", "the project")
        except (SkeletonError, ValueError) as e:
            raise HTTPException(422, str(e)) from None
        return
    if project.get("task") == "semantic_seg" or task.name == "semantic_seg":
        if project.get("task") != "semantic_seg":
            raise HTTPException(422, f"'{recipe.stem}' is a semantic segmentation model; this project labels "
                                     f"{'image classes' if project.get('task') == 'classify' else 'boxes'}")
        if task.name != "semantic_seg":
            raise HTTPException(422, f"'{recipe.stem}' is a {task.label.lower()} model; a semantic segmentation "
                                     "project is pre-labelled with a semantic segmentation model")
        if not weights:
            raise HTTPException(422, "pre-labelling needs trained segmenter weights (choose a training job)")
        try:
            classes = resolve_classes(rec, weights)
            if not classes:
                raise ValueError("the checkpoint has no class map; use a checkpoint from cvlib training")
            classifier_mapping(classes, [c["name"] for c in classes], project["labels"], what="segmenter")
        except (ClassMapError, ValueError) as e:
            raise HTTPException(422, str(e)) from None
        return
    classify = project.get("task") == "classify"
    if classify and task.name != "classify":
        raise HTTPException(422, f"'{recipe.stem}' is a {task.label.lower()} model; a classification project is "
                                 "pre-labelled with an image classifier")
    if not classify and not video and task.name == "classify":
        raise HTTPException(422, f"'{recipe.stem}' is an image classifier; this project labels boxes: use a "
                                 "detection or instance segmentation model")
    if classify or video:
        if not weights:
            raise HTTPException(422, "pre-labelling needs trained classifier weights (choose a training job)")
        try:
            classes = resolve_classes(rec, weights)
            classifier_mapping(classes, [c["name"] for c in classes or []], project["tags"]) if classes else None
        except (ClassMapError, ValueError) as e:
            raise HTTPException(422, str(e)) from None


def annotate_router(store: AnnotationStore, scheduler: Any, recipe_path: Callable[[str], Path],
                    job_view: Callable[[Any], dict[str, Any]], assistant: Any = None) -> APIRouter:
    r = APIRouter(prefix="/annotate")

    def guard(fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'\"")) from None
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    def named(request: Request) -> str:
        """The name of the person who labels: the header ``X-Annotator``, percent-encoded UTF-8."""
        return guard(lambda: person(unquote(request.headers.get("x-annotator", ""))))

    watch = Watch(store)

    def saved(item_id: int, frame: int | None, request: Request, fn: Callable[[], Any]) -> Any:
        """Run a save that replaces the labels of an item, or of a ``frame``. With the header ``X-Base``, the version
        the labels had when they were loaded, it is refused (409) if they are others by now. The answer has the new
        ``version``."""
        who = named(request)
        with watch.lock:
            try:
                guard(lambda: watch.check(item_id, frame, request.headers.get("x-base", "")))
            except Conflict as e:
                raise HTTPException(409, str(e), {"X-Changed-By": quote(e.by)}) from None
            out = signed([item_id], who, fn)
            return {**out, "version": watch.note(item_id, frame, who)}

    def signed(ids: list[int], who: str, fn: Callable[[], Any]) -> Any:
        """Run a save of items, then note who did it."""
        before = store.unfinished(ids)
        out = guard(fn)
        guard(lambda: store.sign(ids, who, before))
        it = out.get("item", out) if isinstance(out, dict) else {}
        if "labeled_by" in it:  # the answer shows the item as it is now
            now = guard(lambda: store.get_item(it["id"]))
            it.update({k: now[k] for k in ("labeled_by", "reviewed_by")})
        return out

    # ------------------------------------------------------------------ projects
    @r.get("/projects")
    def projects() -> list[dict[str, Any]]:
        return store.list_projects()

    @r.post("/projects", status_code=201)
    def create_project(body: ProjectIn) -> dict[str, Any]:
        p = guard(lambda: store.create_project(body.name, body.labels, body.tags, body.task, body.skeleton))
        p["datasets"] = [store.create_dataset(p["id"], body.dataset)] if body.dataset else []
        return p

    @r.post("/practice")
    def practice() -> dict[str, Any]:
        """A small labelled dataset for the first steps; made on the first call."""
        from cvlib.annotate.practice import practice_dataset

        return guard(lambda: practice_dataset(store))

    @r.get("/skeleton-templates")
    def skeleton_templates() -> dict[str, Any]:
        from cvlib.data.keypoints import COORDINATES, TEMPLATES, VISIBILITY

        return {"templates": TEMPLATES, "coordinates": COORDINATES, "visibility": VISIBILITY}

    @r.get("/projects/{project_id}")
    def get_project(project_id: int) -> dict[str, Any]:
        return guard(lambda: store.get_project(project_id))

    @r.patch("/projects/{project_id}")
    def patch_project(project_id: int, body: ProjectPatch) -> dict[str, Any]:
        return guard(lambda: store.update_project(project_id, body.name, body.labels, body.tags))

    @r.delete("/projects/{project_id}", status_code=204)
    def delete_project(project_id: int) -> None:
        guard(lambda: store.delete_project(project_id))

    @r.post("/projects/{project_id}/datasets", status_code=201)
    def create_dataset(project_id: int, body: NameIn) -> dict[str, Any]:
        return guard(lambda: store.create_dataset(project_id, body.name))

    # ------------------------------------------------------------------ action projects
    def poses_of(job_id: int, node: str | None) -> Any:
        from cvlib.pipeline.pose import run_poses

        job = guard(lambda: scheduler.get(job_id))
        if job.kind != "pipeline":
            raise HTTPException(422, f"job {job_id} is a {job.kind} job, not a pipeline")
        return guard(lambda: run_poses(job.work_dir, node, job_id))

    @r.get("/datasets/{dataset_id}/actions")
    def actions(dataset_id: int) -> dict[str, Any]:
        """Sources, segments per class and warnings of an action dataset."""
        return guard(lambda: store.action_overview(dataset_id))

    @r.get("/datasets/{dataset_id}/actions/segments")
    def segments(dataset_id: int, job_id: int, sequence: str, node: str | None = None) -> dict[str, Any]:
        """The labelled segments of one video of a pose-tracking job (``source`` is null before the first one)."""
        node = node or poses_of(job_id, None).node
        src = guard(lambda: store.find_source(dataset_id, job_id, node, sequence))
        return {"source": src, "segments": store.get_segments(src["id"]) if src else []}

    @r.post("/datasets/{dataset_id}/actions/segments", status_code=201)
    def add_segment(dataset_id: int, body: NewSegmentIn, request: Request) -> dict[str, Any]:
        who = named(request)
        run = poses_of(body.job_id, body.node)
        known = guard(lambda: store.find_source(dataset_id, body.job_id, run.node, body.sequence))
        src = known or guard(lambda: store.add_source(dataset_id, run, body.sequence))
        try:
            seg = guard(lambda: store.save_segment(src["id"], body.track_id, body.start_frame, body.end_frame,
                                                   body.label_id))
            store.sign_source(src["id"], who)
            return seg
        except HTTPException:
            if known is None:  # a refused first segment leaves no empty source behind
                store.drop_empty_source(src["id"])
            raise

    @r.put("/actions/segments/{segment_id}")
    def change_segment(segment_id: int, body: SegmentIn, request: Request) -> dict[str, Any]:
        who = named(request)
        source = guard(lambda: store.segment_source(segment_id))
        seg = guard(lambda: store.save_segment(source, body.track_id, body.start_frame, body.end_frame, body.label_id,
                                               segment_id))
        store.sign_source(source, who)
        return seg

    @r.delete("/actions/segments/{segment_id}", status_code=204)
    def delete_segment(segment_id: int) -> None:
        guard(lambda: store.delete_segment(segment_id))

    @r.post("/datasets/{dataset_id}/actions/sources", status_code=201)
    def add_sources(dataset_id: int, body: SourcesIn) -> list[dict[str, Any]]:
        """Take videos of a pose-tracking job into the dataset before they are labelled, to share them out."""
        run = poses_of(body.job_id, body.node)
        return guard(lambda: store.add_sources(dataset_id, run, body.sequences))

    @r.get("/actions/sources/{source_id}/differences")
    def source_differences(source_id: int, other: int) -> dict[str, Any]:
        """``/items/{id}/differences`` for a video of an action project."""
        return guard(lambda: store.source_differences(source_id, other))

    @r.post("/actions/sources/{source_id}/settle")
    def settle_source(source_id: int, body: SettleIn, request: Request) -> dict[str, Any]:
        who = named(request)
        return {"item": guard(lambda: store.settle_source(source_id, body.other, body.take, who))}

    @r.delete("/actions/sources/{source_id}/settle")
    def unsettle_source(source_id: int) -> dict[str, Any]:
        return {"item": guard(lambda: store.unsettle_source(source_id))}

    @r.patch("/actions/sources/{source_id}")
    def patch_source(source_id: int, body: SourcePatch, request: Request) -> dict[str, Any]:
        who = named(request)
        out: dict[str, Any] = {}
        if body.group is not None:
            out = guard(lambda: store.set_source_group(source_id, body.group))
        if body.accept:
            out = guard(lambda: store.accept_source(source_id))
        if body.finished is not None:
            if body.finished:
                guard(lambda: store.sign_source(source_id, who))
            out = guard(lambda: store.finish_source(source_id, body.finished))
        return out

    @r.delete("/actions/sources/{source_id}", status_code=204)
    def delete_source(source_id: int) -> None:
        guard(lambda: store.delete_source(source_id))

    def media_dataset(dataset_id: int, what: str) -> None:
        if guard(lambda: store.get_dataset(dataset_id))["project"].get("task") == "action":
            raise HTTPException(422, f"{what} works on images and videos; an action dataset holds segments of pose "
                                     "tracks (label them on the job's tracking page)")

    # ------------------------------------------------------------------ datasets
    @r.get("/datasets/{dataset_id}")
    def get_dataset(dataset_id: int) -> dict[str, Any]:
        return guard(lambda: store.get_dataset(dataset_id))

    @r.delete("/datasets/{dataset_id}", status_code=204)
    def delete_dataset(dataset_id: int) -> None:
        guard(lambda: store.delete_dataset(dataset_id))

    @r.get("/datasets/{dataset_id}/items")
    def items(dataset_id: int, status: str | None = None, after: int | None = None,
              limit: Annotated[int, Query(ge=1, le=1000)] = 200, order: str = "id",
              q: str | None = None, split: str | None = None, who: str | None = None) -> dict[str, Any]:
        if order != "id" and order not in ORDERS:
            raise HTTPException(422, f"order must be id, {', '.join(ORDERS)}")
        return guard(lambda: store.list_items(dataset_id, status, after, limit, order, q, split, who))

    @r.get("/datasets/{dataset_id}/split")
    def split_info(dataset_id: int, group_by: str = "") -> dict[str, Any]:
        """Items fixed for training, validation and test, and the groups that stay together."""
        return guard(lambda: store.split_info(dataset_id, group_by))

    @r.post("/datasets/{dataset_id}/split")
    def set_split(dataset_id: int, body: SplitIn) -> dict[str, Any]:
        n = guard(lambda: store.set_split(dataset_id, body.split, body.group, body.q, body.status, body.ids))
        return {"changed": n}

    @r.get("/datasets/{dataset_id}/people")
    def people(dataset_id: int) -> list[dict[str, Any]]:
        """Who has items of the dataset, and who labelled and reviewed how many."""
        return guard(lambda: store.people(dataset_id))

    @r.post("/datasets/{dataset_id}/assign")
    def assign(dataset_id: int, body: AssignIn) -> dict[str, Any]:
        return {"assigned": guard(lambda: store.assign(dataset_id, body.names, body.q, body.status, body.ids,
                                                       body.only_free))}

    @r.post("/datasets/{dataset_id}/second", status_code=201)
    def second_opinion(dataset_id: int, body: SecondIn) -> dict[str, Any]:
        """A new dataset with a random share of the files and no labels, for somebody else to label."""
        return guard(lambda: store.second_dataset(dataset_id, body.share, body.assignee, body.name, body.status,
                                                  body.seed))

    @r.get("/datasets/{dataset_id}/agreement")
    def compare_people(dataset_id: int, other: int, iou: Annotated[float, Query(gt=0, le=1)] = 0.5) -> dict[str, Any]:
        """How well this dataset and ``other`` agree on the files that are finished in both."""
        return guard(lambda: agreement(store, dataset_id, other, iou))

    @r.post("/datasets/{dataset_id}/folder")
    def import_folder(dataset_id: int, body: FolderIn) -> dict[str, Any]:
        """Register the images of a folder on the server (files stay where they are)."""
        if body.classes:
            res = guard(lambda: import_class_folders(store, dataset_id, body.path))
            return {"added": res["added"], "classed": res["items"], "loose": res["unmatched_count"]}
        return {"added": guard(lambda: store.import_folder(dataset_id, body.path, body.recursive))}

    @r.post("/datasets/{dataset_id}/upload")
    def upload(dataset_id: int, files: Annotated[list[UploadFile], File()]) -> dict[str, Any]:
        """Copy uploaded images and videos to $CVLIB_HOME/annotate/files/<dataset> and register them."""
        media_dataset(dataset_id, "an upload")
        folder = store.files_dir / "files" / f"{dataset_id:05d}" / uuid.uuid4().hex[:8]
        folder.mkdir(parents=True, exist_ok=True)
        taken = guard(lambda: store.item_names(dataset_id))
        paths = []
        for f in files:
            # the file keeps its name, by which label files find it; only a second file of that name gets another one
            name = _safe_name(f.filename)
            if name in taken:
                name = f"{uuid.uuid4().hex[:8]}-{name}"
            taken.add(name)
            dest = folder / name
            with dest.open("wb") as out:
                shutil.copyfileobj(f.file, out, 1 << 20)
            paths.append(dest)
        added = store.add_files(dataset_id, paths, root=folder)
        return {"added": added, "skipped": len(paths) - added}

    @r.post("/datasets/{dataset_id}/import")
    def import_file(dataset_id: int, file: Annotated[UploadFile, File()], format: Annotated[str, Form()],
                    mode: Annotated[str, Form()] = "replace",
                    status: Annotated[str, Form()] = "done",
                    polygons: Annotated[bool, Form()] = False) -> dict[str, Any]:
        if format not in FORMATS:
            raise HTTPException(422, f"format must be one of {', '.join(FORMATS)}")
        media_dataset(dataset_id, "an annotation import")
        files = guard(lambda: bundle_from_bytes(file.file.read(), _safe_name(file.filename)))
        return guard(lambda: import_annotations(store, dataset_id, format, files, mode, status or None,
                                                  polygons=polygons))

    @r.get("/datasets/{dataset_id}/export")
    def export_file(dataset_id: int, format: str = "coco", all: bool = False, pending: bool = False,
                    frame_step: Annotated[int, Query(ge=1, le=10000)] = 1) -> Response:
        media_dataset(dataset_id, "an annotation export")
        data, name = guard(lambda: export(store, dataset_id, format, None if all else ("done", "reviewed"), pending,
                                          frame_step))
        media = "application/json" if name.endswith(".json") else "application/zip"
        return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @r.get("/datasets/{dataset_id}/stats")
    def stats(dataset_id: int, also: Annotated[list[int] | None, Query()] = None) -> dict[str, Any]:
        """Counts of labels and what a snapshot can use; ``also``: together with these datasets of the project."""
        return guard(lambda: (store.across(dataset_id, also) if also else store).stats(dataset_id))

    @r.get("/datasets/{dataset_id}/checks")
    def checks(dataset_id: int, min_size: float = 4.0, dup_iou: float = 0.9) -> dict[str, Any]:
        return guard(lambda: store.checks(dataset_id, min_size, dup_iou))

    @r.post("/datasets/{dataset_id}/pending")
    def pending(dataset_id: int, body: PendingIn, request: Request) -> dict[str, Any]:
        task = guard(lambda: store.get_dataset(dataset_id))["project"].get("task")

        def done(fn: Callable[[], int]) -> dict[str, Any]:  # without ids nobody looked at the items one by one
            return {"changed": signed(body.item_ids or [], named(request), fn)}

        if task == "keypoint":
            return done(lambda: store.resolve_keypoint_pending(dataset_id, body.accept, body.min_confidence,
                                                               body.item_ids))
        if task == "semantic_seg":
            return done(lambda: store.resolve_mask_pending(dataset_id, body.accept, body.item_ids))
        if task == "panoptic":
            return done(lambda: store.resolve_segments_pending(dataset_id, body.accept, body.item_ids,
                                                               body.min_confidence))
        if task == "vos":
            return done(lambda: store.resolve_videos_pending(dataset_id, body.accept, body.item_ids))
        n = guard(lambda: store.resolve_pending(dataset_id, body.accept, body.min_confidence, body.label_ids))
        return {"changed": n}

    @r.post("/datasets/{dataset_id}/snapshots", status_code=201)
    def snapshot(dataset_id: int, body: SnapshotIn) -> dict[str, Any]:
        return guard(lambda: store.snapshot(dataset_id, body.name, body.val_fraction, body.seed, body.frame_step,
                                            body.include_partial, body.test_fraction, body.group_by, body.also))

    @r.post("/snapshots/{snapshot_id}/train", status_code=201)
    def train(snapshot_id: int, body: TrainIn) -> dict[str, Any]:
        """Queue a training job on a snapshot: the recipe's data paths and num_classes are overridden."""
        overrides = guard(lambda: store.snapshot_overrides(snapshot_id)) + body.overrides
        if body.weights:
            guard(lambda: check_weights(body.weights))
        extra = ["--weights", body.weights] if body.weights else []
        guard(lambda: _check_outlines(store.snapshot_counts(snapshot_id), recipe_path(body.recipe)))
        name = body.name or guard(lambda: store.training_name(snapshot_id, body.recipe))
        job = guard(lambda: scheduler.add(recipe_path(body.recipe), kind="train", name=name, gpus=body.gpus,
                                          overrides=overrides, extra_args=extra))
        return {**job_view(job), "warnings": getattr(job, "warnings", [])}

    @r.post("/datasets/{dataset_id}/prelabel", status_code=201)
    def prelabel(dataset_id: int, body: PrelabelIn) -> dict[str, Any]:
        """Queue a pre-labelling (or error analysis) job."""
        if body.mode not in MODES:
            raise HTTPException(422, f"mode must be one of {', '.join(MODES)}")
        media_dataset(dataset_id, "pre-labelling")
        ds = guard(lambda: store.get_dataset(dataset_id))
        if ds["project"].get("task") == "semantic_seg" and body.mode == "analyze":
            raise HTTPException(422, "error analysis compares boxes; a semantic segmentation dataset is checked with "
                                     "the experiment's per-class IoU and error pixels")
        if ds["project"].get("task") == "keypoint" and body.mode == "analyze":
            raise HTTPException(422, "error analysis compares boxes; a keypoint dataset is checked with the "
                                     "experiment's per-keypoint PCK and errors")
        if ds["project"].get("task") in CLASS_TASKS and body.mode == "analyze":
            raise HTTPException(422, "error analysis compares boxes; a classification dataset is checked with the "
                                     "experiment's report of what is confused")
        if ds["project"]["task"] in KIT_TASKS and body.mode == "analyze":
            raise HTTPException(422, "error analysis compares upright boxes; use the report of the training job")
        if body.stretch and ds["project"]["task"] != "video":
            raise HTTPException(422, "stretch belongs to video classification projects")
        overrides: list[str] = []
        weights = body.weights
        if body.item_id is not None:
            if ds["project"]["task"] != "vos" or body.frame is None:
                raise HTTPException(422, "item_id and frame belong together, in a video object project")
            mask, state = guard(lambda: store.read_frame_mask(body.item_id, body.frame))
            if guard(lambda: store.get_item(body.item_id))["dataset_id"] != dataset_id:
                raise HTTPException(422, f"item {body.item_id} is not in dataset {dataset_id}")
            if mask is None or state != "confirmed" or not mask.any():
                raise HTTPException(422, f"frame {body.frame} has no confirmed mask with an object to start from")
        if body.job_id is not None:
            src = guard(lambda: scheduler.get(body.job_id))
            best = Path(src.work_dir) / "best.pt"
            ckpt = best if best.exists() else Path(src.work_dir) / "last.pt"
            if src.kind != "train" or not ckpt.exists():
                raise HTTPException(422, f"job {body.job_id} is not a train job with a checkpoint")
            recipe, overrides, weights = Path(src.recipe), list(src.overrides or []), str(ckpt)
        elif body.recipe:
            recipe = recipe_path(body.recipe)
        elif ds["project"]["task"] == "vos":  # the published model, which needs no training
            recipe = recipe_path("builtin/recipes/stcn_davis.yaml")
        else:
            raise HTTPException(422, "give a recipe or a job_id")
        _check_prelabel_model(ds["project"], recipe, overrides, weights)
        if not weights and ds["project"]["task"] == "detect":
            raise HTTPException(422, "give the weights: without them the model has random numbers")
        extra = ["--dataset", str(dataset_id), "--conf", str(body.conf), "--mode", body.mode,
                 "--video-step", str(body.video_step), "--files-dir", str(store.files_dir)]
        if weights:
            extra += ["--weights", weights]
        if body.stretch:
            extra += ["--stretch", str(body.stretch)]
        if body.item_id is not None:
            extra += ["--item", str(body.item_id), "--frame", str(body.frame), "--direction", body.direction]
        name = f"{'analyze' if body.mode == 'analyze' else 'prelabel'} {ds['project']['name']}"
        job = guard(lambda: scheduler.add(recipe, kind="prelabel", name=name, gpus=body.gpus,
                                          overrides=overrides, extra_args=extra))
        return job_view(job)

    # ------------------------------------------------------------------ items
    @r.get("/items/{item_id}")
    def item(item_id: int, status: str | None = None, order: str = "id", who: str | None = None,
             frame: Annotated[int | None, Query(ge=0)] = None) -> dict[str, Any]:
        """The item, its annotations (``frame``: only a video frame's) and its neighbours (among items with ``status``
        and assigned to ``who``, if given, in the ``order`` of the list)."""
        if order != "id" and order not in ORDERS:
            raise HTTPException(422, f"order must be id, {', '.join(ORDERS)}")
        it = guard(lambda: store.get_item(item_id))
        version = store.version(item_id, frame)  # first: a change in between is then found, not missed
        return {"item": it, "annotations": store.get_annotations(item_id, frame), "version": version,
                **store.neighbours(item_id, status, order, who)}

    @r.put("/items/{item_id}/annotations")
    def save(item_id: int, body: SaveIn, request: Request,
             frame: Annotated[int | None, Query(ge=0)] = None) -> dict[str, Any]:
        """Replace the annotations of an item, or with ``frame`` those of one video frame."""
        return saved(item_id, frame, request,
                     lambda: store.save_annotations(item_id, body.annotations, body.status, frame))

    # ------------------------------------------------------------------ keypoints of tracked objects in videos
    @r.get("/items/{item_id}/differences")
    def differences(item_id: int, other: int) -> dict[str, Any]:
        """What the annotator of this item and the one of the same file in another dataset (item ``other``) answered,
        before anybody settled it, and which shapes are the same object."""
        return {**guard(lambda: store.differences(item_id, other)), "version": store.version(item_id)}

    @r.post("/items/{item_id}/settle")
    def settle(item_id: int, body: SettleIn, request: Request) -> dict[str, Any]:
        """Write into this item whose labels count, and set it to *reviewed*."""
        return saved(item_id, None, request, lambda: {"item": store.settle(item_id, body.other, body.take)})

    @r.delete("/items/{item_id}/settle")
    def unsettle(item_id: int, request: Request) -> dict[str, Any]:
        """Give a settled item the labels back that it had before."""
        return saved(item_id, None, request, lambda: {"item": store.unsettle(item_id)})

    @r.get("/items/{item_id}/keypoint-frames")
    def keypoint_frames(item_id: int) -> dict[str, Any]:
        """The labelled frames and the tracks of a video in a keypoint project."""
        return guard(lambda: store.keypoint_frames(item_id))

    @r.post("/items/{item_id}/tracks")
    def swap_track(item_id: int, body: TrackIn, request: Request) -> dict[str, Any]:
        """Change a Track ID on a range of frames; a track that has the new ID there gets the old one."""
        return {"changed": signed([item_id], named(request), lambda: store.swap_track(item_id, body.track_id, body.to,
                                                                                      body.start, body.end))}

    @r.post("/datasets/{dataset_id}/poses")
    def import_poses(dataset_id: int, body: PosesIn) -> dict[str, Any]:
        """Add the videos of a pose-tracking job with its points as predictions to review; corrections made before
        stay."""
        run = poses_of(body.job_id, body.node)
        return guard(lambda: store.import_poses(dataset_id, run, body.conf, body.sequences))

    # ------------------------------------------------------------------ class masks (semantic segmentation)
    def packed(m: Any, **headers: str) -> Response:
        import zlib

        import numpy as np

        return Response(zlib.compress(np.ascontiguousarray(m).tobytes(), 6), media_type="application/octet-stream",
                        headers={"X-Width": str(m.shape[1]), "X-Height": str(m.shape[0]), "Cache-Control": "no-store",
                                 **headers})

    async def unpacked(request: Request, it: dict[str, Any], layers: int = 1) -> Any:
        """The masks in a request body: zlib-compressed ``uint8`` of the item's size, one after the other."""
        import zlib

        import numpy as np

        size = it["width"] * it["height"] * layers
        try:
            raw = zlib.decompressobj().decompress(await request.body(), size + 1)
        except zlib.error as e:
            raise HTTPException(422, f"the mask is not zlib-compressed data: {e}") from None
        if len(raw) != size:
            raise HTTPException(422, f"the mask has {len(raw)} pixels; {layers} of {it['width']}x{it['height']} have "
                                     f"{size}")
        return np.frombuffer(raw, np.uint8).reshape(layers, it["height"], it["width"]).copy()

    @r.get("/items/{item_id}/mask")
    def get_mask(item_id: int, layer: str = "label") -> Response:
        """The mask as zlib-compressed raw bytes (``uint8``, row-major, the image's size); headers give the size
        and whether a mask exists (an image without one gets zeros: nothing labelled)."""
        import numpy as np

        it = guard(lambda: store.get_item(item_id))
        m = guard(lambda: store.read_item_mask(item_id, layer))
        exists = m is not None
        if m is None:
            m = np.zeros((it["height"], it["width"]), np.uint8)
        return packed(m, **{"X-Exists": "1" if exists else "0"})

    @r.put("/items/{item_id}/mask")
    async def put_mask(item_id: int, request: Request, layer: str = "label",
                       status: str | None = None) -> dict[str, Any]:
        """Store a mask sent like :func:`get_mask` returns it (zlib-compressed ``uint8`` of the image's size)."""
        it = guard(lambda: store.get_item(item_id))
        m = (await unpacked(request, it))[0]
        return saved(item_id, None, request, lambda: store.save_item_mask(item_id, m, layer, status or None))

    @r.put("/items/{item_id}/segments")
    async def put_segments(item_id: int, request: Request, segments: str, status: str | None = None) -> dict[str, Any]:
        """Panoptic segments of an image: the body has the confirmed and the pending mask of segment numbers one
        after the other (zlib-compressed ``uint8``), ``segments`` is JSON ``{number: label id}``."""
        it = guard(lambda: store.get_item(item_id))
        try:
            table = {int(k): int(v) for k, v in json.loads(segments).items()}
        except (ValueError, TypeError, AttributeError):
            raise HTTPException(422, "segments is a JSON object {segment number: label id}") from None
        label, waiting = await unpacked(request, it, 2)
        return saved(item_id, None, request,
                     lambda: store.save_segments(item_id, label, waiting, table, status or None))

    # ------------------------------------------------------------------ masks of objects in videos
    @r.get("/items/{item_id}/mask-frames")
    def mask_frames(item_id: int) -> dict[str, Any]:
        """The frames of a video that have a mask, confirmed or propagated, and their objects."""
        return guard(lambda: store.mask_frames(item_id))

    @r.post("/items/{item_id}/mask-frames")
    def resolve_frames(item_id: int, body: ResolveFramesIn, request: Request) -> dict[str, Any]:
        """Confirm or throw away the propagated masks of a range of frames."""
        return {"changed": signed([item_id], named(request),
                                  lambda: store.resolve_frames(item_id, body.accept, body.start, body.end))}

    @r.get("/items/{item_id}/frame/{frame}/mask")
    def get_frame_mask(item_id: int, frame: int) -> Response:
        """Object numbers of a frame, in the format of the masks of images; ``X-State`` is confirmed, propagated or
        empty (no mask), ``X-Version`` is what a save of the frame gives as ``X-Base``."""
        import numpy as np

        it = guard(lambda: store.get_item(item_id))
        version = guard(lambda: store.version(item_id, frame))
        m, state = guard(lambda: store.read_frame_mask(item_id, frame))
        return packed(np.zeros((it["height"], it["width"]), np.uint8) if m is None else m,
                      **{"X-State": state, "X-Version": version})

    @r.put("/items/{item_id}/frame/{frame}/mask")
    async def put_frame_mask(item_id: int, frame: int, request: Request) -> dict[str, Any]:
        """Store the mask of a frame as confirmed."""
        it = guard(lambda: store.get_item(item_id))
        m = (await unpacked(request, it))[0]
        def write() -> dict[str, Any]:
            store.save_frame_mask(item_id, frame, m)
            return store.get_item(item_id)

        return saved(item_id, frame, request, write)

    @r.delete("/items/{item_id}/frame/{frame}/mask")
    def delete_frame_mask(item_id: int, frame: int, request: Request) -> dict[str, Any]:
        """Remove the mask of a frame, confirmed or propagated."""
        def write() -> dict[str, Any]:
            store.save_frame_mask(item_id, frame, None)
            return store.get_item(item_id)

        return saved(item_id, frame, request, write)

    @r.get("/items/{item_id}/mask.png")
    def mask_png(item_id: int, layer: str = "label", color: bool = False, original: bool = False,
                 frame: int | None = None) -> Response:
        """The mask as a PNG: class ids (default) or the colour preview; ``original``: as it was before the item was
        settled with a second opinion; ``frame``: object numbers of a frame of a video."""
        import cv2
        import numpy as np

        from cvlib.annotate.store import PALETTE
        from cvlib.data.segmentation import colorize

        it = guard(lambda: store.get_item(item_id))
        view = store.original() if original else store
        m = guard(lambda: view.read_item_mask(item_id, layer) if frame is None else
                  view.read_frame_mask(item_id, frame)[0])
        if m is None:
            if not it["width"] or not it["height"]:
                raise HTTPException(422, f"the size of {it['name']} is unknown, so it has no mask")
            m = np.zeros((it["height"], it["width"]), np.uint8)
        if color:
            project = store.get_dataset(it["dataset_id"])["project"]
            m = colorize(m, [{"id": i, "color": PALETTE[(i - 1) % len(PALETTE)]} for i in range(1, 255)]
                         if frame is not None else
                         view.segment_colors(it) if project["task"] == "panoptic" else project["labels"])
        ok, png = cv2.imencode(".png", m)
        return Response(png.tobytes(), media_type="image/png", headers={"Cache-Control": "no-store"})

    @r.post("/items/status")
    def set_status(body: StatusIn, request: Request) -> dict[str, Any]:
        return {"changed": signed(body.ids, named(request), lambda: store.set_status(body.ids, body.status))}

    @r.post("/items/delete")
    def delete_items(body: IdsIn) -> dict[str, Any]:
        return {"deleted": store.delete_items(body.ids)}

    def decode(it: dict[str, Any], frame: int = 0) -> Any:
        import cv2

        from cvlib.imageio import imread

        src = Path(it["path"])
        if not src.is_file():
            raise HTTPException(404, "the file is missing")
        img = READER.read(src, frame) if it["kind"] == "video" else imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            msg = f"cannot read frame {frame}" if it["kind"] == "video" else "cannot decode the image"
            raise HTTPException(422, msg)
        return img

    @r.post("/items/{item_id}/assist")
    def assist(item_id: int, body: AssistIn) -> Response:
        """The object at the given clicks or box (Segment Anything), as a 0/1 mask in the format of :func:`get_mask`
        or as a shape. Nothing is stored: a person applies it or keeps it as a prediction."""
        import math

        it = guard(lambda: store.get_item(item_id))
        if body.frame and body.frame >= it["frames"]:
            raise HTTPException(422, f"{it['name']} has no frame {body.frame}")
        if not body.points and body.box is None:
            raise HTTPException(422, "give at least one click or a box")
        values = [v for p in body.points for v in p[:2]] + list(body.box or [])
        if not all(math.isfinite(v) for v in values) or any(p[2] not in (0, 1) for p in body.points):
            raise HTTPException(422, "clicks are [x, y, 1 or 0] with finite numbers")
        if body.box and (body.box[2] <= body.box[0] or body.box[3] <= body.box[1]):
            raise HTTPException(422, "the box is [x1, y1, x2, y2] with x2 > x1 and y2 > y1")
        path = Path(it["path"])
        key = (item_id, path.stat().st_mtime_ns if path.is_file() else 0, body.frame)
        try:
            m, score = assistant.segment(key, lambda: decode(it, body.frame), [list(p) for p in body.points],
                                         list(body.box) if body.box else None)
        except (OSError, RuntimeError) as e:  # not downloaded, wrong file, out of memory
            raise HTTPException(503, f"Segment Anything is not available: {e}. Weights are downloaded on first use; "
                                     "without internet access start the server with --sam-weights <file>") from None
        if body.shape != "mask":
            return JSONResponse({"geometry": mask_shape(m.astype(bool), body.shape), "score": round(score, 4)})
        return packed(m.astype("uint8"), **{"X-Score": f"{score:.4f}"})

    def shrink(img: Any, thumb: int | None) -> Any:
        import cv2

        if thumb is None:
            return img
        if thumb not in THUMB_SIZES:
            raise HTTPException(422, f"thumb must be one of {THUMB_SIZES}")
        h, w = img.shape[:2]
        s = thumb / max(h, w)
        if s < 1:
            img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        return img

    @r.get("/items/{item_id}/image")
    def image(item_id: int, thumb: int | None = None) -> Response:
        """The original image, or a cached JPEG thumbnail whose longer side is ``thumb`` (128 / 256 / 512).
        For a video: its first frame."""
        import cv2

        from cvlib.imageio import imwrite_atomic

        it = guard(lambda: store.get_item(item_id))
        src = Path(it["path"])
        if not src.is_file():
            raise HTTPException(404, "the file is missing")
        if thumb is None:
            if it["kind"] == "video":
                return frame_response(item_id, 0, None)
            return FileResponse(src)
        if thumb not in THUMB_SIZES:
            raise HTTPException(422, f"thumb must be one of {THUMB_SIZES}")
        dest = store.files_dir / "thumbs" / f"{item_id // 1000:04d}" / f"{item_id}-{cache_key(src)}-{thumb}.jpg"
        if not dest.exists():
            img = shrink(decode(it), thumb)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not imwrite_atomic(dest, img, [cv2.IMWRITE_JPEG_QUALITY, 85]):
                raise HTTPException(500, "cannot write the thumbnail")
        return FileResponse(dest, headers={"Cache-Control": "max-age=86400"})

    @r.get("/items/{item_id}/frame/{frame}")
    def frame_response(item_id: int, frame: int, thumb: int | None = None) -> Response:
        """One frame of a video as JPEG (decoded exactly, whatever codecs the browser plays)."""
        import cv2

        it = guard(lambda: store.get_item(item_id))
        if it["kind"] != "video":
            raise HTTPException(422, "not a video")
        if frame < 0 or (it["frames"] and frame >= it["frames"]):
            raise HTTPException(404, f"the video has {it['frames']} frames")
        ok, buf = cv2.imencode(".jpg", shrink(decode(it, frame), thumb), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise HTTPException(500, "cannot encode the frame")
        return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    return r

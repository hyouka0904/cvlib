"""Queueing the jobs of a dataset, for every interface: a training on a snapshot, and pre-labelling. What cannot work is
refused here with a :class:`ValueError`, before a job waits for its turn."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from cvlib.annotate.prelabel import MODES
from cvlib.annotate.prelabel_kits import check_kit_model
from cvlib.catalog import resolve_config
from cvlib.job_kinds import argument
from cvlib.job_model import model_of_job
from cvlib.projects import KIT_TASKS, no_analysis, prelabel_recipe

if TYPE_CHECKING:
    from cvlib.annotate.store import AnnotationStore
    from cvlib.scheduler import Scheduler


def queue_training(store: AnnotationStore, scheduler: Scheduler, snapshot_id: int, recipe: Path,
                   name: str | None = None, gpus: int | None = None, overrides: list[str] | None = None,
                   weights: str | None = None) -> Any:
    """Queue a training on a snapshot: the data paths and ``num_classes`` of the recipe are overridden. ``weights``:
    what it starts from."""
    data = store.snapshot_overrides(snapshot_id)
    check_outlines(store.snapshot_counts(snapshot_id), recipe)
    return scheduler.add(recipe, kind="train", name=name or store.training_name(snapshot_id, recipe), gpus=gpus,
                         overrides=[*data, *(overrides or [])], extra_args=["--weights", weights] if weights else [])


def queue_prelabel(store: AnnotationStore, scheduler: Scheduler, dataset_id: int, recipe: str | None = None,
                   weights: str | None = None, job_id: int | None = None, conf: float = 0.3, mode: str = "unlabeled",
                   gpus: int | None = None, video_step: int = 5, stretch: float = 0.0, item_id: int | None = None,
                   frame: int | None = None, direction: str = "forward") -> Any:
    """Queue a pre-labelling (or error analysis) job with a recipe (its id) and weights, or with the model of a finished
    training ``job_id``. The other arguments are those of :func:`cvlib.annotate.prelabel.prelabel`."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    project = store.get_dataset(dataset_id)["project"]
    task = project["task"]
    if task == "action":
        raise ValueError("pre-labelling works on images and videos; an action dataset holds segments of pose tracks "
                         "(label them on the job's tracking page)")
    if mode == "analyze" and (why := no_analysis(task)):
        raise ValueError(why)
    if stretch and task != "video":
        raise ValueError("stretch belongs to video classification projects")
    if item_id is not None:
        if task != "vos" or frame is None:
            raise ValueError("item_id and frame belong together, in a video object project")
        mask, state = store.read_frame_mask(item_id, frame)
        if store.get_item(item_id)["dataset_id"] != dataset_id:
            raise ValueError(f"item {item_id} is not in dataset {dataset_id}")
        if mask is None or state != "confirmed" or not mask.any():
            raise ValueError(f"frame {frame} has no confirmed mask with an object to start from")
    overrides: list[str] = []
    if job_id is not None:
        model = model_of_job(scheduler.get(job_id))
        file, overrides, weights = model.recipe, model.overrides, model.weights
    else:
        if not recipe and task != "vos":
            raise ValueError("give a recipe or a job_id")
        file = resolve_config(recipe or prelabel_recipe(task))
    check_prelabel_model(project, file, overrides, weights)
    if not weights and task == "detect":
        raise ValueError("give the weights: without them the model has random numbers")
    extra = ["--dataset", str(dataset_id), "--conf", str(conf), "--mode", mode, "--video-step", str(video_step),
             "--files-dir", str(store.files_dir)]
    if weights:
        extra += ["--weights", weights]
    if stretch:
        extra += ["--stretch", str(stretch)]
    if item_id is not None:
        extra += ["--item", str(item_id), "--frame", str(frame), "--direction", direction]
    return scheduler.add(file, kind="prelabel", gpus=gpus, overrides=overrides, extra_args=extra,
                         name=f"{'analyze' if mode == 'analyze' else 'prelabel'} {project['name']}")


def dataset_jobs(store: AnnotationStore, scheduler: Scheduler, dataset_id: int, limit: int = 6) -> list[Any]:
    """The newest jobs of a dataset: what pre-labels it, and the trainings on its snapshots."""
    folders = {Path(s["path"]) for s in store.get_dataset(dataset_id)["snapshots"]}

    def of_it(job: Any) -> bool:
        if job.kind == "prelabel":
            return argument(job.extra_args or [], "--dataset") == str(dataset_id)
        paths = [Path(o.partition("=")[2]) for o in job.overrides or []]
        return job.kind == "train" and any(not folders.isdisjoint((p, *p.parents)) for p in paths)

    found: list[Any] = []
    before = None
    while len(found) < limit and (page := scheduler.list(limit=500, before=before)):
        found += filter(of_it, page)
        before = page[-1].id
    return found[:limit]


def check_outlines(counts: dict[str, Any], recipe: Path) -> None:
    """An instance segmentation model learns nothing about masks from boxes."""
    from cvlib.core.config import load_recipe
    from cvlib.tasks import recipe_task

    parts = [p for p in counts.values() if isinstance(p, dict) and "polygons" in p]
    if parts and not any(p["polygons"] for p in parts) and recipe_task(load_recipe(recipe)).name == "instance_seg":
        raise ValueError(f"'{recipe.stem}' learns the outlines of objects, and this snapshot has only boxes: draw "
                         "polygons, or import the labels again and keep their outlines")


def check_prelabel_model(project: dict[str, Any], recipe: Path, overrides: list[str], weights: str | None) -> None:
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
        raise ValueError(f"cannot read recipe {recipe}: {e}") from None
    if project["task"] in KIT_TASKS:
        try:
            check_kit_model(project, rec, weights)
        except (ValueError, FileNotFoundError) as e:
            raise ValueError(f"'{recipe.stem}' cannot pre-label this project: {e}") from None
        return
    video = project["task"] == "video"
    if video and task.name != "video":
        raise ValueError(f"'{recipe.stem}' is a {task.label.lower()} model; a video classification project is "
                                 "pre-labelled with a video classifier")
    if task.kit and not video:
        raise ValueError(f"a {task.label.lower()} model ('{recipe.stem}') cannot pre-label a project")
    if project.get("task") == "keypoint" or task.name == "keypoint":
        if project.get("task") != "keypoint":
            raise ValueError(f"'{recipe.stem}' is a keypoint model; this project labels "
                                     f"{'image classes' if project.get('task') == 'classify' else 'other shapes'}")
        if task.name != "keypoint":
            raise ValueError(f"'{recipe.stem}' is a {task.label.lower()} model; a keypoint project is "
                                     "pre-labelled with a keypoint model (it fills the instance boxes you drew)")
        if not weights:
            raise ValueError("pre-labelling needs trained keypoint model weights (choose a training job)")
        from cvlib.annotate.keypoints import project_skeleton
        from cvlib.data.keypoints import SkeletonError, check_skeleton, checkpoint_skeleton

        try:
            model_sk = checkpoint_skeleton(weights) or (rec.get("skeleton") and rec["skeleton"])
            if not model_sk:
                raise ValueError("the checkpoint has no skeleton; use a checkpoint from cvlib training")
            check_skeleton(model_sk, project_skeleton(project), "the keypoint model", "the project")
        except (SkeletonError, ValueError) as e:
            raise ValueError(str(e)) from None
        return
    if project.get("task") == "semantic_seg" or task.name == "semantic_seg":
        if project.get("task") != "semantic_seg":
            raise ValueError(f"'{recipe.stem}' is a semantic segmentation model; this project labels "
                                     f"{'image classes' if project.get('task') == 'classify' else 'boxes'}")
        if task.name != "semantic_seg":
            raise ValueError(f"'{recipe.stem}' is a {task.label.lower()} model; a semantic segmentation "
                                     "project is pre-labelled with a semantic segmentation model")
        if not weights:
            raise ValueError("pre-labelling needs trained segmenter weights (choose a training job)")
        try:
            classes = resolve_classes(rec, weights)
            if not classes:
                raise ValueError("the checkpoint has no class map; use a checkpoint from cvlib training")
            classifier_mapping(classes, [c["name"] for c in classes], project["labels"], what="segmenter")
        except (ClassMapError, ValueError) as e:
            raise ValueError(str(e)) from None
        return
    classify = project.get("task") == "classify"
    if classify and task.name != "classify":
        raise ValueError(f"'{recipe.stem}' is a {task.label.lower()} model; a classification project is "
                                 "pre-labelled with an image classifier")
    if not classify and not video and task.name == "classify":
        raise ValueError(f"'{recipe.stem}' is an image classifier; this project labels boxes: use a "
                                 "detection or instance segmentation model")
    if classify or video:
        if not weights:
            raise ValueError("pre-labelling needs trained classifier weights (choose a training job)")
        try:
            classes = resolve_classes(rec, weights)
            classifier_mapping(classes, [c["name"] for c in classes or []], project["tags"]) if classes else None
        except (ClassMapError, ValueError) as e:
            raise ValueError(str(e)) from None

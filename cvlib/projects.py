"""What cvlib offers for each kind of annotation project: file formats, models that fit, the first recipe to try.

One place for every interface: the command line builds its options from it, the server gives it to the GUI
(:func:`project_options`). It imports nothing heavy, because the command line needs it at once.
"""

from __future__ import annotations

from typing import Any

PROJECT_TASKS = ("detect", "classify", "semantic_seg", "keypoint", "action", "rotated", "ocr", "anomaly", "panoptic",
                 "vos", "video")
CLASS_TASKS = ("classify", "video")  # one class per file: the project's tags
KIT_TASKS = ("rotated", "ocr", "anomaly", "panoptic", "vos")  # pre-labelled by a model of the task, not by a detector

# import and export; mot: video tracks; masks: semantic segmentation
FORMATS = ("coco", "yolo", "voc", "mot", "masks", "dota", "icdar", "mvtec", "davis", "folders")
EXPORT_FORMATS = (*FORMATS, "pose")  # pose: the videos of a keypoint project as pose tracks
BOX_FORMATS = ("coco", "yolo", "voc", "mot")
# what the projects of the other tasks exchange, the usual one first
TASK_FORMATS = {"rotated": ("coco", "dota", "yolo"), "ocr": ("icdar", "coco"), "anomaly": ("mvtec", "coco"),
                "panoptic": ("coco",), "vos": ("davis",), "classify": ("folders", "coco"), "video": ("folders", "coco"),
                "semantic_seg": ("masks", "coco")}
_IMPORTS = {"keypoint": ("coco",), "action": ()}
_EXPORTS = {"keypoint": ("coco", "pose"), "action": (), "semantic_seg": ("masks",), "video": ("coco",)}

# recipe tasks a project's labels serve besides its own: the instance boxes of a keypoint project train the detector of
# a detect → keypoints pipeline, the classes of a box project's images a multi-label classifier, ...
_ALSO_TRAINS = {"keypoint": ("detect",), "detect": ("instance_seg", "multilabel", "rotated"),
                "classify": ("retrieval",), "action": ("video", "interaction")}
_PRELABELS = {"detect": ("detect", "instance_seg"), "action": ()}

# small recipes made for own data, the first choice of their tasks
_TRAIN = {"detect": "yolox_s_voc", "classify": "resnet18_cls", "video": "r2plus1d_r18_video",
          "semantic_seg": "resnet18_seg", "keypoint": "resnet18_kpt"}
_PRELABEL = {"detect": "yolox_s_coco", "vos": "stcn_davis"}
# published weights of another model that fit all but the new parts of a recipe without weights of its own
_CLOSE_WEIGHTS = {"yolox_s_seg_coco": "yolox_s"}

PRACTICE_PROJECT = "Practice shapes"
PRACTICE_RECIPE = "yolox_synthetic_smoke"  # trains on a CPU in a minute or two


def builtin(recipe: str) -> str:
    """The id of a built-in recipe, as :func:`cvlib.catalog.resolve_config` reads it."""
    return f"builtin/recipes/{recipe}.yaml"


def import_formats(task: str) -> tuple[str, ...]:
    return _IMPORTS.get(task, TASK_FORMATS.get(task, BOX_FORMATS))


def export_formats(task: str) -> tuple[str, ...]:
    return _EXPORTS.get(task, TASK_FORMATS.get(task, BOX_FORMATS))


def train_tasks(task: str) -> tuple[str, ...]:
    """Tasks of the recipes that train on a project, its own first."""
    return (task, *_ALSO_TRAINS.get(task, ()))


def prelabel_tasks(task: str) -> tuple[str, ...]:
    """Tasks of the recipes whose models can pre-label a project."""
    return _PRELABELS.get(task, (task,))


def prelabel_recipe(task: str) -> str | None:
    """The published model that pre-labels a project of this task as it is."""
    return builtin(_PRELABEL[task]) if task in _PRELABEL else None


def no_analysis(task: str) -> str:
    """Why the errors of a model cannot be analysed on a project of this task; empty when they can."""
    if task == "semantic_seg":
        return ("error analysis compares boxes; a semantic segmentation dataset is checked with the experiment's "
                "per-class IoU and error pixels")
    if task == "keypoint":
        return ("error analysis compares boxes; a keypoint dataset is checked with the experiment's per-keypoint PCK "
                "and errors")
    if task in CLASS_TASKS:
        return ("error analysis compares boxes; a classification dataset is checked with the experiment's report of "
                "what is confused")
    return "error analysis compares upright boxes; use the report of the training job" if task in KIT_TASKS else ""


def project_options() -> dict[str, Any]:
    """Everything above for a graphical interface."""
    tasks = {}
    for task in PROJECT_TASKS:
        tasks[task] = {
            "import_formats": list(import_formats(task)), "export_formats": list(export_formats(task)),
            "train_tasks": list(train_tasks(task)), "prelabel_tasks": list(prelabel_tasks(task)),
            "train_recipe": builtin(_TRAIN[task]) if task in _TRAIN else None,
            "prelabel_recipe": prelabel_recipe(task),
            # only a model trained on the project's own classes knows them
            "own_model_only": task in (*CLASS_TASKS, "semantic_seg", "rotated", "panoptic", "anomaly"),
            "analyze": task != "action" and not no_analysis(task),
            "readiness": task in ("ocr", "anomaly", "panoptic", "vos"),  # AnnotationStore.readiness reports on it
        }
    return {"tasks": tasks, "practice": {"project": PRACTICE_PROJECT, "recipe": builtin(PRACTICE_RECIPE)},
            "close_weights": {builtin(r): w for r, w in _CLOSE_WEIGHTS.items()}}

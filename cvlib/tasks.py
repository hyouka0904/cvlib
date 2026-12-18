"""Vision tasks and the checks that keep a model graph, a recipe and a dataset compatible.

A model graph declares its task (``task:`` in the graph YAML, ``detect`` by default). What depends on
the task lives here, so the trainer, the evaluator, the scheduler and the server agree:

* which COCO IoU types are evaluated and which metric picks ``best.pt``;
* which criteria, postprocesses and augmentation pipelines fit the task;
* what the training annotations must contain (instance segmentation needs polygons).

:func:`check_recipe` returns ``(errors, warnings)``; callers refuse to queue or start a run with errors
and show the warnings.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Task:
    name: str
    label: str
    iou_types: tuple[str, ...]  # COCO evaluation types
    primary_metric: str  # picks best.pt and is shown first
    criteria: tuple[str, ...] = ()  # criterion types made for the task (empty: any not claimed by a task)
    postprocesses: tuple[str, ...] = ()
    pipelines: tuple[str, ...] = ()  # augment pipelines (empty: any not claimed by a task)
    needs_masks: bool = False


TASKS: dict[str, Task] = {
    "detect": Task("detect", "Object detection", ("bbox",), "AP"),
    "instance_seg": Task("instance_seg", "Instance segmentation", ("bbox", "segm"), "mask_AP",
                         criteria=("YOLOXSegCriterion",), postprocesses=("YOLOXSegPostprocess",),
                         pipelines=("seg",), needs_masks=True),
}

_CLAIMED_CRITERIA = {c for t in TASKS.values() for c in t.criteria}
_CLAIMED_POST = {p for t in TASKS.values() for p in t.postprocesses}
_CLAIMED_PIPELINES = {p for t in TASKS.values() for p in t.pipelines}
# annotation files larger than this are not scanned when a job is queued (the trainer still checks)
SCAN_LIMIT_BYTES = 64 * 1024 * 1024


def get_task(name: str) -> Task:
    if name not in TASKS:
        raise ValueError(f"unknown task '{name}' (expected one of {', '.join(TASKS)})")
    return TASKS[name]


def recipe_task(recipe: dict[str, Any]) -> Task:
    """Task of the recipe's model graph."""
    from cvlib.graph.spec import load_graph_spec

    return get_task(load_graph_spec(recipe["model"]).task)


def _fits(value: str, own: tuple[str, ...], claimed: set[str]) -> bool:
    return value in own if own else value not in claimed


def check_compatibility(task: Task, recipe: dict[str, Any]) -> list[str]:
    """Model / criterion / postprocess / augmentation mismatches, as readable errors."""
    errors = []
    crit = (recipe.get("criterion") or {}).get("type")
    if crit and not _fits(crit, task.criteria, _CLAIMED_CRITERIA):
        want = ", ".join(task.criteria) if task.criteria else "a detection criterion"
        errors.append(f"the model graph is a {task.label.lower()} model ({task.name}) but the recipe's criterion "
                      f"is {crit}; use {want}")
    post = (recipe.get("postprocess") or {}).get("type", "YOLOXPostprocess")
    if not _fits(post, task.postprocesses, _CLAIMED_POST):
        want = ", ".join(task.postprocesses) if task.postprocesses else "a detection postprocess"
        errors.append(f"the model graph is a {task.label.lower()} model ({task.name}) but the recipe's postprocess "
                      f"is {post}; use {want}")
    pipeline = (recipe.get("augment") or {}).get("pipeline", "yolox")
    if not _fits(pipeline, task.pipelines, _CLAIMED_PIPELINES):
        want = " or ".join(task.pipelines) if task.pipelines else "yolox, detr or rtmdet"
        errors.append(f"augment pipeline '{pipeline}' does not fit a {task.label.lower()} model; use {want}")
    if task.needs_masks and (recipe.get("train") or {}).get("multi_scale"):
        errors.append("train.multi_scale is not supported for instance segmentation (masks are not rescaled); "
                      "remove it")
    return errors


@dataclass
class MaskStats:
    """Polygon coverage of a COCO annotation file."""

    instances: int = 0  # non-crowd instances
    with_mask: int = 0
    box_only_images: tuple[str, ...] = ()  # file names of a few images with box-only instances

    @property
    def box_only(self) -> int:
        return self.instances - self.with_mask


def mask_stats(data: dict[str, Any], examples: int = 5) -> MaskStats:
    files = {im["id"]: im.get("file_name", str(im["id"])) for im in data.get("images", [])}
    st = MaskStats()
    seen: list[str] = []
    for a in data.get("annotations", []):
        if a.get("iscrowd", 0):
            continue
        st.instances += 1
        if a.get("segmentation"):
            st.with_mask += 1
        else:
            name = files.get(a.get("image_id"), str(a.get("image_id")))
            if name not in seen and len(seen) < examples:
                seen.append(name)
    st.box_only_images = tuple(seen)
    return st


def mask_messages(stats: MaskStats, split: str) -> tuple[list[str], list[str]]:
    """Errors and warnings about the polygons of one split."""
    if stats.instances == 0:
        return [], []
    if stats.with_mask == 0:
        return [f"the {split} annotations have no polygons ({stats.instances} instances, all boxes only): instance "
                "segmentation needs polygon (or RLE) masks; draw polygons in the annotation tool or pick a "
                "detection model"], []
    if not stats.box_only:
        return [], []
    examples = ", ".join(stats.box_only_images)
    if split == "train":
        msg = (f"{stats.box_only} of {stats.instances} train instances have a box but no polygon (e.g. {examples}); "
               "they are trained for box and class only, never with the box as a mask")
    else:
        msg = (f"{stats.box_only} of {stats.instances} {split} instances have a box but no polygon (e.g. {examples}); "
               "mask AP treats them as ignored (crowd) regions, box AP counts them normally")
    return [], [msg]


def _scan(ann_file: Any, split: str, limit: int | None) -> tuple[list[str], list[str]]:
    path = Path(str(ann_file))
    try:
        if limit is not None and path.stat().st_size > limit:
            return [], [f"{split} annotations not checked for polygons here (large file); the trainer checks them "
                        "when the run starts"]
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], []  # missing or unreadable: the run reports it with the real error
    return mask_messages(mask_stats(data), split)


def check_recipe(recipe: dict[str, Any], kind: str = "train", scan_limit: int | None = SCAN_LIMIT_BYTES,
                 scan_data: bool = True) -> tuple[list[str], list[str]]:
    """``(errors, warnings)`` for running ``kind`` (train / eval / predict / ...) with ``recipe``."""
    try:
        task = recipe_task(recipe)
    except ValueError as exc:
        return [str(exc)], []
    errors = check_compatibility(task, recipe)
    warnings: list[str] = []
    if kind == "export" and task.name != "detect":
        errors.append(f"ONNX export of {task.label.lower()} models is not supported yet")
    if task.needs_masks and scan_data and kind in ("train", "eval"):
        data = recipe.get("data") or {}
        splits = (["train"] if kind == "train" else []) + ["val"]
        for split in splits:
            if isinstance(data.get(split), dict) and data[split].get("ann_file"):
                e, w = _scan(data[split]["ann_file"], split, scan_limit)
                errors += e
                warnings += w
    return errors, warnings


def check_recipe_file(path: str | Path, overrides: list[str] | None = None,
                      kind: str = "train") -> tuple[list[str], list[str]]:
    """:func:`check_recipe` on a recipe file. A recipe that does not load is not judged here (the job
    reports its own error)."""
    from cvlib.core.config import load_recipe

    try:
        recipe = load_recipe(path, overrides)
        recipe["model"]  # noqa: B018
    except Exception:  # noqa: BLE001
        return [], []
    if kind not in ("train", "eval", "predict", "prelabel", "bench", "export"):
        return [], []
    return check_recipe(recipe, kind)

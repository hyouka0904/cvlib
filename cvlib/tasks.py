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

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cvlib.core.config import recipe_model
from cvlib.custom.sources import is_own


@dataclass(frozen=True)
class Task:
    name: str
    label: str
    iou_types: tuple[str, ...]  # COCO evaluation types
    primary_metric: str  # picks best.pt and is shown first
    criteria: tuple[str, ...] = ()  # criterion types made for the task (empty: any not claimed by a task)
    postprocesses: tuple[str, ...] = ()
    pipelines: tuple[str, ...] = ()  # augment pipelines (empty: any not claimed by a task)
    heads: tuple[str, ...] = ()  # component types allowed as the graph's output (empty: any not claimed)
    needs_masks: bool = False
    image_level: bool = False  # one label per image (classification), no boxes
    dense: bool = False  # one label per pixel (semantic segmentation), no boxes
    topdown: bool = False  # keypoints of each boxed instance, from a crop (keypoint estimation)
    sequence: bool = False  # one label per window of a track's keypoints over time (action recognition)
    kit: str = ""  # "module:Class" in cvlib.kits: trained, evaluated and predicted by the shared kit code

    @property
    def boxes(self) -> bool:
        """Trained on and evaluated with boxes (detection, instance segmentation)."""
        return not (self.image_level or self.dense or self.topdown or self.sequence or self.kit)


TASKS: dict[str, Task] = {
    "detect": Task("detect", "Object detection", ("bbox",), "AP"),
    "instance_seg": Task("instance_seg", "Instance segmentation", ("bbox", "segm"), "mask_AP",
                         criteria=("YOLOXSegCriterion", "MaskRCNNCriterion"),
                         postprocesses=("YOLOXSegPostprocess", "MaskRCNNPostprocess"),
                         pipelines=("seg",), heads=("YOLOXSegHead", "MaskRCNNHead"), needs_masks=True),
    "classify": Task("classify", "Image classification", (), "top1",
                     criteria=("ClassificationCriterion",), postprocesses=("ClassificationPostprocess",),
                     pipelines=("classify",), heads=("ClassifierHead",), image_level=True),
    "semantic_seg": Task("semantic_seg", "Semantic segmentation", (), "mIoU",
                         criteria=("SegmentationCriterion",), postprocesses=("SegmentationPostprocess",),
                         pipelines=("semseg",), heads=("SegHead", "FCNSegHead", "DeepLabV3Head"), dense=True),
    "keypoint": Task("keypoint", "Keypoint estimation", (), "PCK",
                     criteria=("KeypointCriterion",), postprocesses=("KeypointPostprocess",),
                     pipelines=("keypoint",), heads=("KeypointHead", "DeconvKeypointHead"), topdown=True),
    "action": Task("action", "Skeleton action recognition", (), "macro_f1",
                   criteria=("ClassificationCriterion",), postprocesses=("ClassificationPostprocess",),
                   pipelines=("action",), heads=("ClassifierHead",), sequence=True),
    "multilabel": Task("multilabel", "Multi-label classification", (), "mAP", criteria=("AsymmetricLoss",),
                       heads=("ClassifierHead",), kit="multilabel:MultiLabelKit"),
    "retrieval": Task("retrieval", "Image retrieval", (), "R@1", criteria=("ProxyAnchorLoss",),
                      heads=("EmbeddingHead",), kit="retrieval:RetrievalKit"),
    "anomaly": Task("anomaly", "Anomaly detection", (), "image_AUROC", heads=("PatchCoreHead",),
                    kit="anomaly:AnomalyKit"),
    "depth": Task("depth", "Monocular depth", (), "abs_rel", criteria=("AffineInvariantDepthLoss",),
                  heads=("RefineDepthHead",), kit="depth:DepthKit"),
    "flow": Task("flow", "Optical flow", (), "EPE", criteria=("SequenceFlowLoss",), heads=("RAFTUpdate",),
                 kit="flow:FlowKit"),
    "video": Task("video", "Video classification", (), "top1", criteria=("ClipCrossEntropy",),
                  heads=("ClassifierHead",), kit="video:VideoKit"),
    "interaction": Task("interaction", "Two-person interaction", (), "top1", criteria=("InteractionCrossEntropy",),
                        heads=("ClassifierHead",), kit="interaction:InteractionKit"),
    "rotated": Task("rotated", "Rotated object detection", (), "AP50", criteria=("RotatedFCOSCriterion",),
                    heads=("RotatedFCOSHead",), kit="rotated:RotatedKit"),
    "pose3d": Task("pose3d", "3-D human pose", (), "MPJPE", criteria=("LiftingCriterion",), heads=("LiftingMLP",),
                   kit="pose3d:Pose3DKit"),
    "vos": Task("vos", "Video object segmentation", (), "JF", criteria=("PropagationLoss",), heads=("STCN",),
                kit="vos:VOSKit"),
    "ocr": Task("ocr", "Text recognition", (), "word_acc", criteria=("CTCCriterion",), heads=("CTCHead", "CRAFT"),
                kit="ocr:OCRKit"),
    "panoptic": Task("panoptic", "Panoptic segmentation", (), "PQ", criteria=("PanopticDeepLabCriterion",),
                     heads=("PanopticDeepLabHead",), kit="panoptic:PanopticKit"),
    "multitask": Task("multitask", "Segmentation and depth", (), "mIoU", criteria=("UncertaintyWeightedLoss",),
                      heads=("FCNSegHead", "DeepLabV3Head", "SegHead"), kit="multitask:MultiTaskKit"),
    # a class of the user's (``experiment:`` in the recipe instead of ``model:``), see cvlib.experiment
    "own": Task("own", "Own experiment", (), "", kit="own:OwnKit"),
}

_CLAIMED_CRITERIA = {c for t in TASKS.values() for c in t.criteria}
_CLAIMED_POST = {p for t in TASKS.values() for p in t.postprocesses}
_CLAIMED_PIPELINES = {p for t in TASKS.values() for p in t.pipelines}
_CLAIMED_HEADS = {h for t in TASKS.values() for h in t.heads}
# annotation files larger than this are not scanned when a job is queued (the trainer still checks)
SCAN_LIMIT_BYTES = 64 * 1024 * 1024


def get_task(name: str) -> Task:
    if name not in TASKS:
        raise ValueError(f"unknown task '{name}' (expected one of {', '.join(TASKS)})")
    return TASKS[name]


def recipe_task(recipe: dict[str, Any]) -> Task:
    """Task of the recipe's model graph."""
    from cvlib.graph.spec import load_graph_spec

    if recipe.get("experiment"):
        return TASKS["own"]
    return get_task(load_graph_spec(recipe_model(recipe)).task)


def _fits(value: str, own: tuple[str, ...], claimed: set[str]) -> bool:
    return value in own if own else value not in claimed


def check_graph(spec: Any) -> list[tuple[str | None, str]]:
    """``(node id, message)`` issues of a graph spec against its declared task: unknown task, or an output
    node whose component does not produce what the task's criterion and postprocess expect."""
    if spec.task not in TASKS:
        return [(None, f"unknown task '{spec.task}' (expected one of {', '.join(TASKS)})")]
    task = TASKS[spec.task]
    types = {n.id: n.type for n in spec.nodes}
    issues: list[tuple[str | None, str]] = []
    for out in spec.outputs:
        kind = types.get(out)
        if kind and not is_own(kind) and not _fits(kind, task.heads, _CLAIMED_HEADS):
            want = " or ".join(task.heads) if task.heads else "a detection head"
            issues.append((out, f"a {task.label.lower()} graph needs {want} as its output, not {kind} "
                                f"(or change the graph's task)"))
    return issues


def check_compatibility(task: Task, recipe: dict[str, Any]) -> list[str]:
    """Model / criterion / postprocess / augmentation mismatches, as readable errors."""
    errors = []
    crit = (recipe.get("criterion") or {}).get("type")
    if crit and is_own(str(crit)):
        return [f"the recipe's criterion is {crit}; an own loss belongs in the losses section:  "
                f"losses: [{{type: {crit}}}]"]
    if task.kit:
        errors += [f"the model graph is a {task.label.lower()} model ({task.name}) but the recipe's {what} is {got}; "
                   f"use {' or '.join(own)}" for what, got, own in (
                       ("criterion", crit, task.criteria),
                       ("augment pipeline", (recipe.get("augment") or {}).get("pipeline"), (task.name,)))
                   if got and got not in own]
        return errors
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
    resize = (recipe.get("input") or {}).get("resize")
    if task.image_level and resize == "keep_ratio":
        errors.append("input.resize keep_ratio gives images of different sizes; a classifier needs a fixed input: "
                      "use center_crop, stretch or letterbox")
    if task.dense and resize in ("keep_ratio", "center_crop"):
        errors.append(f"input.resize {resize} does not fit semantic segmentation (masks must map back to the whole "
                      "image at a fixed input size): use letterbox or stretch")
    if task.dense and (recipe.get("train") or {}).get("multi_scale"):
        errors.append("train.multi_scale is not used by semantic segmentation; set augment.scale instead")
    if task.topdown and (recipe.get("train") or {}).get("multi_scale"):
        errors.append("train.multi_scale is not used by keypoint estimation (crops have a fixed input size); set "
                      "augment.scale instead")
    if task.sequence:
        errors += _check_sequence_recipe(recipe)
    if task.boxes and resize == "center_crop":
        errors.append(f"input.resize center_crop cuts off the image edges and their boxes; it is for "
                      f"classification only: a {task.label.lower()} model uses letterbox, stretch or keep_ratio")
    if task.needs_masks and (recipe.get("train") or {}).get("multi_scale"):
        errors.append("train.multi_scale is not supported for instance segmentation (masks are not rescaled); "
                      "remove it")
    return errors


# criteria and postprocesses that read a head's output, where a task has several kinds of head
_HEAD_PARTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "YOLOXHead": (("YOLOXCriterion",), ("YOLOXPostprocess",)),
    "RTMDetHead": (("RTMDetCriterion",), ("RTMDetPostprocess",)),
    "FCOSHead": (("FCOSCriterion",), ("FCOSPostprocess",)),
    "RTDETRDecoder": (("RTDETRCriterion",), ("RTDETRPostprocess",)),
    "DFINEDecoder": (("DFINECriterion", "RTDETRCriterion"), ("RTDETRPostprocess",)),
    "YOLOXSegHead": (("YOLOXSegCriterion",), ("YOLOXSegPostprocess",)),
    "MaskRCNNHead": (("MaskRCNNCriterion",), ("MaskRCNNPostprocess",)),
}


def output_heads(spec: Any) -> set[str]:
    types = {n.id: n.type for n in spec.nodes}
    return {types[o] for o in spec.outputs if o in types}


def check_head(spec: Any, recipe: dict[str, Any]) -> list[str]:
    """A criterion or postprocess made for another head of the same task."""
    crit = (recipe.get("criterion") or {}).get("type")
    post = (recipe.get("postprocess") or {}).get("type", "YOLOXPostprocess")
    errors = []
    for head in sorted(output_heads(spec) & set(_HEAD_PARTS)):
        crits, posts = _HEAD_PARTS[head]
        for what, got, want in (("criterion", crit, crits), ("postprocess", post, posts)):
            known = {x for pair in _HEAD_PARTS.values() for x in pair[0 if what == "criterion" else 1]}
            if got in known and got not in want:  # a component of a plug-in is not judged
                errors.append(f"the recipe's {what} {got} cannot read the output of the graph's {head}; use {want[0]}")
    return errors


def _check_sequence_recipe(recipe: dict[str, Any]) -> list[str]:
    """An action recipe's ``sequence`` section, and image settings that would do nothing (or harm)."""
    from cvlib.data.action import SequenceConfig, SequenceConfigError

    errors = []
    try:
        SequenceConfig.from_recipe(recipe)
    except SequenceConfigError as e:
        errors.append(str(e))
    if any((recipe.get("input") or {}).get(k) is not None for k in ("mean", "std", "scale", "color", "resize")):
        errors.append("the recipe's input section (colour, scale, resize) is for images; a skeleton action model is "
                      "normalised by sequence.normalize: remove the input section")
    if (recipe.get("train") or {}).get("multi_scale"):
        errors.append("train.multi_scale is not used by action recognition; remove it")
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


def _peek_task(ann_file: Any) -> str | None:
    """The ``"task"`` a dataset file declares near its start (snapshots write it first), without parsing it."""
    if not ann_file:
        return None
    try:
        with open(str(ann_file), encoding="utf-8", errors="replace") as f:
            head = f.read(256)
    except OSError:
        return None
    import re

    m = re.match(r'\s*\{\s*"task"\s*:\s*"(\w+)"', head)
    return m.group(1) if m else None


def class_stats(data: dict[str, Any]) -> dict[str, int]:
    """Images of a classification file by labelling state: ``labelled`` (one class), ``unlabeled``,
    ``multiple`` (several different classes), and ``boxes`` (annotations with a bbox)."""
    per_image: dict[Any, set[Any]] = {}
    boxes = 0
    for a in data.get("annotations", []):
        per_image.setdefault(a.get("image_id"), set()).add(a.get("category_id"))
        boxes += "bbox" in a
    n = {"labelled": 0, "unlabeled": 0, "multiple": 0, "boxes": boxes}
    for im in data.get("images", []):
        k = len(per_image.get(im.get("id"), ()))
        n["labelled" if k == 1 else "unlabeled" if k == 0 else "multiple"] += 1
    return n


def _scan_classes(ann_file: Any, split: str, limit: int | None) -> tuple[list[str], list[str]]:
    path = Path(str(ann_file))
    try:
        if limit is not None and path.stat().st_size > limit:
            return [], []
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], []
    if data.get("task") not in (None, "classify"):
        return [f"the {split} file is a '{data['task']}' dataset; a classification model needs a classification "
                "snapshot (one class per image)"], []
    n = class_stats(data)
    if n["boxes"] and data.get("task") != "classify":
        return [f"the {split} file has box annotations (a detection dataset); a classification model needs one "
                "image-level class per image"], []
    errors: list[str] = []
    warnings: list[str] = []
    n_cls = len(data.get("categories") or [])
    if split == "train" and n_cls < 2:
        errors.append(f"the train file has {n_cls} classes; a classifier needs at least two")
    if n["labelled"] == 0:
        errors.append(f"the {split} set has no image with exactly one class")
    if n["unlabeled"] or n["multiple"]:
        warnings.append(f"{split}: {n['labelled']} images are used; left out: {n['unlabeled']} without a class, "
                        f"{n['multiple']} with several classes")
    return errors, warnings


def _scan_seg(ann_file: Any, split: str, limit: int | None, mask_dir: Any = None) -> tuple[list[str], list[str]]:
    """Errors / warnings about a semantic segmentation file: its task, classes and masks."""
    from cvlib.data.segmentation import MAX_CLASS_ID, scan_masks

    path = Path(str(ann_file))
    try:
        if limit is not None and path.stat().st_size > limit:
            return [], []
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], []
    if data.get("task") != "semantic_seg":
        kind = data.get("task") or "detection"
        return [f"the {split} file is a '{kind}' dataset; a semantic segmentation model needs a semantic "
                "segmentation snapshot (a class mask per image)"], []
    cats = data.get("categories") or []
    errors: list[str] = []
    if split == "train" and len(cats) < 2:
        errors.append(f"the train file has {len(cats)} classes; a segmenter needs at least two (e.g. background and "
                      "one object)")
    bad = [c.get("id") for c in cats if not 1 <= int(c.get("id", 0)) <= MAX_CLASS_ID]
    if bad:
        errors.append(f"the {split} file has class ids {bad}; mask class ids must be 1..{MAX_CLASS_ID}")
        return errors, []
    if len(data.get("images", [])) > 2000:  # large sets: the trainer scans the masks when it starts
        return errors, []
    root = Path(str(mask_dir)) if mask_dir else path.parent
    st = scan_masks([(im.get("file_name", "?"), root / im["mask_file"] if im.get("mask_file") else None,
                      (int(im["height"]), int(im["width"])) if im.get("height") else None)
                     for im in data.get("images", [])], cats)
    warnings: list[str] = []
    if st.missing:
        errors.append(f"{split}: {st.missing} masks are missing, unreadable or not the image size (e.g. "
                      f"{', '.join(st.examples.get('missing', []))})")
    if st.valid == 0 and not st.missing:
        errors.append(f"the {split} set has no image with a labelled pixel")
    if st.all_ignore:
        warnings.append(f"{split}: {st.valid} images are used; {st.all_ignore} have no labelled pixel and are left out")
    if st.invalid_pixels:
        warnings.append(f"{split}: {st.invalid_pixels} pixels carry values that are not classes {st.invalid_values}; "
                        "they are ignored")
    return errors, warnings


def _scan_kpt(ann_file: Any, split: str, limit: int | None, recipe: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Errors / warnings about a keypoint file: its task, skeleton and usable instances."""
    from cvlib.data.keypoints import Skeleton, SkeletonError, compare_skeletons, keypoint_category, scan_keypoints

    path = Path(str(ann_file))
    try:
        if limit is not None and path.stat().st_size > limit:
            return [], []
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], []
    if data.get("task") not in (None, "keypoint"):
        return [f"the {split} file is a '{data['task']}' dataset; a keypoint model needs a keypoint snapshot (boxes "
                "with keypoints)"], []
    try:
        skeleton = Skeleton.from_category(keypoint_category(data))
    except SkeletonError as e:
        return [f"{split}: {e}"], []
    errors: list[str] = []
    warnings: list[str] = []
    if recipe.get("skeleton"):
        e, w = compare_skeletons(recipe["skeleton"], skeleton, "the recipe", f"the {split} file")
        errors += e
        warnings += w
    use_occ = bool((recipe.get("keypoints") or {}).get("use_occluded", True))
    st, _ = scan_keypoints(data, skeleton, use_occ)
    if st.usable == 0:
        errors.append(f"the {split} set has no usable instance ({st.instances} instances: {st.no_box} without a box, "
                      f"{st.no_keypoints} without a labelled keypoint, {st.wrong_length} with a keypoint count other "
                      f"than the skeleton's {skeleton.num_keypoints})")
    elif st.usable < st.instances:
        warnings.append(f"{split}: {st.usable} of {st.instances} instances are used; left out {st.no_box} without "
                        f"a box, {st.no_keypoints} without a labelled keypoint, {st.wrong_length} with the wrong "
                        "keypoint count")
    return errors, warnings


def _scan_action(ann_file: Any, split: str, limit: int | None, recipe: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Errors / warnings about an action snapshot: its task, classes and skeleton."""
    from cvlib.data.keypoints import Skeleton, SkeletonError, compare_skeletons

    path = Path(str(ann_file))
    try:
        if limit is not None and path.stat().st_size > limit:
            return [], []
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], []
    if data.get("task") != "action":
        return [f"the {split} file is a '{data.get('task') or 'detection'}' dataset; an action model needs an action "
                "snapshot (labelled segments of pose tracks)"], []
    errors: list[str] = []
    warnings: list[str] = []
    cats = data.get("categories") or []
    if split == "train" and len(cats) < 2:
        errors.append(f"the train file has {len(cats)} classes; an action classifier needs at least two")
    if not data.get("segments"):
        errors.append(f"the {split} set has no labelled segment")
    used = {s.get("category_id") for s in data.get("segments") or []}
    empty = [str(c.get("name")) for c in cats if c.get("id") not in used]
    if empty and data.get("segments"):
        warnings.append(f"{split}: no segment of {', '.join(empty)}")
    if recipe.get("skeleton"):
        try:
            e, w = compare_skeletons(recipe["skeleton"], Skeleton.from_dict(data["skeleton"]), "the recipe",
                                     f"the {split} file")
            errors += e
            warnings += w
        except (KeyError, SkeletonError) as exc:
            errors.append(f"{split}: {exc}")
    return errors, warnings


def _split_overlap(data_cfg: dict[str, Any]) -> list[str]:
    """Source videos that an action recipe's training and validation files share."""
    groups = []
    for split in ("train", "val"):
        cfg = data_cfg.get(split)
        try:
            data = json.loads(Path(str(cfg["ann_file"])).read_text(encoding="utf-8"))  # type: ignore[index]
            groups.append({str(s["group"]): str(s.get("video")) for s in data["sources"]})
        except (OSError, ValueError, KeyError, TypeError):
            return []
    return [groups[0][g] for g in groups[0] if g in groups[1]]


OPTIMIZERS = ("SGD", "AdamW", "Adam", "Adadelta")  # cvlib.engine.base.build_optimizer, default first
SCHEDULES = ("cosine", "constant", "exponential", "multistep", "flat_cosine", "poly")  # build_lr_schedule


def check_recipe(recipe: dict[str, Any], kind: str = "train", scan_limit: int | None = SCAN_LIMIT_BYTES,
                 scan_data: bool = True) -> tuple[list[str], list[str]]:
    """``(errors, warnings)`` for running ``kind`` (train / eval / predict / ...) with ``recipe``."""
    from cvlib.graph.spec import load_graph_spec

    if wrong := _check_sections(recipe):
        return wrong, []
    if recipe.get("experiment"):
        return _check_experiment(recipe, kind)
    try:
        spec = load_graph_spec(recipe_model(recipe))
        task = get_task(spec.task)
        if task.name == "own":
            raise ValueError("an own experiment is no model graph: name its class in the recipe with experiment:")
    except ValueError as exc:
        return [str(exc)], []
    from cvlib.custom.snapshot import check_kinds, own_types

    errors = [msg for _, msg in check_graph(spec)] + check_compatibility(task, recipe)
    errors += check_kinds(own_types(spec), recipe.get("_code"))
    errors += _check_own_sections(recipe, {n.id for n in spec.nodes}, task, kind)
    errors += _check_training(recipe) if kind == "train" else []
    if kind == "train" and not errors:
        from cvlib import distill

        errors += _check_lora(recipe, not task.kit or _kit(task).trains, task.label)
        errors += distill.check(recipe, task, {n.id for n in spec.nodes})
    errors += _check_patches(spec, recipe) if kind in ("train", "eval", "export") else []
    if task.kit:
        return _check_kit(task, recipe, kind, errors)
    errors += [] if errors else check_head(spec, recipe)
    warnings: list[str] = []
    if kind == "export" and "MaskRCNNHead" in output_heads(spec):
        errors.append("Mask R-CNN cannot be exported to ONNX (its second stage works on a varying number of boxes); "
                      "use a YOLOX-Seg model")
    if task.image_level and scan_data and kind in ("train", "eval"):
        data = recipe.get("data") or {}
        for split in (["train"] if kind == "train" else []) + ["val"]:
            if isinstance(data.get(split), dict) and data[split].get("ann_file"):
                e, w = _scan_classes(data[split]["ann_file"], split, scan_limit)
                errors += e
                warnings += w
    if task.dense and scan_data and kind in ("train", "eval"):
        data = recipe.get("data") or {}
        for split in (["train"] if kind == "train" else []) + ["val"]:
            if isinstance(data.get(split), dict) and data[split].get("ann_file"):
                e, w = _scan_seg(data[split]["ann_file"], split, scan_limit, data[split].get("mask_dir"))
                errors += e
                warnings += w
    if task.topdown and scan_data and kind in ("train", "eval"):
        data = recipe.get("data") or {}
        for split in (["train"] if kind == "train" else []) + ["val"]:
            if isinstance(data.get(split), dict) and data[split].get("ann_file"):
                e, w = _scan_kpt(data[split]["ann_file"], split, scan_limit, recipe)
                errors += e
                warnings += w
    if task.sequence and scan_data and kind in ("train", "eval"):
        data = recipe.get("data") or {}
        for split in (["train"] if kind == "train" else []) + ["val"]:
            if isinstance(data.get(split), dict) and data[split].get("ann_file"):
                e, w = _scan_action(data[split]["ann_file"], split, scan_limit, recipe)
                errors += e
                warnings += w
        shared = _split_overlap(data) if kind == "train" and not errors else []
        if shared:
            errors.append(f"the training and validation sets share {len(shared)} source video(s) (e.g. "
                          f"{Path(shared[0]).name}): every track and window of a video belongs to one side")
    if task.sequence and kind in ("predict", "prelabel", "bench"):
        errors.append("an action model runs on the pose tracks of a video, not on images: use a pipeline "
                      "(template recognize-actions) on a finished pose-tracking job")
    if task.boxes and scan_data and kind in ("train", "eval"):
        data = recipe.get("data") or {}
        for split in (["train"] if kind == "train" else []) + ["val"]:
            peek = isinstance(data.get(split), dict) and _peek_task(data[split].get("ann_file"))
            if peek == "classify":
                errors.append(f"the {split} file is a classification dataset (one class per image, no boxes); a "
                              f"{task.label.lower()} model needs box annotations; pick a classification model")
            elif peek == "semantic_seg":
                errors.append(f"the {split} file is a semantic segmentation dataset (class masks, no boxes); a "
                              f"{task.label.lower()} model needs box annotations; pick a semantic segmentation model")
            elif peek == "action":
                errors.append(f"the {split} file is an action dataset (segments of pose tracks); a "
                              f"{task.label.lower()} model needs box annotations; pick an action model")
            elif peek == "video":
                errors.append(f"the {split} file is a video classification dataset (one class per video, no boxes); a "
                              f"{task.label.lower()} model needs box annotations; pick a video classification model")
            elif peek == "keypoint" and split == "train":
                warnings.append(f"the {split} file is a keypoint dataset: the {task.label.lower()} model learns its "
                                "instance boxes only (keypoints need a keypoint model)")
    if task.needs_masks and scan_data and kind in ("train", "eval"):
        data = recipe.get("data") or {}
        splits = (["train"] if kind == "train" else []) + ["val"]
        for split in splits:
            if isinstance(data.get(split), dict) and data[split].get("ann_file"):
                e, w = _scan(data[split]["ann_file"], split, scan_limit)
                errors += e
                warnings += w
    return errors, warnings


def _check_lora(recipe: dict[str, Any], trains: bool, label: str) -> list[str]:
    from cvlib.weights import lora

    try:
        if lora.settings(recipe) and not trains:
            return [f"{label.lower()} models are not trained by a loss; remove the lora section"]
    except lora.LoRAError as e:
        return [str(e)]
    return []


def _check_patches(spec: Any, recipe: dict[str, Any]) -> list[str]:
    """A ViT cuts its input into patches: every size it will get has to divide into them."""
    from cvlib.graph.validate import GraphError, resolve

    if not any(n.type == "ViTEmbed" for n in spec.nodes):
        return []
    try:
        from cvlib.api import graph_spec_from_recipe

        strides = {s.stride for n in resolve(graph_spec_from_recipe(recipe)).order if n.spec.type == "ViTEmbed"
                   for s in n.out_shapes}
    except (GraphError, ValueError, KeyError):
        return []  # said elsewhere
    size = (recipe.get("data") or {}).get("img_size")
    sizes = list(size) if isinstance(size, (list, tuple)) else [size]
    where = "data.img_size"
    if (recipe.get("input") or {}).get("resize") == "keep_ratio":
        sizes, where = [32], "a picture resized with keep_ratio, which is padded to a multiple of 32,"
    errors = [f"{where} has to be a multiple of {s}, the patch size of the ViT ({', '.join(map(str, sizes))} is not)"
              for s in strides if any(isinstance(v, int) and v % s for v in sizes)]
    scales = (recipe.get("train") or {}).get("multi_scale") or []
    return errors + [f"train.multi_scale: {v} is no multiple of {s}, the patch size of the ViT" for s in strides
                     for v in scales if isinstance(v, int) and v % s][:1]


def _check_own_sections(recipe: dict[str, Any], nodes: set[str], task: Task, kind: str) -> list[str]:
    """What is wrong with ``losses`` (for a training) and ``metrics``."""
    from cvlib.custom.snapshot import check_kinds
    from cvlib.detectors.losses import LossError, terms
    from cvlib.engine.own_metrics import metric_entries

    if kind not in ("train", "eval"):
        return []
    errors, kinds, on = [], [], []
    try:
        if kind == "train" and recipe.get("losses") is not None:
            used = terms(recipe)
            on += [(t.name, t.node) for t in used if t.node]
            kinds += [t.type for t in used if is_own(t.type)]
            if task.kit and not _kit(task).trains:
                errors.append(f"{task.label.lower()} models are not trained by a loss; remove the losses section")
        measured = metric_entries(recipe)
        if measured and task.kit and not _kit(task).own_metrics:
            errors.append(f"{task.label.lower()} is measured on whole videos, not on outputs of the model: it takes no "
                          "metrics of your own; remove the metrics section")
        ev = recipe.get("eval") or {}
        if measured and task.name == "semantic_seg" and (ev.get("flip") or list(ev.get("scales") or [1]) != [1]):
            errors.append("metrics of your own are measured on one run of the model per image: remove eval.flip and "
                          "eval.scales, or the metrics section")
        for e in measured:
            kinds.append(e["type"])
            on += [(e["name"], e["node"])] if e.get("node") else []
    except LossError as e:
        return [str(e)]
    errors += [f"{name}: the model has no node '{node}' (its nodes: {', '.join(sorted(nodes))})"
               for name, node in on if node not in nodes]
    return errors + check_kinds(kinds, recipe.get("_code"), functions=True)


def _kit(task: Task) -> Any:
    from cvlib.kits import kit_class

    return kit_class(task.kit)


def _check_experiment(recipe: dict[str, Any], kind: str) -> tuple[list[str], list[str]]:
    from cvlib.custom.snapshot import check_kinds

    name = recipe["experiment"]
    if not isinstance(name, str) or not is_own(name):
        return [f"experiment names a class of yours, for example my_file.MyExperiment, not {name!r}"], []
    if kind not in ("train", "eval", "predict"):
        return [f"an own experiment can be trained, evaluated and tried on pictures; there is no '{kind}' for it"], []
    if recipe.get("distill"):
        return ["distill is for model graphs; an own experiment calls its teacher itself (cvlib.distill.Teacher in "
                "its training_step)"], []
    extra = [k for k in ("model", "losses", "metrics", "criterion") if recipe.get(k)]
    if extra:
        return [f"the recipe names an experiment, which brings its own {extra[0]}; remove the section {extra[0]}"], []
    errors = check_kinds([name], recipe.get("_code"))
    if kind == "train":
        errors += _check_training(recipe) + _check_lora(recipe, True, "")
    return errors, []


# settings of a training that are numbers
NUMBERS = {"train": ("batch", "steps", "eval_steps", "eval_interval", "save_interval", "log_interval", "seed",
                     "max_steps", "clip_grad", "ema_decay"),
           "optim": ("lr", "weight_decay", "momentum", "base_batch"),
           "schedule": ("epochs", "warmup_epochs", "no_aug_epochs", "warmup_steps", "min_lr_ratio")}


SECTIONS = ("data", "input", "augment", "train", "optim", "schedule", "eval", "lora", "distill")


def _check_sections(recipe: dict[str, Any]) -> list[str]:
    from cvlib.detectors.base import InputSpec

    errors = [f"{k} is a section with settings of its own ({k}.<name>: ...), not {recipe[k]!r}" for k in SECTIONS
              if recipe.get(k) is not None and not isinstance(recipe[k], dict)]
    known = [f.name for f in dataclasses.fields(InputSpec)]
    if not errors and not recipe.get("experiment"):
        errors += [f"input has no setting '{k}' (it has {', '.join(known)})" for k in recipe.get("input") or {}
                   if k not in known]
    return errors


def _check_training(recipe: dict[str, Any]) -> list[str]:
    errors = []
    for section, known in (("optim", OPTIMIZERS), ("schedule", SCHEDULES)):
        value = (recipe.get(section) or {}).get("type", known[0])
        if value not in known:
            errors.append(f"unknown {section}.type '{value}' (expected {', '.join(known)})")
    for section, keys in NUMBERS.items():
        cfg = recipe.get(section) or {}
        errors += [f"{section}.{k} must be a number, not {cfg[k]!r}" for k in keys
                   if cfg.get(k) is not None and (isinstance(cfg[k], bool) or not isinstance(cfg[k], (int, float)))]
    return errors


def _check_kit(task: Task, recipe: dict[str, Any], kind: str, errors: list[str]) -> tuple[list[str], list[str]]:
    from cvlib.kits import kit_class
    from cvlib.projects import KIT_TASKS

    if kind == "export" or (kind == "prelabel" and task.name not in (*KIT_TASKS, "video")):
        what = "exported to ONNX" if kind == "export" else "used for pre-labelling"
        return [*errors, f"{task.label.lower()} models cannot be {what} yet"], []
    if errors:
        return errors, []
    return kit_class(task.kit).check(recipe, kind)


def check_recipe_file(path: str | Path, overrides: list[str] | None = None,
                      kind: str = "train", weights: str | None = None) -> tuple[list[str], list[str]]:
    """:func:`check_recipe` on a recipe file. A recipe that does not load is not judged here (the job
    reports its own error)."""
    from cvlib.core.config import load_recipe

    try:
        recipe = load_recipe(path, overrides, weights)
        if not recipe.get("experiment"):
            recipe["model"]  # noqa: B018
    except Exception:  # noqa: BLE001
        return [], []
    if kind not in ("train", "eval", "predict", "prelabel", "bench", "export"):
        return [], []
    return check_recipe(recipe, kind)

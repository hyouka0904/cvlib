"""Pipeline nodes for image classification: cut detections out of the frame (``crop``), classify whole
images or crops (``classification_model``), and save still images (``image_output``).

Every crop keeps the index of the detection it was cut from, so classes map back to boxes even when some
boxes are skipped (outside the image, zero area, too small, over the crop limit) or crops are batched.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from cvlib.core.schema import Args
from cvlib.pipeline.nodes import ModelParams, Node, Port, RunContext, _err, _safe_name, register, resolve_model
from cvlib.pipeline.spec import CheckContext, Issue
from cvlib.pipeline.types import (
    ClassificationResult,
    Crop,
    CropResult,
    DetectionResult,
    Frame,
    SequenceInfo,
    TrackResult,
)


def crop_detections(image: np.ndarray, det: DetectionResult, padding: float = 0.0, min_size: float = 2.0,
                    max_crops: int = 0, skip: dict[int, str] | None = None) -> CropResult:
    """Cut each detection box (original pixels) out of ``image``.

    The box is widened by ``padding`` (a fraction of its width and height on each side) and clipped to the
    image. A box is skipped when it is not finite (``invalid``), lies entirely outside the image
    (``outside``), has no area left after clipping (``empty``), is narrower or shorter than ``min_size``
    pixels (``small``), or falls past the ``max_crops`` highest-scoring boxes (``limit``; 0: no limit).
    ``skip`` names boxes that are left out beforehand, with their reason (they do not count against the limit)."""
    h, w = image.shape[:2]
    boxes, scores = det.dets.boxes, det.dets.scores
    order = sorted(range(len(boxes)), key=lambda k: -float(scores[k]))
    crops: list[Crop] = []
    skipped: list[dict[str, Any]] = []
    for k in order:
        if skip and k in skip:
            skipped.append({"index": k, "reason": skip[k]})
            continue
        x1, y1, x2, y2 = (float(v) for v in boxes[k])
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            skipped.append({"index": k, "reason": "invalid"})
            continue
        if padding:
            pw, ph = (x2 - x1) * padding, (y2 - y1) * padding
            x1, y1, x2, y2 = x1 - pw, y1 - ph, x2 + pw, y2 + ph
        if x2 <= 0 or y2 <= 0 or x1 >= w or y1 >= h:
            skipped.append({"index": k, "reason": "outside" if x2 > x1 and y2 > y1 else "empty"})
            continue
        cx1, cy1, cx2, cy2 = max(x1, 0.0), max(y1, 0.0), min(x2, float(w)), min(y2, float(h))
        ix1, iy1, ix2, iy2 = int(math.floor(cx1)), int(math.floor(cy1)), int(math.ceil(cx2)), int(math.ceil(cy2))
        if cx2 - cx1 <= 0 or cy2 - cy1 <= 0 or ix2 <= ix1 or iy2 <= iy1:
            skipped.append({"index": k, "reason": "empty"})
            continue
        if cx2 - cx1 < min_size or cy2 - cy1 < min_size:
            skipped.append({"index": k, "reason": "small"})
            continue
        if max_crops and len(crops) >= max_crops:
            skipped.append({"index": k, "reason": "limit"})
            continue
        crops.append(Crop(k, (cx1, cy1, cx2, cy2), image[iy1:iy2, ix1:ix2]))
    crops.sort(key=lambda c: c.index)
    skipped.sort(key=lambda s: s["index"])
    return CropResult(crops, det, skipped)


class CropParams(Args):
    padding: float = Field(0.0, ge=0.0, le=1.0, description="widen each box by this fraction of its size per side")
    min_size: float = Field(2.0, ge=1.0, description="skip boxes narrower or shorter than this (pixels)")
    max_crops: int = Field(0, ge=0, description="crop only the highest-scoring boxes (0: all)")
    classes: list[int] | None = Field(None, description="crop only boxes of these class indices (others: "
                                                        "skipped as 'class')")
    track_box: Literal["detection", "track"] = Field(
        "detection", description="with tracks: crop at the detection the track matched on this frame, or at the "
                                 "tracker's smoothed box")


def track_crops(image: np.ndarray, tr: TrackResult, p: CropParams) -> CropResult:
    """Crops of the tracks of one frame. Row ``i`` of the result's ``source`` is track row ``i``: its box is the
    matched detection's (``track_box="detection"``, when the tracker passed its detections on) or the tracker's
    box. Only tracks matched to a detection on this frame are cropped; lost tracks (no detection: their box is a
    prediction) are skipped as ``no_detection``."""
    from cvlib.tracking.base import FrameDetections, TrackState

    t = tr.tracks
    boxes = np.asarray(t.boxes, np.float64).reshape(-1, 4).copy()
    skip: dict[int, str] = {}
    src = tr.source
    for k, (st, di) in enumerate(zip(t.states, t.det_index.tolist())):
        if st != TrackState.TRACKED or di < 0:
            skip[k] = "no_detection"
        elif p.track_box == "detection" and src is not None and di < len(src.dets.boxes):
            boxes[k] = src.dets.boxes[di]
        if p.classes is not None and k not in skip and int(t.labels[k]) not in p.classes:
            skip[k] = "class"
    det = DetectionResult(FrameDetections(boxes, np.asarray(t.scores, np.float64), np.asarray(t.labels, np.int64)),
                          tr.names)
    res = crop_detections(image, det, p.padding, p.min_size, p.max_crops, skip)
    res.tracks = tr
    return res


@register
class CropNode(Node):
    type, category, label = "crop", "transform", "Crop Detections"
    description = ("Cuts each detection box, or each track matched on this frame, out of the image (clipped to the "
                   "image) for a classifier or keypoint model; every crop remembers which detection or track it "
                   "came from.")
    Params = CropParams
    inputs = {"image": Port("Image", description="the image the detections were found on"),
              "detections": Port("Detections", required=False, description="boxes in original image pixels"),
              "tracks": Port("Tracks", required=False,
                             description="tracks: only those matched to a detection on this frame are cropped")}
    one_of_inputs = ("detections", "tracks")
    exclusive_inputs = ("detections", "tracks")
    outputs = {"crops": "Crops"}
    timing = "crop"

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self.counts = {"boxes": 0, "crops": 0, "skipped": {}}

    def process(self, frame: Frame, inputs: dict[str, Any]) -> dict[str, Any]:
        p: CropParams = self.p  # type: ignore[assignment]
        img = inputs["image"]
        img = img.image if isinstance(img, Frame) else img
        if inputs.get("tracks") is not None:
            res = track_crops(img, inputs["tracks"], p)
        else:
            det = inputs["detections"]
            skip = None
            if p.classes is not None:
                skip = {k: "class" for k, lab in enumerate(det.dets.labels.tolist()) if int(lab) not in p.classes}
            res = crop_detections(img, det, p.padding, p.min_size, p.max_crops, skip)
        self.counts["boxes"] += len(res.source.dets.boxes)
        self.counts["crops"] += len(res.crops)
        for s in res.skipped:
            self.counts["skipped"][s["reason"]] = self.counts["skipped"].get(s["reason"], 0) + 1
        return {"crops": res}

    def close(self) -> dict[str, Any]:
        return dict(self.counts)


def check_trained_model(node_id: str, p: Any, ctx: CheckContext, task_name: str, noun: str) -> list[Issue]:
    """Checks shared by nodes that run a model trained with cvlib (its class map is in the checkpoint): the
    recipe is of ``task_name``, compatible, has weights that exist, carry classes and (deep) load whole."""
    from cvlib.core.config import load_recipe
    from cvlib.engine.predictor import weights_spec
    from cvlib.tasks import check_compatibility, recipe_task

    try:
        recipe_path, weights, overrides = resolve_model(p)
    except (FileNotFoundError, ValueError) as e:
        return [_err(node_id, str(e), "job" if p.job else "recipe")]
    try:
        recipe = load_recipe(recipe_path, overrides)
        task = recipe_task(recipe)
    except Exception as e:
        return [_err(node_id, f"cannot read recipe: {e}", "recipe")]
    if task.name != task_name:
        node = {"detect": "Detection Model", "instance_seg": "Instance Segmentation Model",
                "classify": "Classification Model", "semantic_seg": "Segmentation Model",
                "keypoint": "Keypoint Model"}.get(task.name)
        hint = f"use the {node} node" if node else "this node cannot run it"
        return [_err(node_id, f"'{recipe_path.stem}' is a {task.label} model; this node needs {noun} ({hint})",
                     "recipe")]
    bad = check_compatibility(task, recipe)
    if bad:
        return [_err(node_id, "; ".join(bad), "recipe")]
    short = noun.split(" model")[0].removeprefix("an ").removeprefix("a ")
    if not weights:
        return [_err(node_id, f"no weights: choose a {short} checkpoint or a training job", "weights")]
    spec = weights_spec(weights)
    if "source" in spec:
        return [_err(node_id, f"'{weights}' are backbone weights without classes; use a checkpoint from "
                              f"training a {short} model", "weights")]
    if not Path(spec["path"]).is_file():
        return [_err(node_id, f"checkpoint '{spec['path']}' does not exist", "weights")]
    if ctx.deep:
        from cvlib.api import detector_from_recipe, load_pretrained
        from cvlib.engine.predictor import resolve_classes

        try:
            if task_name == "keypoint":
                from cvlib.data.keypoints import checkpoint_skeleton

                sk = checkpoint_skeleton(spec["path"])
                if sk is None:
                    return [_err(node_id, "the checkpoint has no skeleton (not from cvlib keypoint training)",
                                 "weights")]
                recipe["num_keypoints"] = sk.num_keypoints
            elif not resolve_classes(recipe, weights) and (task_name != "classify" or
                                                           recipe.get("num_classes") is None):
                return [_err(node_id, f"the checkpoint has no class map (not from cvlib {task.label.lower()} "
                                      "training)" + ("; set classes in the recipe" if task_name == "classify" else ""),
                             "weights")]
            rep = load_pretrained(detector_from_recipe(recipe, with_criterion=False), spec)
        except Exception as e:
            return [_err(node_id, f"the checkpoint does not load: {e}", "weights")]
        if rep.shape_mismatch or rep.missing or not rep.loaded:
            return [_err(node_id, f"checkpoint does not match the model: {rep.summary()}", "weights")]
    return []


class ClassifierParams(Args):
    recipe: str = ModelParams.model_fields["recipe"]
    weights: str = Field("", description="a classifier checkpoint from cvlib training (it holds the class map)")
    job: int | None = ModelParams.model_fields["job"]
    checkpoint: str = ModelParams.model_fields["checkpoint"]
    overrides: list[str] = Field(default_factory=list, description="recipe overrides (key=value)")
    top_k: int = Field(3, ge=1, le=20, description="classes listed per result")
    batch: int = Field(32, ge=1, le=1024, description="crops classified per forward pass")
    device: str = ModelParams.model_fields["device"]


@register
class ClassificationModel(Node):
    type, category, label = "classification_model", "model", "Classification Model"
    description = ("Classifies the whole image, or each crop of a Crop Detections node (then every class is "
                   "linked to its detection box).")
    Params = ClassifierParams
    inputs = {"image": Port("Image", required=False, description="classify the whole image"),
              "crops": Port("Crops", required=False, description="classify each detection's crop")}
    one_of_inputs = ("image", "crops")
    exclusive_inputs = ("image", "crops")
    outputs = {"classifications": "Classifications"}
    timing = "classifier"

    @classmethod
    def check(cls, node_id: str, p: ClassifierParams, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        return check_trained_model(node_id, p, ctx, "classify", "an image classification model")

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self.recipe_path, self.weights, self.overrides = resolve_model(self.p)  # type: ignore[arg-type]
        self._pred = None
        self.images = self.crops = 0

    def _predictor(self):
        if self._pred is None:
            from cvlib.engine.predictor import ClassifierPredictor

            p: ClassifierParams = self.p  # type: ignore[assignment]
            device = p.device if p.device != "auto" else self.run.device
            self._pred = ClassifierPredictor(self.recipe_path, self.weights, self.overrides, device, batch=p.batch)
            self.run.log(f"[{self.id}] {self.recipe_path.stem} on {self._pred.device}: "
                         f"weights {self._pred.report.summary()}; classes {', '.join(self._pred.names)}")
        return self._pred

    def process(self, frame: Frame, inputs: dict[str, Any]) -> dict[str, Any]:
        pred = self._predictor()
        k = self.p.top_k  # type: ignore[attr-defined]
        crops: CropResult | None = inputs.get("crops")
        if crops is None:
            img = inputs["image"]
            img = img.image if isinstance(img, Frame) else img
            item = {"index": None, **pred.describe(pred.classify([img])[0], k)}
            self.images += 1
            return {"classifications": ClassificationResult([item], pred.names)}
        scores = pred.classify([c.image for c in crops.crops])
        items = [{"index": c.index, "box": [round(v, 1) for v in c.box], **pred.describe(s, k)}
                 for c, s in zip(crops.crops, scores)]
        self.crops += len(items)
        return {"classifications": ClassificationResult(items, pred.names, crops.source, list(crops.skipped))}

    def close(self) -> dict[str, Any]:
        return {"images": self.images, "crops": self.crops}

    def provenance(self) -> dict[str, Any]:
        from cvlib.engine.predictor import weights_identity
        from cvlib.engine.provenance import file_hash

        out = {"recipe": str(self.recipe_path), "recipe_sha256": file_hash(self.recipe_path),
               "overrides": self.overrides, "weights": weights_identity(self.weights), "task": "classify",
               "job": self.p.job}  # type: ignore[attr-defined]
        if self._pred is not None:
            out.update(load_report=self._pred.report.summary(), model_signature=self._pred.signature,
                       device=str(self._pred.device), classes=self._pred.classes)
        return out


class ImageOutputParams(Args):
    folder: str = Field("images", description="folder in the run folder; one file per input image")
    format: str = Field("jpg", pattern="^(jpg|png)$", description="jpg or png")


@register
class ImageOutput(Node):
    type, category, label = "image_output", "output", "Image Output"
    description = "Saves each rendered image (named after its source image) for still-image pipelines."
    Params = ImageOutputParams
    inputs = {"frames": Port("RenderedFrame", description="rendered or plain images")}
    timing = "output"

    @classmethod
    def check(cls, node_id: str, p: ImageOutputParams, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        return _safe_name(p.folder + "/x.jpg", node_id, "folder", None)

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self.files: list[str] = []
        self._used: set[str] = set()

    def start_sequence(self, seq: SequenceInfo) -> None:
        self._video = seq.name if seq.is_video else None

    def process(self, frame: Frame, inputs: dict[str, Any]) -> dict[str, Any]:
        from cvlib.imageio import imwrite

        img = inputs["frames"]
        img = img.image if isinstance(img, Frame) else img
        stem = f"{self._video}-{frame.index:06d}" if self._video else Path(frame.source).stem
        name, n = stem, 1
        while name in self._used:  # two inputs with the same file name in different folders
            n += 1
            name = f"{stem}-{n}"
        self._used.add(name)
        rel = f"{self.p.folder}/{name}.{self.p.format}"  # type: ignore[attr-defined]
        if not imwrite(str(self.run.path(rel)), img):
            raise OSError(f"cannot write {rel}")
        self.files.append(rel)
        return {}

    def close(self) -> dict[str, Any]:
        return {"folder": self.p.folder, "files": self.files}  # type: ignore[attr-defined]

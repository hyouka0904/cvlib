"""Built-in pipeline nodes.

A node type declares its parameters (a pydantic schema the GUI turns into a form), its typed input
and output ports, and how it processes one frame. Nodes are grouped by category: ``input``,
``model``, ``tracker``, ``visualization``, ``output``. Every registered tracker becomes a tracker node
automatically, so a new tracker needs no pipeline code.

Adding a node type (e.g. a crop or a classifier for Detector → Crop → Classifier) means subclassing
:class:`Node`, declaring ports with the existing types (or a new type in
:mod:`cvlib.pipeline.types`) and registering it in :data:`cvlib.core.registry.PIPELINE_NODES`.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from pydantic import Field

from cvlib.core.registry import PIPELINE_NODES, TRACKERS
from cvlib.core.schema import Args
from cvlib.pipeline.spec import CheckContext, Issue
from cvlib.pipeline.types import (
    ClassificationResult,
    DetectionResult,
    Frame,
    KeypointResult,
    SequenceInfo,
    TrackResult,
)

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


@dataclass(frozen=True)
class Port:
    type: str
    required: bool = True
    description: str = ""


@dataclass
class RunContext:
    """What a running node can use."""

    out_dir: Path  # outputs are written here (renamed to their final folder when the run ends)
    device: str | None = None
    use_cache: bool = True
    log: Any = print

    def path(self, rel: str) -> Path:
        p = self.out_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


class Node:
    type: ClassVar[str] = ""
    category: ClassVar[str] = ""
    label: ClassVar[str] = ""
    description: ClassVar[str] = ""
    Params: ClassVar[type[Args]] = Args
    inputs: ClassVar[dict[str, Port]] = {}
    outputs: ClassVar[dict[str, str]] = {}
    one_of_inputs: ClassVar[tuple[str, ...]] = ()  # at least one of these optional inputs must be connected
    exclusive_inputs: ClassVar[tuple[str, ...]] = ()  # at most one of these inputs may be connected
    needs_video: ClassVar[bool] = False
    is_video: ClassVar[bool] = False  # input nodes: gives video frames
    unit: ClassVar[str] = "frame"  # input nodes: what one item is; with "track" a sequence's items are its tracks
    timing: ClassVar[str] = ""  # timing group in run reports (detector / tracker / visualization / ...)

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        self.id, self.p, self.run = node_id, params, run

    @classmethod
    def check(cls, node_id: str, params: Args, ctx: CheckContext) -> list[Issue]:
        return []

    def start_sequence(self, seq: SequenceInfo) -> None:
        pass

    def process(self, frame: Frame, inputs: dict[str, Any]) -> dict[str, Any]:
        return {}

    def end_sequence(self, seq: SequenceInfo, complete: bool) -> None:
        pass

    def close(self) -> dict[str, Any]:
        return {}

    def provenance(self) -> dict[str, Any]:
        return {}

    def finish(self, result: dict[str, Any], outputs: Path) -> None:
        """After a successful run, with the run record (``result.json`` as a dict, provenance included) and the
        final outputs folder. A node may add files there and notes to ``result["nodes"][self.id]``."""

    @classmethod
    def describe(cls) -> dict[str, Any]:
        """For the GUI palette."""
        return {"type": cls.type, "category": cls.category, "label": cls.label or cls.type,
                "description": cls.description, "schema": cls.Params.model_json_schema(),
                "inputs": {k: {"type": p.type, "required": p.required, "description": p.description}
                           for k, p in cls.inputs.items()},
                "outputs": dict(cls.outputs), "one_of_inputs": list(cls.one_of_inputs),
                "exclusive_inputs": list(cls.exclusive_inputs),
                "needs_video": cls.needs_video, "is_video": cls.is_video}


def register(cls: type[Node]) -> type[Node]:
    PIPELINE_NODES.register(cls.type, category=cls.category)(cls)
    return cls


def _err(node: str, msg: str, fld: str | None = None) -> Issue:
    return Issue("error", msg, node, fld)


# ---------------------------------------------------------------------- inputs
def _video_files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
    return [path]


class VideoInputParams(Args):
    path: str = Field("", description="a video file, or a folder whose videos are processed one after another")
    start: int = Field(0, ge=0, description="first frame to read")
    end: int | None = Field(None, ge=1, description="stop before this frame (default: the end)")
    stride: int = Field(1, ge=1, description="read every n-th frame (the tracker sees the gaps)")


@register
class VideoInput(Node):
    type, category, label = "video_input", "input", "Video Input"
    description = "Reads a video frame by frame (never the whole file at once). Each video is its own sequence."
    Params = VideoInputParams
    outputs = {"frame": "VideoFrame"}
    is_video = True
    timing = "input"

    @classmethod
    def check(cls, node_id: str, p: VideoInputParams, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        if not p.path:
            return [_err(node_id, "choose a video", "path")]
        path = Path(p.path).expanduser()
        if not path.exists():
            return [_err(node_id, f"'{p.path}' does not exist", "path")]
        files = _video_files(path)
        if not files:
            return [_err(node_id, f"no videos in '{p.path}'", "path")]
        bad = [f for f in files if f.suffix.lower() not in VIDEO_SUFFIXES]
        if bad:
            return [_err(node_id, f"'{bad[0].name}' is not a video ({', '.join(VIDEO_SUFFIXES)})", "path")]
        if p.end is not None and p.end <= p.start:
            return [_err(node_id, "end must be after start", "end")]
        if ctx.deep:
            from cvlib.annotate.video import video_info

            lengths = {}
            for f in files:
                lengths[f.name] = video_info(f)[2]
                if lengths[f.name] <= 0:
                    return [_err(node_id, f"cannot read '{f.name}'", "path")]
            if all(n <= p.start for n in lengths.values()):  # nothing would be read
                longest = max(lengths.values())
                return [_err(node_id, f"start ({p.start}) is past the end of the video ({longest} frames)", "start")]
            short = [k for k, n in lengths.items() if n <= p.start]
            if short:
                return [Issue("warning", f"{', '.join(short)}: shorter than start ({p.start}), skipped", node_id,
                              "start")]
        return []

    def sequences(self) -> list[SequenceInfo]:
        from cvlib.annotate.video import video_info

        p: VideoInputParams = self.p  # type: ignore[assignment]
        out = []
        files = _video_files(Path(p.path).expanduser())
        stems = [f.stem for f in files]
        for f in files:
            w, h, n, fps = video_info(f)
            end = min(n, p.end) if p.end is not None else n
            count = max(0, (end - p.start + p.stride - 1) // p.stride)
            # the sequence name names its output files: a.mp4 and a.avi must not write to the same ones
            name = f.stem if stems.count(f.stem) == 1 else f.name.replace(".", "_")
            out.append(SequenceInfo(name, str(f.resolve()), fps, count, w, h, True, p.start, p.stride,
                                    {"end": end, "total_frames": n}))
        return out

    def frames(self, seq: SequenceInfo) -> Iterator[Frame]:
        import cv2

        cap = cv2.VideoCapture(seq.path)
        try:
            idx = 0
            end = seq.extra["end"]
            while idx < seq.start and cap.grab():
                idx += 1
            while idx < end:
                ok, img = cap.read()
                if not ok:
                    break
                yield Frame(img, idx, idx / (seq.fps or 25.0), seq.path)
                idx += 1
                for _ in range(seq.stride - 1):
                    if idx >= end or not cap.grab():
                        idx = end
                        break
                    idx += 1
        finally:
            cap.release()


class ImageInputParams(Args):
    path: str = Field("", description="an image, a folder of images, or a glob pattern")


@register
class ImageInput(Node):
    type, category, label = "image_input", "input", "Image Input"
    description = "Reads still images one at a time. Images are independent: no tracking."
    Params = ImageInputParams
    outputs = {"image": "Image"}
    timing = "input"

    @staticmethod
    def _files(pattern: str) -> list[Path]:
        import glob

        p = Path(pattern).expanduser()
        if p.is_dir():
            return sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES)
        if p.is_file():
            return [p]
        return sorted(Path(f) for f in glob.glob(str(p), recursive=True) if Path(f).suffix.lower() in IMAGE_SUFFIXES)

    @classmethod
    def check(cls, node_id: str, p: ImageInputParams, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        if not p.path:
            return [_err(node_id, "choose an image, a folder or a pattern", "path")]
        if not cls._files(p.path):
            return [_err(node_id, f"no images found at '{p.path}'", "path")]
        return []

    def sequences(self) -> list[SequenceInfo]:
        files = self._files(self.p.path)  # type: ignore[attr-defined]
        self._list = files
        return [SequenceInfo("images", str(Path(self.p.path).expanduser()), 0.0, len(files), 0, 0, False)]  # type: ignore[attr-defined]

    def frames(self, seq: SequenceInfo) -> Iterator[Frame]:
        from cvlib.imageio import imread

        for i, f in enumerate(self._list):
            img = imread(str(f))
            if img is None:
                self.run.log(f"[{self.id}] skipped unreadable image {f}")
                continue
            yield Frame(img, i, 0.0, str(f))


# ---------------------------------------------------------------------- models
def resolve_recipe(ref: str) -> Path:
    """A recipe path, a config id (``builtin/recipes/x.yaml``) or a bare name (``yolox_s_coco``)."""
    from cvlib.catalog import config_roots, resolve_config

    p = Path(ref).expanduser()
    if p.is_file():
        return p.resolve()
    try:
        return resolve_config(ref)
    except KeyError:
        pass
    for root in config_roots().values():
        for cand in (root / "recipes" / ref, root / "recipes" / f"{ref}.yaml"):
            if cand.is_file():
                return cand.resolve()
    raise FileNotFoundError(f"no recipe '{ref}'")


class ModelParams(Args):
    recipe: str = Field("", description="recipe (model + preprocessing): a name, config id or path")
    weights: str = Field("", description="official weights name or a checkpoint file")
    job: int | None = Field(None, ge=1, description="a finished training job: its recipe and best.pt are used")
    checkpoint: str = Field("best", pattern="^(best|last)$", description="with a job: best.pt or last.pt")
    overrides: list[str] = Field(default_factory=list, description="recipe overrides (key=value)")
    conf: float = Field(0.05, ge=0.0, le=1.0,
                        description="confidence floor; keep it below the tracker's low threshold")
    classes: list[int] | None = Field(None, description="keep only these class indices")
    num_classes: int | None = Field(None, ge=1, description="override the recipe's class count")
    device: str = Field("auto", pattern="^(auto|cpu|cuda(:[0-9]+)?)$", description="auto, cpu or cuda")
    use_cache: bool = Field(True, description="reuse detections of the same video, weights and settings")


def resolve_model(p: ModelParams) -> tuple[Path, str, list[str]]:
    """``(recipe path, weights, overrides)``, from a training job when one is given."""
    if p.job is not None:
        from cvlib.scheduler.db import Job, open_db

        with open_db()() as s:
            job = s.get(Job, p.job)
            if job is None:
                raise FileNotFoundError(f"no job {p.job}")
            if job.kind != "train":
                raise ValueError(f"job {p.job} is a {job.kind} job, not a training job")
            ckpt = Path(job.work_dir) / f"{p.checkpoint}.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"job {p.job} has no {ckpt.name} yet")
            return Path(job.recipe), p.weights or str(ckpt), list(job.overrides or []) + list(p.overrides)
    if not p.recipe:
        raise ValueError("choose a recipe or a training job")
    return resolve_recipe(p.recipe), p.weights, list(p.overrides)


class RecipeNode(Node):
    """Base of the nodes that run a model given by a recipe and weights (or a training job): the predictor is
    built on first use (``_load``), and the run record says which model it was."""

    category = "model"
    task: ClassVar[str] = ""

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self.recipe_path, self.weights, self.overrides = resolve_model(self.p)  # type: ignore[arg-type]
        self._pred: Any = None

    def _load(self, device: str | None) -> Any:
        """The predictor on ``device`` (see :mod:`cvlib.engine.predictor`)."""
        raise NotImplementedError

    def _about(self) -> dict[str, Any]:
        """What the run record says about the loaded model besides its weights and device."""
        return {}

    def _predictor(self) -> Any:
        if self._pred is None:
            device = self.p.device if self.p.device != "auto" else self.run.device  # type: ignore[attr-defined]
            self._pred = self._load(device)
            self.run.log(f"[{self.id}] {self.recipe_path.stem} on {self._pred.device}: "
                         f"weights {self._pred.report.summary()}")
        return self._pred

    def provenance(self) -> dict[str, Any]:
        from cvlib.engine.predictor import weights_identity
        from cvlib.engine.provenance import file_hash

        out = {"recipe": str(self.recipe_path), "recipe_sha256": file_hash(self.recipe_path),
               "overrides": self.overrides, "weights": weights_identity(self.weights), "task": self.task,
               "job": self.p.job}  # type: ignore[attr-defined]
        if self._pred is not None:
            out.update(load_report=self._pred.report.summary(), model_signature=self._pred.signature,
                       device=str(self._pred.device), **self._about())
        return out


class ModelNode(RecipeNode):
    Params = ModelParams
    inputs = {"image": Port("Image", description="image or video frame")}
    timing = "detector"
    task: ClassVar[str] = "detect"

    @classmethod
    def check(cls, node_id: str, p: ModelParams, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        from cvlib.core.config import load_recipe
        from cvlib.engine.predictor import weights_spec
        from cvlib.tasks import get_task, recipe_task
        from cvlib.weights.download import SOURCES

        try:
            recipe_path, weights, overrides = resolve_model(p)
        except (FileNotFoundError, ValueError) as e:
            return [_err(node_id, str(e), "job" if p.job else "recipe")]
        try:
            recipe = load_recipe(recipe_path, overrides, weights)
            task = recipe_task(recipe)
        except Exception as e:
            return [_err(node_id, f"cannot read recipe: {e}", "recipe")]
        if task.name != cls.task:
            want = get_task(cls.task).label
            return [_err(node_id, f"'{recipe_path.stem}' is a {task.label} model; this node needs a {want} model "
                                  f"(use the {'Instance Segmentation' if task.name == 'instance_seg' else 'Detection'}"
                                  " Model node)", "recipe")]
        if not weights:
            return [_err(node_id, "no weights: choose official weights, a checkpoint or a training job", "weights")]
        spec = weights_spec(weights)
        if "source" not in spec and not Path(spec["path"]).is_file():
            return [_err(node_id, f"checkpoint '{spec['path']}' does not exist", "weights")]
        if "source" in spec and spec["source"] not in SOURCES:
            return [_err(node_id, f"unknown weights '{weights}'", "weights")]
        if ctx.deep and "source" not in spec:
            return cls._check_checkpoint(node_id, recipe, spec, p)
        return []

    @staticmethod
    def _check_checkpoint(node_id: str, recipe: dict, spec: dict, p: ModelParams) -> list[Issue]:
        """Load the checkpoint into the model built from the recipe: every tensor must fit."""
        from cvlib.api import detector_from_recipe, load_pretrained
        from cvlib.data.names import fill_num_classes

        recipe = dict(recipe)
        if p.num_classes is not None:
            recipe["num_classes"] = p.num_classes
        fill_num_classes(recipe)
        try:
            det = detector_from_recipe(recipe, with_criterion=False)
            rep = load_pretrained(det, spec)
        except Exception as e:
            return [_err(node_id, f"the checkpoint does not load: {e}", "weights")]
        if rep.shape_mismatch or rep.missing or not rep.loaded:
            hint = ""
            if any("cls" in k or "class" in k for k in rep.shape_mismatch):
                hint = " (different number of classes? set num_classes or pick the matching recipe)"
            return [_err(node_id, f"checkpoint does not match the model: {rep.summary()}{hint}", "weights")]
        return []

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self._cached = None
        self._writer = None
        self.frames_run = self.frames_cached = 0
        self.cache_hits: list[str] = []
        self._recipe = None

    def _load(self, device: str | None) -> Any:
        from cvlib.engine.predictor import Predictor

        p: ModelParams = self.p  # type: ignore[assignment]
        return Predictor(self.recipe_path, self.weights, self.overrides, device, p.conf, p.num_classes)

    def _recipe_info(self) -> tuple[list[str] | None, str]:
        """Class names and model signature without loading weights (for cache hits)."""
        if self._recipe is None:
            from cvlib.core.config import load_recipe
            from cvlib.data.names import fill_num_classes, recipe_class_names
            from cvlib.engine.predictor import model_signature

            p: ModelParams = self.p  # type: ignore[assignment]
            r = load_recipe(self.recipe_path, self.overrides, self.weights)
            if p.num_classes is not None:
                r["num_classes"] = p.num_classes
            fill_num_classes(r)
            r["postprocess"] = {**(r.get("postprocess") or {}), "score_thr": float(p.conf)}
            self._recipe = (recipe_class_names(r), model_signature(r))
        return self._recipe

    def start_sequence(self, seq: SequenceInfo) -> None:
        self._cached = self._writer = None
        p: ModelParams = self.p  # type: ignore[assignment]
        if not (seq.is_video and p.use_cache and self.run.use_cache):
            return
        import cvlib
        from cvlib.engine.predictor import file_sha256, weights_identity
        from cvlib.pipeline.cache import DetectionCache, cache_key

        _, signature = self._recipe_info()
        wid = weights_identity(self.weights)  # official weights without a recorded hash are told apart by name
        parts = {"video": file_sha256(seq.path), "weights": wid["sha256"] or f"{wid['kind']}:{wid['weights']}",
                 "model": signature, "conf": p.conf, "classes": p.classes, "masks": self.task == "instance_seg",
                 "start": seq.start, "end": seq.extra.get("end"), "stride": seq.stride, "cvlib": cvlib.__version__}
        key = cache_key(**parts)
        cache = DetectionCache()
        self._cached = cache.load(key)
        if self._cached is not None:
            self.cache_hits.append(seq.name)
            self.run.log(f"[{self.id}] detections of '{seq.name}' come from the cache ({key[:12]})")
        else:
            self._writer = cache.writer(key, {**parts, "sequence": seq.name, "path": seq.path,
                                              "recipe": str(self.recipe_path), "weights_ref": self.weights})

    def process(self, frame: Frame, inputs: dict[str, Any]) -> dict[str, Any]:
        from cvlib.tracking.base import FrameDetections

        if self._cached is not None:
            dets, polys = self._cached.get(frame.index)
            self.frames_cached += 1
            names = self._recipe_info()[0]
        else:
            pred = self._predictor()
            d, polys = pred(inputs["image"].image)
            dets = FrameDetections.from_detections(d)
            classes = self.p.classes  # type: ignore[attr-defined]
            keep = np.isfinite(dets.boxes).all(1) & np.isfinite(dets.scores)  # a broken model must not break tracking
            if classes is not None:
                keep &= np.isin(dets.labels, classes)
            if not keep.all():
                dets = FrameDetections(dets.boxes[keep], dets.scores[keep], dets.labels[keep])
                if polys is not None:
                    polys = [q for q, k in zip(polys, keep) if k]
            names = pred.names
            self.frames_run += 1
            if self._writer is not None:
                self._writer.add(frame.index, dets, polys)
        out = DetectionResult(dets, names, polys if self.task == "instance_seg" else None)
        return {"detections": out}

    def end_sequence(self, seq: SequenceInfo, complete: bool) -> None:
        if self._writer is not None and complete:
            self._writer.commit()
        self._writer = None

    def close(self) -> dict[str, Any]:
        return {"frames_run": self.frames_run, "frames_cached": self.frames_cached, "cache_hits": self.cache_hits}


@register
class DetectionModel(ModelNode):
    type, label = "detection_model", "Detection Model"
    description = "Runs a detector (YOLOX, RTMDet, FCOS, RT-DETR, D-FINE, ...) on each image or frame."
    outputs = {"detections": "Detections"}
    task = "detect"


@register
class InstanceSegModel(ModelNode):
    type, label = "instance_seg_model", "Instance Segmentation Model"
    description = "Runs an instance segmentation model (YOLOX-Seg); each detection carries its mask outline."
    outputs = {"detections": "InstanceMasks"}
    task = "instance_seg"


# ---------------------------------------------------------------------- trackers
class TrackerNode(Node):
    category = "tracker"
    inputs = {"detections": Port("Detections", description="detections or instance masks of each frame")}
    outputs = {"tracks": "Tracks"}
    needs_video = True
    timing = "tracker"
    tracker_name: ClassVar[str] = ""

    @classmethod
    def check(cls, node_id: str, p: Args, ctx: CheckContext) -> list[Issue]:
        tracker_cls = TRACKERS.get(cls.tracker_name)
        floor = tracker_cls.min_score(p)
        up = ctx.upstream(node_id, "detections")
        if up is not None and up.id in ctx.params and hasattr(ctx.params[up.id], "conf"):
            conf = ctx.params[up.id].conf
            if conf > floor:
                return [Issue("warning", f"'{up.id}' keeps only detections with score >= {conf:g}, but "
                                         f"{cls.label} uses scores down to {floor:g}; lower the model's conf "
                                         f"so it can use them", node_id)]
        return []

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self.tracker = TRACKERS.get(self.tracker_name)(params)
        self._out = None
        self.track_ids: set[tuple[str, int]] = set()  # (sequence, id)
        self.files: dict[str, str] = {}
        self.names: list[str] | None = None

    def start_sequence(self, seq: SequenceInfo) -> None:
        self.tracker.reset(seq.fps or 30.0)  # a new video: nothing carries over
        rel = f"tracks/{self.id}/{seq.name}.jsonl"
        self.files[seq.name] = rel
        self._out = self.run.path(rel).open("w", encoding="utf-8")
        self._ids_seq: set[int] = set()

    def process(self, frame: Frame, inputs: dict[str, Any]) -> dict[str, Any]:
        det: DetectionResult = inputs["detections"]
        self.names = self.names or (list(det.names) if det.names else None)
        out = self.tracker.update(det.dets, frame.index)
        polys = None
        if det.polygons is not None:
            polys = [det.polygons[i] if i >= 0 else None for i in out.det_index.tolist()]
        rows = [[int(i), *[round(float(v), 1) for v in b], round(float(s), 3), int(lab), st.value[0], int(di)]
                for i, b, s, lab, st, di in zip(out.ids, out.boxes, out.scores, out.labels, out.states,
                                                out.det_index)]
        self._out.write(json.dumps({"f": frame.index, "t": rows}, separators=(",", ":")) + "\n")
        self._ids_seq.update(int(i) for i in out.ids)
        return {"tracks": TrackResult(out, det.names, polys, det)}

    def end_sequence(self, seq: SequenceInfo, complete: bool) -> None:
        if self._out is not None:
            self._out.close()
            self._out = None
        self.track_ids.update((seq.name, i) for i in self._ids_seq)

    def close(self) -> dict[str, Any]:
        return {"tracks": len(self.track_ids), "files": self.files, "class_names": self.names,
                "format": "one JSON line per frame: f = frame, t = [[id, x1, y1, x2, y2, score, class, state, det]]"}

    def provenance(self) -> dict[str, Any]:
        return {"tracker": self.tracker_name, "params": self.p.model_dump()}


class PoseTrackerNode(TrackerNode):
    """A tracker that also compares skeletons: keypoints per detection go in, keypoints per track come out."""

    inputs = {"keypoints": Port("Keypoints", description="the keypoints of each detection of the frame, from a "
                                                         "Keypoint Model whose Crop node is fed by the detector")}
    outputs = {"tracks": "Tracks", "keypoints": "Keypoints"}

    @classmethod
    def check(cls, node_id: str, p: Args, ctx: CheckContext) -> list[Issue]:
        from cvlib.pipeline.kpt_nodes import keypoint_track_source

        kp = ctx.upstream(node_id, "keypoints")
        src = keypoint_track_source(ctx, kp.id) if kp is not None else None
        if src is not None:
            return [_err(node_id, f"these keypoints already belong to the tracks of '{src}'; feed the Crop node with "
                                  "the detector's detections", "keypoints")]
        return []

    def process(self, frame: Frame, inputs: dict[str, Any]) -> dict[str, Any]:
        kp: KeypointResult = inputs["keypoints"]
        src = kp.source
        if src is None or kp.tracks is not None:
            raise ValueError(f"'{self.id}' needs the keypoints of detections")
        k = len(kp.skeleton.get("keypoints") or [])
        pts = np.full((len(src.dets.boxes), k, 3), np.nan)
        for it in kp.items:
            pts[it["index"]] = [[q["x"], q["y"], q["score"]] for q in it["keypoints"]]
        src.dets.keypoints, src.dets.sigmas = pts, kp.skeleton.get("sigmas") or None
        tr: TrackResult = super().process(frame, {"detections": src})["tracks"]
        return {"tracks": tr, "keypoints": keypoints_by_track(kp, tr)}


def keypoints_by_track(kp: KeypointResult, tr: TrackResult) -> KeypointResult:
    """The keypoints of a frame's detections as those of the tracks matched to them: row ``i`` is track row ``i``."""
    from cvlib.tracking.base import FrameDetections

    t = tr.tracks
    by_det = {it["index"]: it for it in kp.items}
    why = {s["index"]: s["reason"] for s in kp.skipped}
    boxes = np.asarray(t.boxes, np.float64).reshape(-1, 4).copy()
    items, skipped = [], []
    for i, d in enumerate(t.det_index.tolist()):
        if d >= 0:
            boxes[i] = kp.source.dets.boxes[d]  # type: ignore[union-attr]
        if d in by_det:
            items.append({**by_det[d], "index": i})
        else:
            skipped.append({"index": i, "reason": why.get(d, "no keypoints") if d >= 0 else "no_detection"})
    source = DetectionResult(FrameDetections(boxes, t.scores, t.labels), tr.names)
    return KeypointResult(items, kp.skeleton, source, skipped, tr, kp.min_score)


def _register_trackers() -> None:
    import cvlib.tracking  # noqa: F401  (registers the built-in trackers)

    for entry in TRACKERS:
        if entry.name in PIPELINE_NODES:
            continue
        tcls = entry.obj
        label = {"sort": "SORT", "bytetrack": "ByteTrack",
                 "bytetrack_pose": "ByteTrack + keypoints"}.get(entry.name, entry.name)
        doc = (tcls.__module__ and (__import__(tcls.__module__, fromlist=["_"]).__doc__ or "")).strip().split("\n")[0]
        base = PoseTrackerNode if getattr(tcls, "uses_keypoints", False) else TrackerNode
        node = type(f"{tcls.__name__}Node", (base,), {
            "type": entry.name, "label": label, "Params": tcls.Params, "tracker_name": entry.name,
            "description": doc + (" (default tracker)" if entry.meta.get("default") else "")})
        register(node)


_register_trackers()


# ---------------------------------------------------------------------- visualization
def track_color(track_id: int) -> tuple[int, int, int]:
    """The same colour for a track id everywhere (BGR); the GUI uses the same formula."""
    h = (int(track_id) * 47) % 360
    import colorsys

    r, g, b = colorsys.hsv_to_rgb(h / 360.0, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


class VisualizationParams(Args):
    show_boxes: bool = True
    show_ids: bool = Field(True, description="track ids (with class names)")
    show_scores: bool = False
    show_masks: bool = True
    show_trails: bool = Field(True, description="the path of each track")
    trail_length: int = Field(30, ge=1, le=10000, description="frames of path to draw")
    show_lost: bool = Field(False, description="also draw lost tracks (predicted boxes, dashed)")
    show_keypoints: bool = Field(True, description="skeletons (with tracks: in the track's colour)")
    line_width: int = Field(2, ge=1, le=10)


@register
class Visualization(Node):
    type, category, label = "visualization", "visualization", "Visualization"
    description = ("Draws detections, masks, track ids and trails on the frame; with classifications, the class "
                   "of the image or of each box (#detection det-class score > class score).")
    Params = VisualizationParams
    inputs = {"image": Port("Image"), "detections": Port("Detections", required=False),
              "tracks": Port("Tracks", required=False),
              "classifications": Port("Classifications", required=False,
                                      description="whole-image class, or the class of each detection"),
              "keypoints": Port("Keypoints", required=False, description="skeletons of the detections")}
    one_of_inputs = ("detections", "tracks", "classifications", "keypoints")
    outputs = {"rendered": "RenderedFrame"}
    timing = "visualization"

    @classmethod
    def check(cls, node_id: str, p: Args, ctx: CheckContext) -> list[Issue]:
        return check_keypoints_match_tracks(node_id, ctx)

    def start_sequence(self, seq: SequenceInfo) -> None:
        self.trails: dict[int, deque] = {}

    def process(self, frame: Frame, inputs: dict[str, Any]) -> dict[str, Any]:
        import cv2

        p: VisualizationParams = self.p  # type: ignore[assignment]
        img = frame.image.copy()
        lw = p.line_width
        tr: TrackResult | None = inputs.get("tracks")
        det: DetectionResult | None = inputs.get("detections")
        cls_res: ClassificationResult | None = inputs.get("classifications")
        kp: KeypointResult | None = inputs.get("keypoints")
        if kp is not None and tr is None:
            from cvlib.viz import draw_keypoints

            thr = kp.min_score if p.show_keypoints else 2.0  # nothing reaches 2.0: boxes only
            drawn = []
            for o in kp.objects():
                if o.get("keypoints") is None:  # a skipped detection: its box, if it has one, in grey
                    b = o.get("det_box")
                    if b is not None and p.show_boxes:
                        drawn.append({"box": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                                      "label": f"#{o['index'] + 1} {o.get('skip_reason', '')}"})
                    continue
                label = f"#{o['track_id']}" if "track_id" in o else f"#{o['index'] + 1} {o.get('det_name', '')}"
                if p.show_scores:
                    label += f" {o['det_score']:.2f}/{o['score']:.2f}"
                drawn.append({"box": o["box"] if p.show_boxes else None, "label": label,
                              "keypoints": [[q["x"], q["y"], q["score"]] for q in o["keypoints"]]})
            return {"rendered": draw_keypoints(img, drawn, kp.skeleton.get("edges") or [], thr)}
        if cls_res is not None and tr is None:
            from cvlib.viz import draw_box_classifications, draw_classification

            if cls_res.source is None:  # whole-image class
                return {"rendered": draw_classification(img, cls_res.items[0]) if cls_res.items else img}
            return {"rendered": draw_box_classifications(img, cls_res.objects())}
        if tr is None and det is not None:
            from cvlib.viz import _color

            if p.show_masks and det.polygons:
                overlay = img.copy()
                for poly, lab in zip(det.polygons, det.dets.labels.tolist()):
                    if poly:
                        cv2.fillPoly(overlay, [np.round(np.asarray(poly).reshape(-1, 2)).astype(np.int32)], _color(lab))
                img = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
            for b, s, lab in zip(det.dets.boxes, det.dets.scores, det.dets.labels.tolist()):
                c = _color(lab)
                x1, y1, x2, y2 = (int(round(v)) for v in b)
                if p.show_boxes:
                    cv2.rectangle(img, (x1, y1), (x2, y2), c, lw)
                name = det.names[lab] if det.names and 0 <= lab < len(det.names) else str(lab)
                text = f"{name} {s:.2f}" if p.show_scores else name
                cv2.putText(img, text, (x1, max(10, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
            return {"rendered": img}
        if tr is None:
            return {"rendered": img}
        t = tr.tracks
        if p.show_masks and tr.polygons:
            overlay = img.copy()
            for poly, i in zip(tr.polygons, t.ids.tolist()):
                if poly:
                    cv2.fillPoly(overlay, [np.round(np.asarray(poly).reshape(-1, 2)).astype(np.int32)], track_color(i))
            img = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
        for i, b, s, lab, st in zip(t.ids.tolist(), t.boxes, t.scores, t.labels.tolist(), t.states):
            lost = st.value == "lost"
            if lost and not p.show_lost:
                continue
            c = track_color(i)
            x1, y1, x2, y2 = (int(round(v)) for v in b)
            if not lost:
                trail = self.trails.setdefault(i, deque(maxlen=p.trail_length))
                trail.append(((x1 + x2) // 2, (y1 + y2) // 2))
            if p.show_trails and i in self.trails and len(self.trails[i]) > 1:
                pts = np.array(self.trails[i], np.int32)
                cv2.polylines(img, [pts], False, c, max(1, lw - 1), cv2.LINE_AA)
            if p.show_boxes:
                if lost:
                    for k in range(x1, x2, 8):
                        cv2.line(img, (k, y1), (min(k + 4, x2), y1), c, 1)
                        cv2.line(img, (k, y2), (min(k + 4, x2), y2), c, 1)
                else:
                    cv2.rectangle(img, (x1, y1), (x2, y2), c, lw)
            if p.show_ids:
                name = tr.names[lab] if tr.names and 0 <= lab < len(tr.names) else str(lab)
                text = f"#{i} {name}" + (f" {s:.2f}" if p.show_scores else "")
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, max(th + 6, y1)), c, -1)
                cv2.putText(img, text, (x1 + 2, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
                            cv2.LINE_AA)
        alive = set(t.ids.tolist())
        for k in [k for k in self.trails if k not in alive]:
            del self.trails[k]
        if kp is not None and p.show_keypoints and kp.tracks is not None:
            from cvlib.viz import draw_keypoints

            drawn = [{"keypoints": [[q["x"], q["y"], q["score"]] for q in o["keypoints"]],
                      "color": track_color(o["track_id"])}
                     for o in kp.objects() if o.get("keypoints") is not None]
            img = draw_keypoints(img, drawn, kp.skeleton.get("edges") or [], kp.min_score)
        return {"rendered": img}


# ---------------------------------------------------------------------- outputs
def check_keypoints_match_tracks(node_id: str, ctx: CheckContext) -> list[Issue]:
    """Keypoints of one tracker's tracks drawn or written next to another tracker's tracks would pair IDs wrongly."""
    kp, tr = ctx.upstream(node_id, "keypoints"), ctx.upstream(node_id, "tracks")
    if kp is None or tr is None:
        return []
    from cvlib.pipeline.kpt_nodes import keypoint_track_source

    src = keypoint_track_source(ctx, kp.id)
    if src is None:
        return [Issue("warning", f"'{kp.id}' estimates keypoints of detections, not of tracks: they carry no track "
                                 f"ID; feed its Crop node with '{tr.id}'.tracks", node_id, "keypoints")]
    if src != tr.id:
        return [_err(node_id, f"the keypoints belong to the tracks of '{src}' but the tracks come from '{tr.id}'; "
                              "connect both to the same tracker", "tracks")]
    return []


def unique_name(stem: str, used: set[str]) -> str:
    """``stem``, or ``stem-2``, ``stem-3``... when taken (inputs of the same name in different folders); the
    name is added to ``used``."""
    name, n = stem, 1
    while name in used:
        n += 1
        name = f"{stem}-{n}"
    used.add(name)
    return name


def _safe_name(name: str, node_id: str, fld: str, suffixes: tuple[str, ...] | None) -> list[Issue]:
    from pathlib import PurePosixPath, PureWindowsPath

    p = Path(name)
    # both path rules: a pipeline checked on Linux may run on Windows ('..\\x', 'C:x', '\\x')
    if not name or any(q.anchor or ".." in q.parts for q in (PurePosixPath(name), PureWindowsPath(name))):
        return [_err(node_id, "give a file name inside the run folder (no absolute paths or '..')", fld)]
    if suffixes is not None and p.suffix.lower() not in suffixes:
        return [_err(node_id, f"unsupported format '{p.suffix or name}'; use {', '.join(suffixes)}", fld)]
    return []


class VideoOutputParams(Args):
    filename: str = Field("tracked.mp4", description="file name in the run folder (.mp4, .avi or .mkv)")
    fps: float | None = Field(None, gt=0, description="frame rate (default: the source's, divided by the stride)")
    preview_every: float = Field(2.0, ge=0, description="seconds between live previews (0: none)")


@register
class VideoOutput(Node):
    type, category, label = "video_output", "output", "Video Output"
    description = "Writes the frames to a video file, one per input video (H.264 when OpenCV has it, else MPEG-4)."
    Params = VideoOutputParams
    inputs = {"frames": Port("RenderedFrame", description="rendered or plain frames")}
    needs_video = True
    timing = "output"

    @classmethod
    def check(cls, node_id: str, p: VideoOutputParams, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        return _safe_name(p.filename, node_id, "filename", (".mp4", ".avi", ".mkv"))

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self.files: dict[str, str] = {}
        self._writer = None
        self._last_preview = 0.0

    def start_sequence(self, seq: SequenceInfo) -> None:
        self._seq = seq
        self._writer = None
        p = Path(self.p.filename)  # type: ignore[attr-defined]
        self._rel = str(p) if not self.files else str(p.with_name(f"{p.stem}-{seq.name}{p.suffix}"))
        self.files[seq.name] = self._rel

    def process(self, frame: Frame, inputs: dict[str, Any]) -> dict[str, Any]:
        img = inputs["frames"]
        img = img.image if isinstance(img, Frame) else img
        if self._writer is None:
            from cvlib.viz import video_writer

            fps = self.p.fps or (self._seq.fps or 25.0) / self._seq.stride  # type: ignore[attr-defined]
            self._writer = video_writer(self.run.path(self._rel), fps, (img.shape[1], img.shape[0]))
        self._writer.write(img)
        every = self.p.preview_every  # type: ignore[attr-defined]
        if every and time.monotonic() - self._last_preview >= every:
            from cvlib.imageio import imwrite_atomic

            self._last_preview = time.monotonic()
            # the GUI may be reading the last one: then this preview is left out
            imwrite_atomic(self.run.out_dir.parent / "preview.jpg", img)
        return {}

    def end_sequence(self, seq: SequenceInfo, complete: bool) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def close(self) -> dict[str, Any]:
        return {"files": self.files}


class JSONOutputParams(Args):
    filename: str = Field("results.jsonl", description="JSON Lines file in the run folder: one line per frame")


@register
class JSONOutput(Node):
    type, category, label = "json_output", "output", "JSON Output"
    description = ("Writes detections, tracks, classifications and/or keypoints of every frame as JSON Lines "
                   "(per-detection classes or skeletons: an 'objects' list linking each box to them).")
    Params = JSONOutputParams
    inputs = {"detections": Port("Detections", required=False), "tracks": Port("Tracks", required=False),
              "classifications": Port("Classifications", required=False),
              "keypoints": Port("Keypoints", required=False)}
    one_of_inputs = ("detections", "tracks", "classifications", "keypoints")
    timing = "output"

    @classmethod
    def check(cls, node_id: str, p: JSONOutputParams, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        return _safe_name(p.filename, node_id, "filename", (".jsonl",)) + check_keypoints_match_tracks(node_id, ctx)

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self._f = self.run.path(self.p.filename).open("w", encoding="utf-8")  # type: ignore[attr-defined]
        self.lines = 0
        self._skeleton: dict[str, Any] | None = None
        self._by_track = False

    def start_sequence(self, seq: SequenceInfo) -> None:
        self._seq = seq.name

    def process(self, frame: Frame, inputs: dict[str, Any]) -> dict[str, Any]:
        rec: dict[str, Any] = {"sequence": self._seq, "frame": frame.index, "time": round(frame.time, 3),
                               "source": frame.source}
        det: DetectionResult | None = inputs.get("detections")
        if det is not None:
            rec["detections"] = [
                {"box": [round(float(v), 1) for v in b], "score": round(float(s), 4), "label": int(lab),
                 **({"name": det.names[lab]} if det.names and 0 <= lab < len(det.names) else {}),
                 **({"polygon": det.polygons[k]} if det.polygons is not None else {})}
                for k, (b, s, lab) in enumerate(zip(det.dets.boxes, det.dets.scores, det.dets.labels.tolist()))]
        tr: TrackResult | None = inputs.get("tracks")
        if tr is not None:
            recs = tr.tracks.to_list()
            for k, r in enumerate(recs):
                lab = r["label"]
                if tr.names and 0 <= lab < len(tr.names):
                    r["name"] = tr.names[lab]
                if tr.polygons is not None:
                    r["polygon"] = tr.polygons[k]  # the mask of this track on this frame
            rec["tracks"] = recs
        cr: ClassificationResult | None = inputs.get("classifications")
        if cr is not None:
            if cr.source is None:
                rec["classification"] = cr.items[0] if cr.items else None
            else:  # every detection with its class, or why it has none
                rec["objects"] = cr.objects()
        kp: KeypointResult | None = inputs.get("keypoints")
        if kp is not None:  # every detection (or track) with its skeleton (original pixels), or why it has none
            rec["height"], rec["width"] = frame.image.shape[:2]
            rec["skeleton"] = kp.skeleton.get("keypoints")
            rec["skeleton_edges"] = kp.skeleton.get("edges") or []
            rec["keypoints"] = kp.objects()
            if self._skeleton is None:
                self._skeleton = kp.skeleton
                self._by_track = kp.tracks is not None
        self._f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.lines += 1
        return {}

    def end_sequence(self, seq: SequenceInfo, complete: bool) -> None:
        if not complete:  # the run stopped: release the file so the half-written run folder can be removed
            self._f.close()

    def close(self) -> dict[str, Any]:
        self._f.close()
        out: dict[str, Any] = {"file": self.p.filename, "lines": self.lines}  # type: ignore[attr-defined]
        if self._skeleton is not None:
            out["keypoints"] = "tracks" if self._by_track else "detections"
        return out

    def finish(self, result: dict[str, Any], outputs: Path) -> None:
        """With keypoints: ``<file stem>.meta.json`` next to the JSON Lines file, with the skeleton, the format
        and its conventions, the sequences and where the models, weights and parameters came from."""
        if self._skeleton is None:
            return
        from cvlib.pipeline.pose import POSE_FORMAT, pose_meta

        rel = str(Path(self.p.filename).with_suffix(".meta.json"))  # type: ignore[attr-defined]
        meta = pose_meta(result, self.id, self._skeleton, self._by_track)
        (outputs / rel).write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
        result["nodes"][self.id].update(meta=rel, format=POSE_FORMAT)


class MOTOutputParams(Args):
    folder: str = Field("mot", description="folder in the run folder; one <video>.txt per input video")
    ground_truth: str = Field("", description="optional: MOTChallenge gt.txt (one video) or a folder with "
                                              "<video>/gt/gt.txt, to evaluate the tracks")
    class_names: list[str] | None = Field(None, description="class names for the evaluation report")


@register
class MOTOutput(Node):
    type, category, label = "mot_output", "output", "MOT Output"
    description = ("Writes tracks in MOTChallenge format (frame,id,x,y,w,h,score,class,-1) and, with ground "
                   "truth, evaluates them (HOTA, MOTA, IDF1, ...) and lists the errors.")
    Params = MOTOutputParams
    inputs = {"tracks": Port("Tracks")}
    needs_video = True
    timing = "output"

    @classmethod
    def check(cls, node_id: str, p: MOTOutputParams, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        issues = _safe_name(p.folder + "/x.txt", node_id, "folder", None)
        if p.ground_truth and not Path(p.ground_truth).expanduser().exists():
            issues.append(_err(node_id, f"'{p.ground_truth}' does not exist", "ground_truth"))
        return issues

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self.files: dict[str, str] = {}
        self.seqs: dict[str, SequenceInfo] = {}
        self._f = None

    def start_sequence(self, seq: SequenceInfo) -> None:
        rel = f"{self.p.folder}/{seq.name}.txt"  # type: ignore[attr-defined]
        self.files[seq.name] = rel
        self.seqs[seq.name] = seq
        self._f = self.run.path(rel).open("w", encoding="utf-8")
        self._names = None

    def process(self, frame: Frame, inputs: dict[str, Any]) -> dict[str, Any]:
        tr: TrackResult = inputs["tracks"]
        self._names = tr.names
        a = tr.tracks.active()
        for i, b, s, lab in zip(a.ids, a.boxes, a.scores, a.labels):
            x1, y1, x2, y2 = (float(v) for v in b)
            self._f.write(f"{frame.index + 1},{int(i)},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},"
                          f"{float(s):.4f},{int(lab) + 1},-1\n")
        return {}

    def end_sequence(self, seq: SequenceInfo, complete: bool) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None
        self.seqs[seq.name].extra["class_names"] = self._names

    def _gt_file(self, seq: str) -> Path | None:
        gt = Path(self.p.ground_truth).expanduser()  # type: ignore[attr-defined]
        if gt.is_file():
            return gt if len(self.seqs) == 1 else None
        for cand in (gt / seq / "gt" / "gt.txt", gt / f"{seq}.txt", gt / seq / "gt.txt"):
            if cand.is_file():
                return cand
        return None

    def close(self) -> dict[str, Any]:
        out: dict[str, Any] = {"files": self.files}
        if not self.p.ground_truth:  # type: ignore[attr-defined]
            return out
        from cvlib.tracking.errors import analyze
        from cvlib.tracking.metrics import evaluate
        from cvlib.tracking.mot import read_mot, subsample

        gts, preds, names_used, gt_files = [], [], [], {}
        names = self.p.class_names  # type: ignore[attr-defined]
        for name, rel in self.files.items():
            gt_file = self._gt_file(name)
            if gt_file is None:
                self.run.log(f"[{self.id}] no ground truth for '{name}'")
                continue
            seq = self.seqs[name]
            names = names or seq.extra.get("class_names")
            g = read_mot(gt_file, seq.extra.get("total_frames") or None)
            if seq.start or seq.stride > 1 or (seq.extra.get("end") or g.frames) < g.frames:
                g = subsample(g, seq.start, seq.extra.get("end"), seq.stride)  # only the frames that were read
            p = read_mot(self.run.out_dir / rel, g.frames)
            gts.append(g)
            preds.append(p)
            names_used.append(name)
            gt_files[name] = str(gt_file)
            err = analyze(g, p, class_names=names)
            err_rel = f"{self.p.folder}/{name}.errors.json"  # type: ignore[attr-defined]
            self.run.path(err_rel).write_text(json.dumps(err), encoding="utf-8")
            out.setdefault("errors", {})[name] = {"file": err_rel, "counts": err["counts"]}
        if gts:
            ev = evaluate(gts, preds, names)
            ev["sequences"] = names_used
            ev["ground_truth"] = gt_files
            self.run.path(f"{self.p.folder}/evaluation.json").write_text(json.dumps(ev, indent=1),  # type: ignore[attr-defined]
                                                                         encoding="utf-8")
            out["evaluation"] = {"file": f"{self.p.folder}/evaluation.json", "all": ev["all"],  # type: ignore[attr-defined]
                                 "ground_truth": gt_files}
        return out


# registers crop, classification_model, image_output, segmentation_model, mask_output, keypoint_model and the
# action nodes
from cvlib.pipeline import action_nodes, classify_nodes, kpt_nodes, seg_nodes  # noqa: E402,F401

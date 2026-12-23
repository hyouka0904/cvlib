"""The description of an external model: which predictions or which ONNX file, on which data."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

TASKS = ("detect", "instance_seg", "classify", "semantic_seg", "keypoint")
METRICS = {"detect": "AP", "instance_seg": "mask_AP", "classify": "top1", "semantic_seg": "mIoU", "keypoint": "PCK"}
BOX_FORMATS = ("yolo", "yolo_obj", "boxes_scores", "detr", "boxes_scores_labels", "detections")
KEYPOINT_FORMATS = ("heatmap", "points", "simcc")
Labels = Literal["index", "id"]


class ExternalError(ValueError):
    """The predictions, the model or the description cannot be used; the text says why."""


class _Part(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Data(_Part):
    """The evaluation set, as in a recipe's ``data.val``."""

    ann_file: str | None = None
    img_dir: str | None = None
    mask_dir: str | None = None
    root: str | None = None
    boxes: str | None = Field(None, description="keypoint ONNX models: COCO detections to crop at")

    @model_validator(mode="after")
    def _one(self) -> Data:
        if bool(self.ann_file) == bool(self.root):
            raise ValueError("data needs ann_file (with img_dir) or root")
        return self


class Input(_Part):
    """How an image becomes the network's input."""

    size: int | tuple[int, int] | None = Field(None, description="side, or [height, width]; default: the file's")
    resize: Literal["letterbox", "letterbox_center", "stretch", "center_crop"] | None = None
    color: Literal["rgb", "bgr"] = "rgb"
    divide: float = Field(255.0, gt=0, description="pixel values are divided by this, then mean and std are applied")
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    std: tuple[float, float, float] = (1.0, 1.0, 1.0)
    pad: tuple[float, float, float] | float = Field(114.0, description="padding pixel, 0-255, in the order of color")
    layout: Literal["nchw", "nhwc"] = "nchw"
    crop_ratio: float = Field(0.875, gt=0, le=1)
    interpolation: Literal["linear", "cubic"] = "linear"
    padding: float = Field(1.25, gt=0, description="keypoint models: how much larger than the box the crop is")

    @field_validator("size")
    @classmethod
    def _size(cls, v: Any) -> Any:
        if v is not None and min((v,) if isinstance(v, int) else v) < 1:
            raise ValueError("the input size must be positive")
        return v

    @field_validator("std")
    @classmethod
    def _std(cls, v: Any) -> Any:
        if min(v) <= 0:
            raise ValueError("std must be positive")
        return v


class Output(_Part):
    """What the network's outputs mean."""

    format: str | None = Field(None, description=f"detection: {', '.join(BOX_FORMATS)}; keypoints: "
                                                 f"{', '.join(KEYPOINT_FORMATS)}")
    boxes: str | None = Field(None, description="name of the output, where the shapes do not tell")
    scores: str | None = None
    labels: str | None = None
    masks: str | None = Field(None, description="instance masks at the input size, or mask prototypes (yolo formats)")
    box: Literal["xyxy", "xywh", "cxcywh"] | None = None
    coords: Literal["input", "normalized"] | None = Field(None, description="input pixels, or 0-1 of the input")
    activation: Literal["none", "sigmoid", "softmax"] | None = None
    columns: list[Literal["x1", "y1", "x2", "y2", "score", "class"] | None] | None = None
    multi_label: bool | None = Field(None, description="one box may give a detection for each class")
    nms: float | None = Field(None, gt=0, le=1, description="IoU of the suppression; 0 < x <= 1")
    conf: float = Field(0.001, ge=0, le=1)
    max_det: int = Field(300, ge=1)
    shift: float = Field(0.0, description="heatmaps: added to the decoded points, in input pixels")


class Info(_Part):
    """What the user says about the model. Shown as declared, never checked."""

    source: str | None = None
    url: str | None = None
    training: str | None = None
    params: float | None = Field(None, gt=0, description="number of parameters")
    gflops: float | None = Field(None, gt=0)
    input: str | int | None = None
    latency_ms: float | None = Field(None, gt=0)
    hardware: str | None = None
    notes: str | None = None


class ExternalSpec(_Part):
    task: Literal["detect", "instance_seg", "classify", "semantic_seg", "keypoint"]
    name: str = Field(min_length=1, max_length=120)
    data: Data
    predictions: str | None = None
    onnx: str | None = None
    classes: list[str | None] | None = Field(None, description="the model's classes in order; null: not in the data")
    labels: Labels | None = Field(None, description="class numbers are category ids (default for predictions) or "
                                                    "positions 0, 1, ... (default for ONNX)")
    allow_empty: bool = Field(False, description="images without a prediction were looked at and nothing was found")
    use_occluded: bool = True
    pck_thr: float = Field(0.1, gt=0)
    input: Input | None = None
    output: Output | None = None
    info: Info = Info()

    @model_validator(mode="after")
    def _source(self) -> ExternalSpec:
        if bool(self.predictions) == bool(self.onnx):
            raise ValueError("give either predictions (a result file) or onnx (a model file)")
        if self.predictions and (self.input or self.output or self.data.boxes):
            raise ValueError("input, output and data.boxes describe an ONNX model; they do nothing for predictions")
        if self.classes is not None:
            named = [c for c in self.classes if c is not None]
            if not named or len(set(named)) != len(named):
                raise ValueError("classes must be different names")
        fmt = self.output.format if self.output else None
        allowed = {"detect": BOX_FORMATS, "instance_seg": BOX_FORMATS, "keypoint": KEYPOINT_FORMATS}.get(self.task)
        if fmt and (not allowed or fmt not in allowed):
            raise ValueError(f"output.format '{fmt}' does not exist for {self.task}; "
                             + (f"use one of {', '.join(allowed)}" if allowed else "leave it out"))
        return self

    @property
    def metric(self) -> str:
        return METRICS[self.task]

    @property
    def source(self) -> str:
        return "onnx" if self.onnx else "predictions"

    @property
    def numbers(self) -> str:
        """What class numbers mean: ``id`` or ``index``."""
        return self.labels or ("index" if self.onnx or self.classes is not None else "id")

    @property
    def file(self) -> Path:
        return Path(self.onnx or self.predictions or "")

    @property
    def dataset_name(self) -> str:
        return Path(str(self.data.ann_file or self.data.root)).stem


def parse_spec(data: Any, base: Path, what: str = "the description") -> ExternalSpec:
    """``base``: the folder relative paths start from."""
    from cvlib.core.config import expand_vars

    if not isinstance(data, dict):
        raise ExternalError(f"{what} must be a YAML mapping (cvlib external template TASK shows one)")
    data = {k: v for k, v in data.items() if v is not None}

    def path(v: Any) -> Any:
        if not isinstance(v, str) or not v:
            return v
        if "\0" in v:
            raise ExternalError(f"{what}: a path holds a character that is not allowed")
        p = Path(expand_vars(v))
        return str(p if p.is_absolute() else (base / p).resolve())

    for k in ("predictions", "onnx"):
        if k in data:
            data[k] = path(data[k])
    if isinstance(data.get("data"), dict):
        data["data"] = {k: path(v) for k, v in data["data"].items() if v is not None}
    try:
        return ExternalSpec.model_validate(data)
    except ValidationError as e:
        parts = []
        for err in e.errors()[:5]:
            where = ".".join(str(x) for x in err["loc"])
            text = err["msg"].removeprefix("Value error, ")
            if err["type"] == "extra_forbidden":
                text = "no such setting"
            parts.append(f"{where}: {text}" if where else text)
        raise ExternalError(f"{what}: {'; '.join(parts)}") from None


def load_spec(path: str | Path, overrides: list[str] | None = None) -> ExternalSpec:
    from cvlib.core.config import load_yaml, parse_overrides, set_by_path

    path = Path(path).resolve()
    try:
        data = load_yaml(path.read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise ExternalError(f"cannot read {path}: {e}") from None
    if isinstance(data, dict):
        for k, v in parse_overrides(overrides):
            try:
                set_by_path(data, k, v)
            except KeyError as e:
                raise ExternalError(str(e).strip("'\"")) from None
    return parse_spec(data, path.parent, path.name)


def dump_spec(spec: ExternalSpec) -> str:
    data = spec.model_dump(mode="json", exclude_unset=True)
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def save_spec(spec: ExternalSpec, folder: Path) -> Path:
    """Write the description under a name that is still free."""
    folder.mkdir(parents=True, exist_ok=True)
    base = re.sub(r"[^\w.-]+", "-", spec.name).strip("-.")[:60] or "model"
    text, n = dump_spec(spec), 1
    while True:
        path = folder / (f"{base}.yaml" if n == 1 else f"{base}-{n}.yaml")
        try:
            with path.open("x", encoding="utf-8") as f:
                f.write(text)
            return path
        except FileExistsError:
            n += 1


# ---------------------------------------------------------------------------- examples
_DATA = {
    "detect": "  ann_file: instances_val.json   # COCO file\n  img_dir: val/\n",
    "instance_seg": "  ann_file: instances_val.json   # COCO file with masks\n  img_dir: val/\n",
    "classify": "  root: val/                     # one folder per class; or ann_file + img_dir of a cvlib snapshot\n",
    "semantic_seg": "  root: val/                   # images/, masks/, classes.json; or ann_file, img_dir, mask_dir\n",
    "keypoint": "  ann_file: person_keypoints_val.json\n  img_dir: val/\n",
}
_PREDICTIONS = {
    "detect": ("results.json", 'COCO results: [{"image_id": 1, "category_id": 3, "bbox": [x,y,w,h], "score": 0.9}]'),
    "instance_seg": ("results.json", "COCO results with a segmentation (RLE or polygons) for each instance"),
    "classify": ("results.csv", "columns file,label or file,<class>,<class>,... (scores); JSON also works"),
    "semantic_seg": ("masks/", "a folder with one PNG of class numbers for each image, same name and size"),
    "keypoint": ("results.json", "COCO keypoint results; with ann_id each one belongs to that ground truth"),
}
_ONNX = {
    "detect": ("  size: 640\n  resize: letterbox_center  # letterbox, letterbox_center, stretch\n",
               f"  format: yolo              # {', '.join(BOX_FORMATS)}\n  nms: 0.7\n  conf: 0.001\n"),
    "classify": ("  size: 224\n  resize: center_crop\n  mean: [0.485, 0.456, 0.406]\n  std: [0.229, 0.224, 0.225]\n",
                 "  activation: softmax\n"),
    "semantic_seg": ("  size: [512, 512]          # height, width\n  resize: stretch\n  mean: [0.485, 0.456, 0.406]\n"
                     "  std: [0.229, 0.224, 0.225]\n", ""),
    "keypoint": ("  size: [256, 192]          # height, width\n  mean: [0.485, 0.456, 0.406]\n"
                 "  std: [0.229, 0.224, 0.225]\n", f"  format: heatmap           # {', '.join(KEYPOINT_FORMATS)}\n"),
}
_ONNX["instance_seg"] = _ONNX["detect"]


def template(task: str, onnx: bool = False) -> str:
    if task not in TASKS:
        raise ExternalError(f"no task '{task}'; it is one of {', '.join(TASKS)}")
    text = f"task: {task}\nname: my-model\ndata:\n{_DATA[task]}"
    if onnx:
        inp, out = _ONNX[task]
        text += ("onnx: model.onnx\n# A file written by 'cvlib export' needs nothing below.\n"
                 f"input:\n{inp}  color: rgb\n  divide: 255\n" + (f"output:\n{out}" if out else ""))
    else:
        name, note = _PREDICTIONS[task]
        text += f"predictions: {name}   # {note}\n"
        if task != "keypoint":
            text += "labels: id                     # or index: the classes are counted 0, 1, 2, ...\n"
    return text + ("# classes: [cat, dog]          # the model's class order, where it differs from the data's\n"
                   "info:                          # shown as declared, optional\n  source: paper or repository\n")

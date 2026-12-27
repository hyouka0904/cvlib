"""What a task has to provide to be trained, evaluated, predicted and shown like every other one.

A :class:`Kit` belongs to one recipe. It builds the datasets, evaluates a model into a **report** and turns one input
into a :class:`Prediction`. :mod:`cvlib.kits.run` holds everything the kits share: the trainer, the evaluation and
prediction commands and the model loader.

**Report** (``report.json`` in the work directory; the GUI draws it without knowing the task)::

    {"task": "depth", "best_metric": "abs_rel",
     "metrics": {"abs_rel": 0.12, "delta1": 0.86},
     "metric_info": {"abs_rel": {"better": "lower", "percent": false}, ...},
     "tables": [{"title": "Per class", "columns": ["class", "AP"], "rows": [["cat", 0.71], ...]}],
     "samples": [{"name": "a.jpg", "score": 0.4, "note": "...", "image": "samples/000.jpg"}, ...],
     "num_samples": 120}

``samples`` are the worst validation samples, rendered as pictures.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np
import torch
from torch import nn

from cvlib.core import files
from cvlib.data.classification import check_class_map, describe
from cvlib.engine import probe, scores
from cvlib.engine.precision import autocast

REPORT_NAME = "report.json"
MAX_SAMPLES = 24
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")


@dataclass
class Prediction:
    """The result for one image, clip or frame: ``data`` is JSON, ``image`` the picture that shows it (BGR), and
    ``tables`` (as in a report) list the numbers. ``arrays`` are saved next to the output (``.npz``)."""

    data: dict[str, Any]
    image: np.ndarray | None = None
    tables: list[dict[str, Any]] = field(default_factory=list)
    arrays: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class Metric:
    better: str = "higher"
    percent: bool = True


@dataclass
class Sample:
    """One validation sample of a report. ``bad`` orders them (largest first); ``draw`` renders it when it is kept."""

    name: str
    score: float
    bad: float
    draw: Callable[[], np.ndarray]
    note: str = ""
    value: float | None = None  # of the kit's ``sample_score``, when it is not ``score``
    key: str = ""  # names the sample whatever the model does, when ``name`` does not
    #: ``(input, truth, prediction)`` for pictures of several models side by side: each a picture, a text, a pair of
    #: both, or ``None``
    panels: Callable[[], tuple[Any, Any, Any]] | None = None


class Kit:
    """Base class. A subclass sets the class attributes and implements :meth:`dataset`, :meth:`evaluate` and
    :meth:`predict`."""

    task: ClassVar[str]
    best: ClassVar[str]  # the metric that picks best.pt
    metric_info: ClassVar[dict[str, Metric]]
    inputs: ClassVar[str] = "image"  # what prediction takes: image | pair | video | video_mask | poses
    default_size: ClassVar[int | tuple[int, int]] = 224
    has_classes: ClassVar[bool] = True
    one_by_one: ClassVar[bool] = True  # a sample's result does not depend on the other samples of the evaluation
    frames: ClassVar[bool] = True  # a video can be predicted frame by frame
    trains: ClassVar[bool] = True
    sample_score: ClassVar[tuple[str, str]] = ("", "")  # what the number of one sample is, and which way is better
    #: Outputs of the ONNX file (:mod:`cvlib.export`), in the order of :meth:`deploy`; empty: ``no_export`` says why not
    onnx_outputs: ClassVar[tuple[str, ...]] = ()
    no_export: ClassVar[str] = "it is not implemented"
    onnx_input: ClassVar[str] = "images"
    free_size: ClassVar[dict[int, str]] = {}  # input dimensions that may stay free in the file
    size_step: ClassVar[int] = 0  # what these are a multiple of
    own_metrics: ClassVar[bool] = True  # whether an evaluation runs the model on the samples' tensors

    def __init__(self, recipe: dict[str, Any]) -> None:
        self.recipe = recipe
        size = (recipe.get("data") or {}).get("img_size", self.default_size)
        self.size: tuple[int, int] = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
        self.classes: list[dict[str, Any]] | None = recipe.get("classes")
        self.conf = 0.3

    # ------------------------------------------------------------------ checks before anything is loaded
    @classmethod
    def check(cls, recipe: dict[str, Any], kind: str) -> tuple[list[str], list[str]]:
        """``(errors, warnings)`` of a recipe, from its settings and small dataset files."""
        return [], []

    # ------------------------------------------------------------------ data
    def dataset(self, cfg: dict[str, Any], train: bool) -> Any:
        """The dataset of one split. Items are ``(input tensor, target dict of tensors, meta dict)``."""
        raise NotImplementedError

    def collate(self, batch: list[tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]]) -> Any:
        """Inputs of one size as a tensor, of several sizes as a list (evaluation at the images' own size)."""
        xs = [b[0] for b in batch]
        same = all(x.shape == xs[0].shape for x in xs)
        return torch.stack(xs) if same else xs, [b[1] for b in batch], [b[2] for b in batch]

    @classmethod
    def merge_runs(cls, inputs: Any, outputs: list[Any], nodes: list[dict[str, Any]]
                   ) -> tuple[list[Any], list[dict[str, Any]]] | None:
        """For own metrics: one output (and kept node outputs) per sample, each with a batch dimension of 1, when the
        evaluation runs the model several times per sample. ``None``: it does not."""
        return None

    def loader_options(self, dataset: Any) -> dict[str, Any]:
        """Extra arguments of the training loader."""
        return {}

    def adopt(self, train: Any, val: Any | None) -> None:
        """Take over what the training set decides (the class map), and check that ``val`` agrees."""
        if not self.has_classes:
            return
        self.set_classes(train.classes, "the training set")
        if val is not None:
            check_class_map(self.classes, val.classes, "the training set", "the validation set")

    def set_classes(self, classes: list[dict[str, Any]], what: str) -> None:
        r = self.recipe
        if self.classes:
            check_class_map(self.classes, classes, "the model", what)
        n = self.outputs(len(classes))
        if r.get("num_classes") not in (None, n):
            raise ValueError(f"recipe num_classes={r['num_classes']} but {what} has {len(classes)} classes "
                             f"[{describe(classes)}]")
        self.classes = r["classes"] = classes
        r["class_names"] = [c["name"] for c in classes]
        r["num_classes"] = n

    def outputs(self, classes: int) -> int:
        """Model outputs for a class count."""
        return classes

    # ------------------------------------------------------------------ what a checkpoint has to remember
    def state(self) -> dict[str, Any]:
        return {"classes": self.classes} if self.classes else {}

    def load_state(self, ckpt: dict[str, Any]) -> None:
        """Before the model is built: take over what :meth:`state` stored."""
        if self.has_classes and ckpt.get("classes"):
            self.set_classes([dict(c) for c in ckpt["classes"]], "the checkpoint")

    # ------------------------------------------------------------------ results
    def evaluate(self, model: nn.Module, loader: Any, device: torch.device, amp: torch.dtype | None,
                 out: Path | None) -> dict[str, Any]:
        """Report of ``model`` on ``loader``; sample pictures go to ``out / "samples"``."""
        raise NotImplementedError

    def predict(self, model: nn.Module, image: Any, device: torch.device) -> Prediction:
        """``image``: BGR image, a list of two images (``pair``) or a video path (``video``, ``video_mask``)."""
        raise NotImplementedError

    def predict_video(self, model: nn.Module, path: Path, device: torch.device, options: dict[str, Any]
                      ) -> Iterator[tuple[int, float, Prediction]]:
        """``(frame index, time in seconds, prediction)`` for every frame of a video."""
        for i, t, frame in read_video(path):
            yield i, t, self.predict(model, frame, device)

    def run(self, model: nn.Module, x: Any, device: torch.device, amp: torch.dtype | None) -> list[torch.Tensor]:
        """The model's output for every input of a batch of :meth:`collate`, as float tensors on the CPU."""
        with autocast(device, amp):
            if isinstance(x, torch.Tensor):
                return list(model(x.to(device)).float().cpu())
            return [model(v[None].to(device)).float().cpu()[0] for v in x]

    def summary(self) -> Prediction | None:
        """After :meth:`predict_video` has ended: the result for the whole video, if there is one."""
        return None

    def node_args(self, type_: str) -> dict[str, Any]:
        """Settings in the graph file of the first node of a type."""
        node = self._node(type_)
        return {**node.args, **((self.recipe.get("graph_overrides") or {}).get(node.id) or {})}

    def override(self, type_: str, args: dict[str, Any]) -> None:
        """Set arguments of the first node of a type, for what only the data or a checkpoint knows."""
        over, node = self.recipe.get("graph_overrides") or {}, self._node(type_).id
        self.recipe["graph_overrides"] = {**over, node: {**(over.get(node) or {}), **args}}

    def _node(self, type_: str) -> Any:
        from cvlib.graph.spec import load_graph_spec

        for n in load_graph_spec(self.recipe["model"]).nodes:
            if n.type == type_:
                return n
        raise ValueError(f"the model of a {self.task} recipe needs a {type_} node")

    def example(self) -> torch.Tensor:
        """An input of the model's size, for speed measurement."""
        return torch.rand(1, 3, *self.size) * 255

    # ------------------------------------------------------------------ export
    def deploy(self, y: Any) -> Any:
        """The last steps inside the exported graph: the model's output -> :attr:`onnx_outputs`, tensor operations
        only."""
        return y

    def onnx_meta(self, size: tuple[int, int]) -> dict[str, Any]:
        """What :mod:`cvlib.export.runtime` needs to prepare an input of ``size`` and to read the outputs; ``input``
        is completed by the export."""
        return {}

    # ------------------------------------------------------------------ helpers
    def names(self) -> list[str]:
        return [c["name"] for c in self.classes or []]

    def report(self, metrics: dict[str, float], samples: BestSoFar, n: int, out: Path | None,
               tables: list[dict[str, Any]] | None = None, **extra: Any) -> dict[str, Any]:
        name, better = self.sample_score
        if name and samples.values:
            extra[scores.KEY] = scores.make(name, better, *zip(*samples.values), self.best, metrics.get(self.best))
        return {"task": self.task, "best_metric": self.best, "metrics": metrics,
                "metric_info": {k: vars(v) for k, v in self.metric_info.items() if k in metrics},
                "tables": tables or [], "samples": write_samples(samples.items, out), "num_samples": n, **extra}


def write_samples(samples: list[Sample], out: Path | None) -> list[dict[str, Any]]:
    from cvlib.imageio import imwrite

    if probe.current().takes(samples):
        return []
    rows = []
    for i, s in enumerate(sorted(samples, key=lambda s: -s.bad)[:MAX_SAMPLES]):
        row = {"name": s.name, "score": round(float(s.score), 5), "note": s.note}
        if out is not None:
            (out / "samples").mkdir(parents=True, exist_ok=True)
            row["image"] = f"samples/{i:03d}.jpg"
            img = s.draw()
            f = 640 / max(img.shape[:2])
            if f < 1:
                img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            if not imwrite(str(out / row["image"]), img):
                raise OSError(f"cannot write {out / row['image']}")
        rows.append(row)
    return rows


class BestSoFar:
    """Keeps the worst ``MAX_SAMPLES`` samples of an evaluation, so that not every image stays in memory, and the
    number of every one."""

    def __init__(self) -> None:
        self.items: list[Sample] = []
        self.values: list[tuple[str, float]] = []
        self.probe = probe.current()

    def add(self, sample: Sample) -> None:
        name = sample.key or sample.name
        self.values.append((name, float(sample.score if sample.value is None else sample.value)))
        wanted = self.probe.wants(name)
        if wanted is not None:
            if wanted:
                self.items.append(sample)
            return
        self.items.append(sample)
        if len(self.items) > 4 * MAX_SAMPLES:
            self.items = sorted(self.items, key=lambda s: -s.bad)[:MAX_SAMPLES]


def read_video(path: str | Path, step: int = 1) -> Iterator[tuple[int, float, np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot read the video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    try:
        i = 0
        while True:
            if not cap.grab():
                return
            if i % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    return
                yield i, i / fps, frame
            i += 1
    finally:
        cap.release()


def chw(image: np.ndarray) -> torch.Tensor:
    """BGR uint8 HWC (or a gray HW map) -> float CHW."""
    if image.ndim == 2:
        image = image[..., None]
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()


def read_json(path: str | Path, task: str | None = None) -> dict[str, Any]:
    p = Path(path)
    try:
        data = files.read_json(p)
    except FileNotFoundError:
        raise ValueError(f"no dataset file {p}") from None
    if task and data.get("task") not in (None, task):
        raise ValueError(f"{p} is a '{data['task']}' dataset, not a '{task}' one")
    return data


def load_image(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    from cvlib.imageio import imread

    img = imread(str(path), flags)
    if img is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return img


def load_input(path: str | Path) -> np.ndarray:
    """:func:`load_image` for a picture that goes into the model."""
    from cvlib.imageio import as_input

    return as_input(load_image(path), path)


def side_by_side(*images: np.ndarray) -> np.ndarray:
    """Pictures of the same height next to each other (gray ones become BGR)."""
    h = images[0].shape[0]
    out = []
    for im in images:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im
        if im.shape[0] != h:
            im = cv2.resize(im, (max(1, round(im.shape[1] * h / im.shape[0])), h))
        out.append(im)
    return np.concatenate(out, 1)

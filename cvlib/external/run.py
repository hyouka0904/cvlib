"""Check and evaluate an external model."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cvlib.external.evalset import EvalSet, listing
from cvlib.external.spec import SPACE, ExternalError, ExternalSpec, Input, Output

BIG_FILE = 100 << 20  # larger result files are read by the job, not while it is queued


@dataclass
class Outcome:
    metrics: dict[str, float]
    images: int
    instances: int | None = None
    text: str = ""
    report: dict[str, Any] | None = None
    report_name: str | None = None
    scores: dict[str, Any] | None = None  # of every sample
    errors: dict[str, Any] | None = None
    empty: int = 0
    protocol: str | None = None
    box_source: str | None = None
    size: dict[str, Any] = field(default_factory=dict)
    speed: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    measured: str | None = None  # how, where a number means nothing without it


def _read(ev: EvalSet) -> Any:
    from cvlib.external import results as R

    path = ev.spec.file
    if not path.exists():
        raise ExternalError(f"predictions: {path} does not exist")
    if ev.spec.task == "semantic_seg":
        folder = R.MaskFolder(ev, path)
        folder.check()
        return folder
    if path.is_dir():
        raise ExternalError(f"predictions: {path} is a folder, not a file")
    return {"classify": R.read_classes, "keypoint": R.read_keypoints}.get(ev.spec.task, R.read_detections)(ev, path)


def check(spec: ExternalSpec, full: bool | None = None) -> dict[str, Any]:
    """Everything that can be said before the evaluation. ``full``: also read every prediction (by default unless the
    file is very large). Raises :class:`ExternalError`."""
    file = spec.file
    if not file.exists():
        raise ExternalError(f"{spec.source}: {file} does not exist")
    if spec.task in SPACE:
        return _check_space(spec)
    ev = EvalSet(spec)
    out: dict[str, Any] = {"task": spec.task, "images": len(ev.images), "classes": [c["name"] for c in ev.classes],
                           "dataset": spec.dataset_name, "metric": spec.metric, "empty": 0}
    if spec.onnx:
        model = open_model(ev, "cpu")
        out["model"] = model.about()
        model.try_one()
    elif full or (full is None and (file.is_dir() or file.stat().st_size <= BIG_FILE)):
        data = _read(ev)
        if spec.task in ("detect", "instance_seg", "keypoint"):
            out["empty"] = data[-1]
    return out


def _check_space(spec: ExternalSpec) -> dict[str, Any]:
    from cvlib.scene import SceneError
    from cvlib.scene import evaluate as E

    out = {"task": spec.task, "classes": [], "dataset": spec.dataset_name, "metric": spec.metric, "empty": 0}
    try:
        if spec.task == "novel_view":
            return {**out, **E.check_views(spec)}
        items = E.find_shapes(spec.file, Path(spec.data.shape or ""))
        E.load_shape(items[0][1])
        return {**out, "images": len(items)}
    except SceneError as e:
        raise ExternalError(str(e)) from None


def _space(spec: ExternalSpec, out: Path | None, device: str | None) -> Outcome:
    """A 3-D task."""
    from cvlib.kits.base import REPORT_NAME
    from cvlib.scene import SceneError
    from cvlib.scene import evaluate as E

    try:
        if spec.task == "novel_view":
            report, scene = E.evaluate_views(spec, out, device)
            spec.data.scene = str(scene.file)
        else:
            items = _progress(E.find_shapes(spec.file, Path(spec.data.shape or "")), "shapes")
            report = E.score_shapes(items, E.shape_protocol(spec), out)
    except SceneError as e:
        raise ExternalError(str(e)) from None
    text = "\n".join(f"{k:14s}{v:10.4f}" for k, v in report["metrics"].items())
    return Outcome(report["metrics"], report["num_samples"], text=f"{text}\n({report['protocol']})", report=report,
                   report_name=REPORT_NAME, warnings=report["warnings"], measured=report["protocol"])


# ---------------------------------------------------------------------------- ONNX
def _imread(path: Path) -> np.ndarray:
    from cvlib.imageio import imread

    image = imread(str(path))
    if image is None:
        raise ExternalError(f"cannot read the image {path}")
    return image


def _timed(fn: Callable[..., Any], times: list[float]) -> Callable[..., Any]:
    def run(*args: Any) -> Any:
        start = time.perf_counter()
        out = fn(*args)
        times.append(time.perf_counter() - start)
        return out

    return run


class Runner:
    """One ONNX file on the images of an evaluation set."""

    def __init__(self, ev: EvalSet, session: Any) -> None:
        from cvlib.external.onnx_model import ForeignModel, Timed

        self.ev, self.spec, self.session = ev, ev.spec, session
        self.own: Any = None
        spec = self.spec
        meta = session.get_modelmeta().custom_metadata_map.get("cvlib")
        if meta and spec.input is None and spec.output is None:
            self.time = Timed()
            self._cvlib()
            return
        if spec.input is None:
            raise ExternalError("this file was not written by 'cvlib export', so the description must say how images "
                                "go in (input) and what comes out (output); 'cvlib external template TASK --onnx' "
                                "shows how")
        self.model = ForeignModel(session, spec.task, spec.input or Input(), spec.output or Output(),
                                  len(spec.classes or ev.classes), lambda n: ev.order(None, n), self._labels())
        self.time = self.model.time

    def _labels(self) -> dict[int, int]:
        if self.spec.classes is not None:
            return {k: int(p) for k, p in enumerate(self.ev.order(None))}
        if self.spec.numbers == "index":
            return {k: k for k in range(len(self.ev.classes))}
        return {int(c["id"]): k for k, c in enumerate(self.ev.classes)}

    def _cvlib(self) -> None:
        from cvlib.data.classification import check_class_map
        from cvlib.export.runtime import OnnxModel

        self.own = m = OnnxModel(self.spec.onnx or "", self.session.get_providers())
        m.run, m._detections = _timed(m.run, self.time.run), _timed(m._detections, self.time.post)
        task = m.task
        if task != self.spec.task and not (task == "instance_seg" and self.spec.task == "detect"):
            raise ExternalError(f"the file holds a '{task}' model, the description says '{self.spec.task}'")
        if self.spec.task == "keypoint":
            from cvlib.data.keypoints import SkeletonError, check_skeleton

            try:
                check_skeleton(m.meta.get("skeleton"), self.ev.skeleton, "the model", "the evaluation data")
            except SkeletonError as e:
                raise ExternalError(str(e)) from None
            return
        names = [c["name"] for c in m.meta.get("classes", [])]
        if self.spec.classes is not None or not names:
            self.map = self.ev.order(None, len(names) or None)
            return
        if len(names) != len(self.ev.classes) or set(names) != {c["name"] for c in self.ev.classes}:
            self.map = self.ev.order(names)  # explains what differs
            return
        if self.spec.task in ("classify", "semantic_seg"):
            try:
                check_class_map(m.meta["classes"], self.ev.classes, "the model", "the evaluation data")
            except ValueError as e:
                raise ExternalError(str(e)) from None
        self.map = self.ev.order(names)

    def about(self) -> dict[str, Any]:
        path = Path(self.spec.onnx or "")
        if self.own:
            h, w = self.own.input["height"], self.own.input["width"]
        else:
            h, w = self.model.size
        out: dict[str, Any] = {"input": h if h == w else [h, w], "file_mb": round(path.stat().st_size / 2**20, 2),
                               "from_cvlib": self.own is not None,
                               "outputs": [f"{o.name} {o.shape}" for o in self.session.get_outputs()]}
        if n := count_weights(path):
            out["params"] = n
        return out

    def try_one(self) -> None:
        """One image through the model, so that a wrong description is known before the job waits."""
        ev = self.ev
        i, _, path = ev.images[0]
        if ev.spec.task == "keypoint":
            it = next(iter(ev.instances.values()))
            self.points(_imread(ev.dataset.image_path(it["image"])), [it["bbox"]])
        elif ev.spec.task == "classify":
            self.classify(_imread(path))
        elif ev.spec.task == "semantic_seg":
            self.segment(_imread(path))
        else:
            self.detect(_imread(path), i)

    # -------------------------------------------------- one image
    def _arrange(self, p: np.ndarray) -> np.ndarray:
        if len(p) != len(self.map):
            raise ExternalError(f"the model gives {len(p)} classes, not {len(self.map)}")
        out = np.empty((len(self.ev.classes), *p.shape[1:]), p.dtype)
        keep = self.map >= 0
        out[self.map[keep]] = p[keep]
        return out

    def classify(self, image: np.ndarray) -> np.ndarray:
        return self._arrange(self.own.predict(image)) if self.own else self.model.classify(image)

    def segment(self, image: np.ndarray) -> np.ndarray:
        if self.own:
            return self._arrange(self.own.predict(image)).argmax(0).astype(np.uint8)
        return self.model.segment(image)

    def points(self, image: np.ndarray, boxes: list[Any]) -> np.ndarray:
        if self.own:
            return self.own.predict(image, boxes=boxes)
        return self.model.keypoints(image, boxes, self.ev.skeleton.num_keypoints)

    def detect(self, image: np.ndarray, image_id: Any) -> list[dict[str, Any]]:
        if self.own:
            d = self.own.predict(image, conf=float(self.own.meta.get("score_thr", 0.001)))
            h, w = image.shape[:2]
            d["boxes"] = np.clip(d["boxes"], 0, [w, h, w, h])
            if len(d["labels"]) and int(d["labels"].max()) >= len(self.map):
                raise ExternalError(f"the model gives the class {int(d['labels'].max())}, but it should have "
                                    f"{len(self.map)}")
            d["labels"] = self.map[d["labels"].astype(np.int64)] if len(d["labels"]) else d["labels"]
        else:
            d = self.model.detect(image)
        masks = d.get("masks") if self.spec.task == "instance_seg" else None
        rles: list[dict[str, Any]] = []
        if masks is not None and len(masks):
            from pycocotools import mask as mask_utils

            for m in masks:
                rle = mask_utils.encode(np.asfortranarray(np.asarray(m, np.uint8)))
                rles.append({"size": [int(v) for v in rle["size"]], "counts": rle["counts"].decode("ascii")})
        out = []
        for n, (b, s, lab) in enumerate(zip(d["boxes"].tolist(), d["scores"].tolist(), d["labels"].tolist())):
            if lab < 0:
                continue
            rec = {"image_id": image_id, "category_id": self.ev.classes[int(lab)]["id"], "score": float(s),
                   "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]}
            if rles:
                rec["segmentation"] = rles[n]
            out.append(rec)
        return out


def open_model(ev: EvalSet, device: str | None = None) -> Runner:
    from cvlib.external.onnx_model import open_session

    path = Path(ev.spec.onnx or "")
    if not path.is_file():
        raise ExternalError(f"onnx: {path} does not exist")
    return Runner(ev, open_session(path, device))


def count_weights(path: Path) -> int | None:
    """Numbers stored in the file's weights (constants of the graph included), or ``None`` without the onnx package."""
    try:
        import onnx

        model = onnx.load(str(path), load_external_data=False)
    except Exception:  # noqa: BLE001  (missing, or a protobuf error: the size is only for information)
        return None
    kinds = {onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE, onnx.TensorProto.BFLOAT16,
             onnx.TensorProto.INT8, onnx.TensorProto.UINT8}
    return int(sum(np.prod(t.dims, dtype=np.int64) for t in model.graph.initializer if t.data_type in kinds)) or None


# ---------------------------------------------------------------------------- evaluation
def _progress(items: list[Any], what: str) -> Any:
    step = max(1, len(items) // 20)
    for n, it in enumerate(items):
        if n and n % step == 0:
            print(f"{what}: {n}/{len(items)}", file=sys.stderr, flush=True)
        yield it


def evaluate(spec: ExternalSpec, limit: int | None = None, device: str | None = None, out: Path | None = None
             ) -> Outcome:
    """``limit`` (ONNX only): a trial on this many images. ``out``: folder for the report's pictures."""
    if limit is not None and not spec.onnx:
        raise ExternalError("a limit works for an ONNX model; predictions are always scored on the whole set")
    if spec.task in SPACE:
        return _space(spec, out, device)
    ev = EvalSet(spec)
    if spec.onnx:
        ev.limit(limit)
        return _run_onnx(ev, open_model(ev, device), out)
    data = _read(ev)
    if spec.task == "classify":
        report = ev.score_classes(*data)
        return _with_report(ev, report)
    if spec.task == "semantic_seg":
        return _with_report(ev, ev.score_masks(data.predict, out))
    if spec.task == "keypoint":
        points, people, empty = data
        if points is not None:
            res = _with_report(ev, ev.score_instances(points))
            res.box_source = "external"
            return res
        return Outcome(ev.score_people(people), len(ev.images), empty=empty, protocol="coco")
    results, empty = data
    return _detections(ev, results, empty)


def _detections(ev: EvalSet, results: list[dict[str, Any]], empty: int) -> Outcome:
    metrics, text, errors, scores = ev.score_detections(results)
    return Outcome(metrics, len(ev.images), text=text, errors=errors, empty=empty, scores=scores)


def _with_report(ev: EvalSet, report: dict[str, Any]) -> Outcome:
    from cvlib.engine import classify, keypoint, segment

    text = {"classify": classify, "semantic_seg": segment, "keypoint": keypoint}[ev.spec.task].format_report(report)
    name = {"classify": classify, "semantic_seg": segment, "keypoint": keypoint}[ev.spec.task].REPORT_NAME
    res = Outcome(report["metrics"], len(ev.images), text=text, report=report, report_name=name)
    if ev.spec.task == "keypoint":
        res.images, res.instances = report["num_samples"], report["num_instances"]
    return res


def _run_onnx(ev: EvalSet, model: Runner, out: Path | None) -> Outcome:
    task = ev.spec.task
    if task == "classify":
        res = _with_report(ev, ev.score_classes(np.stack(
            [model.classify(_imread(p)) for _, _, p in _progress(ev.images, "images")])))
    elif task == "semantic_seg":
        done = _progress(ev.images, "images")

        def predict(k: int, size: tuple[int, int]) -> np.ndarray:
            _, name, path = next(done)
            image = _imread(path)
            if image.shape[:2] != tuple(size):
                raise ExternalError(f"{name}: the mask is {size[1]}x{size[0]} but the image is "
                                    f"{image.shape[1]}x{image.shape[0]}")
            return model.segment(image)

        res = _with_report(ev, ev.score_masks(predict, out))
    elif task == "keypoint":
        res = _people(ev, model) if ev.spec.data.boxes else _instances(ev, model)
    else:
        results: list[dict[str, Any]] = []
        found = 0
        for i, _, path in _progress(ev.images, "images"):
            rows = model.detect(_imread(path), i)
            found += bool(rows)
            results += rows
        res = _detections(ev, results, len(ev.images) - found)
    about = model.about()
    res.size = {k: about[k] for k in ("input", "params", "file_mb") if about.get(k) is not None}
    res.speed = model.time.summary(model.session, about["input"])
    return res


def _instances(ev: EvalSet, model: Runner) -> Outcome:
    """One pose for each labelled person, cropped at the ground-truth box, as ``cvlib eval`` does."""
    by_image: dict[Any, list[Any]] = {}
    for a, it in ev.instances.items():
        by_image.setdefault(it["image_id"], []).append((a, it))
    points: dict[Any, np.ndarray | None] = {}
    for group in _progress(list(by_image.values()), "images"):
        image = _imread(ev.dataset.image_path(group[0][1]["image"]))
        for (a, _), p in zip(group, model.points(image, [it["bbox"] for _, it in group])):
            points[a] = p
    res = _with_report(ev, ev.score_instances(points))
    res.box_source = "gt"
    return res


class _Pose:
    """What :func:`cvlib.engine.keypoint.evaluate_coco_topdown` asks of a pose model."""

    def __init__(self, ev: EvalSet, model: Runner) -> None:
        self.skeleton, self.model = ev.skeleton, model

    def predict(self, image: np.ndarray, boxes: list[Any], flip: bool = False) -> list[np.ndarray]:
        return list(self.model.points(image, boxes))


def _people(ev: EvalSet, model: Runner) -> Outcome:
    from cvlib.engine.keypoint import evaluate_coco_topdown
    from cvlib.external.evalset import read_results

    d = ev.spec.data
    boxes = read_results(Path(d.boxes or ""))
    boxes = boxes.get("results", boxes) if isinstance(boxes, dict) else boxes
    if not isinstance(boxes, list) or not all(isinstance(b, dict) and b.get("bbox") and "image_id" in b for b in boxes):
        raise ExternalError("data.boxes must hold COCO detections: image_id, bbox and score")
    if not any(b["image_id"] in ev.used for b in boxes):
        raise ExternalError("data.boxes has no box in the images of the evaluation data: "
                            f"{listing(sorted({str(b['image_id']) for b in boxes}))}")
    if not ev.skeleton.sigmas:
        raise ExternalError("COCO keypoint AP needs the skeleton's sigmas; leave data.boxes out to measure PCK")
    folder = d.img_dir or Path(d.ann_file or "").parent
    metrics, _ = evaluate_coco_topdown(_Pose(ev, model), d.ann_file or "", folder, boxes, sorted(ev.used), flip=False)
    return Outcome(metrics, len(ev.images), protocol="coco", box_source="detections")


# ---------------------------------------------------------------------------- the record
def make_record(spec: ExternalSpec, res: Outcome, spec_file: str | None = None, trial: bool = False
                ) -> dict[str, Any]:
    from cvlib.engine.provenance import environment_info
    from cvlib.weights.download import sha256sum

    file, data = spec.file, spec.data
    external: dict[str, Any] = {"from": spec.source, "file": str(file), "info": spec.info.model_dump(exclude_none=True)}
    if file.is_file():
        external["sha256"] = sha256sum(file)
    if spec_file:
        external["spec"] = spec_file
    if spec.onnx and spec.input:
        external["input"] = spec.input.model_dump(exclude_unset=True, mode="json")
        external["output"] = spec.output.model_dump(exclude_unset=True, mode="json") if spec.output else {}
    if res.empty:
        external["empty_images"] = res.empty
    record: dict[str, Any] = {
        "kind": "eval", "external": external, "task": spec.task, "name": spec.name, "recipe": None, "weights": None,
        "metric": "OKS_AP" if res.protocol == "coco" else spec.metric,
        "dataset": spec.dataset_name, "images": res.images, "trial": trial,
        "data": data.model_dump(exclude_none=True), "metrics": res.metrics, "size": res.size,
        "provenance": {"env": environment_info()},
    }
    if res.measured:
        record["measured"] = res.measured
    if data.ann_file:
        record["data_sha256"] = sha256sum(Path(data.ann_file))
    for key in ("instances", "speed", "errors", "protocol", "box_source"):
        if (v := getattr(res, key)) is not None:
            record[key] = v
    return record


def save(path: Path, record: dict[str, Any], res: Outcome) -> Path:
    from cvlib.engine.report import save_record, write_json_atomic
    from cvlib.engine.scores import of_report

    if res.report is not None and res.report_name:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path.with_name(res.report_name), res.report)
    return save_record(path, json.loads(json.dumps(record, default=str)), res.scores or (
        of_report(res.report) if res.report else None))

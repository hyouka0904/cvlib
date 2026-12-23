"""Run someone else's ONNX file: how an image goes in and what the outputs mean comes from the description.

A file that ``cvlib export`` wrote says all of that itself and is run by :class:`cvlib.export.runtime.OnnxModel`."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cvlib.external.evalset import listing
from cvlib.external.spec import ExternalError, Input, Output

_TYPES = {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(uint8)": np.uint8,
          "tensor(double)": np.float64}
FORMAT_DEFAULTS: dict[str, dict[str, Any]] = {
    "yolo": {"box": "cxcywh", "coords": "input", "activation": "none", "nms": 0.7, "multi_label": True},
    "yolo_obj": {"box": "cxcywh", "coords": "input", "activation": "none", "nms": 0.65, "multi_label": False},
    "boxes_scores": {"box": "xyxy", "coords": "input", "activation": "none", "nms": 0.65, "multi_label": True},
    "detr": {"box": "cxcywh", "coords": "normalized", "activation": "sigmoid", "multi_label": True},
    "boxes_scores_labels": {"box": "xyxy", "coords": "input"},
    "detections": {"box": "xyxy", "coords": "input"},
}
COLUMNS = ["x1", "y1", "x2", "y2", "score", "class"]
MAX_CANDIDATES = 30000


def open_session(path: Path, device: str | None = None) -> Any:
    try:
        import onnxruntime as ort
    except ImportError:
        raise ExternalError("running an ONNX file needs onnxruntime: pip install onnxruntime (or onnxruntime-gpu)"
                            ) from None
    options = ort.SessionOptions()
    options.log_severity_level = 3
    have = ort.get_available_providers()
    providers = ["CPUExecutionProvider"]
    if device != "cpu" and "CUDAExecutionProvider" in have:
        providers.insert(0, "CUDAExecutionProvider")
    elif device and device != "cpu":
        raise ExternalError(f"onnxruntime cannot use '{device}' here (it has {listing(have)}); onnxruntime-gpu can")
    try:
        return ort.InferenceSession(str(path), options, providers=providers)
    except Exception as e:  # noqa: BLE001  (onnxruntime has its own exception types)
        raise ExternalError(f"{path.name} cannot be loaded: {str(e).splitlines()[0][:300]}") from None


class Timed:
    """Times of the network and of what follows it, per image."""

    def __init__(self) -> None:
        self.run: list[float] = []
        self.post: list[float] = []

    def summary(self, session: Any, size: Any) -> dict[str, Any] | None:
        """Like a record of ``cvlib bench``, but measured on the evaluation images; the first ones warm up."""
        skip = min(5, len(self.run) // 2)
        run = np.array(self.run[skip:]) * 1000
        if not len(run):
            return None
        total = run + np.array(self.post[skip:]) * 1000 if len(self.post) == len(self.run) else run
        cuda = session.get_providers()[0] == "CUDAExecutionProvider"
        name = "cpu"
        if cuda:
            import torch

            name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cuda"
        return {"device": name, "dtype": "as in the file", "runtime": "onnxruntime", "size": size, "iters": len(run),
                "latency_ms": float(total.mean()), "latency_p50_ms": float(np.percentile(total, 50)),
                "latency_p90_ms": float(np.percentile(total, 90)), "model_ms": float(run.mean()),
                "fps": float(1000 / total.mean())}


class ForeignModel:
    def __init__(self, session: Any, task: str, inp: Input, out: Output, classes: int = 0,
                 order: Callable[[int], np.ndarray] = np.arange, labels: dict[int, int] | None = None) -> None:
        """``classes``: how many the model should have. ``order(n)``: position in the data for each of the model's
        ``n`` classes (-1: leave out). ``labels``: position for each class number an output with labels gives."""
        self.session, self.task, self.inp, self.out = session, task, inp, out
        self.classes, self.order, self.labels = classes, order, labels or {}
        self.time = Timed()
        self.names = [o.name for o in session.get_outputs()]
        self._inputs()
        self.map: np.ndarray | None = None
        for name in ("boxes", "scores", "labels", "masks"):
            if (n := getattr(out, name)) and n not in self.names:
                raise ExternalError(f"the file has no output '{n}' (it has {listing(self.names, 10)})")

    # ---------------------------------------------------------------- input
    def _inputs(self) -> None:
        inputs = self.session.get_inputs()
        images = [i for i in inputs if len(i.shape) == 4]
        if len(images) != 1:
            raise ExternalError(f"the file needs one image input [N, C, H, W]; it has "
                                f"{listing([f'{i.name} {i.shape}' for i in inputs])}")
        self.image = images[0]
        if self.image.type not in _TYPES:
            raise ExternalError(f"the input type {self.image.type} is not supported")
        # RT-DETR and its relatives also take the size the boxes shall have
        self.extra = [i for i in inputs if i is not self.image]
        for i in self.extra:
            if len(i.shape) != 2 or i.shape[1] not in (2, None) and not isinstance(i.shape[1], str) or i.type not in (
                    "tensor(int64)", "tensor(int32)", "tensor(float)"):
                raise ExternalError(f"the file has a second input '{i.name}' {i.shape} cvlib cannot fill")
        s = self.image.shape
        nhwc = self.inp.layout == "nhwc"
        channels, h, w = (s[3], s[1], s[2]) if nhwc else (s[1], s[2], s[3])
        if isinstance(channels, int) and channels != 3:
            other = "nchw" if nhwc else "nhwc"
            raise ExternalError(f"the input {self.image.name} {s} has {channels} channels, not 3; is its "
                                f"layout {other}?")
        size = self.inp.size
        want = (size, size) if isinstance(size, int) else tuple(size) if size else None
        fixed = tuple(v if isinstance(v, int) and v > 0 else None for v in (h, w))
        if want is None:
            if None in fixed:
                raise ExternalError("the file accepts any input size; say which with input.size")
            want = fixed
        if any(f is not None and f != v for f, v in zip(fixed, want)):
            raise ExternalError(f"input.size is {want[0]}x{want[1]} (height x width) but the file takes "
                                f"{'x'.join(str(f or 'any') for f in fixed)}")
        self.size: tuple[int, int] = (int(want[0]), int(want[1]))
        n = s[0]
        self.batch = n if isinstance(n, int) and n > 0 else None

    @property
    def pad(self) -> tuple[float, float, float]:
        """Padding pixel in BGR."""
        p = self.inp.pad
        p = (p, p, p) if isinstance(p, int | float) else tuple(p)
        return p if self.inp.color == "bgr" else (p[2], p[1], p[0])

    def place(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The resized BGR image and ``[sx, sy, ox, oy]``: input = image pixel * s + o."""
        (sh, sw), (h, w) = self.size, image.shape[:2]
        mode = self.inp.resize or ("center_crop" if self.task == "classify" else "letterbox_center"
                                   if self.task in ("detect", "instance_seg") else "stretch")
        cubic = cv2.INTER_CUBIC if self.inp.interpolation == "cubic" else cv2.INTER_LINEAR
        if mode == "stretch":
            return cv2.resize(image, (sw, sh), interpolation=cubic), np.array([sw / w, sh / h, 0, 0])
        if mode == "center_crop":
            from cvlib.data.transforms import resize_image

            crop = {"crop_ratio": self.inp.crop_ratio, "interpolation": self.inp.interpolation}
            out, _ = resize_image(image, self.size, "center_crop", crop=crop)
            r = min(sh, sw) / self.inp.crop_ratio / min(h, w)
            nw, nh = max(sw, int(round(w * r))), max(sh, int(round(h * r)))
            return out, np.array([nw / w, nh / h, -((nw - sw) // 2), -((nh - sh) // 2)])
        r = min(sh / h, sw / w)
        if mode == "letterbox":  # as cvlib: image at the top left
            nw, nh, ox, oy = max(1, int(w * r)), max(1, int(h * r)), 0, 0
        else:
            nw, nh = min(sw, max(1, round(w * r))), min(sh, max(1, round(h * r)))
            ox, oy = round((sw - nw) / 2 - 0.1), round((sh - nh) / 2 - 0.1)
        out = np.empty((sh, sw, 3), np.uint8)
        out[:] = np.clip(self.pad, 0, 255).astype(np.uint8)
        out[oy:oy + nh, ox:ox + nw] = cv2.resize(image, (nw, nh), interpolation=cubic) if (nh, nw) != (h, w) else image
        return out, np.array([r, r, ox, oy])

    def tensor(self, images: list[np.ndarray]) -> np.ndarray:
        x = np.stack(images)
        if self.inp.color == "rgb":
            x = x[..., ::-1]
        kind = _TYPES[self.image.type]
        if kind is not np.uint8:
            x = (x.astype(np.float32) / self.inp.divide - np.array(self.inp.mean, np.float32)) / np.array(
                self.inp.std, np.float32)
        if self.inp.layout == "nchw":
            x = x.transpose(0, 3, 1, 2)
        return np.ascontiguousarray(x, kind)

    def run(self, images: list[np.ndarray]) -> list[np.ndarray]:
        """Outputs for the placed images; a file with a fixed batch is filled up with copies."""
        x, step = self.tensor(images), self.batch or len(images)
        parts = []
        for k in range(0, len(x), step):
            part = x[k:k + step]
            n = len(part)
            if n < step:
                part = np.concatenate([part, np.repeat(part[-1:], step - n, 0)])
            feed = {self.image.name: part}
            for e in self.extra:
                kind = {"tensor(int64)": np.int64, "tensor(int32)": np.int32}.get(e.type, np.float32)
                feed[e.name] = np.tile(np.array([[self.size[1], self.size[0]]], kind), (len(part), 1))
            start = time.perf_counter()
            try:
                outs = self.session.run(None, feed)
            except Exception as e:  # noqa: BLE001  (onnxruntime has its own exception types)
                raise ExternalError(f"the model failed on an input of {part.shape}: {str(e).splitlines()[0][:300]}"
                                    ) from None
            self.time.run.append(time.perf_counter() - start)
            parts.append(([np.atleast_1d(a) for a in outs], n, step))
        if len(parts) == 1 and parts[0][1] == parts[0][2]:
            return parts[0][0]
        return [np.concatenate([p[0][j][:p[1]] if p[0][j].shape[0] == p[2] else p[0][j]
                                for p in parts]) for j in range(len(self.names))]

    # ---------------------------------------------------------------- outputs
    def _named(self, outs: list[np.ndarray], name: str) -> np.ndarray | None:
        n = getattr(self.out, name)
        return outs[self.names.index(n)] if n else None

    def _shapes(self) -> str:
        return listing([f"{o.name} {o.shape}" for o in self.session.get_outputs()], 10)

    def _order(self, n: int) -> np.ndarray:
        if self.map is None or len(self.map) != n:
            self.map = self.order(n)
        return self.map

    def _probs(self, x: np.ndarray, activation: str, axis: int = -1) -> np.ndarray:
        x = x.astype(np.float32)
        if activation == "sigmoid":
            return 1 / (1 + np.exp(-np.clip(x, -50, 50)))
        if activation == "softmax":
            e = np.exp(x - x.max(axis, keepdims=True))
            return e / e.sum(axis, keepdims=True)
        return x

    def classify(self, image: np.ndarray) -> np.ndarray:
        """Scores in the order of the data's classes."""
        placed, _ = self.place(image)
        outs = self.run([placed])
        x = self._named(outs, "scores")
        x = outs[0] if x is None else x
        x = x[0].reshape(-1) if x.ndim > 1 else x
        order = self._order(len(x))
        p = self._probs(x, self.out.activation or "softmax")
        if not np.isfinite(p).all():
            raise ExternalError("the model's scores are not finite numbers")
        out = np.empty(int(order.max()) + 1, np.float64)
        out[order[order >= 0]] = p[order >= 0]
        return out

    def _to_image(self, grid: np.ndarray, place: np.ndarray, size: tuple[int, int], nearest: bool = False
                  ) -> np.ndarray:
        """A map over the input (any resolution) at the image's pixels."""
        fx, fy = grid.shape[1] / self.size[1], grid.shape[0] / self.size[0]
        sx, sy, ox, oy = place
        # image pixel centre u + 0.5 -> input -> grid, whose samples lie at centres too
        m = np.array([[sx * fx, 0, (0.5 * sx + ox) * fx - 0.5], [0, sy * fy, (0.5 * sy + oy) * fy - 0.5]])
        how = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
        return cv2.warpAffine(grid, m, (size[1], size[0]), flags=how | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    def segment(self, image: np.ndarray) -> np.ndarray:
        """Class position of every pixel (255: none of the data's)."""
        placed, place = self.place(image)
        outs = self.run([placed])
        x = self._named(outs, "scores")
        x = (outs[0] if x is None else x)
        x = x[0] if x.ndim in (3, 4) else x
        if x.ndim == 3 and x.shape[0] == 1:
            x = x[0]
        elif x.ndim == 3 and x.shape[-1] == 1:
            x = x[..., 0]
        size = image.shape[:2]
        if x.ndim == 2:  # class numbers
            if x.dtype.kind == "f" and not np.array_equal(x, np.round(x)):
                raise ExternalError(f"the output is one map of fractions, not classes ({self._shapes()})")
            lut = np.full(256, 255, np.uint8)
            for number, p in self.labels.items():
                if 0 <= number < 256:
                    lut[number] = p if p >= 0 else 255
            if x.min() < 0 or x.max() > 255:
                raise ExternalError(f"the output has class numbers from {x.min()} to {x.max()}")
            return lut[self._to_image(x.astype(np.uint8), place, size, nearest=True)]
        if x.ndim != 3:
            raise ExternalError(f"a segmentation output is [N, C, H, W] or [N, H, W]; it is {self._shapes()}")
        want = self.classes
        if x.shape[0] != want and x.shape[-1] == want:
            x = x.transpose(2, 0, 1)
        order = self._order(x.shape[0])
        best, label = None, np.full(size, 255, np.uint8)
        for channel, p in zip(self._probs(x, self.out.activation or "softmax", 0), order.tolist()):
            if p < 0:
                continue
            full = self._to_image(channel, place, size)
            if best is None:
                best, label[:] = full, p
            else:
                better = full > best
                best[better], label[better] = full[better], p
        return label

    # ---------------------------------------------------------------- detection
    def detect(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """``boxes`` xyxy in the image, ``scores``, ``labels`` (positions) and, for instances, ``masks``."""
        placed, place = self.place(image)
        outs = self.run([placed])
        start = time.perf_counter()
        fmt = self.out.format or "yolo"
        o = {**FORMAT_DEFAULTS[fmt], **{k: v for k, v in self.out.model_dump().items() if v is not None}}
        boxes, scores, labels, extra = self._decode(fmt, outs, o)
        if len(boxes) and not (np.isfinite(boxes).all() and np.isfinite(scores).all()):
            raise ExternalError("the model's boxes or scores are not finite numbers")
        if o["box"] != "xyxy":
            xy = boxes[:, :2] - boxes[:, 2:] / 2 if o["box"] == "cxcywh" else boxes[:, :2]
            boxes = np.concatenate([xy, xy + boxes[:, 2:]], 1)
        if o["coords"] == "normalized":
            boxes = boxes * np.array([self.size[1], self.size[0]] * 2, np.float32)
        keep = labels >= 0
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        extra = extra[keep] if extra is not None else None
        if len(scores) > MAX_CANDIDATES:
            top = np.argpartition(-scores, MAX_CANDIDATES)[:MAX_CANDIDATES]
            boxes, scores, labels = boxes[top], scores[top], labels[top]
            extra = extra[top] if extra is not None else None
        if o.get("nms"):
            import torch
            from torchvision.ops import batched_nms

            k = batched_nms(torch.from_numpy(boxes.astype(np.float32)), torch.from_numpy(scores.astype(np.float32)),
                            torch.from_numpy(labels.astype(np.int64)), float(o["nms"])).numpy()
        else:
            k = np.argsort(-scores, kind="stable")
        k = k[:self.out.max_det]
        boxes, scores, labels = boxes[k], scores[k], labels[k]
        h, w = image.shape[:2]
        found = (boxes - np.tile(place[2:], 2)) / np.tile(place[:2], 2)
        found = np.clip(found, 0, [w, h, w, h])
        self.time.post.append(time.perf_counter() - start)
        res = {"boxes": found, "scores": scores, "labels": labels}
        if self.task == "instance_seg":
            res["masks"] = self._masks(outs, fmt, extra[k] if extra is not None else None, place, found, (h, w))
        return res

    def _check_range(self, scores: np.ndarray, activation: str) -> None:
        if activation == "none" and scores.size and (scores.min() < -1e-3 or scores.max() > 1 + 1e-3):
            raise ExternalError(f"the scores go from {scores.min():.3g} to {scores.max():.3g}, not 0 to 1; if they are "
                                "logits, set output.activation to sigmoid or softmax. If they are boxes, output.format "
                                f"or the outputs' names are wrong ({self._shapes()})")

    def _decode(self, fmt: str, outs: list[np.ndarray], o: dict[str, Any]
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Candidates above the threshold: boxes as the model gives them, scores, positions, and per candidate its
        mask coefficients (``yolo`` formats) or its row (separate masks)."""
        conf = self.out.conf
        if fmt in ("yolo", "yolo_obj"):
            protos = self._prototypes(outs)
            nm = protos.shape[0] if protos is not None else 0
            x = self._named(outs, "boxes")
            if x is None:
                x = next((a for a in outs if a.ndim == 3), None)
            if x is None or x.ndim != 3:
                raise ExternalError(f"the format {fmt} has one output [N, channels, boxes]; the file has "
                                    f"{self._shapes()}")
            x, head = x[0].astype(np.float32), 5 if fmt == "yolo_obj" else 4
            want = head + self.classes + nm
            if x.shape[1] != want and x.shape[0] in (want, 9 - head + self.classes + nm):
                x = x.T
            elif x.shape[1] != want and x.shape[0] < x.shape[1]:
                x = x.T  # the wrong number of classes, explained below
            if (n := x.shape[1] - head - nm) != self.classes:
                other = "yolo" if fmt == "yolo_obj" else "yolo_obj"
                hint = (f"; output.format {other} would fit" if x.shape[1] - (9 - head) - nm == self.classes
                        else "")
                if hint or n < 1:
                    raise ExternalError(f"the output {self._shapes()} does not hold {head} values and "
                                        f"{self.classes} classes for each box{hint}")
            order = self._order(n)
            probs = self._probs(x[:, head:head + n], o["activation"])
            self._check_range(probs, o["activation"])
            if head == 5:
                obj = self._probs(x[:, 4], o["activation"] if o["activation"] == "sigmoid" else "none")
                self._check_range(obj, "none")
                probs = probs * obj[:, None]
            row, cls, score = self._pick(probs, order, o["multi_label"], conf)
            return x[row, :4], score, order[cls], (x[row, head + n:] if nm else row)
        if fmt == "detections":
            x = self._named(outs, "boxes")
            x = outs[0] if x is None else x
            x = (x[0] if x.ndim == 3 else x).astype(np.float32)
            if x.ndim != 2:
                raise ExternalError(f"the format detections has one output [N, boxes, columns]; it is {self._shapes()}")
            cols = self.out.columns or COLUMNS
            if x.shape[1] != len(cols):
                raise ExternalError(f"the output {self._shapes()} has {x.shape[1]} columns; output.columns must name "
                                    f"each one (now {cols})")
            if sorted(c for c in cols if c) != sorted(COLUMNS):
                raise ExternalError(f"output.columns must hold {', '.join(COLUMNS)} once each, and null for others")
            at = [cols.index(c) for c in COLUMNS]
            boxes, scores, raw = x[:, at[:4]], x[:, at[4]], x[:, at[5]]
        else:
            boxes, scores, found = self._parts(outs, fmt)
            if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.ndim > 2:
                raise ExternalError(f"boxes must have the shape [N, boxes, 4], with scores for each; the file has "
                                    f"{self._shapes()}. output.boxes and output.scores name the outputs")
            if found is None:
                if fmt == "boxes_scores_labels":
                    raise ExternalError(f"no output with labels found ({self._shapes()}); name it with output.labels")
                n = self.classes
                if scores.shape[1:] != (n,) and scores.shape[0] == n and scores.shape[1] == len(boxes):
                    scores = scores.T
                if scores.shape[0] != len(boxes):
                    raise ExternalError(f"{len(boxes)} boxes but scores of the shape {scores.shape}")
                order = self._order(scores.shape[1])
                probs = self._probs(scores, o["activation"])
                self._check_range(probs, o["activation"])
                row, cls, score = self._pick(probs, order, o["multi_label"], conf)
                return boxes[row], score, order[cls], row
            raw = found
        self._check_range(scores, "none")
        keep = np.flatnonzero((scores >= conf) & (raw >= 0))
        lab = np.array([self.labels.get(int(v), -2) for v in raw[keep]], np.int64)
        if (lab == -2).any():
            odd = sorted({int(v) for v in raw[keep][lab == -2]})
            raise ExternalError(f"the model gives the class numbers {listing(odd, 8)}, which the data does not have "
                                f"(it has {listing(self.labels, 10)}); set labels: index or id, or list the model's "
                                "classes under 'classes'")
        return boxes[keep], scores[keep], lab, keep

    @staticmethod
    def _pick(probs: np.ndarray, order: np.ndarray, multi: bool, conf: float
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        probs = np.where(order[None] < 0, -1.0, probs) if (order < 0).any() else probs
        if multi:
            row, cls = np.nonzero(probs >= max(conf, 1e-12))
        else:
            cls = probs.argmax(1)
            row = np.flatnonzero(probs.max(1) >= max(conf, 1e-12))
            cls = cls[row]
        return row, cls, probs[row, cls]

    def _parts(self, outs: list[np.ndarray], fmt: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Boxes ``[N, 4]``, scores ``[N]`` or ``[N, C]`` and labels, found by name or else by shape."""
        def flat(a: np.ndarray, dims: int) -> np.ndarray:
            return a[0] if a.ndim == dims + 1 else a

        named = {k: self._named(outs, k) for k in ("boxes", "scores", "labels")}
        rest = [(n, a) for n, a in zip(self.names, outs)
                if n not in (self.out.boxes, self.out.scores, self.out.labels, self.out.masks)]
        with_labels = fmt == "boxes_scores_labels"

        def take(key: str, fits: Callable[[str, np.ndarray], bool]) -> None:
            if named[key] is None:
                found = next(((n, a) for n, a in rest if fits(n, a)), None)
                if found:
                    named[key] = found[1]
                    rest[:] = [r for r in rest if r[0] != found[0]]

        dims = 1 if with_labels else 2
        take("boxes", lambda n, a: a.ndim in (2, 3) and a.shape[-1] == 4 and "box" in n.lower())
        take("boxes", lambda n, a: a.ndim in (2, 3) and a.shape[-1] == 4 and (a.ndim == 3 or with_labels))
        if with_labels:
            take("labels", lambda n, a: a.ndim in (1, 2) and a.dtype.kind in "iu")
            take("labels", lambda n, a: a.ndim in (1, 2) and any(w in n.lower() for w in ("label", "class")))
        take("scores", lambda n, a: a.ndim in (dims, dims + 1))
        if named["boxes"] is None or named["scores"] is None:
            raise ExternalError(f"the format {fmt} needs an output with boxes [N, 4] and one with scores; the file has "
                                f"{self._shapes()}. Name them with output.boxes and output.scores")
        labels = flat(named["labels"], 1) if named["labels"] is not None else None
        boxes, scores = flat(named["boxes"], 2).astype(np.float32), flat(named["scores"], dims).astype(np.float32)
        if with_labels and labels is not None and not len(boxes) == len(scores) == len(labels):
            raise ExternalError(f"{len(boxes)} boxes, {len(scores)} scores and {len(labels)} labels")
        return boxes, scores, labels if with_labels else None

    def _prototypes(self, outs: list[np.ndarray]) -> np.ndarray | None:
        if self.task != "instance_seg":
            return None
        x = self._named(outs, "masks")
        x = next((a for a in outs if a.ndim == 4), None) if x is None else x
        if x is None or x.ndim != 4:
            raise ExternalError(f"no output with mask prototypes [N, M, H, W] ({self._shapes()})")
        return x[0].astype(np.float32)

    def _masks(self, outs: list[np.ndarray], fmt: str, extra: np.ndarray | None, place: np.ndarray, boxes: np.ndarray,
               size: tuple[int, int]) -> np.ndarray:
        out = np.zeros((len(boxes), *size), np.uint8)
        if not len(boxes) or extra is None:
            return out
        if fmt in ("yolo", "yolo_obj"):
            protos = self._prototypes(outs)
            assert protos is not None
            logits = np.tensordot(extra, protos, 1)
            maps, cut = 1 / (1 + np.exp(-np.clip(logits, -50, 50))), True
        else:
            x = self._named(outs, "masks")
            if x is None:
                x = next((a for a in outs if a.ndim in (3, 4) and a.shape[-1] > 4 and a.shape[-2] > 4), None)
            if x is not None and x.ndim == 4:
                x = x[:, 0] if x.shape[1] == 1 else x[0]
            ratio = self.size[1] / self.size[0]
            if x is None or x.ndim != 3 or abs(x.shape[2] / x.shape[1] / ratio - 1) > 0.05 or x.shape[1] < 56:
                raise ExternalError(f"no output with one mask over the whole input for each detection "
                                    f"({self._shapes()})")
            maps, cut = x[extra].astype(np.float32), False
        h, w = size
        ys, xs = np.arange(h)[:, None] + 0.5, np.arange(w)[None] + 0.5
        for i, (m, b) in enumerate(zip(maps, boxes)):
            full = self._to_image(np.ascontiguousarray(m), place, size) > 0.5
            out[i] = full & (xs >= b[0]) & (xs <= b[2]) & (ys >= b[1]) & (ys <= b[3]) if cut else full
        return out

    # ---------------------------------------------------------------- keypoints
    def keypoints(self, image: np.ndarray, boxes: list[Any], k: int) -> np.ndarray:
        """``[N, K, 3]`` (x, y, confidence) in the image for instances given by ``[x, y, w, h]``."""
        from cvlib.data.keypoints import crop_matrix, crop_region, decode_heatmaps, invert_affine, transform_points
        from cvlib.data.keypoints import warp_crop as warp

        if not len(boxes):
            return np.zeros((0, k, 3))
        h, w = self.size
        matrices = [crop_matrix(crop_region(b, w / h, self.inp.padding), (w, h)) for b in boxes]
        outs = self.run([warp(image, m, (w, h), self.pad) for m in matrices])
        fmt = self.out.format or "heatmap"
        first = self._named(outs, "boxes")
        first = outs[0] if first is None else first
        if fmt == "heatmap":
            if first.ndim != 4 or first.shape[1] != k:
                raise ExternalError(f"heatmaps have the shape [N, {k}, H, W] for this skeleton; it is {self._shapes()}")
            pts, conf = decode_heatmaps(first, w / first.shape[-1])
            pts = pts + self.out.shift
        elif fmt == "simcc":
            both = [a for a in outs if a.ndim == 3 and a.shape[1] == k]
            if len(both) != 2:
                raise ExternalError(f"simcc has two outputs [N, {k}, length]; the file has {self._shapes()}")
            fx, fy = both[0].shape[2] / w, both[1].shape[2] / h
            if abs(fx - fy) > 1e-3 and abs(both[1].shape[2] / w - both[0].shape[2] / h) < 1e-3:
                both.reverse()
                fx, fy = both[0].shape[2] / w, both[1].shape[2] / h
            pts = np.stack([both[0].argmax(-1) / fx, both[1].argmax(-1) / fy], -1).astype(np.float64)
            conf = np.clip(np.minimum(both[0].max(-1), both[1].max(-1)), 0, 1)
        else:
            if first.ndim != 3 or first.shape[1] != k or first.shape[2] not in (2, 3):
                raise ExternalError(f"points have the shape [N, {k}, 2 or 3] here; it is {self._shapes()}")
            pts = first[..., :2].astype(np.float64)
            if self.out.coords == "normalized":
                pts = pts * [w, h]
            conf = np.ones(pts.shape[:2])
            if (s := self._named(outs, "scores")) is not None:
                conf = s.reshape(pts.shape[:2])
            elif first.shape[2] == 3:
                conf = first[..., 2]
        if not np.isfinite(pts).all():
            raise ExternalError("the model's points are not finite numbers")
        return np.stack([np.concatenate([transform_points(invert_affine(m), p), np.asarray(c, float)[:, None]], 1)
                         for m, p, c in zip(matrices, pts, conf)])

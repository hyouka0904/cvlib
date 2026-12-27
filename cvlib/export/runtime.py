"""Run an exported model with ONNX Runtime: preprocessing, session and decoding in NumPy and OpenCV.

This file uses nothing else of cvlib and no PyTorch, so it can be copied into another program. It reads what it needs
from the metadata that ``cvlib export`` writes into the file.

    model = OnnxModel("model.onnx")
    result = model.predict(cv2.imread("a.jpg"))               # detection, classification, segmentation
    points = model.predict(image, boxes=[[x, y, w, h], ...])  # keypoints of the given instances
    probs = model.run(windows)[0]                             # action: float32 [N, 3, T, K]
    flow = model.predict([before, after])                     # optical flow; a list of frames for video classes
    poses = model.lift(points, (width, height))               # 3-D poses of key points [N, K, 2]
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    """Indices kept by greedy non-maximum suppression, best first (boxes ``xyxy``)."""
    order, keep = scores.argsort(kind="stable")[::-1], []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(i)
        lt, rb = np.maximum(boxes[i, :2], boxes[rest, :2]), np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.clip(rb - lt, 0, None).prod(1)
        order = rest[inter <= iou * (area[i] + area[rest] - inter)]
    return np.array(keep, np.int64)


#: Tasks with an input or a result of their own, and the method of :class:`OnnxModel` behind ``predict``
TASKS = {"multilabel": "_first", "retrieval": "_first", "depth": "_depth", "multitask": "_multitask",
         "panoptic": "_panoptic", "anomaly": "_anomaly", "rotated": "_rotated", "ocr": "_word", "flow": "_flow",
         "video": "_clip"}


class OnnxModel:
    def __init__(self, path: str | Path, providers: list[str] | None = None) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=providers or ["CPUExecutionProvider"])
        raw = self.session.get_modelmeta().custom_metadata_map.get("cvlib")
        if not raw:
            raise ValueError(f"{path} was not written by 'cvlib export' (it has no cvlib metadata)")
        self.meta: dict[str, Any] = json.loads(raw)
        self.task, self.input = self.meta["task"], self.meta["input"]
        self.names = [c["name"] for c in self.meta.get("classes", [])]

    def run(self, x: np.ndarray) -> list[np.ndarray]:
        """The graph's raw outputs for an input batch. A file with a fixed batch size takes the rows in turn."""
        x = np.ascontiguousarray(x, np.float32)
        n = self.session.get_inputs()[0].shape[0]
        if not isinstance(n, int) or n == len(x):
            return self.session.run(None, {self.input["name"]: x})
        if n != 1:
            raise ValueError(f"the file was exported for batches of {n}, got {len(x)}")
        parts = [self.session.run(None, {self.input["name"]: x[i:i + 1]}) for i in range(len(x))]
        return [np.concatenate(p) for p in zip(*parts)]

    # ---------------------------------------------------------------- input
    def prepare(self, image: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
        """BGR ``uint8`` image -> ``([1, 3, H, W], (rx, ry))``, ratio = network pixels per image pixel."""
        size_h, size_w, mode = self.input["height"], self.input["width"], self.input["resize"]
        h, w = image.shape[:2]
        if mode == "stretch":
            out, ratio = cv2.resize(image, (size_w, size_h)), (size_w / w, size_h / h)
        elif mode == "center_crop":
            r = min(size_h, size_w) / self.input["crop_ratio"] / min(h, w)
            nw, nh = max(size_w, int(round(w * r))), max(size_h, int(round(h * r)))
            if self.input["interpolation"] == "linear":
                out = cv2.resize(image, (nw, nh))
            else:  # antialiased
                from PIL import Image

                how = getattr(Image.Resampling, self.input["interpolation"].upper())
                out = np.asarray(Image.fromarray(image).resize((nw, nh), how))
            y, x = (nh - size_h) // 2, (nw - size_w) // 2
            out, ratio = out[y:y + size_h, x:x + size_w], (r, r)
        else:  # keep the aspect ratio, image at the top left, padding right and below
            r = min(size_h / h, size_w / w)
            nw, nh = max(1, int(w * r)), max(1, int(h * r))
            out = np.empty((size_h, size_w, 3), np.uint8)
            out[:] = np.asarray(self.input["pad"], np.uint8)
            out[:nh, :nw] = cv2.resize(image, (nw, nh))
            ratio = (r, r)
        return out.transpose(2, 0, 1)[None].astype(np.float32), ratio

    def _dynamic(self) -> bool:
        return self.input.get("dynamic") == "size"

    # ---------------------------------------------------------------- prediction
    def predict(self, image: np.ndarray, conf: float = 0.3, boxes: Any = None) -> Any:
        """Detection and instance segmentation: ``{boxes [N, 4] xyxy, scores, labels[, masks [N, H, W] bool]}``;
        classification: ``[C]`` probabilities; semantic segmentation: ``[C, H, W]`` probabilities at the image
        size; keypoints: ``[N, K, 3]`` (x, y, confidence). Coordinates are pixels of ``image``. The other tasks: see
        the methods they are listed with."""
        if self.task in TASKS:
            return getattr(self, TASKS[self.task])(image, conf)
        if self.task == "pose3d":
            raise ValueError("a 3-D pose model takes key points: use lift()")
        if self.task in ("action", "interaction"):
            raise ValueError("an action model takes windows of skeletons: use run()")
        if self.task == "keypoint":
            if boxes is None:
                raise ValueError("a keypoint model needs the instance boxes [x, y, w, h]")
            return self._keypoints(image, boxes)
        x, ratio = self.prepare(image)
        out = self.run(x)
        if self.task == "classify":
            return out[0][0]
        if self.task == "semantic_seg":
            return self._unresize(out[0][0], image.shape[:2], ratio)
        return self._detections(out, image.shape[:2], ratio, conf)

    def _unresize(self, probs: np.ndarray, size: tuple[int, int], ratio: tuple[float, float]) -> np.ndarray:
        h, w = size
        if self.input["resize"] != "stretch":
            probs = probs[:, :max(1, int(h * ratio[1])), :max(1, int(w * ratio[0]))]
        return np.stack([cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) for p in probs])

    def _detections(self, out: list[np.ndarray], size: tuple[int, int], ratio: tuple[float, float], conf: float
                    ) -> dict[str, np.ndarray]:
        named = dict(zip(self.meta["outputs"], out))
        if "labels" in named:  # RT-DETR, D-FINE: ready detections
            b, s, lab = named["boxes"][0], named["scores"][0], named["labels"][0]
            idx = np.flatnonzero((s >= conf) & (s > 0))  # Mask R-CNN fills up with zeros
            b, s, lab = b[idx], s[idx], lab[idx]
        else:
            if "predictions" in named:  # YOLOX: centre, size, objectness, class probabilities
                p = named["predictions"][0]
                b = np.concatenate([p[:, :2] - p[:, 2:4] / 2, p[:, :2] + p[:, 2:4] / 2], 1)
                cls = p[:, 5:]
                idx, lab = np.arange(len(p)), cls.argmax(1)
                s = p[:, 4] * cls.max(1)
                keep = s >= conf
                idx, lab, s = idx[keep], lab[keep], s[keep]
            else:  # FCOS, RTMDet: every (point, class) pair is a candidate
                b, scores = named["boxes"][0], named["scores"][0]
                idx, lab = np.nonzero(scores > conf)
                s = scores[idx, lab]
            b = b[idx]
            if "predictions" not in named:
                b = np.clip(b, 0, [self.input["width"], self.input["height"]] * 2)
                ok = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
                b, s, lab, idx = b[ok], s[ok], lab[ok], idx[ok]
            group = np.zeros_like(lab) if self.meta.get("class_agnostic") else lab
            offset = group[:, None] * (np.abs(b).max() + 1 if len(b) else 0)  # classes never overlap
            keep = nms(b + offset, s, self.meta["nms_iou"])[:self.meta["max_det"]]
            b, s, lab, idx = b[keep], s[keep], lab[keep], idx[keep]
        res = {"boxes": b / np.array([ratio[0], ratio[1]] * 2, np.float32), "scores": s, "labels": lab}
        if "coefficients" in named:
            res["masks"] = self._masks(named["coefficients"][0][idx], named["prototypes"][0], res["boxes"], size, ratio)
        if "masks" in named:
            res["masks"] = np.array([self._paste(m, b, size) for m, b in zip(named["masks"][0][idx], res["boxes"])],
                                    bool).reshape(-1, *size)
        return res

    @staticmethod
    def _paste(prob: np.ndarray, box: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """A small mask that spans its box -> a mask of the image, sampled at the pixel centres."""
        (h, w), (x0, y0, x1, y1), n = size, box, prob.shape[0]
        out = np.zeros((h, w), bool)
        xs, ys = np.arange(max(0, math.floor(x0)), min(w, math.ceil(x1))), np.arange(max(0, math.floor(y0)),
                                                                                     min(h, math.ceil(y1)))
        if len(xs) and len(ys) and x1 > x0 and y1 > y0:
            u, v = (xs + 0.5 - x0) / (x1 - x0) * n - 0.5, (ys + 0.5 - y0) / (y1 - y0) * n - 0.5
            u, v = np.meshgrid(u.astype(np.float32), v.astype(np.float32))
            out[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] = cv2.remap(prob, u, v, cv2.INTER_LINEAR) > 0.5
        return out

    def _masks(self, coefs: np.ndarray, protos: np.ndarray, boxes: np.ndarray, size: tuple[int, int],
               ratio: tuple[float, float]) -> np.ndarray:
        """Coefficients x prototypes -> masks on the image, empty outside each box."""
        (h, w), stride = size, self.input["width"] / protos.shape[2]
        hc = min(protos.shape[1], max(1, math.ceil(h * ratio[1] / stride)))
        wc = min(protos.shape[2], max(1, math.ceil(w * ratio[0] / stride)))
        full = (max(w, round(wc * stride / ratio[0])), max(h, round(hc * stride / ratio[1])))
        ys, xs = np.arange(h)[:, None] + 0.5, np.arange(w)[None] + 0.5
        out = np.zeros((len(coefs), h, w), bool)
        for i, (c, b) in enumerate(zip(coefs, boxes)):
            prob = 1 / (1 + np.exp(-np.tensordot(c, protos[:, :hc, :wc], 1)))
            out[i] = cv2.resize(prob.astype(np.float32), full)[:h, :w] > 0.5
            out[i] &= (xs >= b[0]) & (xs <= b[2]) & (ys >= b[1]) & (ys <= b[3])
        return out

    def _keypoints(self, image: np.ndarray, boxes: Any) -> np.ndarray:
        """Crop each box (enlarged, widened to the input's aspect ratio), read the heatmap peaks, map them back."""
        w_in, h_in = self.input["width"], self.input["height"]
        crops, back = [], []
        for x, y, w, h in np.asarray(boxes, float).reshape(-1, 4):
            cx, cy = x + w / 2, y + h / 2
            w, h = max(w, 1e-3) * self.input["padding"], max(h, 1e-3) * self.input["padding"]
            w = max(w, h * w_in / h_in)
            s = w_in / w
            tx, ty = w_in / 2 - s * cx, h_in / 2 - s * cy  # input = s * image + t, in continuous pixels
            m = np.array([[s, 0, s * 0.5 + tx - 0.5], [0, s, s * 0.5 + ty - 0.5]])  # OpenCV samples pixel centres
            crops.append(cv2.warpAffine(image, m, (w_in, h_in), borderValue=self.input["pad"]).transpose(2, 0, 1))
            back.append((s, tx, ty))
        if not crops:
            return np.zeros((0, len(self.meta.get("skeleton", {}).get("keypoints", [])), 3))
        heat = self.run(np.stack(crops))[0]
        n, k, hh, wh = heat.shape
        flat = heat.reshape(n, k, -1)
        idx = flat.argmax(-1)
        px, py = idx % wh, idx // wh

        def quarter(step: int, inside: np.ndarray) -> np.ndarray:  # towards the higher neighbour
            at = [np.take_along_axis(flat, np.clip(idx + d, 0, hh * wh - 1)[..., None], -1)[..., 0]
                  for d in (step, -step)]
            return np.where(inside, 0.25 * np.sign(at[0] - at[1]), 0)

        stride, shift = w_in / wh, self.meta.get("shift", 0.0)
        u = (px + quarter(1, (px > 0) & (px < wh - 1)) + 0.5) * stride + shift
        v = (py + quarter(wh, (py > 0) & (py < hh - 1)) + 0.5) * stride + shift
        s, tx, ty = (np.array(c)[:, None] for c in zip(*back))
        return np.stack([(u - tx) / s, (v - ty) / s, np.clip(flat.max(-1), 0, 1)], -1)

    # ---------------------------------------------------------------- the other tasks
    def _first(self, image: np.ndarray, _: float) -> np.ndarray:
        """Multi-label: ``[C]`` probabilities; retrieval: the ``[D]`` embedding, of length 1."""
        return self.run(self.prepare(image)[0])[0][0]

    def _dense(self, image: np.ndarray) -> list[np.ndarray]:
        """The outputs for an image that keeps its shape, without padding. A file with a fixed input gets the image in
        the top left corner, its edges repeated."""
        size = (self.input["height"], self.input["width"])
        (h, w), m = image.shape[:2], self.input["multiple"]
        f = min(size[0] / h, size[1] / w)
        nh, nw = (max(m, min(int(v * f / m + 0.5) * m, s - s % m)) for v, s in ((h, size[0]), (w, size[1])))
        x = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
        if not self._dynamic():
            x = cv2.copyMakeBorder(x, 0, size[0] - nh, 0, size[1] - nw, cv2.BORDER_REPLICATE)
        return [o[0, :, :nh, :nw] for o in self.run(x.transpose(2, 0, 1)[None])]

    def _depth(self, image: np.ndarray, _: float) -> np.ndarray:
        """``[H, W]`` inverse depth: larger is nearer, without a unit."""
        y = self._dense(image)[0][0]
        return np.maximum(cv2.resize(y, image.shape[1::-1], interpolation=cv2.INTER_CUBIC), 0)

    def _multitask(self, image: np.ndarray, _: float) -> dict[str, np.ndarray]:
        """``{"classes": [H, W] indices into names, "depth": [H, W] metres}``."""
        logits, inverse = (np.stack([cv2.resize(p, image.shape[1::-1]) for p in y]) for y in self._dense(image))
        return {"classes": logits.argmax(0), "depth": 1 / np.maximum(inverse[0], 1e-3)}

    def _panoptic(self, image: np.ndarray, _: float) -> dict[str, Any]:
        """``{"ids": [H, W], "segments": [{"class", "thing", "score"}, ...]}``: id k is segment k - 1, 0 is unknown."""
        opt, things = self.meta["panoptic"], np.isin(np.arange(len(self.meta["classes"])), self.meta["things"])
        probs, heat, offset = self._dense(image)
        prob, cls, heat = probs.max(0), probs.argmax(0), heat[0]
        k = opt["kernel"]
        peak = cv2.dilate(heat, np.ones((k, k), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=-np.inf)
        spots = np.argwhere((heat == peak) & (heat > opt["center_thr"]))
        spots = spots[np.argsort(-heat[tuple(spots.T)], kind="stable")][:opt["topk"]]
        out, segments, mask = np.zeros(cls.shape, np.uint16), [], things[cls]
        if len(spots) and mask.any():
            at = np.argwhere(mask)
            to = (at + offset[:, mask].T).astype(np.float32)
            nearest = np.concatenate([((p[:, None] - spots[None]) ** 2).sum(-1).argmin(1)
                                      for p in np.array_split(to, len(to) // 65536 + 1)])
            for s in np.unique(nearest):
                mine = tuple(at[nearest == s].T)
                score = prob[mine].mean() * np.clip(heat[tuple(spots[s])], 0, 1)
                segments.append({"class": int(np.bincount(cls[mine]).argmax()), "thing": True, "score": float(score)})
                out[mine] = len(segments)
        for c in np.unique(cls[~mask]):
            m = cls == c
            if m.sum() >= opt["stuff_area"]:
                segments.append({"class": int(c), "thing": False, "score": float(prob[m].mean())})
                out[m] = len(segments)
        ids = cv2.resize(out, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        return {"ids": ids.astype(np.int32), "segments": segments}

    def _anomaly(self, image: np.ndarray, _: float) -> dict[str, Any]:
        """``{"score", "map": [H, W], "threshold"}``: the map belongs to the middle of the image, which the model saw; a
        score at or above the threshold is an anomaly."""
        h, w, n = self.input["height"], self.input["width"], self.input["resize_to"]
        im, y, x = cv2.resize(image, (n, n)), (n - h) // 2, (n - w) // 2
        d = self.run(im[y:y + h, x:x + w].transpose(2, 0, 1)[None])[0][0, 0]
        heat = cv2.GaussianBlur(cv2.resize(d, (w, h)), (0, 0), self.meta["sigma"])
        return {"score": float(d.max()), "map": heat, "threshold": self.meta["threshold"]}

    def _rotated(self, image: np.ndarray, conf: float) -> dict[str, np.ndarray]:
        """``{boxes [N, 5]: centre, long side, short side, angle in radians; scores; labels}``."""
        (h, w), tile, size = image.shape[:2], self.meta["tile"], (self.input["height"], self.input["width"])

        def starts(n: int) -> list[int]:
            if not tile:
                return [0]
            out = list(range(0, max(n - tile["size"], 0) + 1, tile["size"] - tile["overlap"]))
            return out if out[-1] + tile["size"] >= n else [*out, n - tile["size"]]

        parts = []
        for y0, x0 in ((y, x) for y in starts(h) for x in starts(w)):
            part = image[y0:y0 + tile["size"], x0:x0 + tile["size"]] if tile else image
            f = min(size[0] / part.shape[0], size[1] / part.shape[1])
            nh, nw = max(1, round(part.shape[0] * f)), max(1, round(part.shape[1] * f))
            x = np.full((*size, 3), self.input["pad"], np.uint8)
            x[:nh, :nw] = cv2.resize(part, (nw, nh), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
            p = self.run(x.transpose(2, 0, 1)[None])[0][0]
            p = np.column_stack([p[:, :5], p[:, 5:].max(1), p[:, 5:].argmax(1)])
            p = p[p[:, 5] >= conf]
            p = p[np.argsort(-p[:, 5], kind="stable")][:self.meta["topk"]]
            p[:, :4] /= f
            p[:, :2] += (x0, y0)
            parts.append(p)
        b = np.concatenate(parts)
        swap = b[:, 2] < b[:, 3]
        b[swap, 2:4] = b[swap, 3:1:-1]
        b[:, 4] = (b[:, 4] + swap * np.pi / 2 + np.pi / 2) % np.pi - np.pi / 2
        b, keep = b[np.argsort(-b[:, 5], kind="stable")], []
        rects = [((r[0], r[1]), (r[2], r[3]), np.rad2deg(r[4])) for r in b.astype(float).tolist()]
        for i, r in enumerate(rects):  # greedy suppression within each class
            if len(keep) == self.meta["max_det"]:
                break
            if all(b[k, 6] != b[i, 6] or self._overlap(r, rects[k]) <= self.meta["nms_iou"] for k in keep):
                keep.append(i)
        return {"boxes": b[keep, :5], "scores": b[keep, 5], "labels": b[keep, 6].astype(int)}

    @staticmethod
    def _overlap(a: Any, b: Any) -> float:
        """Intersection over union of two OpenCV rotated rectangles."""
        points = cv2.rotatedRectangleIntersection(a, b)[1]
        both = 0.0 if points is None or len(points) < 3 else cv2.contourArea(cv2.convexHull(points))
        return both / max(a[1][0] * a[1][1] + b[1][0] * b[1][1] - both, 1e-9)

    def _word(self, image: np.ndarray, _: float) -> tuple[str, float]:
        """``(text, score)`` of a picture of one word."""
        if not self.meta.get("charset"):
            raise ValueError("the file does not know its characters: export a trained checkpoint")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        h, w = self.input["height"], self.input["width"]
        if self.input["resize"] == "word":  # as wide as the word is
            nw = max(8, math.ceil(gray.shape[1] / gray.shape[0] * h))
            nw = nw if self._dynamic() else min(nw, w)
            gray = cv2.resize(gray, (nw, h), interpolation=cv2.INTER_CUBIC)
            if nw < w and not self._dynamic():
                gray = cv2.copyMakeBorder(gray, 0, 0, 0, w - nw, cv2.BORDER_REPLICATE)
        else:
            gray = cv2.resize(gray, (w, h))
        probs = self.run(gray[None, None])[0][0]
        k, p = probs.argmax(1), probs.max(1)
        keep = np.r_[True, k[1:] != k[:-1]] & (k > 0)  # repeats joined, blanks removed
        text = "".join(self.meta["charset"][i - 1] for i in k[keep])
        return text, float(np.exp(np.log(p[keep]).mean())) if text else 0.0

    def _flow(self, images: Any, _: float) -> np.ndarray:
        """``[H, W, 2]``: how far every pixel of the first of two images moves, in pixels (x, y)."""
        a, b = images
        if a.shape != b.shape:
            raise ValueError("the two images differ in size")
        h, w = a.shape[:2]
        if self._dynamic():  # at its own size, with sides that are a multiple of 8
            ph, pw = (max(-(-n // 8) * 8, 128) - n for n in (h, w))
            t, left = ph // 2, pw // 2
            x = [cv2.copyMakeBorder(im, t, ph - t, left, pw - left, cv2.BORDER_REPLICATE) for im in (a, b)]
            return self.run(np.stack(x).transpose(3, 0, 1, 2)[None])[0][0].transpose(1, 2, 0)[t:t + h, left:left + w]
        size = (self.input["width"], self.input["height"])
        y = self.run(np.stack([cv2.resize(im, size) for im in (a, b)]).transpose(3, 0, 1, 2)[None])[0][0]
        return cv2.resize(y.transpose(1, 2, 0), (w, h)) * np.float32([w / size[0], h / size[1]])

    def _clip(self, frames: Any, _: float) -> np.ndarray:
        """``[C]`` probabilities of a stretch of video: a list of BGR frames, of which evenly spaced ones are read."""
        (h, w), th, tw = frames[0].shape[:2], self.input["height"], self.input["width"]
        n, k = len(frames), self.input["frames"]
        f = max(th / h, tw / w) * self.input["scale"]
        nh, nw = max(round(h * f), th), max(round(w * f), tw)
        y, x = (nh - th) // 2, (nw - tw) // 2
        clip = [cv2.resize(frames[min(round(i * n / k), n - 1)], (nw, nh))[y:y + th, x:x + tw] for i in range(k)]
        return self.run(np.stack(clip).transpose(3, 0, 1, 2)[None])[0][0]

    def lift(self, points: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """``[N, K, 3]`` in millimetres from the first key point. ``points``: ``[N, K, 2]`` in the order of the file's
        skeleton, in pixels of a picture of ``size`` (width, height)."""
        w, h = size
        x = (np.asarray(points, np.float32)[..., :2] - np.float32([w / 2, h / 2])) / (w / 2)
        x = (x - np.float32(self.meta["mean"])) / np.float32(self.meta["std"])
        return self.run(x.transpose(0, 2, 1)[..., None])[0]

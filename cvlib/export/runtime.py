"""Run an exported model with ONNX Runtime: preprocessing, session and decoding in NumPy and OpenCV.

This file uses nothing else of cvlib and no PyTorch, so it can be copied into another program. It reads what it needs
from the metadata that ``cvlib export`` writes into the file.

    model = OnnxModel("model.onnx")
    result = model.predict(cv2.imread("a.jpg"))               # detection, classification, segmentation
    points = model.predict(image, boxes=[[x, y, w, h], ...])  # keypoints of the given instances
    probs = model.run(windows)[0]                             # action: float32 [N, 3, T, K]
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

    # ---------------------------------------------------------------- prediction
    def predict(self, image: np.ndarray, conf: float = 0.3, boxes: Any = None) -> Any:
        """Detection and instance segmentation: ``{boxes [N, 4] xyxy, scores, labels[, masks [N, H, W] bool]}``;
        classification: ``[C]`` probabilities; semantic segmentation: ``[C, H, W]`` probabilities at the image
        size; keypoints: ``[N, K, 3]`` (x, y, confidence). Coordinates are pixels of ``image``."""
        if self.task == "action":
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
            idx = np.flatnonzero(s >= conf)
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
        return res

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

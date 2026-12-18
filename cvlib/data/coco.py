"""COCO-format detection dataset (cvlib's internal annotation format)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cvlib.core.registry import DATASETS


@DATASETS.register("COCODetection")
class COCODetection:
    """Reads a COCO JSON file.

    Items are ``(image, boxes, labels, meta)``: ``image`` is BGR uint8 HWC,
    ``boxes`` float32 ``[N,4]`` xyxy pixels, ``labels`` int64 contiguous class
    indices. Crowd annotations are skipped. Images without annotations are kept
    (they are negative samples).
    """

    def __init__(self, ann_file: str | Path, img_dir: str | Path, transform: Any = None) -> None:
        self.ann_file = Path(ann_file)
        self.img_dir = Path(img_dir)
        self.transform = transform
        with self.ann_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
        cats = sorted(data.get("categories", []), key=lambda c: c["id"])
        self.cat_ids = [c["id"] for c in cats]
        self.class_names = [c["name"] for c in cats]
        self.cat_to_label = {cid: i for i, cid in enumerate(self.cat_ids)}
        anns: dict[int, list[dict[str, Any]]] = {}
        for a in data.get("annotations", []):
            anns.setdefault(a["image_id"], []).append(a)
        self.images = sorted(data["images"], key=lambda im: im["id"])
        self._targets = [self._parse(anns.get(im["id"], []), im) for im in self.images]

    @property
    def num_classes(self) -> int:
        return len(self.cat_ids)

    def _parse(self, anns: list[dict[str, Any]], im: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        boxes, labels = [], []
        # clip to the image when its size is known (0 or missing: the header could not be read)
        w = float(im.get("width") or 0) or float("inf")
        h = float(im.get("height") or 0) or float("inf")
        for a in anns:
            if a.get("iscrowd", 0):
                continue
            x, y, bw, bh = a["bbox"]
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(w, x + bw), min(h, y + bh)
            if a.get("area", bw * bh) > 0 and x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                labels.append(self.cat_to_label[a["category_id"]])
        return (np.asarray(boxes, np.float32).reshape(-1, 4), np.asarray(labels, np.int64))

    def __len__(self) -> int:
        return len(self.images)

    def load(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        im = self.images[idx]
        path = self.img_dir / im["file_name"]
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"cannot read image {path}")
        boxes, labels = self._targets[idx]
        meta = {"image_id": im["id"], "orig_size": (image.shape[0], image.shape[1])}
        return image, boxes.copy(), labels.copy(), meta

    def __getitem__(self, idx: int):
        item = self.load(idx)
        return self.transform(*item) if self.transform else item

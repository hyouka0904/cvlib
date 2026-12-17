"""Class names of standard label sets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

VOC20 = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
    "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]


def recipe_class_names(recipe: dict[str, Any]) -> list[str] | None:
    """Recipe ``class_names``, else the validation set's categories, else COCO / VOC names by class count."""
    if recipe.get("class_names"):
        return list(recipe["class_names"])
    ann = ((recipe.get("data") or {}).get("val") or {}).get("ann_file")
    if ann and Path(str(ann)).is_file():
        try:
            cats = json.loads(Path(str(ann)).read_text(encoding="utf-8")).get("categories") or []
            return [c["name"] for c in sorted(cats, key=lambda c: c["id"])]
        except (OSError, ValueError, KeyError):
            pass
    return {80: COCO80, 20: VOC20}.get(int(recipe.get("num_classes") or 0))

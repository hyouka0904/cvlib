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


def imagenet_classes() -> list[tuple[str, str]]:
    """``(WordNet id, name)`` of the 1000 ImageNet classes in the order of every ImageNet model's output (which is
    also the order of class folders named by WordNet id)."""
    text = Path(__file__).with_name("imagenet_classes.txt").read_text(encoding="utf-8")
    return [tuple(line.split(" ", 1)) for line in text.splitlines()]  # type: ignore[misc]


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
    n = int(recipe.get("num_classes") or 0)
    if n == 1000:
        return [name for _, name in imagenet_classes()]
    return {80: COCO80, 20: VOC20}.get(n)


def fill_num_classes(recipe: dict[str, Any], default: int = 80) -> int:
    """The class count of a detection recipe that names none: its class names, then the categories of the data it was
    trained on (as training does), else ``default``. Sets and returns ``recipe["num_classes"]``."""
    if recipe.get("num_classes") is None:
        n = len(recipe.get("class_names") or [])
        for split in ("train", "val"):
            ann = ((recipe.get("data") or {}).get(split) or {}).get("ann_file")
            if not n and ann and Path(str(ann)).is_file():
                try:
                    n = len(json.loads(Path(str(ann)).read_text(encoding="utf-8")).get("categories") or [])
                except (OSError, ValueError, AttributeError):
                    continue
        recipe["num_classes"] = n or default
    return int(recipe["num_classes"])


def ade20k_classes() -> list[str]:
    """The 150 classes of the ADE20K scene parsing challenge in id order (1..150)."""
    return Path(__file__).with_name("ade20k_classes.txt").read_text(encoding="utf-8").splitlines()

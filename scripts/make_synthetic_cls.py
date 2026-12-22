"""Generate a tiny synthetic classification dataset (the colour of one shape) and detection scenes.

**Classification** (``OUT/train.json``, ``OUT/val.json``): one filled shape per image, its class is the
colour: ``red``, ``green`` or ``blue`` (category ids 1, 2, 3). The shape type, size, place and the
background vary, so the class is the only thing the colour decides. Images go to ``OUT/images``.

**Scenes** (``OUT/scenes/{train,val}.json``, with ``--scenes``): several non-overlapping shapes per image
as a COCO detection file (categories square / circle / triangle, as in ``make_synthetic.py``); every
annotation also records its ``color`` (the classification class name), so a detect → crop → classify
pipeline has a known answer for each box.

    python scripts/make_synthetic_cls.py OUT_DIR --train 240 --val 60 --scenes 120
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from cvlib.imageio import imwrite

COLORS = {"red": (40, 40, 220), "green": (50, 200, 50), "blue": (220, 60, 40)}  # BGR
SHAPES = ["square", "circle", "triangle"]


def _color(rng: np.random.Generator, name: str) -> tuple[int, int, int]:
    base = np.array(COLORS[name], np.int64)
    return tuple(int(v) for v in np.clip(base + rng.integers(-25, 26, 3), 0, 255))


def draw_shape(img: np.ndarray, shape: str, x: int, y: int, s: int, color: tuple[int, int, int]) -> None:
    if shape == "square":
        cv2.rectangle(img, (x, y), (x + s - 1, y + s - 1), color, -1)
    elif shape == "circle":
        cv2.circle(img, (x + s // 2, y + s // 2), s // 2, color, -1)
    else:
        cv2.fillPoly(img, [np.array([[x + s // 2, y], [x, y + s - 1], [x + s - 1, y + s - 1]], np.int32)], color)


def _background(rng: np.random.Generator, size: int) -> np.ndarray:
    return np.full((size, size, 3), int(rng.integers(0, 70)), np.uint8)


def make_cls_split(out: Path, split: str, n: int, size: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    names = list(COLORS)
    images, anns = [], []
    for i in range(n):
        cls = i % len(names)  # balanced classes
        img = _background(rng, size)
        s = int(rng.integers(size // 3, int(size * 0.8)))
        x, y = int(rng.integers(0, size - s + 1)), int(rng.integers(0, size - s + 1))
        draw_shape(img, SHAPES[int(rng.integers(0, 3))], x, y, s, _color(rng, names[cls]))
        name = f"images/{split}_{i:05d}.jpg"
        imwrite(out / name, img)
        images.append({"id": i + 1, "file_name": name, "width": size, "height": size})
        anns.append({"id": i + 1, "image_id": i + 1, "category_id": cls + 1})
    data = {"task": "classify", "images": images, "annotations": anns,
            "categories": [{"id": j + 1, "name": c} for j, c in enumerate(names)]}
    path = out / f"{split}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def make_scene_split(out: Path, split: str, n: int, size: int, seed: int, max_objects: int = 4) -> Path:
    rng = np.random.default_rng(seed)
    img_dir = out / "scenes" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    names = list(COLORS)
    images, anns = [], []
    for i in range(n):
        img = _background(rng, size)
        boxes: list[tuple[int, int, int]] = []
        for _ in range(int(rng.integers(1, max_objects + 1))):
            for _try in range(30):
                s = int(rng.integers(size // 7, size // 3))
                x, y = int(rng.integers(0, size - s)), int(rng.integers(0, size - s))
                if all(x + s + 4 <= bx or bx + bs + 4 <= x or y + s + 4 <= by or by + bs + 4 <= y
                       for bx, by, bs in boxes):
                    break
            else:
                continue
            boxes.append((x, y, s))
            shape, color = int(rng.integers(0, 3)), names[int(rng.integers(0, 3))]
            draw_shape(img, SHAPES[shape], x, y, s, _color(rng, color))
            anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": shape + 1, "bbox": [x, y, s, s],
                         "area": float(s * s), "iscrowd": 0, "color": color})
        name = f"{i:05d}.jpg"
        imwrite(img_dir / name, img)
        images.append({"id": i + 1, "file_name": name, "width": size, "height": size})
    data = {"images": images, "annotations": anns,
            "categories": [{"id": j + 1, "name": c} for j, c in enumerate(SHAPES)]}
    path = out / "scenes" / f"{split}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--train", type=int, default=240)
    p.add_argument("--val", type=int, default=60)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--scenes", type=int, default=0, help="scene images for training a detector (0: none)")
    p.add_argument("--scene-size", type=int, default=256)
    a = p.parse_args()
    make_cls_split(a.out, "train", a.train, a.size, 0)
    make_cls_split(a.out, "val", a.val, a.size, 1)
    if a.scenes:
        make_scene_split(a.out, "train", a.scenes, a.scene_size, 2)
        make_scene_split(a.out, "val", max(a.scenes // 4, 8), a.scene_size, 3)
    print(f"wrote synthetic classification data to {a.out}")


if __name__ == "__main__":
    main()

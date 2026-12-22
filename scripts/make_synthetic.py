"""Generate a tiny synthetic COCO-format dataset (coloured shapes).

Every object has a box and a polygon ``segmentation`` (the shape's outline), so the same data
serves detection and instance-segmentation smoke runs. Used by tests and CPU smoke runs; needs no
download.

    python scripts/make_synthetic.py OUT_DIR --train 64 --val 16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from cvlib.imageio import imwrite

CLASSES = ["square", "circle", "triangle"]


def make_split(out: Path, split: str, n: int, size: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    img_dir = out / split
    img_dir.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    ann_id = 1
    for i in range(n):
        img = np.full((size, size, 3), rng.integers(0, 60), np.uint8)
        k = int(rng.integers(0, 4))  # some images have no objects (negative samples)
        for _ in range(k):
            cls = int(rng.integers(0, len(CLASSES)))
            s = int(rng.integers(size // 8, size // 3))
            x = int(rng.integers(0, size - s))
            y = int(rng.integers(0, size - s))
            color = tuple(int(c) for c in rng.integers(120, 256, 3))
            if cls == 0:
                cv2.rectangle(img, (x, y), (x + s, y + s), color, -1)
                poly = np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], np.float64)
            elif cls == 1:
                cx, cy, rad = x + s // 2, y + s // 2, s // 2
                cv2.circle(img, (cx, cy), rad, color, -1)
                t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
                poly = np.stack([cx + rad * np.cos(t), cy + rad * np.sin(t)], 1)
            else:
                pts = np.array([[x + s // 2, y], [x, y + s], [x + s, y + s]], np.int32)
                cv2.fillPoly(img, [pts], color)
                poly = pts.astype(np.float64)
            area = 0.5 * abs(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], 1)))
            anns.append({"id": ann_id, "image_id": i + 1, "category_id": cls + 1,
                         "bbox": [x, y, s, s], "area": round(float(area), 2), "iscrowd": 0,
                         "segmentation": [[round(float(v), 2) for v in poly.reshape(-1)]]})
            ann_id += 1
        name = f"{i:05d}.jpg"
        imwrite(img_dir / name, img)
        images.append({"id": i + 1, "file_name": name, "width": size, "height": size})
    data = {"images": images, "annotations": anns,
            "categories": [{"id": j + 1, "name": c} for j, c in enumerate(CLASSES)]}
    ann_file = out / f"{split}.json"
    ann_file.write_text(json.dumps(data), encoding="utf-8")
    return ann_file


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--train", type=int, default=64)
    p.add_argument("--val", type=int, default=16)
    p.add_argument("--size", type=int, default=256)
    a = p.parse_args()
    make_split(a.out, "train", a.train, a.size, 0)
    make_split(a.out, "val", a.val, a.size, 1)
    print(f"wrote synthetic dataset to {a.out}")


if __name__ == "__main__":
    main()

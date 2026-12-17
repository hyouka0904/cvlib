"""Generate a tiny synthetic COCO-format detection dataset (coloured shapes).

Used by tests and CPU smoke runs; needs no download.

    python scripts/make_synthetic.py OUT_DIR --train 64 --val 16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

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
            elif cls == 1:
                cv2.circle(img, (x + s // 2, y + s // 2), s // 2, color, -1)
            else:
                pts = np.array([[x + s // 2, y], [x, y + s], [x + s, y + s]], np.int32)
                cv2.fillPoly(img, [pts], color)
            anns.append({"id": ann_id, "image_id": i + 1, "category_id": cls + 1,
                         "bbox": [x, y, s, s], "area": float(s * s), "iscrowd": 0})
            ann_id += 1
        name = f"{i:05d}.jpg"
        cv2.imwrite(str(img_dir / name), img)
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

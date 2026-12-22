"""Generate a tiny synthetic semantic segmentation dataset (shapes on a textured background).

Every image is non-square (landscape or portrait). Classes, with deliberately non-contiguous ids so the
id → output index mapping is exercised::

    id 1  background   every pixel that is not a shape
    id 2  square       a red-ish filled square
    id 5  disc         a green-ish filled circle

Each mask is a single-channel PNG with the raw class id per pixel; ``0`` marks pixels left unlabelled
(ignored): a strip along one edge of every image, and every ``--blank``-th training image is entirely
unlabelled (its mask is all 0). Output is a snapshot-style folder::

    OUT/train.json  OUT/val.json  OUT/images/*.jpg  OUT/masks/*.png

    python scripts/make_synthetic_seg.py OUT_DIR --train 48 --val 12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from cvlib.imageio import imwrite

CLASSES = [{"id": 1, "name": "background", "color": "#202020"},
           {"id": 2, "name": "square", "color": "#e04040"},
           {"id": 5, "name": "disc", "color": "#40c040"}]
SIZES = [(64, 96), (96, 64), (72, 112), (80, 56)]  # (H, W)


def make_image(rng: np.random.Generator, h: int, w: int, ignore_strip: bool = True
               ) -> tuple[np.ndarray, np.ndarray]:
    img = (rng.integers(0, 40, (h, w, 1)) + rng.integers(20, 60)).astype(np.uint8).repeat(3, 2)
    mask = np.full((h, w), 1, np.uint8)
    for _ in range(int(rng.integers(1, 4))):
        s = int(rng.integers(min(h, w) // 5, min(h, w) // 2))
        x, y = int(rng.integers(0, w - s)), int(rng.integers(0, h - s))
        if rng.random() < 0.5:
            col = tuple(int(v) for v in np.clip(np.array([40, 40, 210]) + rng.integers(-20, 21, 3), 0, 255))
            cv2.rectangle(img, (x, y), (x + s - 1, y + s - 1), col, -1)
            cv2.rectangle(mask, (x, y), (x + s - 1, y + s - 1), 2, -1)
        else:
            col = tuple(int(v) for v in np.clip(np.array([50, 200, 50]) + rng.integers(-20, 21, 3), 0, 255))
            cv2.circle(img, (x + s // 2, y + s // 2), s // 2, col, -1)
            cv2.circle(mask, (x + s // 2, y + s // 2), s // 2, 5, -1)
    if ignore_strip:  # an unlabelled strip along one edge
        k = int(rng.integers(3, 7))
        side = int(rng.integers(0, 4))
        if side == 0:
            mask[:k] = 0
        elif side == 1:
            mask[-k:] = 0
        elif side == 2:
            mask[:, :k] = 0
        else:
            mask[:, -k:] = 0
    return img, mask


def make_split(out: Path, split: str, n: int, seed: int, blank_every: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    images = []
    for i in range(n):
        h, w = SIZES[i % len(SIZES)]
        img, mask = make_image(rng, h, w)
        if blank_every and i % blank_every == blank_every - 1:
            mask[:] = 0
        name = f"{split}_{i:04d}"
        imwrite(out / "images" / f"{name}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        imwrite(out / "masks" / f"{name}.png", mask)
        images.append({"id": i + 1, "file_name": f"images/{name}.jpg", "width": w, "height": h,
                       "mask_file": f"masks/{name}.png"})
    path = out / f"{split}.json"
    path.write_text(json.dumps({"task": "semantic_seg", "ignore_value": 0, "categories": CLASSES,
                                "images": images}, indent=1), encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--train", type=int, default=48)
    ap.add_argument("--val", type=int, default=12)
    ap.add_argument("--blank", type=int, default=8, help="every N-th training image is entirely unlabelled")
    a = ap.parse_args()
    make_split(a.out, "train", a.train, 0, a.blank)
    make_split(a.out, "val", a.val, 1)
    print(f"wrote {a.out}/train.json ({a.train} images) and val.json ({a.val})")


if __name__ == "__main__":
    main()

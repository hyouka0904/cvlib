"""Generate a tiny synthetic 2D keypoint dataset (COCO keypoints, skeleton ``kite5``).

Every image is non-square (or square, one size in four) and holds one to three "kites": five keypoints
``top, left, right, bottom, centre`` joined by grey lines, each point drawn as a dot of its own colour (top white,
left red, right blue, bottom green, centre yellow). Left and right sit at different heights and distances from
the centre, so a horizontal flip only matches if the two are swapped. Per instance:

* with probability ``--occlude`` one point (not the centre) is covered by a grey patch: visibility ``1``
  (occluded), coordinates kept;
* with probability ``--skip`` one visible point is left unlabelled: visibility ``0``, coordinates ``0``;
* kites may reach over the image border: points outside the image get visibility ``0``, the box is clipped.

Coordinates follow cvlib's convention (continuous pixels, ``(0, 0)`` = top-left image corner). Output::

    OUT/train.json  OUT/val.json  OUT/images/*.png

    python scripts/make_synthetic_kpt.py OUT_DIR --train 120 --val 30
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

KEYPOINTS = ["top", "left", "right", "bottom", "centre"]
EDGES = [[0, 1], [0, 2], [1, 3], [2, 3], [0, 4], [4, 3]]
FLIP = [[1, 2]]
COLORS = [(255, 255, 255), (40, 40, 230), (230, 80, 30), (40, 200, 40), (30, 220, 230)]  # BGR
SIZES = [(120, 160), (160, 120), (100, 200), (128, 128)]  # (H, W)
# kite shape in units of its size: (dx, dy) before rotation
SHAPE = np.array([[0.0, -1.0], [-0.55, -0.15], [0.75, 0.2], [0.1, 1.0], [0.0, 0.0]])


def category() -> dict:
    return {"id": 1, "name": "kite", "supercategory": "shape", "keypoints": KEYPOINTS,
            "skeleton": [[a + 1, b + 1] for a, b in EDGES], "flip_pairs": [[a + 1, b + 1] for a, b in FLIP],
            "sigmas": None}


def make_image(rng: np.random.Generator, h: int, w: int, occlude: float, skip: float) -> tuple[np.ndarray, list]:
    img = (rng.integers(0, 35, (h, w, 3)) + rng.integers(30, 70)).astype(np.uint8)
    insts = []
    for _ in range(int(rng.integers(1, 4))):
        size = float(rng.uniform(14, 30))
        cx = float(rng.uniform(-0.05, 1.05) * w)
        cy = float(rng.uniform(-0.05, 1.05) * h)
        a = float(rng.uniform(-0.6, 0.6))
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        pts = (SHAPE * [size * 0.8, size]) @ rot.T + [cx, cy]
        for i, j in EDGES:
            p, q = pts[i] * 16, pts[j] * 16  # sub-pixel line ends (shift=4)
            cv2.line(img, tuple(int(round(v)) for v in p - 8), tuple(int(round(v)) for v in q - 8), (150, 150, 150),
                     2, cv2.LINE_AA, shift=4)
        for k, p in enumerate(pts):
            c = (p - 0.5) * 16  # dot centred on the continuous coordinate
            cv2.circle(img, (int(round(c[0])), int(round(c[1]))), 3 * 16, COLORS[k], -1, cv2.LINE_AA, shift=4)
        vis = np.full(5, 2, np.int64)
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        vis[~inside] = 0
        if rng.random() < occlude:
            k = int(rng.integers(0, 4))
            if vis[k] == 2:
                x, y = pts[k]
                cv2.rectangle(img, (int(x) - 5, int(y) - 5), (int(x) + 5, int(y) + 5), (110, 110, 110), -1)
                vis[k] = 1
        if rng.random() < skip:
            cand = np.flatnonzero(vis == 2)
            if len(cand):
                vis[int(rng.choice(cand))] = 0
        if not (vis > 0).any():
            continue
        x0, y0 = np.clip(pts.min(0) - 4, 0, [w, h])
        x1, y1 = np.clip(pts.max(0) + 4, 0, [w, h])
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        kps = np.concatenate([pts, vis[:, None]], 1)
        kps[vis == 0, :2] = 0
        insts.append({"bbox": [round(float(x0), 2), round(float(y0), 2), round(float(x1 - x0), 2),
                               round(float(y1 - y0), 2)],
                      "keypoints": [round(float(v), 2) for v in kps.reshape(-1)]})
    return img, insts


def make_split(out: Path, split: str, n: int, seed: int, occlude: float, skip: float) -> dict:
    rng = np.random.default_rng(seed)
    images, anns = [], []
    for i in range(n):
        h, w = SIZES[i % len(SIZES)]
        img, insts = make_image(rng, h, w, occlude, skip)
        name = f"images/{split}_{i:04d}.png"
        cv2.imwrite(str(out / name), img)
        images.append({"id": i + 1, "file_name": name, "width": w, "height": h})
        for inst in insts:
            vis = inst["keypoints"][2::3]
            anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": 1, "iscrowd": 0,
                         "bbox": inst["bbox"], "area": round(inst["bbox"][2] * inst["bbox"][3], 2),
                         "keypoints": inst["keypoints"], "num_keypoints": int(sum(v > 0 for v in vis))})
    return {"task": "keypoint", "info": {"description": "cvlib synthetic kites"}, "images": images,
            "annotations": anns, "categories": [category()]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=120)
    ap.add_argument("--val", type=int, default=30)
    ap.add_argument("--occlude", type=float, default=0.3)
    ap.add_argument("--skip", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for split, n, seed in (("train", args.train, args.seed), ("val", args.val, args.seed + 1)):
        data = make_split(out, split, n, seed, args.occlude, args.skip)
        (out / f"{split}.json").write_text(json.dumps(data), encoding="utf-8")
        print(f"{split}: {len(data['images'])} images, {len(data['annotations'])} instances")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

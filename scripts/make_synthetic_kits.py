"""Tiny synthetic datasets for the CPU smoke runs of the task kits (docs/features/task-kits.md).

    python scripts/make_synthetic_kits.py OUT_DIR [--only anomaly ...]

Each dataset goes to ``OUT_DIR/synthetic_<name>``. They show that a task runs from data to report; a score on them says
nothing about real images.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from cvlib.imageio import imwrite

MAKERS: dict[str, Callable[[Path, float, int], None]] = {}


def maker(fn: Callable[[Path, float, int], None]) -> Callable[[Path, float, int], None]:
    MAKERS[fn.__name__] = fn
    return fn


def count(n: int, scale: float) -> int:
    return max(2, round(n * scale))


@maker
def anomaly(out: Path, scale: float, seed: int) -> None:
    """MVTec layout: striped tiles; the defects are dark spots and scratches, with masks."""
    rng = np.random.default_rng(seed)

    def tile() -> np.ndarray:
        x = np.arange(128) + rng.uniform(0, 16)
        img = np.repeat((150 + 40 * np.sin(x * np.pi / 8))[None], 128, 0)[..., None] * np.array([0.8, 0.9, 1.0])
        return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)

    for d in ("train/good", "test/good", "test/spot", "test/scratch", "ground_truth/spot", "ground_truth/scratch"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for i in range(count(16, scale)):
        imwrite(out / f"train/good/{i:03d}.png", tile())
    for i in range(count(6, scale)):
        imwrite(out / f"test/good/{i:03d}.png", tile())
        for kind in ("spot", "scratch"):
            img, mask = tile(), np.zeros((128, 128), np.uint8)
            a = rng.integers(24, 104, 2)
            if kind == "spot":
                cv2.circle(mask, tuple(int(v) for v in a), int(rng.integers(7, 13)), 255, -1)
            else:
                b = a + rng.integers(-24, 25, 2) + 8
                cv2.line(mask, tuple(int(v) for v in a), tuple(int(v) for v in b), 255, 4)
            img[mask > 0] = (30, 40, 60)
            imwrite(out / f"test/{kind}/{i:03d}.png", img)
            imwrite(out / f"ground_truth/{kind}/{i:03d}_mask.png", mask)


def texture(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    small = rng.integers(0, 256, (h // 8, w // 8, 3), dtype=np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


@maker
def depth(out: Path, scale: float, seed: int) -> None:
    """Boxes in front of a sloping floor; what is nearer is brighter. Depth in millimetres, 0 where unknown."""
    rng = np.random.default_rng(seed)
    for split, n in (("train", count(8, scale)), ("val", count(4, scale))):
        for d in ("images", "depth"):
            (out / split / d).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            z = np.repeat(np.linspace(6, 2, 128)[:, None], 160, 1)
            for _ in range(3):
                x, y, s = int(rng.integers(0, 120)), int(rng.integers(0, 90)), int(rng.integers(20, 50))
                z[y:y + s, x:x + s] = np.minimum(z[y:y + s, x:x + s], rng.uniform(1, 3))
            img = np.clip(300 / z[..., None] * (0.7 + texture(rng, 128, 160) / 850), 0, 255).astype(np.uint8)
            z[:6] = 0
            imwrite(out / split / "images" / f"{i:03d}.png", img)
            imwrite(out / split / "depth" / f"{i:03d}.png", (z * 1000).astype(np.uint16))


@maker
def flow(out: Path, scale: float, seed: int) -> None:
    """FlyingChairs layout: a textured background and a textured square that move by different whole pixels."""
    from cvlib.kits.flow import write_flo

    rng = np.random.default_rng(seed)
    for split, n in (("train", count(8, scale)), ("val", count(4, scale))):
        (out / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            back, front = texture(rng, 176, 208), texture(rng, 48, 48)
            (du, dv), (u, v) = rng.integers(-5, 6, 2), rng.integers(-8, 9, 2)
            x, y = rng.integers(30, 80, 2)
            a, b = back[8:152, 8:184].copy(), back[8 - dv:152 - dv, 8 - du:184 - du].copy()
            motion = np.empty((144, 176, 2), np.float32)
            motion[:] = du, dv
            a[y:y + 48, x:x + 48], motion[y:y + 48, x:x + 48] = front, (u, v)
            b[y + v:y + v + 48, x + u:x + u + 48] = front
            imwrite(out / split / f"{i:05d}_img1.png", a)
            imwrite(out / split / f"{i:05d}_img2.png", b)
            write_flo(out / split / f"{i:05d}_flow.flo", motion)


@maker
def video(out: Path, scale: float, seed: int) -> None:
    """Folders per class; the class is the direction in which a square moves."""
    from cvlib.viz import video_writer

    rng = np.random.default_rng(seed)
    for split, n in (("train", count(6, scale)), ("val", count(3, scale))):
        for name, (dx, dy) in {"down": (0, 3), "left": (-3, 0), "right": (3, 0)}.items():
            (out / split / name).mkdir(parents=True, exist_ok=True)
            for i in range(n):
                back, x, y = texture(rng, 64, 80) // 4, 40 - 10 * dx, 32 - 9 * dy
                w = video_writer(out / split / name / f"{i:02d}.mp4", 10.0, (80, 64))
                for t in range(20):
                    im = back.copy()
                    cx, cy = int(x + dx * t), int(y + dy * t)
                    cv2.rectangle(im, (cx - 8, cy - 8), (cx + 8, cy + 8), (60, 220, 250), -1)
                    w.write(im)
                w.release()


@maker
def interaction(out: Path, scale: float, seed: int) -> None:
    """Action snapshot with two kites that approach or part, and one far away that carries no class of a pair."""
    import json

    from cvlib.data.action import dataset_json, write_tracks
    from cvlib.data.keypoints import Skeleton
    from cvlib.data.synthetic_kpt import category, kite_points

    rng = np.random.default_rng(seed)
    names = ["approach", "part"]
    for split, n in (("train", count(16, scale)), ("val", count(6, scale))):
        sources, segments = [], []
        for i in range(n):
            c, y = i % 2, float(rng.uniform(70, 120))
            tracks = {}
            for tid in (1, 2, 3):
                s: dict = {k: [] for k in ("frames", "time", "state", "track_box", "box", "score", "keypoints",
                                           "skip_reason")}
                for f in range(30):
                    t = f / 29
                    gap = 90 * (1 - t if c == 0 else t) + 15
                    x = {1: 160 - gap, 2: 160 + gap, 3: 600}[tid] + rng.normal(0, 0.5)
                    pts = np.asarray(kite_points(x, y, 20, 0.0), float)[:, :2] + rng.normal(0, 0.5, (5, 2))
                    x0, y0, x1, y1 = (float(v) for v in (*pts.min(0), *pts.max(0)))
                    for k, v in (("frames", f), ("time", f / 10), ("state", "tracked"),
                                 ("track_box", [x0, y0, x1, y1]), ("box", [x0, y0, x1 - x0, y1 - y0]),
                                 ("score", 0.9), ("keypoints", [[float(a), float(b), 0.9] for a, b in pts]),
                                 ("skip_reason", None)):
                        s[k].append(v)
                tracks[tid] = {"track_id": tid, "class": 0, "name": "kite", **s}
                segments.append({"id": len(segments) + 1, "source": i + 1, "track_id": tid, "start_frame": 0,
                                 "end_frame": 29, "category_id": (c if tid < 3 else 1 - c) + 1})
            rel = f"poses/{split}-{i:03d}.json"
            write_tracks(out / rel, tracks)
            sources.append({"id": i + 1, "video": f"{split}-{i:03d}.mp4", "sequence": f"{split}-{i:03d}", "job": None,
                            "node": None, "group": f"{split}-{i}", "fps": 10.0, "frames": 30, "step": 1, "poses": rel})
        cats = [{"id": i + 1, "name": v} for i, v in enumerate(names)]
        data = dataset_json(Skeleton.from_category(category()).to_dict(), cats, sources, segments, "synthetic pairs")
        (out / f"{split}.json").write_text(json.dumps(data), encoding="utf-8")


@maker
def rotated(out: Path, scale: float, seed: int) -> None:
    """COCO JSON with ``obb``: long bars and squat blocks at any angle."""
    import json

    from cvlib.ops.rotated import corners, rotated_iou

    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for split, n in (("train", count(24, scale)), ("val", count(8, scale))):
        images, anns = [], []
        for i in range(n):
            img, boxes = texture(rng, 128, 160) // 3, np.zeros((0, 5))
            for _ in range(8):
                c = int(rng.integers(2))
                w, h = ((rng.uniform(40, 60), rng.uniform(9, 13)), (rng.uniform(24, 30), rng.uniform(17, 21)))[c]
                b = np.array([[rng.uniform(30, 130), rng.uniform(30, 98), w, h, rng.uniform(-np.pi / 2, np.pi / 2)]])
                if len(boxes) == 4 or rotated_iou(b, boxes).any():
                    continue
                boxes = np.concatenate([boxes, b])
                p = corners(b)[0]
                cv2.fillPoly(img, [np.round(p).astype(np.int32)], ((60, 200, 250), (240, 140, 60))[c])
                x0, y0, x1, y1 = (float(v) for v in (*p.min(0), *p.max(0)))
                anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": c + 1, "iscrowd": 0,
                             "bbox": [x0, y0, x1 - x0, y1 - y0], "area": float(w * h),
                             "obb": [*(float(v) for v in b[0, :4]), float(np.rad2deg(b[0, 4]))]})
            name = f"{split}_{i:03d}.png"
            imwrite(out / "images" / name, img)
            images.append({"id": i + 1, "file_name": name, "width": 160, "height": 128})
        (out / f"{split}.json").write_text(json.dumps(
            {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "bar"},
                                                                   {"id": 2, "name": "block"}]}), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", nargs="+", choices=list(MAKERS))
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the number of samples")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for name in args.only or MAKERS:
        MAKERS[name](args.out / f"synthetic_{name}", args.scale, args.seed)
        print(f"wrote {args.out / f'synthetic_{name}'}")


if __name__ == "__main__":
    main()

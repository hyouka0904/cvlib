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

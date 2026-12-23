"""Generate a tiny synthetic COCO-format dataset (coloured shapes).

Every object has a box and a polygon ``segmentation`` (the shape's outline), so the same data
serves detection and instance-segmentation smoke runs. Used by tests and CPU smoke runs; needs no
download. The pictures come from ``cvlib.data.shapes``.

    python scripts/make_synthetic.py OUT_DIR --train 64 --val 16
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cvlib.data.shapes import CLASSES, make_split  # noqa: F401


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

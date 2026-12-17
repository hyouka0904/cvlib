"""Cut a small subset out of a COCO JSON file (for quick smoke runs).

    python scripts/make_coco_subset.py instances_val2017.json subset.json --num 128
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("ann_file", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--num", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    data = json.loads(a.ann_file.read_text(encoding="utf-8"))
    images = sorted(data["images"], key=lambda im: im["id"])
    random.Random(a.seed).shuffle(images)
    keep = images[: a.num]
    ids = {im["id"] for im in keep}
    out = {**data, "images": keep, "annotations": [x for x in data["annotations"] if x["image_id"] in ids]}
    a.out.write_text(json.dumps(out), encoding="utf-8")
    print(f"{a.out}: {len(keep)} images, {len(out['annotations'])} annotations")


if __name__ == "__main__":
    main()

"""Turn a public semantic segmentation dataset into a cvlib one.

    python scripts/seg_dataset.py voc VOCdevkit/VOC2012 $CVLIB_HOME/datasets/voc-seg
    python scripts/seg_dataset.py ade20k ADEChallengeData2016 $CVLIB_HOME/datasets/ade20k

cvlib stores class ids from 1 and 0 for pixels that are not labelled. Pascal VOC stores background 0, classes 1..20
and void 255; ADE20K (the 150-class scene parsing challenge) stores classes 1..150 and 0 for the rest. Writes
``train.json`` and ``val.json`` with images and masks below the output folder.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from cvlib.data.names import VOC20, ade20k_classes
from cvlib.data.segmentation import decode_mask, default_color, write_mask


def voc_files(root: Path, split: str) -> Iterator[tuple[str, Path, Path]]:
    for n in (root / "ImageSets/Segmentation" / f"{split}.txt").read_text(encoding="utf-8").split():
        yield n, root / "JPEGImages" / f"{n}.jpg", root / "SegmentationClass" / f"{n}.png"


def ade20k_files(root: Path, split: str) -> Iterator[tuple[str, Path, Path]]:
    folder = {"train": "training", "val": "validation"}[split]
    if not (root / "images" / folder).is_dir():
        raise SystemExit(f"error: {root / 'images' / folder} does not exist")
    for img in sorted((root / "images" / folder).glob("*.jpg")):
        yield img.stem, img, root / "annotations" / folder / f"{img.stem}.png"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=["voc", "ade20k"])
    p.add_argument("source", type=Path, help="unpacked dataset (the folder with JPEGImages, or with images/training)")
    p.add_argument("out", type=Path)
    p.add_argument("--splits", nargs="+", choices=["train", "val"], default=["train", "val"])
    a = p.parse_args()
    lut = np.zeros(256, np.uint8)
    if a.dataset == "voc":
        names, files = ["background", *VOC20], voc_files
        lut[:21] = np.arange(1, 22)
    else:
        names, files = ade20k_classes(), ade20k_files
        lut[:151] = np.arange(151)
    cats = [{"id": i + 1, "name": n, "color": default_color(i)} for i, n in enumerate(names)]
    for split in a.splits:
        images: list[dict] = []
        missing = 0
        for sub in ("images", "masks"):
            (a.out / sub).mkdir(parents=True, exist_ok=True)
        for k, (n, src, seg) in enumerate(files(a.source, split)):
            if not (src.is_file() and seg.is_file()):
                missing += 1
                continue
            mask = lut[decode_mask(seg)]
            write_mask(a.out / "masks" / f"{n}.png", mask)
            shutil.copyfile(src, a.out / "images" / f"{n}.jpg")
            images.append({"id": k + 1, "file_name": f"images/{n}.jpg", "mask_file": f"masks/{n}.png",
                           "width": int(mask.shape[1]), "height": int(mask.shape[0])})
        data = {"task": "semantic_seg", "ignore_value": 0, "categories": cats, "images": images}
        (a.out / f"{split}.json").write_text(json.dumps(data), encoding="utf-8")
        print(f"{split}: {len(images)} images" + (f", {missing} without image or mask left out" if missing else ""))


if __name__ == "__main__":
    main()

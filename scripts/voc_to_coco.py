"""Convert Pascal VOC XML annotations to COCO JSON (cvlib's internal format).

    python scripts/voc_to_coco.py VOCdevkit OUT_DIR

Writes ``voc0712_trainval.json`` (VOC2007 + VOC2012 trainval) and
``voc07_test.json``, with image paths relative to ``VOCdevkit`` (so use
``img_dir: VOCdevkit`` in the recipe), and difficult objects marked as crowd so
evaluation ignores them, following the usual VOC protocol.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
    "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]


def convert(root: Path, splits: list[tuple[str, str]], out: Path) -> None:
    images, anns = [], []
    ann_id = 1
    img_id = 1
    for year, split in splits:
        base = root / f"VOC{year}"
        ids = (base / "ImageSets" / "Main" / f"{split}.txt").read_text().split()
        for sid in ids:
            tree = ET.parse(base / "Annotations" / f"{sid}.xml").getroot()
            size = tree.find("size")
            w, h = int(size.find("width").text), int(size.find("height").text)
            images.append({"id": img_id, "file_name": f"VOC{year}/JPEGImages/{sid}.jpg", "width": w, "height": h})
            for obj in tree.findall("object"):
                name = obj.find("name").text.strip()
                diff = obj.find("difficult")
                difficult = int(diff.text) if diff is not None else 0
                bb = obj.find("bndbox")
                x1, y1 = float(bb.find("xmin").text) - 1, float(bb.find("ymin").text) - 1
                x2, y2 = float(bb.find("xmax").text), float(bb.find("ymax").text)
                anns.append({"id": ann_id, "image_id": img_id, "category_id": VOC_CLASSES.index(name) + 1,
                             "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1),
                             "iscrowd": difficult})
                ann_id += 1
            img_id += 1
    data = {"images": images, "annotations": anns,
            "categories": [{"id": i + 1, "name": c} for i, c in enumerate(VOC_CLASSES)]}
    out.write_text(json.dumps(data), encoding="utf-8")
    print(f"{out}: {len(images)} images, {len(anns)} objects")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("voc_root", type=Path, help="VOCdevkit directory containing VOC2007 and VOC2012")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    convert(a.voc_root, [("2007", "trainval"), ("2012", "trainval")], a.out / "voc0712_trainval.json")
    convert(a.voc_root, [("2007", "test")], a.out / "voc07_test.json")


if __name__ == "__main__":
    main()

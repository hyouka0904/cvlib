"""Generate synthetic pose-tracking videos and a training set of their frames (see cvlib.tracking.synthetic_pose).

    python scripts/make_synthetic_pose.py OUT_DIR --videos 0 --train-seeds 100-111 --val-seeds 200-202 --every 3

Writes::

    OUT/videos/pose-000.mp4  OUT/videos/pose-000/{gt/gt.txt, seqinfo.ini, keypoints.json}  (evaluation videos)
    OUT/train.json  OUT/val.json  OUT/images/*.png    (COCO keypoints: boxes and kite5 keypoints, category "kite")

The training and validation frames come from other seeds than the evaluation videos, so a detector and a keypoint
model trained on them never saw the evaluation videos. Blank frames are left out of the training set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def frames_set(out: Path, split: str, seed_list: list[int], every: int) -> dict:
    from cvlib.data.synthetic_kpt import category
    from cvlib.imageio import imwrite
    from cvlib.tracking.synthetic_pose import SyntheticPoseSequence

    images, anns = [], []
    for s in seed_list:
        seq = SyntheticPoseSequence(s)
        for f in range(0, seq.n, every):
            gts = seq.gt(f)
            if not gts:
                continue
            name = f"images/{split}_{s:03d}_{f:03d}.png"
            imwrite(out / name, seq.frame(f))
            images.append({"id": len(images) + 1, "file_name": name, "width": seq.w, "height": seq.h})
            for g in gts:
                x0, y0, x1, y1 = g.box
                kps = [round(float(v), 2) for v in g.keypoints.reshape(-1)]
                anns.append({"id": len(anns) + 1, "image_id": len(images), "category_id": 1, "iscrowd": 0,
                             "bbox": [x0, y0, round(x1 - x0, 2), round(y1 - y0, 2)],
                             "area": round((x1 - x0) * (y1 - y0), 2), "keypoints": kps,
                             "num_keypoints": int(sum(v > 0 for v in kps[2::3])), "track_id": g.gid})
    return {"task": "keypoint", "info": {"description": "cvlib synthetic pose-tracking frames"}, "images": images,
            "annotations": anns, "categories": [category()]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--videos", default="0", help="seeds of the evaluation videos (e.g. 0 or 0-2)")
    ap.add_argument("--train-seeds", default="100-111")
    ap.add_argument("--val-seeds", default="200-202")
    ap.add_argument("--every", type=int, default=3, help="take every n-th frame of a training video")
    args = ap.parse_args(argv)
    from cvlib.tracking.synthetic_pose import SyntheticPoseSequence

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for s in seeds(args.videos):
        video = SyntheticPoseSequence(s).write(out / "videos")
        print(f"video: {video}")
    for split, sl in (("train", seeds(args.train_seeds)), ("val", seeds(args.val_seeds))):
        data = frames_set(out, split, sl, args.every)
        (out / f"{split}.json").write_text(json.dumps(data), encoding="utf-8")
        print(f"{split}: {len(data['images'])} frames, {len(data['annotations'])} kites")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

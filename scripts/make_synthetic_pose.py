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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--videos", default="0", help="seeds of the evaluation videos (e.g. 0 or 0-2)")
    ap.add_argument("--train-seeds", default="100-111")
    ap.add_argument("--val-seeds", default="200-202")
    ap.add_argument("--every", type=int, default=3, help="take every n-th frame of a training video")
    args = ap.parse_args(argv)
    from cvlib.tracking.synthetic_pose import SyntheticPoseSequence, frames_dataset, seeds

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for s in seeds(args.videos):
        video = SyntheticPoseSequence(s).write(out / "videos")
        print(f"video: {video}")
    for split, sl in (("train", seeds(args.train_seeds)), ("val", seeds(args.val_seeds))):
        data = frames_dataset(out, split, [SyntheticPoseSequence(s) for s in sl], args.every)
        (out / f"{split}.json").write_text(json.dumps(data), encoding="utf-8")
        print(f"{split}: {len(data['images'])} frames, {len(data['annotations'])} kites")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

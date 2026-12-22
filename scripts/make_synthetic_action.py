"""Generate synthetic skeleton action data (see cvlib.tracking.synthetic_action).

    python scripts/make_synthetic_action.py OUT_DIR
    python scripts/make_synthetic_action.py OUT_DIR --videos 0-5,50 --pose-train-seeds 300-311 --pose-val-seeds 400-402

Writes::

    OUT/train.json  OUT/val.json  OUT/poses/*.json      labelled pose tracks (no video, no model needed)
    OUT/videos/action-000.mp4  OUT/videos/action-000/   real videos with ground truth (--videos): actions.json,
                                                        keypoints.json, gt/gt.txt
    OUT/pose/{train,val}.json  OUT/pose/images/*.png    frames to train a detector and a keypoint model for those
                                                        videos (--pose-train-seeds, --pose-val-seeds)

A seed is one source video. Use different seeds for every split and purpose, so that no model sees its evaluation
videos.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--train-seeds", default="100-123")
    ap.add_argument("--val-seeds", default="200-207")
    ap.add_argument("--videos", default="", help="seeds to write as real videos, e.g. 0-5")
    ap.add_argument("--pose-train-seeds", default="", help="seeds whose frames train a detector / keypoint model")
    ap.add_argument("--pose-val-seeds", default="")
    ap.add_argument("--every", type=int, default=5, help="take every n-th frame of those")
    args = ap.parse_args(argv)
    from cvlib.tracking.synthetic_action import SyntheticActionSequence, write_action_dataset
    from cvlib.tracking.synthetic_pose import frames_dataset, seeds

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, data in write_action_dataset(out, {"train": seeds(args.train_seeds),
                                                  "val": seeds(args.val_seeds)}).items():
        print(f"{split}: {len(data['sources'])} source videos, {len(data['segments'])} segments")
    for s in seeds(args.videos):
        print(f"video: {SyntheticActionSequence(s).write(out / 'videos')}")
    for split, text in (("train", args.pose_train_seeds), ("val", args.pose_val_seeds)):
        if text:
            (out / "pose" / "images").mkdir(parents=True, exist_ok=True)
            data = frames_dataset(out / "pose", split, [SyntheticActionSequence(s) for s in seeds(text)], args.every)
            (out / "pose" / f"{split}.json").write_text(json.dumps(data), encoding="utf-8")
            print(f"pose {split}: {len(data['images'])} frames, {len(data['annotations'])} kites")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

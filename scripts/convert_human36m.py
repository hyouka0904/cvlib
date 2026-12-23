"""Convert Human3.6M to the dataset files of the 3-D pose task.

    pip install cdflib
    python scripts/convert_human36m.py H36M_DIR OUT_DIR [--step 1]

``H36M_DIR`` holds the unpacked ``D2_Positions`` and ``D3_Positions_mono`` archives that Human3.6M gives to registered
researchers: ``S1/MyPoseFeatures/D3_Positions_mono/Directions.54138969.cdf`` and so on. Subjects 1, 5, 6, 7 and 8 become
``train.npz``, subjects 9 and 11 ``val.npz`` (the published split). ``--step 5`` keeps every fifth frame.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from cvlib.kits.pose3d import H36M, H36M_EDGES, H36M_FLIP

JOINTS = [0, 1, 2, 3, 6, 7, 8, 12, 13, 14, 15, 17, 18, 19, 25, 26, 27]  # of the 32 in the files, in the order of H36M
HEIGHT = {"54138969": 1002, "60457274": 1002}  # the other two cameras: 1000
SPLITS = {"train": (1, 5, 6, 7, 8), "val": (9, 11)}


def read_pose(path: Path, dims: int) -> np.ndarray:
    import cdflib

    v = np.asarray(cdflib.CDF(str(path)).varget("Pose"), np.float32)
    return v.reshape(-1, 32, dims)[:, JOINTS]


def convert(root: Path, subjects: tuple[int, ...], step: int) -> dict[str, np.ndarray]:
    p2, p3, sizes, action, names = [], [], [], [], []
    for s in subjects:
        for f3 in sorted((root / f"S{s}").rglob("D3_Positions_mono/*.cdf")):
            m = re.fullmatch(r"(.+?)(?: \d+)?\.(\d+)\.cdf", f3.name)
            f2 = f3.parent.parent / "D2_Positions" / f3.name
            if not m or m[1].startswith("_ALL"):
                continue
            if not f2.is_file():
                print(f"skipped {f3}: no {f2.name} in D2_Positions")
                continue
            a, b = read_pose(f2, 2)[::step], read_pose(f3, 3)[::step]
            n = min(len(a), len(b))
            if m[1] not in names:
                names.append(m[1])
            p2.append(a[:n])
            p3.append(b[:n])
            sizes.append(np.tile(np.float32([1000, HEIGHT.get(m[2], 1000)]), (n, 1)))
            action.append(np.full(n, names.index(m[1]), np.int64))
    if not p2:
        raise SystemExit(f"error: no D3_Positions_mono/*.cdf of the subjects {', '.join(f'S{s}' for s in subjects)} "
                         f"in {root}")
    return {"pose2d": np.concatenate(p2), "pose3d": np.concatenate(p3), "size": np.concatenate(sizes),
            "action": np.concatenate(action), "actions": np.asarray(names), "keypoints": np.asarray(H36M),
            "edges": np.asarray(H36M_EDGES), "flip_pairs": np.asarray(H36M_FLIP)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--step", type=int, default=1, help="keep every n-th frame")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for split, subjects in SPLITS.items():
        data = convert(args.root, subjects, max(args.step, 1))
        np.savez(args.out / f"{split}.npz", **data)
        print(f"{split}: {len(data['pose2d'])} poses, {len(data['actions'])} actions -> {args.out / f'{split}.npz'}")


if __name__ == "__main__":
    main()

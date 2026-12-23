"""Convert the two-person classes of NTU RGB+D (60 and 120) to an action snapshot for the interaction model.

    python scripts/convert_ntu_skeletons.py SKELETON_DIR OUT_DIR [--split xsub|xview]

``SKELETON_DIR`` holds the ``S001C001P001R001A050.skeleton`` files, which NTU gives to registered researchers. The
colour image positions of the 25 joints are used (what a 2-D pose model sees), not the 3-D ones. The split is the
published cross-subject or cross-view split of NTU RGB+D 60.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from cvlib.data.action import dataset_json, write_tracks

CLASSES = {50: "punching", 51: "kicking", 52: "pushing", 53: "pat on back", 54: "point finger", 55: "hugging",
           56: "giving something", 57: "touch pocket", 58: "handshaking", 59: "walking towards", 60: "walking apart"}
SUBJECTS = {1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38}  # training, cross-subject
JOINTS = ["spine base", "spine mid", "neck", "head", "left shoulder", "left elbow", "left wrist", "left hand",
          "right shoulder", "right elbow", "right wrist", "right hand", "left hip", "left knee", "left ankle",
          "left foot", "right hip", "right knee", "right ankle", "right foot", "spine shoulder", "left hand tip",
          "left thumb", "right hand tip", "right thumb"]
EDGES = [[0, 1], [1, 20], [20, 2], [2, 3], [20, 4], [4, 5], [5, 6], [6, 7], [20, 8], [8, 9], [9, 10], [10, 11], [0, 12],
         [12, 13], [13, 14], [14, 15], [0, 16], [16, 17], [17, 18], [18, 19], [7, 21], [7, 22], [11, 23], [11, 24]]
FLIP = [[4, 8], [5, 9], [6, 10], [7, 11], [12, 16], [13, 17], [14, 18], [15, 19], [21, 23], [22, 24]]


def read_skeleton(path: Path) -> tuple[dict[int, dict[str, Any]], int]:
    """``(tracks as in read_pose_series, number of frames)`` of one ``.skeleton`` file."""
    it = iter(path.read_text().split("\n"))
    n = int(next(it))
    ids: dict[str, int] = {}
    tracks: dict[int, dict[str, Any]] = {}
    for f in range(n):
        for _ in range(int(next(it))):
            body = next(it).split()[0]
            pts = []
            for _ in range(int(next(it))):
                v = next(it).split()
                x, y, state = float(v[5]), float(v[6]), int(float(v[11]))
                known = x == x and y == y  # NaN outside the image
                pts.append([x, y, {2: 0.9, 1: 0.4}.get(state, 0.0)] if known else [0, 0, 0])
            t = tracks.setdefault(ids.setdefault(body, len(ids) + 1),
                                  {k: [] for k in ("frames", "state", "box", "score", "keypoints")})
            xs, ys = [p[0] for p in pts if p[2]], [p[1] for p in pts if p[2]]
            if not xs:
                continue
            box = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
            for k, value in (("frames", f), ("state", "tracked"), ("box", box), ("score", 1.0), ("keypoints", pts)):
                t[k].append(value)
    return {i: t for i, t in tracks.items() if t["frames"]}, n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("skeletons", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--split", choices=["xsub", "xview"], default="xsub")
    args = ap.parse_args()
    parts: dict[str, tuple[list, list]] = {"train": ([], []), "val": ([], [])}
    skipped = 0
    for path in sorted(args.skeletons.glob("*.skeleton")):
        m = re.fullmatch(r"S(\d+)C(\d+)P(\d+)R(\d+)A(\d+)", path.stem)
        if m is None or int(m[5]) not in CLASSES or int(m[1]) > 17:
            continue
        tracks, n = read_skeleton(path)
        pair = sorted(tracks, key=lambda i: -len(tracks[i]["frames"]))[:2]
        if len(pair) < 2:
            skipped += 1
            continue
        train = int(m[3]) in SUBJECTS if args.split == "xsub" else int(m[2]) in (2, 3)
        sources, segments = parts["train" if train else "val"]
        rel = f"poses/{path.stem}.json"
        write_tracks(args.out / rel, {i: tracks[i] for i in pair})
        sources.append({"id": len(sources) + 1, "video": f"{path.stem}_rgb.avi", "sequence": path.stem, "job": None,
                        "node": None, "group": path.stem, "fps": 30.0, "frames": n, "step": 1, "poses": rel})
        for i in pair:
            f = tracks[i]["frames"]
            segments.append({"id": len(segments) + 1, "source": len(sources), "track_id": i, "start_frame": f[0],
                             "end_frame": f[-1], "category_id": int(m[5])})
    skeleton = {"keypoints": JOINTS, "edges": EDGES, "flip_pairs": FLIP, "name": "ntu25"}
    cats = [{"id": k, "name": v} for k, v in CLASSES.items()]
    for name, (sources, segments) in parts.items():
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"{name}.json").write_text(json.dumps(
            dataset_json(skeleton, cats, sources, segments, f"NTU RGB+D two-person classes, {args.split}")))
        print(f"{name}: {len(sources)} videos")
    print(f"left out {skipped} videos with fewer than two bodies")


if __name__ == "__main__":
    main()

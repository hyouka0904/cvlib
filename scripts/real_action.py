"""Real-footage check of skeleton action recognition: fetch the videos, queue the pose jobs, score the test videos.

    python scripts/real_action.py fetch VIDEO_DIR
    python scripts/real_action.py track VIDEO_DIR --server http://127.0.0.1:8000 -o jobs.json
    python scripts/real_action.py score --poses poses.jsonl --actions actions.jsonl --truth truth.json

The videos, their licences and the split are in benchmarks/real_action/videos.yaml; the whole procedure is in
docs/en/guides/real-action-check.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks" / "real_action" / "videos.yaml"
DETECTOR = {"recipe": "configs/recipes/yolox_s_coco.yaml", "weights": "yolox_s"}
KEYPOINTS = {"keypoint_recipe": "configs/recipes/simplepose_r18_coco.yaml", "keypoint_weights": "simplepose_r18_coco"}


def manifest() -> list[dict[str, Any]]:
    import yaml

    data = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    return [{"url": f"{data['intel']}/{v['name']}.mp4", **v} for v in data["videos"]]


def download(url: str, sha256: str, size: int | None) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{size - 1}"} if size else {})
    with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310  (fixed https URLs of the manifest)
        data = r.read(size) if size else r.read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise SystemExit(f"error: {url} has SHA-256 {got}, expected {sha256}")
    return data


def cut(src: Path, dst: Path, frames: int) -> None:
    """The first ``frames`` frames as an MP4 file: a cut-off AVI has no index, so nothing could seek in it."""
    import cv2

    cap, writer, tmp = cv2.VideoCapture(str(src)), None, dst.with_name(dst.stem + ".part.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = 0
    while n < frames:
        ok, img = cap.read()
        if not ok:
            break
        if writer is None:
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
        writer.write(img)
        n += 1
    cap.release()
    if writer is not None:
        writer.release()
    if n < frames:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"error: {src.name} gives only {n} of {frames} frames")
    tmp.replace(dst)


def fetch(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for v in manifest():
        dst = out / f"{v['name']}.mp4"
        if dst.is_file() and (v.get("frames") or hashlib.sha256(dst.read_bytes()).hexdigest() == v["sha256"]):
            print(f"have {dst.name}")
            continue
        data = download(v["url"], v["sha256"], v.get("bytes"))
        if v.get("frames"):
            raw = out / f"{v['name']}.source.avi"
            raw.write_bytes(data)
            try:
                cut(raw, dst, v["frames"])
            finally:
                raw.unlink()
        else:
            dst.write_bytes(data)
        print(f"wrote {dst.name}")


def call(base: str, path: str, body: Any = None) -> Any:
    req = urllib.request.Request(base.rstrip("/") + path, None if body is None else json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310  (the user's own server)
        return json.load(r)


def track(videos: Path, server: str, output: Path, names: list[str]) -> None:
    """One ``track-keypoints`` job per video: people only, every ``stride``-th frame (about 10 per second)."""
    jobs = json.loads(output.read_text(encoding="utf-8")) if output.is_file() else {}
    for v in manifest():
        if names and v["name"] not in names:
            continue
        path = (videos / f"{v['name']}.mp4").resolve()
        spec = call(server, "/api/pipeline/templates/track-keypoints",
                    {"video": str(path), **{k: str(ROOT / x) if k.endswith("recipe") else x
                                            for k, x in {**DETECTOR, **KEYPOINTS}.items()}})["spec"]
        spec["nodes"]["video"]["params"]["stride"] = v["stride"]
        spec["nodes"]["detector"]["params"]["classes"] = [0]  # COCO person
        res = call(server, "/api/pipeline/run", {"spec": spec, "job_name": f"pose-{v['name']}"})
        jobs[v["name"]] = res["jobs"][0]["id"]
        output.write_text(json.dumps(jobs, indent=1), encoding="utf-8")  # each time: a later failure keeps these
        print(f"job {jobs[v['name']]}: {v['name']}")


def score(args: argparse.Namespace) -> None:
    from cvlib.pipeline.action_eval import evaluate_action_runs, format_scores

    truth = json.loads(Path(args.truth).read_text(encoding="utf-8"))
    if not len(args.poses) == len(args.actions):
        raise SystemExit("error: give one --actions file per --poses file")
    report = evaluate_action_runs(list(zip(args.poses, args.actions)), truth)
    print(format_scores(report))
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=1), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fetch", help="download the videos and cut the clips")
    a.add_argument("out", type=Path)
    a = sub.add_parser("track", help="queue a track-keypoints job per video on a running server")
    a.add_argument("videos", type=Path)
    a.add_argument("--server", default="http://127.0.0.1:8000")
    a.add_argument("--only", nargs="*", default=[], help="video names (default: all)")
    a.add_argument("-o", "--output", type=Path, default=Path("jobs.json"), help="{video name: job id}")
    a = sub.add_parser("score", help="compare recognised actions with a truth file")
    a.add_argument("--poses", nargs="+", required=True, help="poses.jsonl of the pose jobs")
    a.add_argument("--actions", nargs="+", required=True, help="actions.jsonl, in the order of --poses")
    a.add_argument("--truth", required=True)
    a.add_argument("-o", "--output", help="write the report as JSON")
    args = ap.parse_args(argv)
    if args.cmd == "fetch":
        fetch(args.out)
    elif args.cmd == "track":
        track(args.videos, args.server, args.output, args.only)
    else:
        sys.path.insert(0, str(ROOT))
        score(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

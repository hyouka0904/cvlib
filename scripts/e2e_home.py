"""Prepare a small cvlib home for the browser tests (web/e2e) and serve it.

    python scripts/e2e_home.py HOME_DIR [--port 8790]

Synthetic videos, images and masks, a detector (YOLOX-tiny from its official COCO weights) and a keypoint model trained
on them in about a minute on a CPU, and a saved ``e2e-poses`` pipeline. The models see the frames of the test video:
this checks that the flows work, not how good a model is. A folder that is ready is used again; ``--no-models`` leaves
the training out. With ``--port`` the server of an app window (``cvlib app``) starts when everything is there, and ends
when a file ``stop`` appears in the folder.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "configs" / "recipes"


def prepare_data(home: Path) -> None:
    data = home / "datasets" / "synthetic_action"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic_action.py"), str(data), "--videos", "0",
                    "--train-seeds", "100-115", "--val-seeds", "200-203", "--pose-train-seeds", "0,300-303",
                    "--pose-val-seeds", "400", "--every", "4"], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic_kits.py"), str(home / "datasets"),
                    "--only", "vos"], check=True)
    (home / "data.json").write_text("{}", encoding="utf-8")


def prepare_models(home: Path) -> None:
    data = home / "datasets" / "synthetic_action"
    sets: list[str] = []
    for split in ("train", "val"):
        sets += [f"data.{split}.ann_file={(data / 'pose' / f'{split}.json').as_posix()}",
                 f"data.{split}.img_dir={(data / 'pose').as_posix()}"]
    models = {
        "det": (["yolox_tiny_pose_synthetic.yaml", "--weights", "yolox_tiny"], 3,
                ["schedule.epochs=8", "schedule.warmup_epochs=1", "schedule.no_aug_epochs=1", "augment.mosaic_prob=0",
                 "optim.lr=0.05", "train.batch=4", "train.eval_interval=8", "train.ema=false", "data.img_size=256"]),
        "kpt": (["resnet18_kpt_synthetic_smoke.yaml"], 1, ["schedule.epochs=5", "train.eval_interval=5"]),
    }
    procs = {}
    for name, ((recipe, *args), threads, extra) in models.items():
        log = (home / f"train-{name}.log").open("w", encoding="utf-8")
        procs[name] = subprocess.Popen(
            [sys.executable, "-m", "cvlib", "train", str(RECIPES / recipe), *args, "--device", "cpu", "--work-dir",
             str(home / "models" / name), "--set", *sets, *extra], stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "OMP_NUM_THREADS": str(threads)})
    failed = [n for n, p in procs.items() if p.wait()]
    if failed:
        for n in failed:
            print((home / f"train-{n}.log").read_text(encoding="utf-8")[-4000:], file=sys.stderr)
        raise SystemExit(f"training failed: {', '.join(failed)}")

    from cvlib.pipeline.templates import template

    video = data / "videos" / "action-000.mp4"
    spec = template("track-keypoints-pose", video=str(video), recipe=str(RECIPES / "yolox_tiny_pose_synthetic.yaml"),
                    weights=str(home / "models" / "det" / "best.pt"),
                    keypoint_recipe=str(RECIPES / "resnet18_kpt_synthetic_smoke.yaml"),
                    keypoint_weights=str(home / "models" / "kpt" / "best.pt"),
                    ground_truth=str(video.parent / "action-000" / "gt" / "gt.txt"))
    spec.name = "e2e-poses"
    (home / "pipelines").mkdir(exist_ok=True)
    spec.save(home / "pipelines" / "e2e-poses.yaml")
    (home / "ready.json").write_text(json.dumps({"video": str(video)}), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("home")
    ap.add_argument("--port", type=int, help="serve it on this port afterwards")
    ap.add_argument("--token", default="only-for-the-browser-tests", help="key of that server")
    ap.add_argument("--no-models", action="store_true", help="only the data: enough for all but web/e2e/flows.spec.ts")
    args = ap.parse_args(argv)
    home = Path(args.home).resolve()
    home.mkdir(parents=True, exist_ok=True)
    os.environ["CVLIB_HOME"] = str(home)
    if not (home / "ready.json").exists():
        if not (home / "data.json").exists():
            prepare_data(home)
        if not args.no_models:
            prepare_models(home)
    if args.port:
        return serve(home, args.port, args.token)
    return 0


def serve(home: Path, port: int, token: str) -> int:
    """The server of an app window with its key, and the background service that runs the jobs."""
    import signal
    import time

    from cvlib.app import hosts
    from cvlib.app.connection import Connection
    from cvlib.scheduler import service

    (home / "server_token").write_text(token, encoding="ascii")
    (home / "server_token").chmod(0o600)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    hosts.remember(hosts.LOCAL, port=port)
    conn = Connection()
    try:
        conn.open(timeout=180)
        if conn.port != port:
            raise SystemExit(f"port {port} is taken")
        print(f"the app's server answers on {conn.base}", flush=True)
        while conn.alive() and not (home / "stop").exists():  # a file, as Windows has no polite signal
            time.sleep(0.5)
        return 0 if (home / "stop").exists() else 1
    finally:
        conn.close()
        service.stop()


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import atexit
import importlib.util
import json
import os
import pickle
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pytest

# With pytest-xdist every worker is its own process: let each use one thread, or N workers times N
# threads fight over the cores (twice as slow as running serially). Jobs the tests start inherit it.
if os.environ.get("PYTEST_XDIST_WORKER"):
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_var, "1")
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(1)

# never the home of whoever runs the tests: their masks have the same item numbers as those of a test
_HOME = tempfile.mkdtemp(prefix="cvlib-tests-")
atexit.register(shutil.rmtree, _HOME, ignore_errors=True)
os.environ["CVLIB_HOME"] = _HOME

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import answers  # noqa: E402

answers.watch()
DURATIONS = Path(__file__).with_name("durations.json")


# ---------------------------------------------------------------- CI shards
# CVLIB_SHARD=i/n runs the i-th of n shards (1-based). Tests are dealt out longest first to the shard with
# the least time so far, using the times in tests/durations.json (tests not listed there count 1 s), so the
# shards take about as long. Tests that need the same slow fixture go to one shard together, so that it is made once.
# CVLIB_RECORD_DURATIONS=1 rewrites that file from a full run (setup + call).
SLOW_FIXTURES = ("kpt_trained",)


def _shard() -> tuple[int, int] | None:
    raw = os.environ.get("CVLIB_SHARD", "").strip()
    if not raw:
        return None
    i, n = (int(x) for x in raw.split("/"))
    if not 1 <= i <= n:
        raise pytest.UsageError(f"CVLIB_SHARD={raw}: expected i/n with 1 <= i <= n")
    return i, n


def pytest_collection_modifyitems(config, items):
    shard = _shard()
    if shard is None:
        return
    import json

    times = json.loads(DURATIONS.read_text(encoding="utf-8")) if DURATIONS.exists() else {}
    i, n = shard
    load = [0.0] * n
    groups: dict[str, list] = {}
    for item in items:
        slow = next((f for f in SLOW_FIXTURES if f in getattr(item, "fixturenames", ())), None)
        groups.setdefault(slow or item.nodeid, []).append(item)
    cost = {name: sum(times.get(it.nodeid, 1.0) for it in its) for name, its in groups.items()}
    kept = set()
    for name in sorted(groups, key=lambda g: (-cost[g], g)):
        k = min(range(n), key=lambda j: (load[j], j))
        load[k] += cost[name]
        if k == i - 1:
            kept |= {id(it) for it in groups[name]}
    deselected = [it for it in items if id(it) not in kept]
    items[:] = [it for it in items if id(it) in kept]  # keep collection order
    config.hook.pytest_deselected(items=deselected)


_recorded: dict[str, float] = {}


def pytest_runtest_logreport(report):
    if os.environ.get("CVLIB_RECORD_DURATIONS") and report.when in ("setup", "call"):
        _recorded[report.nodeid] = round(_recorded.get(report.nodeid, 0.0) + report.duration, 2)


def pytest_sessionfinish(session, exitstatus):
    if os.environ.get("CVLIB_RECORD_DURATIONS") and not os.environ.get("PYTEST_XDIST_WORKER") and _recorded:
        import json

        DURATIONS.write_text(json.dumps(dict(sorted(_recorded.items())), indent=0) + "\n", encoding="utf-8")


def _made_once(tmp_path_factory, name: str, make) -> Path:
    """The folder that ``make(folder)`` filled, made by one of the workers of pytest-xdist and used by all of them
    (read only: copy what a test changes). A worker that dies while making it does not hold up the others for ever."""
    if not os.environ.get("PYTEST_XDIST_WORKER"):
        out = tmp_path_factory.mktemp(name)
        make(out)
        return out
    out = tmp_path_factory.getbasetemp().parent / f"shared-{name}"
    done, failed = out.with_suffix(".done"), out.with_suffix(".failed")
    try:
        out.mkdir()
    except FileExistsError:
        end = time.monotonic() + 600
        while not done.exists():
            if failed.exists() or time.monotonic() > end:
                pytest.fail(f"another worker could not make '{name}'")
            time.sleep(0.1)
        return out
    try:
        make(out)
    except BaseException:
        failed.touch()
        raise
    done.touch()
    return out


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("synthetic")
    mod = _load_script("make_synthetic")
    mod.make_split(out, "train", 12, 128, 0)
    mod.make_split(out, "val", 4, 128, 1)
    return out


@pytest.fixture
def yolox_yaml() -> Path:
    return ROOT / "configs" / "models" / "yolox.yaml"


@pytest.fixture(scope="session")
def synthetic_cls(tmp_path_factory) -> Path:
    """Colour classification set (red / green / blue, 32 px) plus a few detection scenes."""
    out = tmp_path_factory.mktemp("synthetic_cls")
    mod = _load_script("make_synthetic_cls")
    mod.make_cls_split(out, "train", 24, 32, 0)
    mod.make_cls_split(out, "val", 9, 32, 1)
    mod.make_scene_split(out, "val", 3, 128, 3)
    return out


CLS_SMOKE = ROOT / "configs" / "recipes" / "resnet18_cls_synthetic_smoke.yaml"


def cls_sets(data: Path) -> list[str]:
    """``--set`` entries pointing the classification smoke recipe at a synthetic_cls folder (32 px)."""
    return [f"data.train.ann_file={data / 'train.json'}", f"data.train.img_dir={data}",
            f"data.val.ann_file={data / 'val.json'}", f"data.val.img_dir={data}", "data.img_size=32"]


@pytest.fixture(scope="session")
def cls_trained(synthetic_cls, tmp_path_factory):
    """A ResNet-18 classifier trained for two epochs on ``synthetic_cls``: ``(work dir, last metrics)``."""
    from cvlib.core.config import load_recipe
    from cvlib.engine.classify import ClassificationTrainer

    work = tmp_path_factory.mktemp("cls_run")
    recipe = load_recipe(CLS_SMOKE, cls_sets(synthetic_cls) + ["schedule.epochs=2", "train.batch=8",
                                                                "train.log_interval=1"])
    metrics = ClassificationTrainer(recipe, work, device="cpu").train()
    return work, metrics


SEG_SMOKE = ROOT / "configs" / "recipes" / "resnet18_seg_synthetic_smoke.yaml"


@pytest.fixture(scope="session")
def synthetic_seg(tmp_path_factory) -> Path:
    """Shapes segmentation set: non-square images, classes background / square / disc (ids 1, 2, 5),
    unlabelled strips, every 6th training mask blank."""
    out = tmp_path_factory.mktemp("synthetic_seg")
    mod = _load_script("make_synthetic_seg")
    mod.make_split(out, "train", 18, 0, blank_every=6)
    mod.make_split(out, "val", 6, 1)
    return out


def seg_sets(data: Path, size: int = 64) -> list[str]:
    """``--set`` entries pointing the segmentation smoke recipe at a synthetic_seg folder."""
    return [f"data.train.ann_file={data / 'train.json'}", f"data.val.ann_file={data / 'val.json'}",
            f"data.img_size={size}"]


@pytest.fixture(scope="session")
def seg_trained(synthetic_seg, tmp_path_factory):
    """A ResNet-18 segmenter trained for three epochs on ``synthetic_seg``: ``(work dir, last metrics)``."""
    from cvlib.core.config import load_recipe
    from cvlib.engine.segment import SegmentationTrainer

    work = tmp_path_factory.mktemp("seg_run")
    recipe = load_recipe(SEG_SMOKE, seg_sets(synthetic_seg) + ["schedule.epochs=3", "train.batch=6",
                                                                "train.log_interval=1"])
    metrics = SegmentationTrainer(recipe, work, device="cpu").train()
    return work, metrics


KPT_SMOKE = ROOT / "configs" / "recipes" / "resnet18_kpt_synthetic_smoke.yaml"


@pytest.fixture(scope="session")
def synthetic_kpt(tmp_path_factory) -> Path:
    """Kite keypoint set (skeleton kite5): non-square images with 1-3 instances, occluded (v=1) and unlabelled
    (v=0) points, kites over the image border."""
    def make(out: Path) -> None:
        mod = _load_script("make_synthetic_kpt")
        (out / "images").mkdir()
        for split, n, seed in (("train", 60, 0), ("val", 12, 1)):
            data = mod.make_split(out, split, n, seed, 0.3, 0.1)
            (out / f"{split}.json").write_text(json.dumps(data), encoding="utf-8")

    return _made_once(tmp_path_factory, "synthetic_kpt", make)


def kpt_sets(data: Path) -> list[str]:
    """``--set`` entries pointing the keypoint smoke recipe at a synthetic_kpt folder."""
    return [f"data.train.ann_file={data / 'train.json'}", f"data.val.ann_file={data / 'val.json'}"]


@pytest.fixture(scope="session")
def kpt_trained(synthetic_kpt, tmp_path_factory):
    """A ResNet-18 keypoint model trained for eight epochs on ``synthetic_kpt``: ``(work dir, last metrics)``."""
    from cvlib.core.config import load_recipe
    from cvlib.engine.keypoint import KeypointTrainer

    def make(out: Path) -> None:
        recipe = load_recipe(KPT_SMOKE, kpt_sets(synthetic_kpt) + ["schedule.epochs=8", "train.log_interval=1"])
        (out / "metrics.pickle").write_bytes(pickle.dumps(KeypointTrainer(recipe, out / "run", device="cpu").train()))

    made = _made_once(tmp_path_factory, "kpt_trained", make)
    work = tmp_path_factory.mktemp("kpt_run") / "run"  # a copy: tests write into it
    shutil.copytree(made / "run", work)
    return work, pickle.loads((made / "metrics.pickle").read_bytes())


ACTION_SMOKE = ROOT / "configs" / "recipes" / "pose_tcn_action_synthetic_smoke.yaml"


def action_sets(data: Path) -> list[str]:
    return [f"data.train.ann_file={(data / 'train.json').as_posix()}",
            f"data.val.ann_file={(data / 'val.json').as_posix()}"]


@pytest.fixture(scope="session")
def action_data(tmp_path_factory) -> Path:
    """Synthetic action windows: 12 training and 6 validation source videos (no video files)."""
    from cvlib.tracking.synthetic_action import write_action_dataset

    out = tmp_path_factory.mktemp("action")
    write_action_dataset(out, {"train": list(range(100, 112)), "val": list(range(200, 206))})
    return out


@pytest.fixture(scope="session")
def action_trained(action_data, tmp_path_factory):
    """The temporal CNN trained with the smoke recipe on ``action_data``: ``(work dir, last metrics)``."""
    from cvlib.core.config import load_recipe
    from cvlib.engine.action import ActionTrainer

    work = tmp_path_factory.mktemp("action_run")
    return work, ActionTrainer(load_recipe(ACTION_SMOKE, action_sets(action_data)), work, device="cpu").train()


def write_pose_run(work: Path, seqs: list, videos: Path) -> Path:
    """The files a finished ``track-keypoints`` run leaves (result.json, poses.jsonl and its meta file), made from
    the noisy ground truth of synthetic action sequences. Returns the pose file."""
    from cvlib.data.keypoints import Skeleton
    from cvlib.data.synthetic_kpt import KEYPOINTS, category
    from cvlib.pipeline.pose import POSE_FORMAT

    out = work / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    skeleton = Skeleton.from_category(category()).to_dict()
    lines, records = [], []
    for q in seqs:
        tracks = q.series()
        video = videos / f"{q.name}.mp4"
        records.append({"name": q.name, "path": str(video), "frames": q.n, "fps": q.fps, "width": q.w, "height": q.h,
                        "is_video": True, "start": 0, "stride": 1, "seconds": 1.0, "end": q.n})
        for f in range(q.n):
            rows = []
            for t, s in tracks.items():
                if f not in s["frames"]:
                    continue
                n = s["frames"].index(f)
                kps = s["keypoints"][n]
                rows.append({"track_id": t, "state": s["state"][n], "track_box": s["track_box"][n], "box": s["box"][n],
                             "class": 0, "name": "kite", "score": s["score"][n], "skip_reason": s["skip_reason"][n],
                             "keypoints": kps and [{"name": k, "x": x, "y": y, "score": c}
                                                   for k, (x, y, c) in zip(KEYPOINTS, kps)]})
            lines.append(json.dumps({"sequence": q.name, "source": str(video), "frame": f,
                                     "time": round(f / q.fps, 4), "keypoints": rows}))
    (out / "poses.jsonl").write_text("\n".join(lines) + "\n")
    nodes = {"video": {"type": "video_input", "params": {"path": str(videos)}},
             "tracker": {"type": "bytetrack", "inputs": {}}, "keypoints": {"type": "keypoint_model", "params": {}},
             "json": {"type": "json_output", "params": {"filename": "poses.jsonl"},
                      "inputs": {"tracks": "tracker.tracks", "keypoints": "keypoints.keypoints"}}}
    (out / "poses.meta.json").write_text(json.dumps(
        {"format": POSE_FORMAT, "by_track": True, "skeleton": skeleton, "file": "poses.jsonl", "sequences": records,
         "nodes": {}}))
    (work / "result.json").write_text(json.dumps(
        {"pipeline": {"name": "poses", "nodes": nodes}, "sequences": records, "frames": sum(q.n for q in seqs),
         "nodes": {"json": {"file": "poses.jsonl", "keypoints": "tracks", "meta": "poses.meta.json"}},
         "provenance": {"nodes": {}}}))
    return out / "poses.jsonl"


# An experiment with pictures; one of its validation set is in its training set too.
NOISE = '''
import torch
from torch import nn
from cvlib.experiment import Experiment


class Noise(Experiment):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(1, 1)

    def dataset(self, split, data):
        x = torch.rand(12, 3, 16, 16, generator=torch.Generator().manual_seed(0 if split == "train" else 1))
        if split == "val":
            x[4] = torch.rand(12, 3, 16, 16, generator=torch.Generator().manual_seed(0))[7]
        return torch.utils.data.TensorDataset(x, torch.arange(12) % 3)

    def training_step(self, batch):
        return self.net(batch[0].mean((1, 2, 3))[:, None]).mean()
'''

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

# With pytest-xdist every worker is its own process: let each use one thread, or N workers times N
# threads fight over the cores (twice as slow as running serially). Jobs the tests start inherit it.
if os.environ.get("PYTEST_XDIST_WORKER"):
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_var, "1")
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
DURATIONS = Path(__file__).with_name("durations.json")


# ---------------------------------------------------------------- CI shards
# CVLIB_SHARD=i/n runs the i-th of n shards (1-based). Tests are dealt out longest first to the shard with
# the least time so far, using the times in tests/durations.json (tests not listed there count 1 s), so the
# shards take about as long. CVLIB_RECORD_DURATIONS=1 rewrites that file from a full run (setup + call).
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
    keep = []
    for item in sorted(items, key=lambda it: (-times.get(it.nodeid, 1.0), it.nodeid)):
        k = min(range(n), key=lambda j: (load[j], j))
        load[k] += times.get(item.nodeid, 1.0)
        if k == i - 1:
            keep.append(item)
    kept = {id(it) for it in keep}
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
    out = tmp_path_factory.mktemp("synthetic_kpt")
    mod = _load_script("make_synthetic_kpt")
    (out / "images").mkdir()
    for split, n, seed in (("train", 60, 0), ("val", 12, 1)):
        data = mod.make_split(out, split, n, seed, 0.3, 0.1)
        (out / f"{split}.json").write_text(json.dumps(data), encoding="utf-8")
    return out


def kpt_sets(data: Path) -> list[str]:
    """``--set`` entries pointing the keypoint smoke recipe at a synthetic_kpt folder."""
    return [f"data.train.ann_file={data / 'train.json'}", f"data.val.ann_file={data / 'val.json'}"]


@pytest.fixture(scope="session")
def kpt_trained(synthetic_kpt, tmp_path_factory):
    """A ResNet-18 keypoint model trained for eight epochs on ``synthetic_kpt``: ``(work dir, last metrics)``."""
    from cvlib.core.config import load_recipe
    from cvlib.engine.keypoint import KeypointTrainer

    work = tmp_path_factory.mktemp("kpt_run")
    recipe = load_recipe(KPT_SMOKE, kpt_sets(synthetic_kpt) + ["schedule.epochs=8", "train.log_interval=1"])
    metrics = KeypointTrainer(recipe, work, device="cpu").train()
    return work, metrics

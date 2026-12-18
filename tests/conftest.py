from __future__ import annotations

import importlib.util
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

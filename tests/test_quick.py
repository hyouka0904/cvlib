"""What makes the interfaces quick: commands that load no PyTorch, small answers, files a browser keeps."""

import gzip
import importlib.util
import json
import subprocess
import sys

import pytest

import cvlib.scheduler.gpu as gpu
from cvlib.scheduler.scheduler import detect_gpus

web = pytest.mark.skipif(importlib.util.find_spec("fastapi") is None, reason="needs the 'server' extra")


def loaded_by(code: str, home) -> set[str]:
    """Which of the large libraries ``code`` loads."""
    end = "\nimport sys\nprint('|' + ' '.join(m for m in ('torch', 'torchvision', 'onnx') if m in sys.modules))"
    env = {**__import__("os").environ, "CVLIB_HOME": str(home)}
    env.pop("CVLIB_GPUS", None)
    r = subprocess.run([sys.executable, "-c", code + end], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    return set(r.stdout.rpartition("|")[2].split())


def test_commands_that_only_look_load_no_torch(tmp_path):
    if gpu.query_gpus() == [] and gpu.may_have_gpu():
        pytest.skip("only PyTorch can tell of this machine's GPU")
    commands = [["queue", "ls"], ["annotate", "ls"], ["weights", "list"], ["study", "ls"], ["daemon", "status"]]
    code = f"from cvlib.cli.main import main\nfor c in {commands!r}:\n    main(c)"
    assert loaded_by(code, tmp_path) == set()


@web
def test_the_server_answers_its_first_page_without_torch(tmp_path):
    if gpu.query_gpus() == [] and gpu.may_have_gpu():
        pytest.skip("only PyTorch can tell of this machine's GPU")
    code = ("from fastapi.testclient import TestClient\nfrom cvlib.server import ServerConfig, create_app\n"
            "with TestClient(create_app(ServerConfig(run_scheduler=False))) as c:\n"
            "    for p in ('/', '/api/health', '/api/system', '/api/jobs'):\n"
            "        assert c.get(p).status_code == 200, p")
    assert loaded_by(code, tmp_path) == set()


@web
def test_system_info_reads_the_version_of_torch(tmp_path):
    import torch

    from cvlib.server.system import system_info

    info = system_info(str(tmp_path))
    assert info["torch"] == str(torch.__version__) and (info["cuda"] is None or info["gpus"])


def test_names_of_a_package():
    import cvlib.data
    from cvlib.data import COCODetection
    from cvlib.data.coco import COCODetection as Same

    assert COCODetection is Same and {"build_loader", "collate"} <= set(dir(cvlib.data))
    for package in ("annotate", "assist", "data", "engine", "graph", "weights"):
        p = importlib.import_module(f"cvlib.{package}")
        assert all(getattr(p, n) is not None for n in p.__all__)
        with pytest.raises(AttributeError, match="no attribute 'nothing'"):
            p.nothing  # noqa: B018


def test_torch_is_asked_for_gpus_only_if_there_may_be_one(monkeypatch):
    import torch

    for name in ("CVLIB_GPUS", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("cvlib.scheduler.scheduler.query_gpus", lambda: [])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    for may, found in ((True, [0, 1]), (False, [])):
        monkeypatch.setattr("cvlib.scheduler.scheduler.may_have_gpu", lambda may=may: may)
        assert detect_gpus() == found


@web
def test_text_is_compressed_and_pictures_are_not():
    from fastapi import FastAPI, Response
    from fastapi.testclient import TestClient
    from starlette.responses import StreamingResponse

    from cvlib.server.compress import Compress

    app, rows = FastAPI(), [{"id": i, "name": f"image {i}"} for i in range(30_000)]
    app.add_middleware(Compress)
    long = json.dumps(rows).encode()
    app.get("/long")(lambda: Response(long, media_type="application/json"))
    app.get("/short")(lambda: {"a": 1})
    app.get("/picture")(lambda: Response(b"\xff" * 5000, media_type="image/jpeg"))
    app.get("/zipped")(lambda: Response(gzip.compress(long), media_type="application/json",
                                        headers={"Content-Encoding": "gzip"}))
    app.get("/stream")(lambda: StreamingResponse(iter([b"x" * 3000, b"y" * 3000]), media_type="text/plain"))
    app.get("/error")(lambda: Response(b"e" * 5000, 422, media_type="text/plain"))
    c = TestClient(app)
    r = c.get("/long")
    assert r.json() == rows and r.headers["content-encoding"] == "gzip" and r.headers["vary"] == "Accept-Encoding"
    assert int(r.headers["content-length"]) < len(long) / 4
    assert c.get("/zipped").json() == rows
    for path in ("/short", "/picture", "/stream", "/error"):
        assert "content-encoding" not in c.get(path).headers, path
    assert c.get("/stream").content == b"x" * 3000 + b"y" * 3000
    plain = c.get("/long", headers={"Accept-Encoding": "identity"})
    assert plain.content == long and "content-encoding" not in plain.headers


@web
def test_a_browser_keeps_the_scripts_but_asks_for_the_page(tmp_path):
    from fastapi.testclient import TestClient

    from cvlib.server import ServerConfig, create_app

    gui = tmp_path / "gui"
    (gui / "assets").mkdir(parents=True)
    (gui / "index.html").write_text("the page")
    (gui / "assets" / "index-abc.js").write_text("let a = 1;" * 500)
    c = TestClient(create_app(ServerConfig(db=str(tmp_path / "x.db"), run_scheduler=False, static_dir=gui,
                                           annotate_dir=tmp_path / "a")))
    r = c.get("/assets/index-abc.js")
    assert r.text == "let a = 1;" * 500 and "immutable" in r.headers["cache-control"]
    assert r.headers["content-encoding"] == "gzip"
    for page in ("/", "/data/3"):
        assert c.get(page).text == "the page" and c.get(page).headers["cache-control"] == "no-cache"
    assert c.get("/assets/index-old.js").status_code == 404  # a script of the version before, not the page


def test_colour_jitter_and_mixup_are_the_plain_formulas():
    import cv2
    import numpy as np

    from cvlib.data.transforms import AugmentConfig, MosaicDataset, augment_hsv

    rng = np.random.default_rng(0)
    a, b = (rng.integers(0, 256, (64, 64, 3), np.uint8) for _ in range(2))
    for seed in range(20):
        np.random.seed(seed)
        g = (np.random.uniform(-1, 1, 3) * [90, 200, 200] * np.random.randint(0, 2, 3)).astype(np.int16)
        hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV).astype(np.int16) + g
        hsv = np.stack([hsv[..., 0] % 180, hsv[..., 1].clip(0, 255), hsv[..., 2].clip(0, 255)], -1).astype(np.uint8)
        out = a.copy()
        np.random.seed(seed)
        augment_hsv(out, 90, 200, 200)
        assert np.array_equal(out, cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))

    class One:
        def __len__(self):
            return 1

        def load(self, i):
            return b, np.zeros((0, 4), np.float32), np.zeros(0, np.int64), {}

    data = MosaicDataset(One(), 64, AugmentConfig(mixup_scale=(1.0, 1.0)), None)
    out = data._mixup(a, np.zeros((0, 4), np.float32), np.zeros(0, np.int64))[0]
    halves = [(a.astype(int) + x) // 2 for x in (b, b[:, ::-1])]
    assert any(np.array_equal(out, h) for h in halves)

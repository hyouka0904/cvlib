"""Component editor API: save an edited graph, derive a recipe for it and train it (P5 acceptance)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
import yaml

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from cvlib.core.config import load_recipe  # noqa: E402
from cvlib.graph import load_graph_spec  # noqa: E402
from cvlib.scheduler.scheduler import SchedulerConfig  # noqa: E402
from cvlib.server import ServerConfig, create_app  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    cfg = ServerConfig(db=str(tmp_path / "s.db"), scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"),
                       run_scheduler=False, static_dir=tmp_path / "no-gui")
    with TestClient(create_app(cfg)) as c:
        yield c


def edited_yolox() -> str:
    """YOLOX with a slimmer neck: fewer CSP repeats, an extra 1x1 conv before the P3 output, and positions."""
    g = yaml.safe_load((ROOT / "configs/models/yolox.yaml").read_text())
    g["name"] = "yolox-slim-neck"
    nodes = g["nodes"]
    for n in nodes:
        if n["group"] == "neck" and n["type"] == "CSPLayer":
            n["args"]["n"] = 1
    i = next(k for k, n in enumerate(nodes) if n["id"] == "C3_p3")
    p3_mix = {"id": "p3_mix", "type": "Conv", "in": ["C3_p3"], "args": {"out_ch": 256, "k": 1}, "group": "neck"}
    nodes.insert(i + 1, p3_mix)
    for n in nodes:
        if n["id"] in ("bu_conv2", "head"):
            n["in"] = ["p3_mix" if x == "C3_p3" else x for x in n["in"]]
    g["layout"] = {n["id"]: [float(k * 10), 0.0] for k, n in enumerate(nodes)}
    return yaml.safe_dump(g, sort_keys=False)


def test_layout_is_part_of_the_spec():
    spec = load_graph_spec(yaml.safe_load(edited_yolox()))
    assert spec.layout["p3_mix"] == [180.0, 0.0]
    assert "layout" in spec.to_yaml()


def test_edit_save_derive_and_train(client):
    text = edited_yolox()
    check = client.post("/api/graph/validate", json={"yaml": text, "scale": "tiny", "params": True}).json()
    assert check["valid"], check["issues"]
    assert check["layout"]["p3_mix"] == [180.0, 0.0]
    base = client.get("/api/graphs/builtin/models/yolox.yaml", params={"scale": "tiny", "params": True}).json()
    # at the tiny scale the neck already has one repeat, so only the new conv adds parameters
    mix = next(n for n in check["nodes"] if n["id"] == "p3_mix")
    assert mix["out_shapes"][0]["stride"] == 8 and mix["params"] > 0
    assert check["total_params"] - base["total_params"] == mix["params"]

    saved = client.post("/api/graphs", json={"name": "yolox_slim", "yaml": text}).json()
    assert saved["id"] == "user/models/yolox_slim.yaml" and saved["valid"]
    assert client.post("/api/graphs", json={"name": "yolox_slim", "yaml": text}).status_code == 409
    assert client.post("/api/graphs", json={"name": "yolox_slim", "yaml": text, "overwrite": True}).status_code == 201
    assert client.post("/api/graphs", json={"name": "../evil", "yaml": text}).status_code == 422
    assert client.post("/api/graphs", json={"name": "bad", "yaml": "name: x\nnodes: 3"}).status_code == 422
    assert any(g["id"] == saved["id"] for g in client.get("/api/graphs").json())
    # a draft with a broken connection can be saved; the issue is reported
    g = yaml.safe_load(text)
    next(n for n in g["nodes"] if n["id"] == "p3_mix")["in"] = ["nowhere"]
    broken = yaml.safe_dump(g, sort_keys=False)
    draft = client.post("/api/graphs", json={"name": "draft", "yaml": broken}).json()
    assert not draft["valid"] and draft["issues"][0]["node"] == "p3_mix"

    rec = client.post("/api/recipes", json={"base": "builtin/recipes/yolox_synthetic_smoke.yaml",
                                            "graph": saved["id"], "name": "yolox_slim_smoke"}).json()
    assert rec["id"] == "user/recipes/yolox_slim_smoke.yaml" and rec["model"] == "user/models/yolox_slim.yaml"
    recipe = load_recipe(rec_path(client, rec["id"]))
    assert load_graph_spec(recipe["model"]).name == "yolox-slim-neck"
    assert client.post("/api/recipes", json={"base": "builtin/recipes/nope.yaml", "graph": saved["id"],
                                             "name": "x"}).status_code == 404

    # train the edited model straight from the queue
    synthetic = Path(recipe["data"]["train"]["ann_file"]).parent
    if not (synthetic / "train.json").exists():
        import importlib.util

        spec = importlib.util.spec_from_file_location("make_synthetic", ROOT / "scripts/make_synthetic.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.make_split(synthetic, "train", 8, 128, 0)
        mod.make_split(synthetic, "val", 4, 128, 1)
    job = client.post("/api/jobs", json={"recipe": rec["id"], "kind": "train", "overrides": [
        "schedule.epochs=1", "schedule.warmup_epochs=0", "schedule.no_aug_epochs=0", "data.img_size=128",
        "train.batch=4", "train.eval_interval=1"]}).json()
    sch = client.app.state.scheduler
    end = time.time() + 240
    while time.time() < end and sch.get(job["id"]).status not in ("done", "failed"):
        sch.tick()
        time.sleep(0.2)
    assert sch.get(job["id"]).status == "done", client.get(f"/api/jobs/{job['id']}/log").json()["text"][-2000:]


def rec_path(client, rid: str) -> str:
    from cvlib.server import catalog

    return str(catalog.resolve_config(rid))

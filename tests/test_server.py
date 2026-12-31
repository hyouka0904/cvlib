"""Web server API: catalog, graph validation, jobs, metrics, logs, inference and the WebSocket feed."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from cvlib.scheduler.scheduler import SchedulerConfig  # noqa: E402
from cvlib.server import ServerConfig, create_app  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

ROOT = Path(__file__).resolve().parents[1]
SMOKE = "builtin/recipes/yolox_synthetic_smoke.yaml"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    cfg = ServerConfig(db=str(tmp_path / "s.db"), scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"),
                       run_scheduler=False, ws_interval=0.05, results_dir=ROOT / "benchmarks" / "results",
                       static_dir=tmp_path / "no-gui")
    with TestClient(create_app(cfg)) as c:
        yield c


def test_catalog(client):
    assert client.get("/api/health").json()["ok"]
    recipes = {r["id"]: r for r in client.get("/api/recipes").json()}
    # a published model brings its weights, a recipe that only starts from a backbone does not
    weights = {k.split("/")[-1][:-5]: r["weights"] for k, r in recipes.items()}
    assert weights["yolox_s_coco"] == "yolox_s" and weights["raft_things"] == "raft_things"
    assert weights["rotated_fcos_r50_dota"] is None
    r = recipes["builtin/recipes/yolox_s_coco.yaml"]
    assert r["model"] == "builtin/models/yolox.yaml" and r["scale"] == "s" and r["num_classes"] == 80
    assert "model:" in client.get(f"/api/recipes/{SMOKE}").text
    assert client.get("/api/recipes/builtin/..%2F..%2Fpyproject.toml").status_code == 404
    assert client.get("/api/recipes/builtin/recipes/nope.yaml").status_code == 404
    graphs = {g["id"]: g for g in client.get("/api/graphs").json()}
    assert {"s", "tiny", "x"} <= set(graphs["builtin/models/yolox.yaml"]["scales"])
    comps = {c["name"]: c for c in client.get("/api/components").json()}
    assert comps["Focus"]["category"] == "backbone" and "out_ch" in comps["Focus"]["args_schema"]["properties"]
    assert comps["Focus"]["scaled"] == {"out_ch": "width"}
    bench = client.get("/api/benchmarks").json()
    assert any(b["name"].startswith("yolox") for b in bench) and not Path(bench[0]["_file"]).is_absolute()
    assert any(w["name"] == "yolox_s" for w in client.get("/api/weights").json())
    board = client.get("/api/leaderboard").json()
    top = {b["name"]: b for b in board}
    assert {b["task"] for b in board} >= {"detect", "classify"} and board[0]["published"] >= board[1]["published"]
    assert top["YOLOX-S"]["metric_label"] == "box AP" and top["YOLOX-S"]["params"] == 8968255
    assert top["YOLOX-S"]["measured"] is None and not top["YOLOX-S"]["verified"]
    sysinfo = client.get("/api/system").json()
    assert sysinfo["scheduler"]["gpus"] == [] and sysinfo["cpu_count"] > 0
    assert "web GUI is not built" in client.get("/").text


def test_graph_info_and_validation(client):
    g = client.get("/api/graphs/builtin/models/yolox.yaml", params={"scale": "s", "params": True}).json()
    assert g["valid"] and g["total_params"] == 8968255
    stem = g["nodes"][0]
    assert stem["args"]["out_ch"] == 64 and stem["resolved_args"]["out_ch"] == 32  # width 0.5 applied
    assert stem["out_shapes"] == [{"channels": 32, "stride": 2, "kind": "feature"}]
    raw = client.get("/api/graphs/builtin/models/yolox.yaml", params={"raw": True}).text
    ok = client.post("/api/graph/validate", json={"yaml": raw, "scale": "s"}).json()
    assert ok["valid"] and "params" not in ok["nodes"][0]

    bad = raw.replace("type: Focus", "type: NoSuchThing", 1)
    res = client.post("/api/graph/validate", json={"yaml": bad}).json()
    assert not res["valid"] and res["issues"][0]["node"] == "stem"
    assert "unknown component" in res["issues"][0]["message"]
    assert res["nodes"]  # the editor still gets the nodes
    res = client.post("/api/graph/validate", json={"yaml": "a: [1"}).json()
    assert not res["valid"] and res["issues"][0]["message"].startswith("YAML")
    res = client.post("/api/graph/validate", json={"yaml": raw, "scale": "huge"}).json()
    assert not res["valid"]


def test_jobs_api(client):
    app_sch = client.app.state.scheduler
    r = client.post("/api/jobs", json={"recipe": SMOKE, "kind": "bench", "name": "b", "extra_args": ["--iters", "0"],
                                       "overrides": ["train.batch=2"]})
    assert r.status_code == 201
    job = r.json()
    assert job["recipe_id"] == SMOKE and job["status"] == "queued" and job["gpus"] == 0
    assert client.post("/api/jobs", json={"recipe": SMOKE, "kind": "dance"}).status_code == 422
    assert client.post("/api/jobs", json={"recipe": "builtin/nope.yaml"}).status_code == 404
    assert client.post("/api/jobs", json={"recipe": SMOKE, "bogus": 1}).status_code == 422
    sw = client.post("/api/sweeps", json={"recipe": SMOKE, "grid": {"optim.lr": [0.1, 0.2]}}).json()
    assert len(sw["jobs"]) == 2 and sw["sweep"]["grid"] == {"optim.lr": [0.1, 0.2]}
    assert client.post("/api/sweeps", json={"recipe": SMOKE, "grid": {}}).status_code == 422

    page = client.get("/api/jobs", params={"limit": 2}).json()
    assert [j["id"] for j in page["jobs"]] == [3, 2] and page["next"] == 2
    page = client.get("/api/jobs", params={"limit": 2, "before": page["next"]}).json()
    assert [j["id"] for j in page["jobs"]] == [1] and page["next"] is None
    assert len(client.get("/api/jobs", params={"sweep": sw["sweep"]["id"]}).json()["jobs"]) == 2

    detail = client.get(f"/api/jobs/{job['id']}").json()
    assert detail["command"][-4:] == ["--iters", "0", "--set", "train.batch=2"]
    assert detail["task"] == "detect"  # the experiment page asks only for the reports a detector writes
    assert client.get("/api/jobs/99").status_code == 404
    assert client.post("/api/jobs/3/pause").json()["status"] == "paused"
    assert client.post("/api/jobs/3/resume").json()["status"] == "queued"
    assert client.post("/api/jobs/3/cancel").json()["status"] == "cancelled"
    assert client.post("/api/jobs/3/pause").status_code == 409
    assert client.post("/api/jobs/3/explode").status_code == 404

    # run job 1 for real through the scheduler (sweep job 2 is cancelled first)
    client.post("/api/jobs/2/cancel")
    end = time.time() + 180
    while time.time() < end and app_sch.get(1).status not in ("done", "failed"):
        app_sch.tick()
        time.sleep(0.2)
    log = client.get("/api/jobs/1/log").json()
    assert app_sch.get(1).status == "done", log["text"]
    assert log["offset"] > 0 and client.get("/api/jobs/1/log", params={"offset": log["offset"]}).json()["text"] == ""
    assert client.get("/api/jobs/1/result").json()["size"]["params"] > 0
    assert client.get("/api/jobs/1/files/job.json").json()["id"] == 1
    assert client.get("/api/jobs/1/files/..%2F..%2Fs.db").status_code == 404
    assert client.get("/api/jobs/1/play/..%2F..%2Fs.db").status_code == 404
    assert client.get("/api/jobs/1/play/job.json").status_code == 422
    assert client.get("/api/jobs/2/result").status_code == 404


def test_metrics_and_websocket(client):
    sch = client.app.state.scheduler
    job = client.post("/api/jobs", json={"recipe": SMOKE}).json()
    wd = Path(job["work_dir"])
    wd.mkdir(parents=True)
    with (wd / "metrics.jsonl").open("w") as f:
        for s in range(3):
            f.write(json.dumps({"step": s, "phase": "train", "time": 0.0, "loss": 3.0 - s}) + "\n")
    sch.ingest_all()
    m = client.get(f"/api/jobs/{job['id']}/metrics").json()
    assert m["names"] == ["loss"] and [p["value"] for p in m["points"]] == [3.0, 2.0, 1.0]
    assert client.get(f"/api/jobs/{job['id']}/metrics", params={"after": m["last"]}).json()["points"] == []

    with client.websocket_connect("/api/ws") as ws:
        msgs = [ws.receive_json() for _ in range(2)]
        jobs_msg = next(x for x in msgs if x["type"] == "jobs")
        assert jobs_msg["jobs"][0]["id"] == job["id"]
        assert any(x["type"] == "gpus" for x in msgs)
        ws.send_json({"watch": {"not a number": 0}})  # ignored; the connection keeps going
        ws.send_text("not json")
        ws.send_bytes(b"\x00")
        ws.send_json({"watch": {str(job["id"]): 0}})
        msg = ws.receive_json()
        while msg["type"] != "metrics":
            msg = ws.receive_json()
        assert msg["job_id"] == job["id"] and len(msg["points"]) == 3
        client.post(f"/api/jobs/{job['id']}/cancel")
        msg = ws.receive_json()
        while msg["type"] != "jobs":
            msg = ws.receive_json()
        assert msg["jobs"][0]["status"] == "cancelled"
        with (wd / "metrics.jsonl").open("a") as f:
            f.write(json.dumps({"step": 3, "phase": "train", "time": 0.0, "loss": 0.5}) + "\n")
        sch.ingest_all()
        msg = ws.receive_json()
        while msg["type"] != "metrics":
            msg = ws.receive_json()
        assert [p["value"] for p in msg["points"]] == [0.5]  # only the new point


def test_predict(client, synthetic_dataset, tmp_path):
    image = cv2.imread(str(next((synthetic_dataset / "val").glob("*.jpg"))))
    ok, buf = cv2.imencode(".jpg", image)
    assert ok
    r = client.post("/api/predict", data={"recipe": SMOKE, "conf": "0.0"},
                    files={"file": ("x.jpg", buf.tobytes(), "image/jpeg")})
    assert r.status_code == 200, r.text
    out = r.json()
    assert (out["width"], out["height"]) == (image.shape[1], image.shape[0])
    assert out["weights"] == "random initialisation" and out["device"] == "cpu"
    for d in out["detections"]:
        assert len(d["box"]) == 4 and d["name"]
    bad = client.post("/api/predict", data={"recipe": SMOKE}, files={"file": ("x.jpg", b"nope", "image/jpeg")})
    assert bad.status_code == 422
    noise = np.zeros((8, 8, 3), np.uint8)
    r = client.post("/api/predict", data={"recipe": SMOKE, "weights": str(tmp_path / "missing.pt")},
                    files={"file": ("x.png", cv2.imencode(".png", noise)[1].tobytes(), "image/png")})
    assert r.status_code == 422


def test_spa_static(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<html>cvlib</html>")
    (static / "assets" / "app.js").write_text("console.log(1)")
    cfg = ServerConfig(db=str(tmp_path / "s.db"), scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"),
                       run_scheduler=False, static_dir=static)
    with TestClient(create_app(cfg)) as c:
        assert c.get("/").text == "<html>cvlib</html>"
        assert c.get("/experiments/3").text == "<html>cvlib</html>"  # client-side route
        assert c.get("/assets/app.js").text == "console.log(1)"
        assert c.get("/api/health").json()["ok"]
        assert c.get("/api/no-such-thing").status_code == 404  # not the GUI page


def test_upload_and_video_predict_job(client, synthetic_dataset, tmp_path):
    """Upload a short video, queue a predict job on it and get an annotated video and detections back."""
    frames = sorted((synthetic_dataset / "val").glob("*.jpg"))
    first = cv2.imread(str(frames[0]))
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (first.shape[1], first.shape[0]))
    for f in frames:
        writer.write(cv2.resize(cv2.imread(str(f)), (first.shape[1], first.shape[0])))
    writer.release()
    up = client.post("/api/uploads", files={"file": ("my clip.avi", path.read_bytes(), "video/x-msvideo")})
    assert up.status_code == 201
    stored = Path(up.json()["path"])
    assert stored.exists() and stored.name.endswith("my_clip.avi") and up.json()["size"] == path.stat().st_size

    body = {"recipe": SMOKE, "kind": "predict", "extra_args": [str(stored), "--conf", "0.0"]}
    job = client.post("/api/jobs", json=body)
    assert job.status_code == 201, job.text
    j = job.json()
    detail = client.get(f"/api/jobs/{j['id']}").json()
    cmd = detail["command"]
    assert cmd[cmd.index("--output") + 1] == str(Path(j["work_dir"]) / "output.mp4")
    assert cmd[cmd.index("--save") + 1] == str(Path(j["work_dir"]) / "detections.json")
    sch = client.app.state.scheduler
    end = time.time() + 180
    while time.time() < end and sch.get(j["id"]).status not in ("done", "failed"):
        sch.tick()
        time.sleep(0.2)
    assert sch.get(j["id"]).status == "done", client.get(f"/api/jobs/{j['id']}/log").json()["text"]
    dets = client.get(f"/api/jobs/{j['id']}/files/detections.json").json()
    assert len(dets["results"]) == len(frames) and dets["results"][1]["frame"] == 1
    video = client.get(f"/api/jobs/{j['id']}/files/output.mp4")
    assert video.status_code == 200 and len(video.content) > 1000


def test_a_predict_job_lists_the_pictures_it_wrote(client, tmp_path):
    """One picture, a folder of them, or the folder of a segmenter, whose masks are no pictures to look at."""
    body = {"recipe": SMOKE, "kind": "predict", "extra_args": [str(tmp_path)]}
    j = client.post("/api/jobs", json=body).json()
    wd = Path(j["work_dir"])
    for name in ("one.png", "output/b.png", "output/sub/a #1.jpg", "output/notes.txt",
                 "seg.jpg/classes.json", "seg.jpg/masks/a.png", "seg.jpg/overlay/a.jpg"):
        (wd / name).parent.mkdir(parents=True, exist_ok=True)
        (wd / name).write_bytes(b"x")

    def pictures(name):
        return client.get(f"/api/jobs/{j['id']}/pictures/{name}")

    assert pictures("one.png").json() == {"pictures": ["one.png"]}
    assert pictures("output").json() == {"pictures": ["output/b.png", "output/sub/a #1.jpg"]}
    assert pictures("seg.jpg").json() == {"pictures": ["seg.jpg/overlay/a.jpg"]}
    assert client.get(f"/api/jobs/{j['id']}/files/output/sub/a%20%231.jpg").status_code == 200
    assert pictures("missing").status_code == pictures("%2e%2e/other").status_code == 404


def test_inference_cache_reloads_a_rewritten_checkpoint(tmp_path):
    """best.pt is rewritten while a run trains: the GUI must not keep serving the first copy."""
    import os

    import torch

    from cvlib.api import detector_from_recipe
    from cvlib.core.config import load_recipe
    from cvlib.engine.inference import InferenceService
    from cvlib.server.app import _recipe_path

    recipe = _recipe_path(SMOKE)
    det = detector_from_recipe(load_recipe(recipe), with_criterion=False)
    ckpt = tmp_path / "best.pt"
    torch.save({"model": det.state_dict()}, ckpt)
    svc = InferenceService(device="cpu")
    first = svc.load(recipe, str(ckpt))
    assert svc.load(recipe, str(ckpt)) is first
    torch.save({"model": det.state_dict()}, ckpt)
    st = ckpt.stat()
    os.utime(ckpt, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert svc.load(recipe, str(ckpt)) is not first


def test_a_broken_user_recipe_does_not_hide_the_others(client, tmp_path):
    user = tmp_path / "home" / "configs" / "recipes"
    user.mkdir(parents=True)
    (user / "list.yaml").write_text("- just\n- a list\n")
    recipes = {r["id"]: r for r in client.get("/api/recipes").json()}
    assert "error" in recipes["user/recipes/list.yaml"]
    assert "builtin/recipes/yolox_s_coco.yaml" in recipes


def test_impossible_numbers_and_names_are_refused(client):
    """They ended in a 500: SQLite has 64-bit integers, and no path holds a NUL."""
    assert client.get(f"/api/jobs/{10**30}").status_code == 422
    assert client.get(f"/api/annotate/items/{10**30}").status_code == 422
    assert client.get("/api/jobs/1/files/%00").status_code == 422
    assert client.get("/api/jobs", params={"x": "\0"}).status_code == 422


def test_wrong_input_that_json_cannot_repeat(client):
    head = {"content-type": "application/json"}
    for value in ("NaN", "[Infinity]"):
        r = client.post("/api/jobs", content=f'{{"recipe": {value}}}', headers=head)
        assert r.status_code == 422 and r.json()["detail"][0]["loc"] == ["body", "recipe"], value
    r = client.post("/api/streams", content='{"recipe": "\\ud800", "source": "0"}', headers=head)
    assert r.status_code == 422 and "incomplete character" in r.text
    r = client.post("/api/streams", content='{"recipe": "\\ud83d\\ude00", "source": "0"}', headers=head)
    assert r.status_code == 404  # a whole one, sent in two halves
    project = client.post("/api/annotate/projects", json={"name": "p", "dataset": "d"}).json()
    r = client.post(f"/api/annotate/datasets/{project['datasets'][0]['id']}/folder", json={"path": "x" * 5000})
    assert r.status_code == 422, r.text


def test_numbers_that_json_has_not_are_null():
    from cvlib.server.app import SafeJSON

    assert json.loads(SafeJSON({"a": [float("nan"), 1.5], "b": float("inf")}).body) == {"a": [None, 1.5], "b": None}


def test_unknown_optimizer_and_schedule_are_refused_when_queued(client):
    for section in ("optim", "schedule"):
        r = client.post("/api/jobs", json={"recipe": SMOKE, "overrides": [f"{section}.type=Foo"]})
        assert r.status_code == 422 and f"unknown {section}.type 'Foo'" in r.text

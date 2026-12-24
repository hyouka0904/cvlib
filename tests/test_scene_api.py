"""Scenes over HTTP, in the queue, in the terminal interface and in comparisons."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from test_scene import splat_file, unpack  # noqa: E402

from cvlib.cli.main import main  # noqa: E402
from cvlib.compare import Results  # noqa: E402
from cvlib.fairness import report  # noqa: E402
from cvlib.scene import estimate as E  # noqa: E402
from cvlib.scene import scene as S  # noqa: E402
from cvlib.scheduler.scheduler import SchedulerConfig  # noqa: E402
from cvlib.server.app import ServerConfig, create_app  # noqa: E402


@pytest.fixture()
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    app = create_app(ServerConfig(db=str(tmp_path / "q.db"), scheduler=SchedulerConfig(gpus=[]), run_scheduler=False,
                                  infer_device="cpu"))
    return TestClient(app), app.state.scheduler


def run_job(sch, job_id: int) -> None:
    cmd = sch.command(sch.get(job_id))
    assert main(cmd[cmd.index("cvlib") + 1:]) == 0
    with sch.Session() as s:
        job = s.get(type(sch.get(job_id)), job_id)
        sch._ingest(s, job)
        job.status = "done"
        s.commit()


def test_a_scene_from_import_to_snapshot(server, tmp_path):
    c, _ = server
    assert c.get("/api/scenes").json() == []
    made = c.post("/api/scenes/practice", json={}).json()
    assert made["test"] == 3 and len(made["views"]) == 24 and made["mesh"] and made["radius"] > 1
    assert c.post("/api/scenes/practice", json={}).status_code == 422
    r = c.post("/api/scenes/practice/export", json={"out": str(tmp_path / "out"), "format": "transforms"})
    assert r.status_code == 200, r.text
    r = c.post("/api/scenes", json={"source": str(tmp_path / "out"), "name": "again", "copy_photos": True, "unit": "m"})
    assert r.status_code == 201 and r.json()["unit"] == "m" and r.json()["points"] == 3000
    assert c.post("/api/scenes", json={"source": "relative"}).status_code == 422
    assert "neither" in c.post("/api/scenes", json={"source": str(tmp_path / "home")}).json()["detail"]
    assert c.get("/api/scenes/again/check").json()["verdict"] == "ok"
    first = made["views"][0]["name"]
    img = c.get("/api/scenes/practice/photo", params={"view": first, "points": True, "size": 100})
    assert cv2.imdecode(np.frombuffer(img.content, np.uint8), 1).shape == (75, 100, 3)
    assert c.get("/api/scenes/practice/photo", params={"view": "../x"}).status_code == 404
    head, a = unpack(c.get("/api/scenes/practice/points", params={"limit": 100}).content)
    assert head["count"] == 100 and head["total"] == 3000 and len(a["color"]) == 300
    v1 = c.post("/api/scenes/practice/snapshots", json={}).json()
    assert v1["hash"] and v1["name"] == "practice" and [s["name"] for s in v1["snapshots"]] == ["v1"]
    changed = c.put("/api/scenes/practice/split", json={"test": [first], "unused": []}).json()
    assert (changed["train"], changed["test"]) == (23, 1)
    assert c.get("/api/scenes/practice", params={"snapshot": "v1"}).json()["test"] == 3
    for body in ({}, {"every": 8, "test": [first]}, {"every": 1}, {"test": ["nobody"]}):
        assert c.put("/api/scenes/practice/split", json=body).status_code == 422
    assert c.get("/api/scenes/practice", params={"snapshot": "v9"}).status_code == 404
    assert c.get("/api/scenes/..%2Fx").status_code == 404
    assert c.delete("/api/scenes/again").status_code == 200 and c.get("/api/scenes/again").status_code == 404


def test_3d_files_for_the_viewer(server, tmp_path):
    c, _ = server
    splat_file(tmp_path / "s.ply")
    head, _a = unpack(c.get("/api/shape", params={"path": str(tmp_path / "s.ply")}).content)
    assert head["kind"] == "splats" and head["name"] == "s.ply"
    (tmp_path / "x.txt").write_text("secret")
    assert c.get("/api/shape", params={"path": str(tmp_path / "x.txt")}).status_code == 422
    assert c.get("/api/shape/raw", params={"path": str(tmp_path / "s.ply")}).status_code == 422
    assert c.get("/api/shape", params={"path": str(tmp_path / "no.ply")}).status_code == 404
    assert c.get("/api/shape").status_code == 422
    (tmp_path / "bad.ply").write_text("ply\n")
    assert "bad.ply" in c.get("/api/shape", params={"path": str(tmp_path / "bad.ply")}).json()["detail"]


def test_cameras_are_looked_for_in_the_queue(server, tmp_path, monkeypatch):
    import sys

    c, sch = server
    c.post("/api/scenes/practice", json={})
    photos = str(S.scenes_dir() / "practice" / "images")
    c.post("/api/scenes/practice/export", json={"out": str(tmp_path / "answer")})
    monkeypatch.setattr(E, "program", lambda: None)
    assert c.get("/api/colmap").json()["available"] is False
    r = c.post("/api/scenes/estimate", json={"spec": {"source": photos}})
    assert r.status_code == 422 and "pycolmap" in r.json()["detail"]
    monkeypatch.setattr(E, "program", lambda: ("colmap", "colmap"))
    copy_it = "import shutil, sys; shutil.copytree(sys.argv[1], sys.argv[2] + '/0')"
    monkeypatch.setattr(E, "_commands", lambda kind, exe, db, images, sparse, *a: [
        ("cameras", [sys.executable, "-c", copy_it, str(tmp_path / "answer/sparse/0"), str(sparse)])])
    r = c.post("/api/scenes/estimate", json={"spec": {"source": photos, "name": "found"}})
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["kind"] == "cameras" and job["gpus"] == 0
    run_job(sch, job["id"])
    result = json.loads((Path(sch.get(job["id"]).work_dir) / "result.json").read_text())
    assert result["scene"] == "found" and c.get("/api/scenes/found").json()["test"] == 3
    for spec in ({"source": photos, "name": "found"}, {"source": photos, "every": 1}, {"source": "x"}, {"other": 1},
                 {"source": str(tmp_path / "nothing")}):
        assert c.post("/api/scenes/estimate", json={"spec": spec}).status_code == 422


def test_scores_compare_only_when_measured_alike(server, tmp_path):
    c, sch = server
    c.post("/api/scenes/practice", json={})
    out = tmp_path / "renders"
    out.mkdir()
    for v in S.load("practice").split("test"):
        cv2.imwrite(str(out / v.name), cv2.GaussianBlur(cv2.imread(v.file), (0, 0), 1))
    ids = []
    for _ in range(2):
        spec = {"task": "novel_view", "name": "m", "predictions": str(out), "data": {"scene": "practice"},
                "views": {"lpips": "none"}}
        assert c.post("/api/external/check", json={"spec": spec}).json()["images"] == 3
        ids.append(c.post("/api/external", json={"spec": spec}).json()["id"])
    assert [d["data"]["scene"] for d in c.get("/api/external/data").json() if d["task"] == "novel_view"]
    mesh = str(S.scenes_dir() / "practice" / "mesh.ply")
    for t in (0.1, 0.1, 0.2):
        spec = {"task": "shape", "name": "s", "predictions": mesh, "data": {"shape": mesh},
                "shape": {"points": 2000, "threshold": t}}
        ids.append(c.post("/api/external", json={"spec": spec}).json()["id"])
    for i in ids:
        run_job(sch, i)
    rows = report(Results(sch), ids[:2])["rows"]
    assert rows[0]["metric"] == "PSNR" and rows[0]["group"] == rows[1]["group"] is not None
    assert rows[0]["better"] == "higher" and 20 < float(rows[0]["score"]) < 40
    same = report(Results(sch), ids[2:4])
    assert same["rows"][0]["group"] == same["rows"][1]["group"] is not None
    differs = report(Results(sch), ids[3:])
    assert differs["rows"][0]["group"] != differs["rows"][1]["group"]
    said = next(x for x in differs["checks"] if x["key"] == "metric")
    assert said["level"] == "bad" and "measured differently" in said["text"] and "0.2" in json.dumps(said)
    records = c.get("/api/external").json()
    assert {r["task"] for r in records} == {"novel_view", "shape"}


def test_an_own_model_and_a_result_from_outside_compare(server, tmp_path):
    from cvlib.custom.sources import add_source

    c, sch = server
    c.post("/api/scenes/practice", json={})
    example = Path(__file__).parents[1] / "examples/scenes"
    add_source(example / "nerf.py")
    a = sch.add(example / "nerf.yaml", kind="train", overrides=["train.steps=2", "train.eval_steps=2", "args.rays=32",
                                                                "args.samples=4"])
    run_job(sch, a.id)
    photos = str(S.scenes_dir() / "practice" / "images")
    spec = {"task": "novel_view", "name": "photos", "predictions": photos, "data": {"scene": "practice"},
            "views": {"lpips": "none"}}
    b = c.post("/api/external", json={"spec": spec}).json()["id"]
    run_job(sch, b)
    rep = report(Results(sch), [a.id, b])
    assert rep["rows"][0]["group"] == rep["rows"][1]["group"] is not None, rep


def test_scenes_in_the_terminal(server):
    from cvlib.tui.commands import CommandError, Context, execute, suggestions
    from cvlib.tui.data import Backend
    from cvlib.tui.i18n import Translator

    _, sch = server
    shown = []

    class UI:
        def show_text(self, title, lines):
            shown.extend(lines)

    backend = Backend()
    backend.sch = sch
    ctx = Context(backend, UI(), Translator("en"))
    assert "no scenes yet" in execute(ctx, "/scene")[0]
    execute(ctx, "/scene practice")
    assert "24 photos" in shown[0] and "practice" in execute(ctx, "/scene ls")[0]
    assert execute(ctx, "/scene snapshot practice")[0].endswith("scene.json")
    assert any("practice" in s[0] for s in suggestions(ctx, "/scene show "))
    for bad in ("/scene show nothing", "/scene split practice", "/scene estimate /nowhere"):
        with pytest.raises((CommandError, ValueError)):
            execute(ctx, bad)

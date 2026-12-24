"""The analyses over HTTP and in the terminal interface."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pytest

pytest.importorskip("fastapi")

from conftest import SEG_SMOKE  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from cvlib.cli.main import main  # noqa: E402
from cvlib.scheduler.scheduler import SchedulerConfig  # noqa: E402
from cvlib.server.app import ServerConfig, create_app  # noqa: E402


@pytest.fixture(scope="module")
def trained(seg_trained, cls_trained):
    return seg_trained[0], cls_trained[0]


@pytest.fixture()
def server(tmp_path, monkeypatch, trained):
    """Two finished trainings of the same segmenter and one of a classifier."""
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    app = create_app(ServerConfig(db=str(tmp_path / "q.db"), scheduler=SchedulerConfig(gpus=[]), run_scheduler=False,
                                  infer_device="cpu"))
    sch, ids = app.state.scheduler, []
    for i, src in enumerate((trained[0], trained[0], trained[1])):
        job = sch.add(src / "recipe.yaml", name=f"run {i}")
        shutil.copytree(src, job.work_dir, dirs_exist_ok=True)
        ids.append(job.id)
        with sch.Session() as s:
            row = s.get(type(job), job.id)
            row.status = "done"
            s.commit()
    first = json.loads((Path(sch.get(ids[0]).work_dir) / "scores.json").read_text())
    values = [v * 0.5 if i % 2 else v for i, v in enumerate(first["values"])]
    (Path(sch.get(ids[1]).work_dir) / "scores.json").write_text(json.dumps({**first, "values": values}))
    return TestClient(app), sch, ids


def run_job(sch, job_id: int) -> None:
    cmd = sch.command(sch.get(job_id))
    assert main(cmd[cmd.index("cvlib") + 1:]) == 0


def test_an_analysis_from_the_browser(server):
    c, sch, (a, b, other) = server
    o = c.get("/api/analysis/options").json()
    assert {"name": "fog", "group": "weather"} in o["corruptions"] and o["strengths"] == [1, 2, 3, 4, 5]
    r = c.post("/api/analysis", json={"analysis": "robust", "jobs": [a, b], "gpus": 0, "options": {
        "corruptions": ["fog"], "strengths": [1], "limit": 2}})
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["kind"] == "analyze" and job["priority"] == 10
    got = c.get(f"/api/analysis/{job['id']}").json()
    assert got["data"] is None and [m["name"] for m in got["spec"]["models"]] == ["run 0", "run 1"]
    run_job(sch, job["id"])
    data = c.get(f"/api/analysis/{job['id']}").json()["data"]
    assert data["done"] == data["total"] == 4 and data["models"][1]["results"][0]["values"][0] is not None
    assert c.get(f"/api/jobs/{job['id']}").status_code == 200
    for body, words in (({"jobs": []}, "1 to 6"), ({"jobs": [a, other], "analysis": "pictures"}, "different tasks"),
                        ({"jobs": [job["id"]]}, "has no model"), ({"jobs": [a], "options": {"seeed": 1}}, "seeed"),
                        ({"jobs": [a], "options": {"corruptions": ["smoke"]}}, "smoke")):
        r = c.post("/api/analysis", json={"analysis": "robust", **body})
        assert r.status_code == 422 and words in r.text, r.text
    assert c.post("/api/analysis", json={"analysis": "robust", "jobs": [999]}).status_code == 404
    assert c.get(f"/api/analysis/{a}").status_code == 404


def test_a_figure_from_the_browser(server):
    c, sch, (a, b, _) = server
    job = c.post("/api/analysis", json={"analysis": "pictures", "jobs": [a, b], "gpus": 0,
                                        "options": {"count": 2}}).json()
    assert c.post(f"/api/analysis/{job['id']}/figure", json={}).status_code == 422  # not run yet
    run_job(sch, job["id"])
    rows = c.get(f"/api/analysis/{job['id']}").json()["data"]["rows"]
    assert c.get(f"/api/jobs/{job['id']}/files/{rows[0]['models'][0]['image']}").status_code == 200
    for kind, start in (("png", b"\x89PNG"), ("svg", b"<"), ("pdf", b"%PDF")):
        r = c.post(f"/api/analysis/{job['id']}/figure", json={"format": kind, "options": {
            "rows": [rows[0]["key"]], "labels": {"0": "Ours", "1": "基準"}, "crops": {rows[0]["key"]: [0, 0, .5, .5]}}})
        assert r.status_code == 200 and r.content.startswith(start)
        assert isinstance(json.loads(unquote(r.headers["x-cvlib-notes"])), list)
    for bad in ({"width": 0}, {"rows": ["nobody"]}, {"what": 1}, {"crop": [0, 0, 2, 2]}, {"columns": [7]},
                {"labels": 3}, {"rows": 5}, {"crops": [1]}):
        assert c.post(f"/api/analysis/{job['id']}/figure", json={"options": bad}).status_code == 422, bad


def test_sample_by_sample(server):
    c, _, (a, b, other) = server
    d = c.get(f"/api/compare/samples?a={a}&b={b}").json()
    assert d["names"] == ["run 0", "run 1"] and d["worse_count"] and not d["better_count"] and d["mean"] < 0
    changes = [abs(r["change"]) for r in d["rows"]]
    assert changes == sorted(changes, reverse=True) and d["total"] == len(changes)
    assert len(c.get(f"/api/compare/samples?a={a}&b={b}&limit=1").json()["rows"]) == 1
    text = c.get(f"/api/compare/samples.csv?a={a}&b={b}").content.decode("utf-8-sig")
    assert text.count("\n") == d["total"] + 1
    r = c.get(f"/api/compare/samples?a={a}&b={other}")
    assert r.status_code == 422 and "was measured by" in r.text
    assert c.get(f"/api/compare/samples?a={a}&b=999").status_code == 404


def test_heat_maps_over_http(server, tmp_path):
    import base64

    import cv2

    c, sch, (a, *_) = server
    folder = Path(sch.get(a).work_dir)
    form = {"recipe": str(folder / "recipe.yaml"), "weights": str(folder / "best.pt")}
    png = cv2.imencode(".png", np.random.default_rng(0).integers(0, 255, (48, 64, 3), np.uint8))[1].tobytes()
    files = {"file": ("a.png", png)}
    d = c.post("/api/explain/parts", data=form, files=files).json()
    usable = [p for p in d["parts"] if p["gradcam"] is None]
    assert usable and d["classes"]
    d = c.post("/api/explain", data={**form, "node": usable[-1]["id"], "wanted": "1"}, files=files).json()
    assert d["node"] == usable[-1]["id"]
    for k in ("image", "heat"):
        img = cv2.imdecode(np.frombuffer(base64.b64decode(d[k]), np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (d["height"], d["width"], 3)
    assert c.post("/api/explain", data={**form, "method": "attention"}, files=files).status_code == 422
    assert c.post("/api/explain", data={**form, "node": "nothing"}, files=files).status_code == 422
    assert c.post("/api/explain", data=form, files={"file": ("a.png", b"")}).status_code == 422


def test_from_the_terminal_interface(server, monkeypatch):
    pytest.importorskip("textual")
    from cvlib.tui.commands import CommandError, Context, execute, suggestions
    from cvlib.tui.data import Backend
    from cvlib.tui.i18n import Translator

    _, sch, (a, b, _other) = server
    shown = []

    class UI:
        def selected(self):
            return None

        def show_text(self, title, lines):
            shown.extend(lines)

    backend = Backend()
    backend.sch = sch
    ctx = Context(backend, UI(), Translator("en"))
    out = execute(ctx, f"/analyze robust {a} {b} --limit 2 --gpus 0")
    assert "job 4" in out[-1] and sch.get(4).kind == "analyze"
    execute(ctx, f"/analyze compare {a} {b}")
    assert any("worse on" in line for line in shown)
    for bad, words in ((f"/analyze robust {a} --out x", "--out"), ("/analyze robust 99", "no job 99"),
                       ("/analyze", ""), (f"/analyze run {SEG_SMOKE} --out x", "usage")):
        with pytest.raises(CommandError, match=words):
            execute(ctx, bad)
    assert {str(a), str(b)} <= {s[0].split()[-1] for s in suggestions(ctx, "/analyze robust ")}

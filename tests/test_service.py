"""The background scheduler: one per database, GPUs of other people, the server's key and who can read the home."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cvlib.cli.main import main as cli_main
from cvlib.home import cvlib_home, home_is_shared
from cvlib.scheduler import Scheduler, gpu, service
from cvlib.scheduler import scheduler as scheduler_module
from cvlib.scheduler.scheduler import SchedulerConfig, detect_gpus

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs" / "recipes" / "yolox_synthetic_smoke.yaml"


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CVLIB_GPUS", "")
    return tmp_path / "home"


# ---------------------------------------------------------------------------- one scheduler
def test_only_one_scheduler_holds_the_queue(home, capsys):
    a, b = service.SchedulerLock(None, "serve", {"gpus": [0]}), service.SchedulerLock(None, "queue")
    assert service.status() is None
    assert a.acquire() and a.acquire()  # asking again is fine
    assert not b.acquire(wait=0.1)
    info = service.status()
    assert info["kind"] == "serve" and info["pid"] == os.getpid() and info["gpus"] == [0]
    assert cli_main(["queue", "run", "--once"]) == 2
    assert "already run by cvlib serve" in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="stop that program"):
        service.stop()
    assert cli_main(["daemon", "stop"]) == 1
    a.release()
    assert service.status() is None and b.acquire()
    b.release()


def test_the_lock_follows_the_database(tmp_path, home):
    path = tmp_path / "other" / "q.db"
    assert service.service_files(path) == service.service_files(f"sqlite:///{path}")
    assert service.service_files(None)["lock"].parent == home
    files = service.service_files("postgresql://u:secret@db/x")
    assert files["lock"].parent == home and "secret" not in str(files["lock"])


def test_daemon_runs_jobs_and_outlives_its_starter(home, capsys):
    """Started by a program that ends; a queued job runs; a new daemon takes over what the old one left."""
    out = subprocess.run([sys.executable, "-m", "cvlib", "daemon", "start", "--interval", "0.2"], capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    try:
        info = service.status()
        assert info["kind"] == "daemon" and info["pid"] != os.getpid()
        assert cli_main(["daemon", "start"]) == 0
        assert "already run" in capsys.readouterr().out
        sch = Scheduler(None, SchedulerConfig(gpus=[]))
        # fails at once (no such weights), which is all this needs: the daemon started and reaped it
        job = sch.add(RECIPE, kind="bench", extra_args=["--iters", "0", "--weights", "nothing.pt"])
        end = time.time() + 90
        while sch.get(job.id).status not in ("failed", "done") and time.time() < end:
            time.sleep(0.2)
        assert sch.get(job.id).status == "failed"
        assert cli_main(["daemon", "status"]) == 0
        assert "1 failed" in capsys.readouterr().out
    finally:
        service.stop()
    assert service.status() is None
    assert cli_main(["daemon", "status"]) == 3
    assert cli_main(["daemon", "stop"]) == 0


def test_a_daemon_that_cannot_start_says_why(home, tmp_path):
    with pytest.raises(RuntimeError, match="did not start"):
        service.start(None, ["--interval", "soon"])


def test_priority(tmp_path, capsys):
    db = str(tmp_path / "q.db")
    sch = Scheduler(db, SchedulerConfig(gpus=[], runs_dir=tmp_path))
    a, b = sch.add(RECIPE), sch.add(RECIPE)
    assert cli_main(["queue", "--db", db, "priority", str(b.id), "7"]) == 0
    assert sch.get(b.id).priority == 7 and sch.get(a.id).priority == 0
    sch.cancel(b.id)
    with pytest.raises(ValueError, match="only a waiting job"):
        sch.set_priority(b.id, 1)
    with pytest.raises(KeyError):
        sch.set_priority(99, 1)
    assert cli_main(["queue", "--db", db, "priority", "1", "99999999999999999999"]) == 2
    assert sch.counts() == {"queued": 1, "cancelled": 1}


def test_a_job_cancelled_elsewhere_is_never_started(tmp_path):
    """The round holds the database's write lock from its first read, so an edit waits for it instead of being lost."""
    from sqlalchemy import text
    from sqlalchemy.exc import OperationalError

    sch = Scheduler(tmp_path / "q.db", SchedulerConfig(gpus=[], runs_dir=tmp_path))
    other = Scheduler(tmp_path / "q.db", SchedulerConfig(gpus=[], runs_dir=tmp_path))
    sch.add(RECIPE)
    with sch._writing(), other.Session() as s:
        s.execute(text("PRAGMA busy_timeout=50"))
        with pytest.raises(OperationalError, match="locked"):
            s.execute(text("UPDATE jobs SET status = 'cancelled'"))


# ---------------------------------------------------------------------------- GPUs
SMI = """0, GPU-aaa, NVIDIA RTX 4090, 92, 18200, 24564, 71
1, GPU-bbb, NVIDIA RTX 4090, 3, 11400, 24564, 58
2, GPU-ccc, Quadro, P400, [N/A], 200, 2048, [N/A]
"""


@pytest.fixture
def smi(monkeypatch):
    """``nvidia-smi`` with three GPUs; ``apps`` holds the lines of its process list."""
    state = {"gpus": SMI, "apps": ""}

    def run(*args):
        text = state["apps"] if args[0].startswith("--query-compute") else state["gpus"]
        return [[x.strip() for x in line.split(",")] for line in text.strip().splitlines() if line.strip()]

    monkeypatch.setattr(gpu, "_smi", run)
    monkeypatch.setitem(gpu._cache, "t", 0.0)
    monkeypatch.setattr(gpu, "gpu_status", lambda max_age=0: gpu.query_gpus())
    monkeypatch.setattr(scheduler_module, "gpu_status", gpu.query_gpus)
    return state


def test_query_gpus(smi):
    smi["apps"] = "GPU-bbb, 4242, 11000\nGPU-zzz, 1, 5\n"
    gpus = gpu.query_gpus()
    assert [g["index"] for g in gpus] == [0, 1, 2]
    assert gpus[0]["memory_used"] == 18200 and gpus[0]["temperature"] == 71 and gpus[0]["processes"] == []
    assert gpus[1]["processes"] == [{"pid": 4242, "memory": 11000.0}]
    assert gpus[2]["name"] == "Quadro, P400" and gpus[2]["util"] is None and gpus[2]["memory_used"] == 200


def test_gpus_of_other_people_get_no_job(tmp_path, smi, monkeypatch):
    who = {10: {"user": "me", "mine": True, "command": ["python", "-m", "cvlib", "serve"]},
           20: {"user": "you", "mine": False, "command": ["python", "-m", "cvlib", "train"]},
           30: {"user": "me", "mine": True, "command": ["python", "other.py"]}}
    monkeypatch.setattr(gpu, "process_info", who.get)
    started = []

    class Proc:
        pid = 1

        def poll(self):
            return None

    def launch(cmd, wd, env):
        started.append((env["CUDA_VISIBLE_DEVICES"], env["CUDA_DEVICE_ORDER"]))
        return Proc()

    sch = Scheduler(tmp_path / "q.db", SchedulerConfig(gpus=[0, 1], runs_dir=tmp_path), launcher=launch)
    sch.add(RECIPE)
    smi["apps"] = "GPU-aaa, 20, 18000\nGPU-bbb, 30, 11000\n"
    sch.tick()
    assert started == [] and sch.get(1).status == "queued"  # both are taken: one by you, one by my other program
    smi["apps"] = "GPU-aaa, 20, 18000\nGPU-bbb, 10, 11000\n"
    sch.tick()
    assert started == [("1", "PCI_BUS_ID")]  # my cvlib server does not block my queue

    sch.add(RECIPE)
    sch.tick()
    assert len(started) == 1
    sch.cfg.shared_gpu_mb = None  # --ignore-others
    sch.tick()
    assert started[1][0] == "0"


def test_memory_without_a_process_list_counts(smi):
    """Inside a container nvidia-smi names no processes."""
    gpus = gpu.query_gpus()
    assert gpu.taken_by_others(gpus[0], 1000) and not gpu.taken_by_others(gpus[2], 1000)
    assert not gpu.taken_by_others({"index": 0, "memory_used": None}, 1000)


def test_process_info():
    me = gpu.process_info(os.getpid())
    assert me["mine"] and me["command"]
    assert gpu.process_info(2**22 + 12345) is None
    assert gpu.is_server({"mine": True, "command": ["/usr/bin/python3", "/x/bin/cvlib", "serve", "--port", "80"]})
    assert gpu.is_server({"mine": True, "command": ["python", "-m", "cvlib", "serve"]})
    for command in (["python", "-m", "cvlib", "train", "serve.yaml"], ["python", "/home/me/cvlib/play.py", "serve"],
                    ["python", "-m", "cvlib.scheduler.worker"], []):
        assert not gpu.is_server({"mine": True, "command": command})
    assert not gpu.is_server({"mine": False, "command": ["cvlib", "serve"]}) and not gpu.is_server(None)


def test_gpu_numbers_are_those_of_the_machine(monkeypatch, smi):
    monkeypatch.delenv("CVLIB_GPUS", raising=False)
    monkeypatch.setattr(scheduler_module, "query_gpus", gpu.query_gpus)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert detect_gpus() == [0, 1, 2]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,1")
    assert detect_gpus() == [2, 1]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bb")
    assert detect_gpus() == [1]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert detect_gpus() == []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,-1,0")
    assert detect_gpus() == [1]


# ---------------------------------------------------------------------------- who may look
@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_a_new_home_belongs_to_its_owner(home):
    from cvlib.server.auth import server_token, token_file

    assert cvlib_home().stat().st_mode & 0o777 == 0o700
    assert not home_is_shared()
    token = server_token()
    assert token == server_token() and len(token) >= 20
    assert token_file().stat().st_mode & 0o777 == 0o600
    token_file().write_text("short")
    assert server_token() != "short"
    home.chmod(0o755)
    assert home_is_shared()


def test_the_server_wants_its_key(tmp_path, home):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from cvlib.server import ServerConfig, create_app

    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("GUI")
    key = "k" * 32
    app = create_app(ServerConfig(db=str(tmp_path / "q.db"), scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path),
                                  run_scheduler=False, token=key, static_dir=static))
    with TestClient(app) as c:
        for path in ("/api/health", "/api/jobs", "/docs", "/openapi.json", "/", "/api/health?token=" + key):
            assert c.get(path).status_code == 401, path
        assert c.post("/api/jobs", json={"recipe": "x"}).status_code == 401
        page = c.get("/", headers={"Accept": "text/html"})
        assert page.status_code == 401 and "cvlib serve" in page.text
        assert c.get("/?token=wrong").status_code == 401 and c.get("/?token=é").status_code == 401
        with pytest.raises(WebSocketDisconnect), c.websocket_connect("/api/ws") as ws:
            ws.receive_json()
        assert c.get("/api/health", headers={"Authorization": f"Bearer {key}"}).status_code == 200
        assert c.get("/api/health", headers={"Authorization": "Bearer wrong"}).status_code == 401

        r = c.get(f"/experiments?token={key}&tab=1", follow_redirects=False)
        assert r.status_code == 200 and 'content="0;url=/experiments?tab=1"' in r.text and key not in r.text
        assert "httponly" in r.headers["set-cookie"].lower() and "samesite=strict" in r.headers["set-cookie"].lower()
        for path in ("//evil.example/x", "/%5C/evil.example", '/"><script>'):
            away = c.get(f"{path}?token={key}&a=%22%3E", follow_redirects=False)
            assert "url=//" not in away.text and "url=/\\" not in away.text and "<script>" not in away.text
        assert c.get("/").text == "GUI" and c.get("/api/health").json()["ok"]  # the cookie
        with c.websocket_connect("/api/ws") as ws:
            assert ws.receive_json()["type"] in ("jobs", "gpus")


def test_the_server_leaves_the_queue_to_the_daemon(tmp_path, home):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cvlib.server import ServerConfig, create_app

    db = str(tmp_path / "q.db")
    daemon = service.SchedulerLock(db, "daemon")
    assert daemon.acquire()
    cfg = ServerConfig(db=db, scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path), scheduler_interval=0.05)
    with TestClient(create_app(cfg)) as c:
        time.sleep(0.3)
        assert c.get("/api/system").json()["scheduler"] == {
            "running": True, "gpus": [], "reserved": [], "max_cpu_jobs": 1, "by": "daemon"}
        daemon.release()
        end = time.time() + 10
        while c.get("/api/system").json()["scheduler"]["by"] != "serve" and time.time() < end:
            time.sleep(0.05)
        assert service.status(db)["kind"] == "serve"
    assert service.status(db) is None


def test_no_arguments_print_the_help_in_a_script(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["cvlib"])
    assert cli_main() == 0
    assert "daemon" in capsys.readouterr().out


def test_status_file_that_is_damaged(home):
    lock = service.SchedulerLock(None, "daemon")
    assert lock.acquire()
    service.service_files()["json"].write_text(json.dumps([1]))
    assert service.status() == {"kind": "unknown"}
    service.service_files()["json"].write_text("{")
    assert service.describe(service.status()) == "another scheduler"
    lock.release()


def test_a_new_service_adopts_the_jobs_of_a_crashed_one(home):
    first = service.start(None, ["--interval", "0.2"])
    try:
        sch = Scheduler(None, SchedulerConfig(gpus=[]))
        job = sch.add(RECIPE, kind="bench", extra_args=["--iters", "200", "--warmup", "0"])
        end = time.time() + 60
        while sch.get(job.id).status != "running" and time.time() < end:
            time.sleep(0.05)
        import psutil

        crashed = psutil.Process(first["pid"])
        crashed.kill()
        crashed.wait(20)
        pid = sch.get(job.id).pid
        assert service.status() is None and psutil.pid_exists(pid)
        assert service.start(None, ["--interval", "0.2"])["pid"] != first["pid"]
        while sch.get(job.id).status == "running" and time.time() < end + 60:
            time.sleep(0.1)
        done = sch.get(job.id)
        assert (done.status, done.restarts) == ("done", 0), (Path(done.work_dir) / "job.log").read_text()[-2000:]
    finally:
        service.stop()


def test_the_note_of_a_crashed_holder_is_not_taken_for_the_next(home):
    lock = service.SchedulerLock(None, "daemon")
    assert lock.acquire() and service.status()["pid"] == os.getpid()
    file = service.service_files(None)["json"]
    info = json.loads(file.read_text())
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    file.write_text(json.dumps({**info, "pid": gone.pid}))
    assert service.status() == {"kind": "unknown"}
    lock.release()


def test_programs_can_make_the_database_at_the_same_time(tmp_path):
    code = ("import sys, time\nfrom cvlib.scheduler.db import open_db\n"
            "time.sleep(max(float(sys.argv[2]) - time.time(), 0))\nopen_db(sys.argv[1])")
    for n in range(3):
        at = str(time.time() + 2)
        procs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path / f"{n}.db"), at], stderr=subprocess.PIPE,
                                  text=True) for _ in range(4)]
        for p in procs:
            assert not p.communicate(timeout=60)[1]


def test_a_table_made_meanwhile_by_another_program(tmp_path, monkeypatch):
    from cvlib.scheduler import db

    real, calls = db.Base.metadata.create_all, []

    def create_all(engine):
        calls.append(1)
        real(engine)
        if len(calls) == 1:
            real(engine, checkfirst=False)  # "table jobs already exists": seen as missing, made by the other one

    monkeypatch.setattr(db.Base.metadata, "create_all", create_all)
    with db.open_db(tmp_path / "q.db")() as s:
        assert s.query(db.Job).count() == 0 and len(calls) == 2


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows programs die while their libraries are unloaded")
@pytest.mark.parametrize(("args", "code"), [(["queue", "ls"], 0), (["queue", "add", "no-such-recipe"], 2)])
def test_a_command_ends_before_its_libraries_are_unloaded(home, args, code):
    # os._exit stands for what goes wrong after the command: it was registered earlier, so it would run later
    r = subprocess.run([sys.executable, "-c", "import atexit, os, sys; atexit.register(os._exit, 77); "
                        "from cvlib.cli.main import run; sys.exit(run())", *args], capture_output=True, text=True)
    assert r.returncode == code and (r.stdout + r.stderr).strip()

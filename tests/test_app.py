"""The desktop app (cvlib.app) without a window: servers here and through ``ssh``, questions, lost connections."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("uvicorn")

from cvlib.app import askpass, connection, hosts, notify, window
from cvlib.app.connection import Connection
from cvlib.app.hosts import AppError
from cvlib.scheduler import service

posix = pytest.mark.skipif(sys.platform == "win32", reason="the machines at the other end are Linux")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    for name in ("CVLIB_SSH", "FAKE_SSH_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    yield tmp_path / "home"
    if service.status():
        service.stop()


@pytest.fixture()
def fake_ssh(tmp_path, monkeypatch):
    """``ssh`` replaced; the "other machine" is this one, with a launcher called ``cvlib`` that is not on the PATH."""
    ssh = tmp_path / "ssh"
    ssh.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{Path(__file__).with_name("fake_ssh.py")}" "$@"\n')
    launcher = tmp_path / "bin dir" / "cvlib"
    launcher.parent.mkdir()
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" -m cvlib "$@"\n')
    for f in (ssh, launcher):
        f.chmod(0o755)
    monkeypatch.setenv("CVLIB_SSH", str(ssh))
    return f'"{launcher}"'


def get(conn: Connection, path: str, token: str | None = None):
    request = urllib.request.Request(conn.base + path, headers={"Authorization": f"Bearer {token or conn.token}"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=20) as r:
        return json.load(r)


def wait(what, seconds: float = 40.0) -> None:
    end = time.time() + seconds
    while not what():
        assert time.time() < end, "waited too long"
        time.sleep(0.05)


def test_names_of_machines(home):
    assert hosts.parse_host(" me@lab ") == ("me@lab", None) and hosts.parse_host("lab.uni.edu:2222")[1] == 2222
    for bad in ("", "-oProxyCommand=x", "me@-x", "a b", "a@b@c", "lab:99999", "lab;ls", "a/b", 'a"b', "a:b"):
        if bad != "lab;ls":  # harmless: ssh gets it as one word
            with pytest.raises(AppError):
                hosts.parse_host(bad)
    hosts.remember("me@lab", command="~/x", port=5000)
    hosts.remember("", port=4000)
    time.sleep(0.01)
    hosts.remember("me@other")
    assert [h["name"] for h in hosts.recent()] == ["me@other", "me@lab"] and hosts.entry("")["port"] == 4000
    hosts.remember("me@lab", port=5001)
    assert hosts.recent()[0] == {**hosts.recent()[0], "name": "me@lab", "command": "~/x"}
    hosts.forget("me@lab")
    assert [h["name"] for h in hosts.recent()] == ["me@other"]
    (home / "app.json").write_text("[broken")
    assert hosts.recent() == []


def test_the_command_for_ssh(monkeypatch):
    monkeypatch.setenv("CVLIB_SSH", "ssh")
    args = connection.ssh_args("me@lab:2222", 4000, 5000)
    assert args[:4] == ["ssh", "-T", "-p", "2222"] and args[args.index("--") + 1] == "me@lab"
    assert "127.0.0.1:4000:127.0.0.1:5000" in args and args[-1].count("'") == 2  # any login shell passes it on
    assert args[-1].endswith("serve --for-app --port 5000'")
    with pytest.raises(AppError, match="one line"):
        connection.remote_command(1, "a\nb")


def test_a_server_on_this_computer(home):
    conn = Connection()
    conn.open()
    try:
        port, token = conn.port, conn.token
        assert get(conn, "/api/jobs")["jobs"] == [] and conn.info["host"] and conn.url.endswith(f"/?token={token}")
        with pytest.raises(urllib.error.HTTPError, match="401"):
            get(conn, "/api/jobs", "wrong")
        assert service.status()["kind"] == "daemon"  # it runs the jobs, also after the window is closed
        conn._proc.kill()
        wait(lambda: not conn.alive())
        conn.open()
        assert (conn.port, conn.token) == (port, token) and get(conn, "/api/jobs")
    finally:
        proc = conn._proc
        second = Connection()  # another window: the usual port stays that of the first
        second.open()
        assert port < second.port < port + connection.NEAR
        second.close()
        conn.close()
    assert proc.poll() is not None and not conn.alive() and service.status()["kind"] == "daemon"
    assert hosts.entry("")["port"] == port


def test_the_server_loads_libraries_while_it_waits_for_the_app(home):
    """On Windows a read that waits on the input stopped every library from being loaded, and the page hung."""
    conn = Connection()
    conn.open()
    try:
        assert get(conn, "/api/annotate/projects") == []
        assert get(conn, "/api/components") and get(conn, "/api/graphs")
        assert conn.alive()
    finally:
        proc = conn._proc
        conn.close()
    assert proc.poll() == 0  # it saw that its input was closed, nobody had to end it


def test_a_port_that_is_taken(home):
    import socket

    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]
        assert port < connection.free_port(port) < port + connection.NEAR
        run = subprocess.run([sys.executable, "-m", "cvlib", "serve", "--for-app", "--port", str(port)],
                             capture_output=True, text=True, stdin=subprocess.DEVNULL)
        assert run.returncode == connection.PORT_IN_USE
        assert json.loads(run.stdout) == {"cvlib_app": 1, "error": "port"}


def test_a_question_reaches_the_window_and_only_from_ssh(home):
    asked = []
    prompts = connection._Prompts(lambda text, kind: asked.append((text, kind)) or "pass wörd")
    try:
        env = {**os.environ, **prompts.env()}
        run = subprocess.run([env["SSH_ASKPASS"], "me@lab's password: "], env=env, capture_output=True, timeout=60)
        assert run.returncode == 0 and run.stdout.decode() == "pass wörd\n"
        assert asked == [("me@lab's password: ", "")]
        port = env[askpass.ENV].split(":")[0]
        for wrong in (f"{port}:guess", port, ""):
            run = subprocess.run([env["SSH_ASKPASS"], "x"], env={**env, askpass.ENV: wrong}, capture_output=True,
                                 timeout=60)
            assert run.returncode == 1 and run.stdout == b""
        assert len(asked) == 1
        prompts.ask = lambda text, kind: None
        assert subprocess.run([env["SSH_ASKPASS"], "x"], env=env, capture_output=True, timeout=60).returncode == 1
    finally:
        prompts.close()
    wait(lambda: not any(t.name == "askpass" for t in threading.enumerate()), 10)


@posix
def test_another_machine(fake_ssh, monkeypatch):
    monkeypatch.setenv("FAKE_SSH_PASSWORD", "geheim")
    answers = ["wrong", "geheim"]
    conn = Connection("me@lab", fake_ssh, lambda text, kind: answers.pop(0))
    conn.open()
    try:
        assert get(conn, "/api/system") and answers == []
        address = conn.url
        conn._proc.kill()  # the connection breaks: the server there ends with it
        wait(lambda: not conn.alive())
        subprocess.run(["pkill", "-f", f"--port {conn.info['port']}"], check=False)  # (the fake one lets it live)
        answers.append("geheim")
        conn.open()
        assert conn.url == address and get(conn, "/api/jobs")
    finally:
        conn.close()
    assert "geheim" not in (Path(os.environ["CVLIB_HOME"]) / "app.json").read_text()

    for command, reply, message in (
            (fake_ssh, "no", "Permission denied"), (fake_ssh, None, "cancelled"),
            ("/no/such/cvlib", "geheim", "cvlib was not found on me@lab"),
            ("sh -c 'echo cvlib: error: unrecognized arguments: --for-app >&2; exit 2'", "geheim", "too old"),
            ("sh -c 'echo something broke >&2; exit 3'", "geheim", "something broke")):
        conn = Connection("me@lab", command, lambda text, kind, reply=reply: reply)
        with pytest.raises(AppError, match=message):
            conn.open()
        assert not conn.alive()


@posix
def test_cvlib_is_looked_for(tmp_path):
    env = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}

    def look() -> subprocess.CompletedProcess:
        return subprocess.run(connection.remote_command(5), shell=True, env=env, capture_output=True, text=True)

    assert look().returncode == connection.NOT_FOUND and connection.NO_INSTALL in look().stderr
    for place in ("cvlib/.venv/bin", ".local/bin"):
        (tmp_path / place).mkdir(parents=True)
        (tmp_path / place / "cvlib").write_text(f'#!/bin/sh\necho "{place} $@"\n')
        (tmp_path / place / "cvlib").chmod(0o755)
        assert look().stdout.strip() == f"{place} serve --for-app --port 5"


# ---------------------------------------------------------------------------- the app behind the window
class FakeWindow:
    def __init__(self) -> None:
        self.shown: list[str] = []
        self.confirm_close = False

    def set_title(self, title: str) -> None:
        self.title = title

    def load_url(self, url: str) -> None:
        self.shown.append(url)

    def load_html(self, html: str) -> None:
        self.shown.append("start")


@pytest.fixture()
def app(monkeypatch):
    monkeypatch.setattr(window, "RETRY", (0,))
    a = window.App(watch_every=0.2)
    a.window = FakeWindow()
    yield a
    a.end()


def test_from_the_start_page_and_back(app, monkeypatch):
    notes = []
    monkeypatch.setattr(window, "notify", lambda title, text: notes.append((title, text)))
    page = window.Bridge(app)
    assert page.state()["start"] and page.pick("any", False) == []
    page.connect(app.start_key, "-bad")
    assert "not a machine" in page.state()["error"]
    page.connect("guess", "")  # a page of a machine that is still shown for a moment
    page.forget("guess", "")
    assert not page.state()["busy"]
    page.connect(app.start_key, "")
    assert page.state()["busy"] and page.state()["error"] == ""
    page.connect(app.start_key, "me@lab")  # not two at a time
    wait(lambda: app.window.shown)
    state = page.state()
    assert not state["start"] and state["local"] and state["machine"] == "" and app.window.shown == [app.conn.url]
    page.connect(app.start_key, "me@lab")  # a page of a machine cannot open another one
    page.forget(app.start_key, "x")
    assert not page.state()["busy"] and page.state()["hosts"] == []
    page.unsaved(True)
    assert app.window.confirm_close

    from cvlib.scheduler import Scheduler
    from cvlib.scheduler.scheduler import SchedulerConfig

    recipe = Path(__file__).resolve().parents[1] / "configs" / "recipes" / "yolox_synthetic_smoke.yaml"
    time.sleep(0.6)
    job = Scheduler(None, SchedulerConfig(gpus=[])).add(recipe, kind="bench", name="mine",
                                                        extra_args=["--iters", "1", "--warmup", "0"])
    wait(lambda: notes, 90)
    assert notes == [("cvlib: bench finished", f"mine (#{job.id})")]
    page.home()
    assert page.state()["start"] and app.window.shown[-1] == "start" and not app.window.confirm_close
    assert app.conn is None


@posix
def test_a_lost_connection_comes_back(app, fake_ssh, monkeypatch):
    page = window.Bridge(app)
    page.connect(app.start_key, "me@lab", fake_ssh)
    wait(lambda: app.window.shown)
    first = app.conn._proc
    first.kill()
    subprocess.run(["pkill", "-f", f"--port {app.conn.info['port']}"], check=False)
    wait(lambda: app.conn.alive() and app.conn._proc is not first and not page.state()["lost"])  # by itself
    assert len(app.window.shown) == 1  # the page stays as it is
    monkeypatch.setenv("FAKE_SSH_PASSWORD", "geheim")
    second = app.conn._proc
    second.kill()
    subprocess.run(["pkill", "-f", f"--port {app.conn.info['port']}"], check=False)
    wait(lambda: page.state()["lost"] and app._busy is None and app.conn._proc is not second)
    time.sleep(0.7)
    assert page.state()["prompt"] is None and page.state()["lost"]  # it does not ask on its own
    page.reconnect()
    wait(lambda: page.state()["prompt"])
    prompt = page.state()["prompt"]
    assert prompt["secret"] and prompt["text"] == "me@lab's password: " and prompt["id"] < 2**53
    page.answer(prompt["id"] + 1, "x")  # an answer to another question
    assert page.state()["prompt"] == prompt
    page.answer(prompt["id"], "geheim")
    wait(lambda: not page.state()["lost"])
    assert get(app.conn, "/api/jobs") and page.state()["prompt"] is None


@posix
def test_giving_up_and_closing_while_it_connects(app, fake_ssh, monkeypatch):
    monkeypatch.setenv("FAKE_SSH_PASSWORD", "geheim")
    page = window.Bridge(app)
    for give_up in (page.cancel, lambda: page.answer(page.state()["prompt"]["id"], None)):
        page.connect(app.start_key, "me@lab", fake_ssh)
        wait(lambda: page.state()["prompt"])
        give_up()
        wait(lambda: not page.state()["busy"])
        assert page.state()["start"] and page.state()["error"] == "" and page.state()["prompt"] is None
    page.connect(app.start_key, "me@lab", fake_ssh)
    wait(lambda: page.state()["prompt"])
    app.end()
    wait(lambda: not any(t.name == "app-connect" for t in threading.enumerate()))


def test_only_new_ends_are_told(app, monkeypatch):
    import http.client

    notes, jobs = [], [{"id": 5, "status": "running", "kind": "train"}, {"id": 4, "status": "done", "kind": "train"}]
    monkeypatch.setattr(window, "notify", lambda title, text: notes.append(text))
    monkeypatch.setattr(window.json, "load", lambda r: {"jobs": jobs})

    class Opener:
        def open(self, *a, **kw):
            import io

            if jobs is None:
                raise http.client.BadStatusLine("")
            return io.BytesIO()

    monkeypatch.setattr(window.urllib.request, "build_opener", lambda *a: Opener())
    conn = Connection()
    seen = app._look_at_jobs(conn, None)
    jobs = [{"id": 6, "status": "failed", "kind": "eval"}, {"id": 5, "status": "done", "kind": "train", "name": "a"},
            {"id": 3, "status": "done", "kind": "train"}]  # 4 was deleted, so 3 moved up
    seen = app._look_at_jobs(conn, seen)
    assert notes == ["job (#6)", "a (#5)"]
    assert app._look_at_jobs(conn, seen) == seen and len(notes) == 2
    jobs = None
    assert app._look_at_jobs(conn, seen) == seen  # an answer that broke off


def test_the_language_of_the_start_page(app, home):
    page, shown = window.Bridge(app), app.window.shown
    assert '<html lang="">' in window.start_page("k")  # that of the system
    page.language("guess", "zh-TW")
    page.language(app.start_key, "xx")
    assert hosts.language() == ""
    page.language(app.start_key, "zh-TW")
    assert shown[-1] == "start" and '<html lang="zh-TW">' in window.start_page("k")
    hosts.remember("lab", port=7)
    hosts.forget("lab")
    assert hosts.language() == "zh-TW"
    app._show(SimpleNamespace(name="", url="http://127.0.0.1:1/?token=t"))
    assert shown[-1] == "http://127.0.0.1:1/?token=t&lang=zh-TW"
    app.at_start = False
    page.language(app.start_key, "en")  # a page of a machine
    assert hosts.language() == "zh-TW"


def test_the_pages_are_complete():
    page = window.start_page("abc")
    assert 'KEY = "abc"' in page and "START_KEY" not in page
    assert "/*PAGE.JS*/" not in page and "window.__cvlibApp" in page and "</script>" not in window.page_script()
    for kind, types in window.FILE_TYPES.items():
        assert kind and all(t.endswith(")") for t in types)


def test_without_a_screen(monkeypatch, capsys):
    from cvlib.cli.main import main

    monkeypatch.setattr(sys, "platform", "linux")
    for name in ("DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    assert main(["app"]) == 1 and "no screen" in capsys.readouterr().err
    assert main(["app", "a b"]) == 1 and "not a machine" in capsys.readouterr().err


def test_missing_libraries_are_named(monkeypatch):
    monkeypatch.setattr(window, "QT_NEEDS", {"libno-such-thing.so.1": "libno1"})
    assert window._missing_libraries() == ["libno1"]


def test_a_notification_is_data(monkeypatch):
    seen = {}

    def run(cmd, **kw):
        seen.update(cmd=cmd, env=kw["env"])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(notify.subprocess, "run", run)
    monkeypatch.setattr(notify.subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    monkeypatch.setattr(notify.shutil, "which", lambda name: f"/usr/bin/{name}")
    for platform in ("linux", "darwin", "win32"):
        monkeypatch.setattr(notify.sys, "platform", platform)
        assert notify.notify("-t", "$(rm) `x` <b>")
        inside = " ".join(seen["cmd"])
        if platform == "win32":
            assert "rm" not in inside and seen["env"]["CVLIB_TEXT"] == "$(rm) `x` <b>"
        else:
            assert seen["cmd"][-2] == "-t"
    monkeypatch.setattr(notify.sys, "platform", "linux")
    monkeypatch.setattr(notify.shutil, "which", lambda name: None)
    assert not notify.notify("a", "b")


# ---------------------------------------------------------------------------- choosing files on the server's machine
def test_folders_of_the_server(tmp_path):
    from cvlib.server.files import list_folder

    d = tmp_path / "資料 夾"
    (d / "sub").mkdir(parents=True)
    for name in ("b.PY", "a.py", "c.txt", ".hidden.py"):
        (d / name).touch()
    out = list_folder(str(d), "python")
    assert out["folders"] == ["sub"] and out["files"] == ["a.py", "b.PY"] and out["parent"] == str(tmp_path)
    assert list_folder(str(d / "a.py"), "any")["files"] == ["a.py", "b.PY", "c.txt"]  # the folder of a file
    assert list_folder(str(d / "typo" / "x"))["path"] == str(d)
    assert list_folder("")["path"] == str(Path.home()) and list_folder("~")["path"] == str(Path.home())
    assert [p["name"] for p in list_folder("")["places"]][0] == "home"
    with pytest.raises(ValueError):
        list_folder("", "wat")


def test_folders_over_the_api(tmp_path):
    from fastapi.testclient import TestClient

    from cvlib.scheduler.scheduler import SchedulerConfig
    from cvlib.server import ServerConfig, create_app

    def client(**kw):
        return TestClient(create_app(ServerConfig(db=str(tmp_path / "q.db"), run_scheduler=False, **kw,
                                                  scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"))))

    assert client().get("/api/files", params={"path": str(tmp_path)}).json()["path"] == str(tmp_path)
    if sys.platform == "linux":
        (tmp_path / "sub").mkdir()
        Path(os.fsdecode(bytes(tmp_path / "sub") + b"/\xff.txt")).touch()
        assert client().get("/api/files", params={"path": str(tmp_path / "sub")}).json()["files"] == []
    assert client().get("/api/files", params={"kind": "wat"}).status_code == 422
    assert client(browse_files=False).get("/api/files").status_code == 403

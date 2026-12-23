"""The installer, with a stand-in for uv: no download, no real environment (CI installs the real wheel)."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cvlib import home, selfinstall
from cvlib.catalog import config_id, find_recipe
from cvlib.selfinstall import InstallError, State

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def place(tmp_path, monkeypatch):
    """An empty user account and a uv that makes empty environments."""
    calls: list[tuple[str, ...]] = []

    def uv(root, *args):
        calls.append(args)
        if fail and fail[0] in args:
            raise InstallError("uv failed")
        if args[0] == "venv":
            env = Path(args[-1])
            site = env / ("Lib" if selfinstall.WINDOWS else "lib/python3.12") / "site-packages"
            (site / "cvlib" / "share" / "configs" / "recipes").mkdir(parents=True)
            (site / "cvlib" / "share" / "configs" / "recipes" / "a.yaml").write_text("{}")

    fail: list[str] = []
    monkeypatch.setenv("CVLIB_INSTALL_DIR", str(tmp_path / "app"))
    monkeypatch.setenv("CVLIB_BIN_DIR", str(tmp_path / "bin"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setattr(selfinstall, "uv", uv)
    monkeypatch.setattr(selfinstall, "check", lambda root, env: None)
    monkeypatch.setattr(selfinstall, "in_use", lambda folder: False)
    monkeypatch.setattr(selfinstall, "user_path", lambda folder, add: None)
    if selfinstall.WINDOWS:
        monkeypatch.setattr(selfinstall, "shortcut", lambda root, state: None)
    selfinstall_calls = calls
    return tmp_path, selfinstall_calls, fail


def publish(tmp_path, monkeypatch, version, sha=None):
    folder = tmp_path / "rel" / "latest" / "download"
    folder.mkdir(parents=True, exist_ok=True)
    wheel = folder / f"cvlib-{version}-py3-none-any.whl"
    wheel.write_bytes(version.encode())
    (folder / "latest.json").write_text(json.dumps({
        "version": version, "wheel": wheel.name, "sha256": sha or hashlib.sha256(wheel.read_bytes()).hexdigest()}))
    monkeypatch.setenv("CVLIB_RELEASES", (tmp_path / "rel").as_uri())


def gone(path):
    """On Windows the last files are deleted after the program has ended."""
    end = time.time() + 30
    while path.exists() and time.time() < end:
        time.sleep(.2)
    return not path.exists()


def quiet(text):
    pass


def test_install_update_remove(place, monkeypatch):
    tmp, calls, _ = place
    root = selfinstall.default_root()
    publish(tmp, monkeypatch, "1.0")
    state = selfinstall.install(root, ["server", "app"], "cpu", None, None, quiet)
    assert (state.version, state.env) == ("1.0", 1) and selfinstall.read_state(root) == state
    launcher = selfinstall.launcher(root)
    assert (r"envs\1\Scripts" if selfinstall.WINDOWS else str(root / "envs" / "1")) in launcher.read_text()
    if not selfinstall.WINDOWS:
        assert os.access(launcher, os.X_OK)
        assert f'Exec="{launcher}" app' in selfinstall.desktop_file().read_text() or sys.platform == "darwin"
    assert ("--torch-backend", "cpu") == calls[1][4:6] and calls[1][6].startswith("cvlib[server,app] @ file:")
    selfinstall.add(root, state, ["timm>=1", "einops"])
    selfinstall.drop(root, state, ["einops"])
    assert not selfinstall.update(root, state, say=quiet)  # the newest already
    publish(tmp, monkeypatch, "1.1")
    assert selfinstall.update(root, state, say=quiet)
    assert "timm>=1" in calls[-1] and (state.version, state.env, state.packages) == ("1.1", 2, ["timm>=1"])
    assert [p.name for p in (root / "envs").iterdir()] == ["2"]
    assert (root / "share" / "1" / "configs" / "recipes" / "a.yaml").is_file()  # jobs of 1.0 still find it
    assert selfinstall.kept_wheel(root, "1.1") and not selfinstall.kept_wheel(root, "1.0")
    again = selfinstall.install(root, ["server"], "cpu", None, None, quiet)  # a repair keeps the packages
    assert again.packages == ["timm>=1"] and again.env == 3
    assert selfinstall.uninstall(root) == [] and gone(launcher) and gone(root)
    with pytest.raises(InstallError, match="no cvlib installation"):
        selfinstall.uninstall(root)


@pytest.mark.parametrize("step", ["venv", "pip"])
def test_a_failed_update_changes_nothing(place, monkeypatch, step):
    tmp, _, fail = place
    root = selfinstall.default_root()
    publish(tmp, monkeypatch, "1.0")
    state = selfinstall.install(root, ["server"], "auto", None, None, quiet)
    before = selfinstall.launcher(root).read_text(), (root / "install.json").read_text()
    publish(tmp, monkeypatch, "1.1")
    fail.append(step)
    with pytest.raises(InstallError):
        selfinstall.update(root, state, say=quiet)
    assert before == (selfinstall.launcher(root).read_text(), (root / "install.json").read_text())
    assert [p.name for p in (root / "envs").iterdir()] == ["1"]
    fail.clear()
    publish(tmp, monkeypatch, "1.1", sha="0" * 64)
    with pytest.raises(InstallError, match="checksum"):
        selfinstall.update(root, state, say=quiet)
    monkeypatch.setenv("CVLIB_RELEASES", (tmp / "nowhere").as_uri())
    with pytest.raises(InstallError, match="cannot download"):
        selfinstall.update(root, state, say=quiet)


def test_nothing_foreign_is_touched(place, monkeypatch):
    tmp, _, _ = place
    root = selfinstall.default_root()
    publish(tmp, monkeypatch, "1.0")
    root.mkdir()
    (root / "thesis.txt").write_text("x")
    with pytest.raises(InstallError, match="other files"):
        selfinstall.install(root, [], "auto", None, None, quiet)
    (root / "thesis.txt").unlink()
    if not selfinstall.WINDOWS:
        other = selfinstall.launcher(root)
        other.parent.mkdir()
        other.write_text("#!/bin/sh\n")
        with pytest.raises(InstallError, match="another installation"):
            selfinstall.install(root, [], "auto", None, None, quiet)
        other.unlink()
    selfinstall.install(root, [], "auto", None, None, quiet)
    (root / "notes.txt").write_text("mine")
    selfinstall.uninstall(root)
    assert gone(root / "bin")
    assert [p.name for p in root.iterdir()] == ["notes.txt"]


def test_open_programs_are_found(tmp_path):
    program = tmp_path / "envs" / "1" / "run.py"
    program.parent.mkdir(parents=True)
    program.write_text("import time; print('up', flush=True); time.sleep(60)")
    assert not selfinstall.in_use(tmp_path / "envs" / "1")
    p = subprocess.Popen([sys.executable, str(program)], stdout=subprocess.PIPE)
    try:
        p.stdout.readline()
        assert selfinstall.in_use(tmp_path / "envs" / "1") and selfinstall.in_use(tmp_path / "envs", others=True)
        assert not selfinstall.in_use(tmp_path / "envs" / "11")
    finally:
        p.kill()
        p.wait()


def test_package_names():
    for good in ("timm", "timm>=1", "a_b[c,d]==1.0.*", "x >= 1, < 2"):
        assert selfinstall.requirement(good) == good
    for bad in ("", "-r x", "--index-url=x", "../x", "git+https://x", "a b", "a;b", "a @ file:///x",
                "torch==1", "cvlib", "/etc", "a\nb"):
        with pytest.raises(InstallError):
            selfinstall.requirement(bad)
    assert selfinstall.base_name("My_Pkg[x]>=1") == "my-pkg"


def test_recipes_of_an_installation(tmp_path, monkeypatch):
    assert home.share_dir() == ROOT  # a working copy
    for n in ("1", "2"):
        (tmp_path / "share" / n / "configs" / "recipes").mkdir(parents=True)
        (tmp_path / "share" / n / "configs" / "recipes" / "a.yaml").write_text("{}")
    monkeypatch.setattr(home, "__file__", str(tmp_path / "envs" / "2" / "lib" / "cvlib" / "home.py"))
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "envs" / "2"))
    assert home.share_dir() == tmp_path / "share" / "2"
    assert find_recipe("a") == tmp_path / "share" / "2" / "configs" / "recipes" / "a.yaml"
    old = tmp_path / "share" / "1" / "configs" / "recipes" / "a.yaml"
    assert config_id(old) == "builtin/recipes/a.yaml" and config_id(tmp_path / "share" / "1") is None
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    assert home.share_dir() == tmp_path / "envs" / "2" / "lib" / "cvlib" / "share"


def test_the_installer_needs_nothing_else():
    """It runs before cvlib exists."""
    r = subprocess.run([sys.executable, "-I", "-S", str(ROOT / "cvlib" / "selfinstall.py"), "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "--torch" in r.stdout, r.stderr


def test_output_that_knows_no_chinese(tmp_path):
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "CVLIB_HOME": str(tmp_path / "小明")}
    r = subprocess.run([sys.executable, "-m", "cvlib", "self"], env=env, capture_output=True)
    assert r.returncode == 0 and rb"\u5c0f\u660e" in r.stdout, r.stderr


def test_self_command_outside_an_installation(capsys):
    from cvlib.cli.main import main

    assert main(["self", "info"]) == 0 and "Not set up by the installer" in capsys.readouterr().out
    assert main(["self", "update"]) == 2 and "git, uv or pip" in capsys.readouterr().err


def test_over_http(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from cvlib.server import ServerConfig, create_app
    from cvlib.server import install_api as api

    ran = []

    class Done:
        returncode, stdout = 1, b"no such package"

    def run(cmd, **kw):
        ran.append(cmd[3:])
        return Done()

    with TestClient(create_app(ServerConfig(db=str(tmp_path / "q.db"), run_scheduler=False))) as c:
        assert c.get("/api/install").json()["managed"] is False
        assert c.post("/api/install", json={"action": "update"}).status_code == 409
        monkeypatch.setattr(selfinstall, "current_root", lambda: tmp_path)
        monkeypatch.setattr(selfinstall, "read_state", lambda root: State("9.9", 2, packages=["timm"]))
        monkeypatch.setattr(api.subprocess, "run", run)
        got = c.get("/api/install").json()
        assert got["managed"] and got["installed"] == "9.9" != got["version"] and got["packages"] == ["timm"]
        assert c.post("/api/install", json={"action": "add", "package": "--index-url=x"}).status_code == 422
        assert c.post("/api/install", json={"action": "add", "package": "einops"}).status_code == 202
        end = time.time() + 10
        while (got := c.get("/api/install").json())["busy"] and time.time() < end:
            time.sleep(.02)
        assert got["result"] == {"action": "add", "ok": False, "text": "no such package"}
        assert ran == [["self", "add", "einops"]]
        monkeypatch.setattr(api, "enabled", lambda: False)
        assert c.post("/api/install", json={"action": "add", "package": "einops"}).status_code == 403

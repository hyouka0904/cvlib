#!/usr/bin/env python3
"""Start, check, drive and stop one disposable cvlib for a verification run. Run it from anywhere.

    control.py up RUN [--models]        server, scheduler, practice files and a browser of its own
    control.py doctor RUN               read-only: is this instance worth driving?
    control.py browser RUN COMMAND …    one step in the browser (browser.mjs --help)
    control.py cli RUN -- ARGS …        `cvlib ARGS …` on the data of this run; {home} is its folder
    control.py tui RUN start|send|show|stop …   the terminal interface in its own tmux
    control.py down RUN                 stop what `up` started and delete its data; the evidence stays

Evidence goes to runs/verify/RUN/ (ignored by git): steps.jsonl has every browser and CLI step.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PYTHON = ROOT / ".venv" / "bin" / "python"
WEB = ROOT / "web"
BUNDLE = ROOT / "cvlib" / "server" / "static" / "index.html"


def evidence(run: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][\w.-]*", run):
        raise SystemExit(f"a run name has letters, digits, '.', '_' and '-': {run!r}")
    return ROOT / "runs" / "verify" / run


def load(run: str) -> dict:
    f = evidence(run) / "state.json"
    if not f.exists():
        raise SystemExit(f"there is no run {run!r}: control.py up {run}")
    state = json.loads(f.read_text())
    if state.get("stopped"):
        raise SystemExit(f"run {run!r} was stopped; its evidence is in {evidence(run)}")
    return state


def save(run: str, state: dict) -> None:
    f = evidence(run) / "state.json"
    f.write_text(json.dumps(state, indent=1))
    f.chmod(0o600)  # it holds the key of the throw-away server


def newest(*folders: Path) -> float:
    files = (p for d in folders for p in ([d] if d.is_file() else d.rglob("*")))
    return max((p.stat().st_mtime for p in files if p.is_file() and "__pycache__" not in p.parts), default=0)


def bundle_is_old() -> bool:
    sources = newest(WEB / "src", WEB / "index.html", WEB / "package.json", WEB / "vite.config.ts")
    return not BUNDLE.exists() or BUNDLE.stat().st_mtime < sources


def ours(pid: int | None, mark: str) -> bool:
    """Whether ``pid`` still is the process this run started: a number can be used again."""
    if not pid:
        return False
    got = subprocess.run(["ps", "-ww", "-p", str(pid), "-o", "stat=,args="], capture_output=True, text=True).stdout
    return mark in got and not got.lstrip().startswith("Z")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(state: dict, path: str, key: bool = True) -> tuple[int, str]:
    headers = {"Authorization": f"Bearer {state['token']}"} if key else {}
    req = urllib.request.Request(f"http://127.0.0.1:{state['port']}{path}", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, ""
    except OSError as e:
        return 0, str(e)


def env_of(state: dict) -> dict[str, str]:
    return {**os.environ, "CVLIB_HOME": state["home"], "CUDA_VISIBLE_DEVICES": "", "LANG": "C.UTF-8"}


def usable(state: dict) -> bool:
    """The API works and the scheduler has said that it runs, not only that a port answers."""
    code, text = get(state, "/api/system")
    return (code == 200 and bool(json.loads(text)["scheduler"]["running"])
            and get(state, "/api/annotate/projects")[0] == 200)


def up(run: str, models: bool) -> int:
    out = evidence(run)
    if out.exists():
        raise SystemExit(f"{out} exists: take another run name, evidence is never overwritten")
    for need, how in ((PYTHON, "uv sync --extra dev --extra server --extra export --extra tui"),
                      (WEB / "node_modules", "npm ci, in web/")):
        if not need.exists():
            raise SystemExit(f"{need} is missing: {how}")
    if bundle_is_old():
        print("the built GUI is older than web/src: npm run build", flush=True)
        subprocess.run(["npm", "run", "build", "--silent"], cwd=WEB, check=True, stdout=subprocess.DEVNULL)
    out.mkdir(parents=True)
    home = tempfile.mkdtemp(prefix=f"cvlib-verify-{run}-")
    state = {"run": run, "home": home, "port": free_port(), "token": secrets.token_urlsafe(16), "models": models,
             "started": time.time(), "evidence": str(out),
             "revision": subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True,
                                        text=True).stdout.strip()}
    save(run, state)
    cmd = [str(PYTHON), str(ROOT / "scripts" / "e2e_home.py"), home, "--port", str(state["port"]),
           "--token", state["token"], *([] if models else ["--no-models"])]
    log_file = out / "server.log"
    with log_file.open("wb") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=log, stdin=subprocess.DEVNULL, env=env_of(state), cwd=ROOT,
                             start_new_session=True)
    state["server"] = p.pid
    save(run, state)
    try:
        end = time.time() + (600 if models else 180)
        while not usable(state):
            if p.poll() is not None or time.time() > end:
                raise SystemExit(f"the server did not start:\n{log_file.read_text(errors='replace')[-3000:]}")
            time.sleep(0.5)
        subprocess.run(["node", str(HERE / "browser.mjs"), str(out / "state.json"), "start"], check=True)
    except BaseException:
        down(run)
        raise
    print(f"ready: http://127.0.0.1:{state['port']}  home {home}  evidence {out}")
    return doctor(run)


def doctor(run: str) -> int:
    state, bad = load(run), 0

    def check(ok: bool, text: str) -> None:
        nonlocal bad
        bad += not ok
        print(("ok   " if ok else "BAD  ") + text)

    check(ours(state.get("server"), state["home"]), f"the server process {state.get('server')} is the one of this run")
    code, text = get(state, "/api/system")
    info = json.loads(text) if code == 200 else {}
    check(code == 200, f"port {state['port']} answers with the key of this run (HTTP {code})")
    check(get(state, "/api/annotate/projects", key=False)[0] == 401, "and refuses a request without a key")
    check(bool(info.get("scheduler", {}).get("running")), "the scheduler runs")
    check(not changed_since(state), "the server runs the present Python code")
    check(not bundle_is_old(), "the GUI is built from the present web/src")
    pid = state.get("browser")
    check(ours(pid, state["home"]), f"the browser process {pid} is the one of this run")
    print(f"     revision {state['revision']}, models {'yes' if state['models'] else 'no'}")
    return 1 if bad else 0


def changed_since(state: dict) -> bool:
    return any(p.stat().st_mtime > state["started"] for p in (ROOT / "cvlib").rglob("*.py"))


def note(state: dict, **step: object) -> None:
    with (Path(state["evidence"]) / "steps.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": time.strftime("%H:%M:%S"), **step}, ensure_ascii=False) + "\n")


def cli(run: str, args: list[str]) -> int:
    state = load(run)
    args = [a.replace("{home}", state["home"]) for a in (args[1:] if args[:1] == ["--"] else args)]
    r = subprocess.run([str(PYTHON), "-m", "cvlib", *args], env=env_of(state), cwd=ROOT, capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    note(state, cli=["cvlib", *args], exit=r.returncode, stdout=r.stdout[-4000:], stderr=r.stderr[-4000:])
    return r.returncode


def tui(run: str, action: str, args: list[str]) -> int:
    state = load(run)
    tmux = ["tmux", "-L", f"cvlib-verify-{run}", "-f", "/dev/null"]
    if action == "start":
        env = " ".join(f"{k}={shlex.quote(v)}" for k, v in (("CVLIB_HOME", state["home"]), ("CUDA_VISIBLE_DEVICES", ""),
                                                          ("LANG", "C.UTF-8")))
        return subprocess.run([*tmux, "-u", "new-session", "-d", "-s", "tui", "-x", "160", "-y", "48", "-c", str(ROOT),
                               f"env {env} {shlex.quote(str(PYTHON))} -m cvlib"]).returncode
    if action == "send":  # tmux key names (Enter, Escape, Down, Tab); anything else is typed as it is
        code = 0
        for a in args:
            named = re.fullmatch(r"Enter|Escape|Tab|Space|BSpace|Up|Down|Left|Right|PgUp|PgDn|C-.", a)
            code |= subprocess.run([*tmux, "send-keys", "-t", "tui", *([] if named else ["-l"]), "--", a]).returncode
            time.sleep(0.3)
        note(state, tui=args, exit=code)
        return code
    if action == "show":  # optionally: wait up to 60 s for a text, then print the screen
        end = time.time() + 60
        while True:
            r = subprocess.run([*tmux, "capture-pane", "-p", "-t", "tui"], capture_output=True, text=True)
            found = not args or args[0] in r.stdout
            if r.returncode or found or time.time() > end:
                break
            time.sleep(0.5)
        print(r.stdout.rstrip() or r.stderr.rstrip())
        note(state, tui_screen=r.stdout.rstrip(), waited_for=args[:1], found=found)
        if not found:
            print(f"the text {args[0]!r} did not appear", file=sys.stderr)
        return r.returncode or int(not found)
    return subprocess.run([*tmux, "kill-server"], stderr=subprocess.DEVNULL).returncode


def end(pid: int | None, mark: str, wait: float) -> bool:
    if not ours(pid, mark):
        return True
    os.kill(pid, signal.SIGTERM)
    stop = time.time() + wait
    while ours(pid, mark) and time.time() < stop:
        time.sleep(0.2)
    return not ours(pid, mark)


def down(run: str) -> int:
    state = load(run)
    home = state["home"]
    if shutil.which("tmux"):
        tui(run, "stop", [])
    left = [name for name in ("browser", "server") if not end(state.get(name), home, 45)]
    # the scheduler's service ends with the server; this is for a server that crashed
    subprocess.run([str(PYTHON), "-m", "cvlib", "daemon", "stop"], env=env_of(state), cwd=ROOT, capture_output=True)
    if left:
        print(f"still running: {', '.join(f'{n} {state[n]}' for n in left)}; {home} is kept", file=sys.stderr)
        return 1
    if Path(home).name.startswith("cvlib-verify-"):
        shutil.rmtree(home, ignore_errors=True)
    save(run, {**state, "token": None, "stopped": time.time()})
    print(f"stopped, {home} deleted; evidence: {state['evidence']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["up", "doctor", "browser", "cli", "tui", "down"])
    ap.add_argument("run")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.action == "up":
        if a.args not in ([], ["--models"]):
            ap.error(f"unknown: {a.args}")
        return up(a.run, bool(a.args))
    if a.action == "browser":
        load(a.run)
        state_file = evidence(a.run) / "state.json"
        return subprocess.run(["node", str(HERE / "browser.mjs"), str(state_file), *a.args]).returncode
    if a.action == "cli":
        return cli(a.run, a.args)
    if a.action == "tui":
        if not a.args or a.args[0] not in ("start", "send", "show", "stop"):
            ap.error("tui RUN start | send KEY … | show [TEXT] | stop")
        return tui(a.run, a.args[0], a.args[1:])
    return {"doctor": doctor, "down": down}[a.action](a.run)


if __name__ == "__main__":
    raise SystemExit(main())

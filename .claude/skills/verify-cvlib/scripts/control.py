#!/usr/bin/env python3
"""Start, check, drive and stop one disposable cvlib for a verification run. Run it from anywhere.

    control.py up RUN [--models]        server, scheduler, practice files and a browser of its own
    control.py doctor RUN               read-only: is this instance worth driving?
    control.py browser RUN COMMAND …    one step in the browser (browser.mjs --help)
    control.py cli RUN [--has TEXT] [--fails] -- ARGS …
                                        `cvlib ARGS …` on the data of this run; {home} is its folder
    control.py tui RUN start|send|show|stop …   the terminal interface (tmux, or a console window on Windows)
    control.py down RUN                 stop what `up` started and delete its data; the evidence stays

    control.py replay [--jobs N] FEATURE …|all
                                        the `bash` blocks of features/FEATURE.md, each in a run of its own

Evidence goes to runs/verify/RUN/ (ignored by git): steps.jsonl has every browser and CLI step.
Linux, macOS and Windows.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WINDOWS = sys.platform == "win32"
PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")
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


def process(pid: int | None, mark: str):
    """The process ``pid`` if it still is the one this run started: a number can be used again."""
    import psutil

    with contextlib.suppress(psutil.Error, TypeError, ValueError):
        p = psutil.Process(pid) if pid else None
        if p and p.status() != psutil.STATUS_ZOMBIE and any(mark in a for a in p.cmdline()):
            return p
    return None


def build() -> None:
    print("the built GUI is older than web/src: npm run build", flush=True)
    npm = shutil.which("npm") or "npm"
    subprocess.run([npm, "run", "build", "--silent"], cwd=WEB, check=True, stdout=subprocess.DEVNULL)


def ours(pid: int | None, mark: str) -> bool:
    return process(pid, mark) is not None


def end(p) -> bool:
    """End a process with its children."""
    import psutil

    tree = [p] if p else []
    with contextlib.suppress(psutil.Error, AttributeError):
        tree += p.children(recursive=True)
    for step in ("terminate", "kill"):
        for x in tree:
            with contextlib.suppress(psutil.Error):
                getattr(x, step)()
        tree = psutil.wait_procs(tree, timeout=10)[1]
    return not tree


def apart() -> dict:
    """The process goes on when this script ends."""
    if WINDOWS:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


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
    return {**os.environ, "CVLIB_HOME": state["home"], "CUDA_VISIBLE_DEVICES": "", "LANG": "C.UTF-8",
            "PYTHONIOENCODING": "utf-8"}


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
        build()
    out.mkdir(parents=True)
    home = tempfile.mkdtemp(prefix=f"cvlib-verify-{run}-")
    state = {"run": run, "home": home, "port": free_port(), "token": secrets.token_hex(16), "models": models,
             "started": time.time(), "evidence": str(out),
             "revision": subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True,
                                        text=True).stdout.strip()}
    save(run, state)
    cmd = [str(PYTHON), str(ROOT / "scripts" / "e2e_home.py"), home, "--port", str(state["port"]),
           "--token", state["token"], *([] if models else ["--no-models"])]
    log_file = out / "server.log"
    with log_file.open("wb") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=log, stdin=subprocess.DEVNULL, env=env_of(state), cwd=ROOT,
                             **apart())
    state["server"] = p.pid
    save(run, state)
    try:
        end = time.time() + (600 if models else 180)
        while not usable(state):
            if p.poll() is not None or time.time() > end:
                logs = [log_file, *Path(home).glob("*.log"), *Path(home).glob("*/*.log")]
                raise SystemExit("\n".join([
                    "the server did not start", f"/api/system: {get(state, '/api/system')}",
                    f"/api/annotate/projects: {get(state, '/api/annotate/projects')}",
                    *(f"--- {p.name}\n{p.read_text(errors='replace')[-2000:]}" for p in logs)]))
            time.sleep(0.5)
        subprocess.run(["node", str(HERE / "browser.mjs"), str(out / "state.json"), "start"], check=True)
    except BaseException:
        down(run)
        raise
    print(f"===== {run}  http://127.0.0.1:{state['port']}  home {home}  evidence {out}")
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
    for who, b in state.get("browsers", {"me": {"pid": None}}).items():
        check(ours(b["pid"], state["home"]), f"the browser process {b['pid']} ({who}) is the one of this run")
    print(f"     revision {state['revision']}, models {'yes' if state['models'] else 'no'}")
    return 1 if bad else 0


def changed_since(state: dict) -> bool:
    return any(p.stat().st_mtime > state["started"] for p in (ROOT / "cvlib").rglob("*.py"))


def note(state: dict, **step: object) -> None:
    with (Path(state["evidence"]) / "steps.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": time.strftime("%H:%M:%S"), **step}, ensure_ascii=False) + "\n")


def cli(run: str, args: list[str]) -> int:
    state, text, fails = load(run), None, False
    while args and args[0] != "--":
        if args[0] == "--has" and len(args) > 1:
            text, args = args[1], args[2:]
        elif args[0] == "--fails":  # wrong input: a message and an exit code, not a traceback
            fails, args = True, args[1:]
        else:
            raise SystemExit("cli RUN [--has TEXT] [--fails] -- ARGS …")
    args = [a.replace("{home}", state["home"]) for a in args[1:]]
    r = subprocess.run([str(PYTHON), "-m", "cvlib", *args], env=env_of(state), cwd=ROOT, capture_output=True,
                       encoding="utf-8", errors="replace")
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    wrong = []
    if text and text not in r.stdout + r.stderr:
        wrong.append(f"the output has no {text!r}")
    if fails and (not r.returncode or "Traceback" in r.stderr):
        wrong.append("a plain error message was expected")
    note(state, cli=["cvlib", *args], exit=r.returncode, stdout=r.stdout[-4000:], stderr=r.stderr[-4000:], wrong=wrong)
    for w in wrong:
        print(f"FAILED: {w}", file=sys.stderr)
    return 1 if wrong else 0 if fails else r.returncode


TUI_READY = "Type / for the commands"  # keys sent before the command line is there are lost
KEYS = r"Enter|Escape|Tab|Space|BSpace|Up|Down|Left|Right|PgUp|PgDn|C-."


def tui(run: str, action: str, args: list[str]) -> int:
    state = load(run)
    tmux = ["tmux", "-L", f"cvlib-verify-{run}", "-f", "/dev/null"]
    console = [sys.executable, str(HERE / "winconsole.py"), str(state.get("console"))]

    def screen() -> tuple[int, str]:
        cmd = [*console, "show"] if WINDOWS else [*tmux, "capture-pane", "-p", "-t", "tui"]
        r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
        return r.returncode, (r.stdout if r.returncode == 0 else r.stderr).rstrip()

    if action == "start":
        if WINDOWS:
            p = subprocess.Popen(f'cmd /c "mode con: cols=160 lines=48 & "{PYTHON}" -m cvlib"', env=env_of(state),
                                 cwd=ROOT, creationflags=subprocess.CREATE_NEW_CONSOLE)
            save(run, {**state, "console": p.pid})
            return tui(run, "show", [TUI_READY])
        if not shutil.which("tmux"):
            raise SystemExit("tmux is missing: install it with the system's package manager")
        env = " ".join(f"{k}={shlex.quote(env_of(state)[k])}" for k in ("CVLIB_HOME", "CUDA_VISIBLE_DEVICES", "LANG"))
        code = subprocess.run([*tmux, "-u", "new-session", "-d", "-s", "tui", "-x", "160", "-y", "48", "-c", str(ROOT),
                               f"env {env} {shlex.quote(str(PYTHON))} -m cvlib"]).returncode
        return code or tui(run, "show", [TUI_READY])
    if action == "send":  # names of keys; anything else is typed as it is
        code = 0
        for a in args:
            literal = [] if re.fullmatch(KEYS, a) else ["-l"]
            code |= subprocess.run([*console, "send", a] if WINDOWS else
                                   [*tmux, "send-keys", "-t", "tui", *literal, "--", a]).returncode
            time.sleep(0.3)
        note(state, tui=args, exit=code)
        return code
    if action == "show":  # optionally: wait up to 60 s for a text, then print the screen
        stop = time.time() + 60
        while True:
            code, text = screen()
            found = not args or args[0] in text
            if found or time.time() > stop:
                break
            time.sleep(0.5)
        print(text)
        note(state, tui_screen=text, waited_for=args[:1], found=found)
        if not found:
            print(f"FAILED: the text {args[0]!r} did not appear", file=sys.stderr)
        return code or int(not found)
    if not WINDOWS:
        return subprocess.run([*tmux, "kill-server"], stderr=subprocess.DEVNULL).returncode
    import psutil

    with contextlib.suppress(psutil.Error, KeyError):
        p = psutil.Process(state["console"])
        if any("mode con" in a for a in p.cmdline()):
            end(p)
    return 0


def down(run: str) -> int:
    import psutil

    state = load(run)
    home = Path(state["home"])
    if WINDOWS or shutil.which("tmux"):
        tui(run, "stop", [])
    for b in state.get("browsers", {}).values():
        end(process(b["pid"], str(home)))
    if server := process(state.get("server"), str(home)):
        (home / "stop").touch()  # scripts/e2e_home.py then ends its server and the scheduler's service
        with contextlib.suppress(psutil.TimeoutExpired):
            server.wait(45)
        end(process(state["server"], str(home)))
    # after a server that crashed: its service, and whatever else works on this run's folder
    subprocess.run([str(PYTHON), "-m", "cvlib", "daemon", "stop"], env=env_of(state), cwd=ROOT, capture_output=True)
    left = [p for p in psutil.process_iter() if p.pid != os.getpid() and process(p.pid, str(home))]
    if not all([end(p) for p in left]):
        print(f"something of this run does not stop; {home} is kept", file=sys.stderr)
        return 1
    for _ in range(20):  # Windows gives files free a moment after their process ended
        if home.name.startswith("cvlib-verify-"):
            shutil.rmtree(home, ignore_errors=True)
        if not home.exists():
            break
        time.sleep(0.5)
    save(run, {**state, "token": None, "stopped": time.time()})
    print(f"stopped, {home} {'could not be deleted' if home.exists() else 'deleted'}; evidence: {state['evidence']}")
    return int(home.exists())


def features() -> list[str]:
    return sorted(p.stem for p in (HERE.parent / "features").glob("*.md") if p.stem != "README")


def steps_of(text: str) -> list[str]:
    """The commands of the ``bash`` blocks. ``sh`` blocks need something that a fresh run does not have."""
    blocks = re.findall(r"^( *)```bash\n(.*?)^\1```", text, re.S | re.M)
    return [s for _, b in blocks for line in b.splitlines() if (s := line.strip()) and not s.startswith("#")]


def replay(feature: str) -> int:
    text = (HERE.parent / "features" / f"{feature}.md").read_text(encoding="utf-8")
    run = f"replay-{feature}-{time.strftime('%m%d-%H%M%S')}"
    begun = time.time()
    try:
        if up(run, "--models" in text):
            down(run)
            return 1
    except (SystemExit, subprocess.CalledProcessError) as e:  # it has cleaned up; the other files still run
        print(e, flush=True)
        return 1
    words = {"B": ["browser", run], "CLI": ["cli", run]}
    try:
        for step in steps_of(text):
            first, *rest = shlex.split(step)
            if first == "$C":  # $C tui $RUN …
                argv = [run if a == "$RUN" else a for a in rest]
            elif first == "CLI" and rest[:1] and rest[0] not in ("--has", "--fails", "--"):
                argv = [*words[first], "--", *rest]
            elif first in words:
                argv = [*words[first], *rest]
            else:
                raise SystemExit(f"{feature}.md: a step starts with B, CLI or $C: {step}")
            started = time.time()
            # a file and no pipe: on Windows a program that goes on running, as the browser, keeps a pipe open
            out = evidence(run) / "step.log"
            with out.open("wb") as f:
                try:
                    r = subprocess.run([sys.executable, __file__, *argv], stdin=subprocess.DEVNULL, stdout=f,
                                       stderr=subprocess.STDOUT, timeout=1000).returncode
                except subprocess.TimeoutExpired:
                    r = "no end"
            print(f"{'FAIL' if r else 'ok  '} {time.time() - started:4.0f} s  {step}", flush=True)
            if r:
                print(out.read_text(encoding="utf-8", errors="replace")[-3000:], flush=True)
                browser(run, ["screenshot", "failure"])
                return 1
        print(f"{feature}: every step passed in {time.time() - begun:.0f} s")
        return 0
    finally:
        down(run)


def replay_all(names: list[str], jobs: int) -> int:
    if jobs == 1:
        failed = [n for n in names if replay(n)]
        print(f"failed: {', '.join(failed)}" if failed else f"all {len(names)} passed")
        return int(bool(failed))

    def one(name: str) -> int:
        r = subprocess.run([sys.executable, __file__, "replay", name], capture_output=True, encoding="utf-8",
                           errors="replace")
        print(f"===== {name}\n{r.stdout}{r.stderr}", flush=True)
        return r.returncode

    if bundle_is_old():
        build()
    with ThreadPoolExecutor(jobs) as pool:
        failed = [n for n, code in zip(names, pool.map(one, names), strict=True) if code]
    print(f"failed: {', '.join(failed)}" if failed else f"all {len(names)} passed")
    return int(bool(failed))


def browser(run: str, args: list[str]) -> int:
    load(run)
    return subprocess.run(["node", str(HERE / "browser.mjs"), str(evidence(run) / "state.json"), *args]).returncode


def main() -> int:
    if PYTHON.exists() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():  # psutil is there
        return subprocess.run([str(PYTHON), __file__, *sys.argv[1:]]).returncode
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["up", "doctor", "browser", "cli", "tui", "down", "replay"])
    ap.add_argument("run")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    if sys.argv[1:2] == ["replay"]:
        rp = argparse.ArgumentParser(prog="control.py replay")
        rp.add_argument("--jobs", type=int, default=1)
        rp.add_argument("features", nargs="+", choices=["all", *features()])
        a = rp.parse_args(sys.argv[2:])
        return replay_all(features() if "all" in a.features else a.features, a.jobs)
    # not argparse: it would take the options of a step for its own
    a = ap.parse_args(sys.argv[1:3])
    a.args = sys.argv[3:]
    if a.action == "up":
        if a.args not in ([], ["--models"]):
            ap.error(f"unknown: {a.args}")
        return up(a.run, bool(a.args))
    if a.action == "browser":
        return browser(a.run, a.args)
    if a.action == "cli":
        return cli(a.run, a.args)
    if a.action == "tui":
        if not a.args or a.args[0] not in ("start", "send", "show", "stop"):
            ap.error("tui RUN start | send KEY … | show [TEXT] | stop")
        return tui(a.run, a.args[0], a.args[1:])
    return {"doctor": doctor, "down": down}[a.action](a.run)


if __name__ == "__main__":
    raise SystemExit(main())

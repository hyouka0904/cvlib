"""Install, update and remove cvlib as an application with a Python of its own.

This one file is also the installer: ``install.sh`` and ``install.ps1`` download it from the release and run it before
cvlib exists, so it uses the standard library only. Later it is ``cvlib self``.

Everything is in one folder (:func:`default_root`); the user's data is not, it stays in ``$CVLIB_HOME``::

    install.json     what is installed (State)
    uv, python/, cache/, download/
    envs/<n>/        one Python environment per installed version; the newest is the one in use
    share/<n>/       the recipes of each version: jobs that ran them keep their files after an update

An update builds a new environment beside the old one and switches the launcher at the end. So a failed update changes
nothing, and programs that still run keep their files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

RELEASES = "https://github.com/hyouka0904/cvlib/releases"
PYTHON = "3.12"
EXTRAS = ("server", "tui", "export")
WINDOWS = os.name == "nt"
OWN = ("envs", "python", "cache", "share", "bin", "download", "uv", "uv.exe", "installer.py", "install.json")
Say = Callable[[str], None]


class InstallError(RuntimeError):
    """Something the user has to know; no traceback."""


@dataclass
class State:
    version: str = ""
    env: int = 0
    extras: list[str] = field(default_factory=lambda: list(EXTRAS))
    packages: list[str] = field(default_factory=list)  # what the user added
    torch: str = "auto"  # uv's --torch-backend


# ---------------------------------------------------------------------------- places
def default_root() -> Path:
    if own := os.environ.get("CVLIB_INSTALL_DIR"):
        return Path(own).expanduser().absolute()
    if WINDOWS:
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "cvlib"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "cvlib"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "cvlib"


def current_root() -> Path | None:
    """The installation this Python belongs to; ``None`` in a development or pip environment."""
    env = Path(sys.prefix)
    root = env.parent.parent
    return root if env.parent.name == "envs" and (root / "install.json").is_file() else None


def launcher(root: Path) -> Path:
    if WINDOWS:
        return root / "bin" / "cvlib.cmd"
    return Path(os.environ.get("CVLIB_BIN_DIR") or Path.home() / ".local" / "bin") / "cvlib"


def env_python(root: Path, env: int) -> Path:
    folder = root / "envs" / str(env)
    return folder / "Scripts" / "python.exe" if WINDOWS else folder / "bin" / "python"


def read_state(root: Path) -> State | None:
    try:
        data = json.loads((root / "install.json").read_text(encoding="utf-8"))
        return State(**{k: v for k, v in data.items() if k in State.__dataclass_fields__})
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def write_file(path: Path, text: str, executable: bool = False) -> None:
    """Replace a file in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name)
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.chmod(tmp, 0o755 if executable else 0o644)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------- the release
def fetch(url: str, target: Path | None = None) -> bytes:
    """The content of a URL; written to ``target`` when given."""
    try:
        with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310  (https, or a local test release)
            if target is None:
                return r.read()
            with target.open("wb") as f:
                shutil.copyfileobj(r, f)
            return b""
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise InstallError(f"there is no such release of cvlib ({url})") from None
        raise InstallError(f"{url}: {e}") from None
    except (urllib.error.URLError, OSError) as e:
        raise InstallError(f"cannot download {url}: {getattr(e, 'reason', e)}") from None


def release(version: str | None = None) -> dict[str, str]:
    """``{version, wheel, sha256, url}`` of a release: the newest, or the one asked for."""
    base = os.environ.get("CVLIB_RELEASES", RELEASES).rstrip("/")
    folder = f"{base}/download/v{version.removeprefix('v')}" if version else f"{base}/latest/download"
    try:
        info = json.loads(fetch(f"{folder}/latest.json"))
        wheel, sha, found = info["wheel"], info["sha256"], info["version"]
    except (ValueError, KeyError, TypeError):
        raise InstallError(f"{folder}/latest.json is not a cvlib release") from None
    if not re.fullmatch(r"cvlib-[\w.+-]+\.whl", str(wheel)):
        raise InstallError(f"unexpected file name {wheel!r} in the release")
    return {"version": str(found), "wheel": wheel, "sha256": str(sha), "url": f"{folder}/{wheel}"}


def any_letters() -> None:
    """Print names that the output's encoding lacks as escapes instead of failing: a pipe on an English Windows knows no
    小明."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # None in pythonw
            stream.reconfigure(errors="backslashreplace")


def tell(text: str) -> None:
    print(text, flush=True)  # in step with what uv writes, also into a file


def get_wheel(root: Path, wanted: str | None, local: str | None, say: Say) -> tuple[Path, str]:
    folder = root / "download"
    if local:
        wheel = Path(local).expanduser().absolute()
        m = re.fullmatch(r"cvlib-([\w.+]+)-py3-none-any\.whl", wheel.name)
        if not wheel.is_file() or not m:
            raise InstallError(f"{local} is not a cvlib wheel")
        if wheel.parent != folder:
            folder.mkdir(parents=True, exist_ok=True)
            wheel = Path(shutil.copy(wheel, folder))
        return wheel, m[1]
    rel = release(wanted)
    folder.mkdir(parents=True, exist_ok=True)
    say(f"downloading cvlib {rel['version']}")
    wheel = folder / rel["wheel"]
    fetch(rel["url"], wheel)
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != rel["sha256"]:
        wheel.unlink()
        raise InstallError("the download is damaged (its checksum is wrong); try again")
    return wheel, rel["version"]


def kept_wheel(root: Path, version: str) -> Path | None:
    """The installed version's wheel, for a repair without a download."""
    return next(iter((root / "download").glob(f"cvlib-{version}-*.whl")), None)


# ---------------------------------------------------------------------------- the environment
def uv(root: Path, *args: str) -> None:
    own = root / ("uv.exe" if WINDOWS else "uv")
    program = str(own) if own.is_file() else shutil.which("uv")
    if not program:
        raise InstallError("uv is missing; run the installer again")
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")}
    env.update(UV_PYTHON_INSTALL_DIR=str(root / "python"), UV_CACHE_DIR=str(root / "cache"), UV_NO_CONFIG="1")
    # with the arguments of the user in a list, never through a shell
    code = subprocess.run([program, *args], env=env, stdin=subprocess.DEVNULL).returncode
    if code:
        raise InstallError(f"uv {args[0]}{' ' + args[1] if args[0] == 'pip' else ''} failed (see above)")


def pip(root: Path, env: int, state: State, *args: str) -> None:
    backend = [] if state.torch == "pypi" else ["--torch-backend", state.torch]
    uv(root, "pip", "install", "--python", str(env_python(root, env)), *backend, *args)


def check(root: Path, env: int) -> None:
    """The environment can start cvlib and compute."""
    code = "import torch, torchvision, cv2, cvlib.cli.main; (torch.ones(2) @ torch.ones(2)).item()"
    r = subprocess.run([str(env_python(root, env)), "-I", "-c", code], capture_output=True, text=True,
                       stdin=subprocess.DEVNULL)
    if r.returncode:
        raise InstallError("cvlib does not start with these packages:\n" + r.stderr.strip()[-1500:])


def requirement(name: str) -> str:
    """A package name with an optional version, as in ``timm>=1``. Options, paths and URLs are refused."""
    name = name.strip()
    limit = r"[<>=!~]=? *[\w.*+!-]+"
    if not re.fullmatch(rf"[A-Za-z0-9][\w.-]*(\[[\w,.-]+\])? *({limit}( *, *{limit})*)?", name):
        raise InstallError(f"{name!r} is not a package name (as in: timm, or timm>=1.0)")
    if base_name(name) in ("cvlib", "torch", "torchvision"):
        raise InstallError(f"{base_name(name)} belongs to cvlib itself")
    return name


def base_name(req: str) -> str:
    return re.split(r"[\[<>=!~\s]", req, maxsplit=1)[0].lower().replace("_", "-")


def build(root: Path, state: State, wheel: Path, say: Say) -> int:
    """A new environment beside the present one. Its number; removed again when anything fails."""
    envs = root / "envs"
    envs.mkdir(parents=True, exist_ok=True)
    env = max([0, state.env, *(int(p.name) for p in envs.iterdir() if p.name.isdigit())]) + 1
    try:
        say("preparing Python")
        uv(root, "venv", "--quiet", "--python", PYTHON, "--managed-python", str(envs / str(env)))
        say("installing PyTorch and cvlib: several GB with an NVIDIA GPU, this can take minutes")
        spec = f"cvlib[{','.join(state.extras)}] @ {wheel.as_uri()}"
        pip(root, env, state, spec, *state.packages)
        check(root, env)
        keep_share(root, env)
    except BaseException:
        remove(envs / str(env))
        remove(root / "share" / str(env))
        raise
    return env


def keep_share(root: Path, env: int) -> None:
    """Copy the recipes out of the environment: jobs in the queue point at them after the environment is gone."""
    folder = envs_packages(root, env)
    if (source := folder / "cvlib" / "share").is_dir():
        shutil.copytree(source, root / "share" / str(env), dirs_exist_ok=True)


def envs_packages(root: Path, env: int) -> Path:
    base = root / "envs" / str(env)
    found = [base / "Lib" / "site-packages"] if WINDOWS else sorted(base.glob("lib/python*/site-packages"))
    if not found:
        raise InstallError(f"{base} is not a Python environment")
    return found[0]


def switch(root: Path, state: State, env: int, version: str) -> None:
    """Make an environment the one in use."""
    state.env, state.version = env, version
    write_file(root / "install.json", json.dumps(asdict(state), indent=2))
    scripts = root / "envs" / str(env) / ("Scripts" if WINDOWS else "bin")
    if WINDOWS:
        # Relative, as cmd.exe misreads a user name like 小明 in the file. One line that ends with exit: an update
        # replaces this file while it runs, and cmd.exe would go on reading it.
        write_file(launcher(root), f'@"%~dp0..\\envs\\{env}\\Scripts\\cvlib.exe" %* & exit /b\r\n')
    else:
        text = f"#!/bin/sh\n{MARK}\nexec {quote(str(scripts / 'cvlib'))} \"$@\"\n"
        write_file(launcher(root), text, executable=True)
    shortcut(root, state)


MARK = "# written by the cvlib installer"


def quote(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def desktop_file() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "applications" / "cvlib.desktop"


def start_menu() -> Path:
    return Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "cvlib.lnk"


def shortcut(root: Path, state: State) -> None:
    """An entry for the desktop app in the system's menu."""
    if "app" not in state.extras or sys.platform == "darwin":
        return
    python = env_python(root, state.env)
    if WINDOWS:
        def ps(value: Any) -> str:
            return "'" + str(value).replace("'", "''") + "'"

        # WScript.Shell writes a .lnk but knows only the letters of the system's code page; Shell.Application knows all,
        # but only changes an existing one. So: an empty one in a folder with a plain name, change it, move it.
        script = ("$ErrorActionPreference = 'Stop'; $name = 'cvlib-' + $PID + '.lnk'; "
                  "$tmp = Join-Path $env:PUBLIC $name; "
                  "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($tmp); "
                  "$s.TargetPath = \"$env:WINDIR\\explorer.exe\"; $s.Save(); "
                  "$l = (New-Object -ComObject Shell.Application).NameSpace($env:PUBLIC).ParseName($name).GetLink; "
                  f"$l.Path = {ps(python.with_name('pythonw.exe'))}; $l.Arguments = '-m cvlib app'; "
                  "$l.WorkingDirectory = [Environment]::GetFolderPath('UserProfile'); $l.Save(); "
                  f"New-Item -ItemType Directory -Force {ps(start_menu().parent)} | Out-Null; "
                  f"Move-Item -Force -LiteralPath $tmp -Destination {ps(start_menu())}")
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], check=False)
    else:
        path = str(launcher(root)).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
        write_file(desktop_file(), "[Desktop Entry]\nType=Application\nName=cvlib\n"
                   "Comment=Computer-vision research: data, models, training, comparison\n"
                   f'Exec="{path}" app\nCategories=Science;Development;\nTerminal=false\n')


# ---------------------------------------------------------------------------- removing
def remove(path: Path) -> bool:
    """Delete a file or folder tree, read-only files included. ``False`` when something is still in use."""
    def again(function: Any, name: str, _: Any) -> None:
        try:
            os.chmod(name, stat.S_IRWXU)
            function(name)
        except OSError:
            pass

    if path.is_symlink() or path.is_file():
        try:
            path.unlink()
        except OSError:
            return False
    elif path.is_dir():
        shutil.rmtree(path, onerror=again)
    return not path.exists()


def in_use(folder: Path, others: bool = False) -> bool:
    """Whether a program runs from a folder. ``True`` when that cannot be told. ``others``: apart from this one."""
    try:
        import psutil
    except ImportError:
        return True
    start = os.path.normcase(os.path.normpath(folder)) + os.sep
    me = psutil.Process()
    own = {me.pid, *(p.pid for p in me.parents())} if others else set()
    for p in psutil.process_iter(["cmdline"]):
        if p.pid not in own and any(os.path.normcase(os.path.normpath(a)).startswith(start)
                                    for a in (p.info["cmdline"] or [])[:2]):
            return True
    return False


def clean(root: Path, state: State) -> None:
    """Remove the environments of earlier versions that no program uses."""
    envs = root / "envs"
    for p in envs.iterdir() if envs.is_dir() else ():
        if p.name.isdigit() and int(p.name) < state.env and not in_use(p):
            remove(p)
    for p in (root / "download").glob("*"):
        if p != kept_wheel(root, state.version):
            remove(p)


# ---------------------------------------------------------------------------- commands
def install(root: Path, extras: list[str], torch: str, version: str | None, wheel: str | None, say: Say) -> State:
    """Install, or repair: an existing installation keeps the packages the user added."""
    if root.exists() and not root.is_dir():
        raise InstallError(f"{root} is a file")
    foreign = [p.name for p in root.iterdir() if p.name not in OWN] if root.is_dir() else []
    if foreign and read_state(root) is None:
        raise InstallError(f"{root} already holds other files ({', '.join(foreign[:3])}); "
                           "choose another folder with CVLIB_INSTALL_DIR")
    target = launcher(root)
    if not WINDOWS and target.exists() and MARK not in target.read_text(encoding="utf-8", errors="replace"):
        raise InstallError(f"{target} belongs to another installation; move it away, or choose another folder with "
                           "CVLIB_BIN_DIR")
    root.mkdir(parents=True, exist_ok=True)
    old = read_state(root)
    state = State(extras=extras, torch=torch, packages=old.packages if old else [], env=old.env if old else 0)
    path, found = get_wheel(root, version, wheel, say)
    switch(root, state, build(root, state, path, say), found)
    clean(root, state)
    return state


def update(root: Path, state: State, version: str | None = None, wheel: str | None = None, say: Say = tell) -> bool:
    """``False`` when the newest version is installed already."""
    if not wheel and not version and release()["version"] == state.version:
        return False
    path, found = get_wheel(root, version, wheel, say)
    switch(root, state, build(root, state, path, say), found)
    clean(root, state)
    return True


def add(root: Path, state: State, names: list[str]) -> None:
    new = [requirement(n) for n in names]
    have = {base_name(n) for n in new}
    before = list(state.packages)
    pip(root, state.env, state, *new)
    try:
        check(root, state.env)
    except InstallError as e:
        uv(root, "pip", "uninstall", "--python", str(env_python(root, state.env)), *sorted(have))
        raise InstallError(f"{e}\nremoved again: {', '.join(sorted(have))}. If cvlib does not start now, run: "
                           "cvlib self repair") from None
    state.packages = [p for p in before if base_name(p) not in have] + new
    write_file(root / "install.json", json.dumps(asdict(state), indent=2))


def drop(root: Path, state: State, names: list[str]) -> None:
    gone = {base_name(n) for n in names}
    if unknown := gone - {base_name(p) for p in state.packages}:
        raise InstallError(f"not added by you: {', '.join(sorted(unknown))}")
    uv(root, "pip", "uninstall", "--python", str(env_python(root, state.env)), *sorted(gone))
    state.packages = [p for p in state.packages if base_name(p) not in gone]
    write_file(root / "install.json", json.dumps(asdict(state), indent=2))


def uninstall(root: Path) -> list[str]:
    """Remove the application, not the user's data. Paths that are still there because this program uses them."""
    if read_state(root) is None:
        raise InstallError(f"no cvlib installation in {root}")
    if WINDOWS:
        remove(start_menu())
        user_path(root / "bin", add=False)
    else:
        remove(launcher(root))
        if sys.platform != "darwin":
            remove(desktop_file())
    # cmd.exe still reads the command in bin and fails if it is gone
    left = [str(root / name) for name in OWN if (WINDOWS and name == "bin") or not remove(root / name)]
    if WINDOWS:  # this Python runs from there too: delete the rest when it has ended
        def ps(path: Any) -> str:
            return "'" + str(path).replace("'", "''") + "'"

        script = "Start-Sleep 3; " + "".join(f"Remove-Item -Recurse -Force -LiteralPath {ps(p)}; " for p in left)
        script += f"if (-not (Get-ChildItem -Force -LiteralPath {ps(root)})) {{ Remove-Item -LiteralPath {ps(root)} }}"
        subprocess.Popen(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", script],
                         creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return []
    try:
        root.rmdir()
    except OSError:
        pass  # something else is in it
    return left


def user_path(folder: Path, add: bool) -> None:
    """Windows: put a folder on the user's PATH, or take it off."""
    import winreg

    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_ALL_ACCESS) as key:
        try:
            value, kind = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            value, kind = "", winreg.REG_EXPAND_SZ
        parts = [p for p in value.split(";") if p and os.path.normcase(p) != os.path.normcase(str(folder))]
        winreg.SetValueEx(key, "Path", 0, kind, ";".join([*parts, str(folder)] if add else parts))
    import ctypes  # tell open programs, so that a new terminal has it

    ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x1A, 0, "Environment", 2, 3000, None)


def on_path(folder: Path) -> bool:
    here = os.path.normcase(str(folder))
    return any(os.path.normcase(p) == here for p in os.environ.get("PATH", "").split(os.pathsep))


def wants_app() -> bool:
    """A computer with a screen gets the desktop app too."""
    return WINDOWS or sys.platform == "darwin" or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="installer.py", description="Install cvlib.")
    options(p)
    args = p.parse_args(argv)
    any_letters()
    root = default_root()
    say: Say = lambda text: tell(f"==> {text}")  # noqa: E731
    try:
        extras = list(EXTRAS) + (["app"] if (wants_app() if args.app is None else args.app) else [])
        state = install(root, extras, args.torch, args.version, args.wheel, say)
        if WINDOWS:
            user_path(root / "bin", add=True)
    except InstallError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped; nothing was changed", file=sys.stderr)
        return 130
    say(f"cvlib {state.version} is installed")
    if WINDOWS:
        print("Open a new terminal and type:  cvlib")
    elif not on_path(launcher(root).parent):
        print(f"Add {launcher(root).parent} to your PATH, for example:\n"
              f"  echo 'export PATH=\"{launcher(root).parent}:$PATH\"' >> ~/.profile\n"
              f"Until then:  {launcher(root)}")
    else:
        print("Start it with:  cvlib")
    if "app" in state.extras:
        print("Desktop app:    cvlib app" + ("" if sys.platform == "darwin" else "   (also in the system's menu)"))
    print("Update, add packages, remove:  cvlib self --help")
    return 0


def options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--app", action=argparse.BooleanOptionalAction, default=None,
                   help="with the desktop app (default: when this computer has a screen)")
    p.add_argument("--torch", default="auto", metavar="BACKEND",
                   help="PyTorch build: auto (by the GPU found here), cpu, cu126, ..., or pypi (the package index)")
    p.add_argument("--version", help="install this release instead of the newest")
    p.add_argument("--wheel", help="install this wheel file instead of a release")


if __name__ == "__main__":
    raise SystemExit(main())

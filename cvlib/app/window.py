"""The window of ``cvlib app`` (pywebview): a start page to choose the machine, then the graphical interface.

The interface comes from the server that :class:`~cvlib.app.connection.Connection` starts. ``page.js`` runs in every
page: it asks :class:`Bridge` for the state, shows a lost connection and the questions of ``ssh``, and tells whether
something is not saved yet.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import secrets
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any

from cvlib.app import hosts
from cvlib.app.connection import Connection
from cvlib.app.hosts import AppError
from cvlib.app.notify import notify
from cvlib.home import cvlib_home

HERE = Path(__file__).parent
FILE_TYPES = {
    "image": ("Images (*.jpg;*.jpeg;*.png;*.bmp;*.webp;*.tif;*.tiff)",),
    "video": ("Videos (*.mp4;*.avi;*.mov;*.mkv;*.webm;*.m4v)",),
    "media": ("Images and videos (*.jpg;*.jpeg;*.png;*.bmp;*.webp;*.tif;*.tiff;*.mp4;*.avi;*.mov;*.mkv;*.webm;*.m4v)",),
    "python": ("Python files (*.py)",),
    "weights": ("Checkpoints (*.pt;*.pth;*.safetensors;*.onnx)",),
    "onnx": ("ONNX models (*.onnx)",),
    "results": ("Predictions (*.json;*.csv;*.tsv;*.txt)",),
    "data": ("Annotations (*.json;*.zip;*.txt;*.xml;*.yaml;*.yml)",),
}
RETRY = (0, 3, 10, 30, 60)  # seconds between attempts to get a lost connection back
FINAL = {"done": "finished", "failed": "failed"}


class App:
    """What the window shows: the start page, or a machine and whether it answers."""

    def __init__(self, watch_every: float = 4.0) -> None:
        self.window: Any = None
        self.conn: Connection | None = None
        self.at_start = True
        self.watch_every = watch_every
        self.closed = threading.Event()
        self._lock = threading.RLock()
        self._busy: Connection | None = None  # being opened
        self._error = ""
        self._lost = False
        self._prompt: dict[str, Any] | None = None
        self._prompts = 0
        self._answer: str | None = None
        self._answered = threading.Event()
        self._quiet = False  # an attempt that nobody asked for: no questions
        self._watched = 0
        self._closing: threading.Thread | None = None  # the machine that was left ends its server
        self.start_key = secrets.token_urlsafe(16)  # known to the start page only, not to pages of a machine
        self._folder = str(Path.home())  # where the next file window opens

    # ------------------------------------------------------------------ for the page
    def state(self) -> dict[str, Any]:
        with self._lock:
            shown = self._busy or self.conn
            return {"start": self.at_start, "busy": self._busy is not None and not self._quiet, "error": self._error,
                    "lost": self._lost, "prompt": self._prompt, "machine": shown.name if shown else None,
                    "local": bool(self.conn and self.conn.local),
                    "hosts": hosts.recent() if self.at_start else []}

    def connect(self, name: str, command: str = "") -> None:
        """Open a machine (``""``: this one) in the background; the page follows :meth:`state`."""
        with self._lock:
            if self._busy or not self.at_start:
                return
            self._error = ""
            try:
                self._busy = Connection(name.strip(), command.strip(), self._ask)
            except AppError as e:
                self._error = str(e)
                return
        threading.Thread(target=self._open, args=(self._busy,), daemon=True, name="app-connect").start()

    def _open(self, conn: Connection) -> None:
        error = ""
        if self._closing:
            self._closing.join()  # its port is wanted again
        try:
            conn.open()
        except AppError as e:
            error = str(e)
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
        with self._lock:
            self._busy = self._prompt = None
            if self.closed.is_set():
                conn.close()
                return
            if error:
                self._error = "" if error == "cancelled" else error
                return
            self.conn, self.at_start, self._lost = conn, False, False
            self._watched += 1
            threading.Thread(target=self._watch, args=(conn, self._watched), daemon=True, name="app-watch").start()
        self._show(conn)

    def _show(self, conn: Connection) -> None:
        self.window.set_title(f"cvlib – {conn.name}" if conn.name else "cvlib")
        lang = hosts.language()  # the pages of a machine start with it until another one is chosen there
        self.window.load_url(f"{conn.url}&lang={lang}" if lang else conn.url)

    def home(self) -> None:
        """Back to the start page. The server of the machine ends, its jobs go on."""
        with self._lock:
            if self.at_start:
                return
            conn, self.conn, self.at_start, self._lost, self._error = self.conn, None, True, False, ""
            self._watched += 1
            self.window.confirm_close = False
            busy = self._busy
        if busy:
            busy.cancel()
            self._give(None)
        if conn:  # takes seconds when the line is dead
            self._closing = threading.Thread(target=conn.close, daemon=True, name="app-close")
            self._closing.start()
        self.window.set_title("cvlib")
        self.window.load_html(start_page(self.start_key))

    def language(self, lang: str) -> None:
        """Show the start page in another language, and from now on."""
        with self._lock:
            if self._busy or not self.at_start:
                return
            hosts.set_language(lang)
            self._error = ""
        self.window.load_html(start_page(self.start_key))

    def reconnect(self) -> None:
        with self._lock:
            conn = self.conn
            if conn is None or not self._lost:
                return
            if self._busy:
                self._quiet = False  # an attempt is under way: from now on it may ask
                return
            self._busy, self._quiet, self._error = conn, False, ""
        threading.Thread(target=self._reopen, args=(conn,), daemon=True, name="app-reconnect").start()

    def _reopen(self, conn: Connection) -> bool:
        """The same address and key as before: the page goes on where it was, with what is not saved yet."""
        address, error = conn.url, ""
        try:
            conn.open()
        except AppError as e:
            error = str(e)
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
        finally:
            with self._lock:
                self._busy, self._prompt, self._quiet = None, None, False
        with self._lock:
            if self.conn is not conn or self.closed.is_set():
                conn.close()
                return True
            if error:
                self._error = "" if error == "cancelled" else error
                return False
            self._lost, self._error = False, ""
        if conn.url != address:  # the port was taken meanwhile
            self._show(conn)
        return True

    # ------------------------------------------------------------------ questions of ssh
    def _ask(self, text: str, kind: str) -> str | None:
        if self._quiet:
            return None
        self._answered.clear()
        with self._lock:
            self._prompts += 1
            self._prompt = {"id": self._prompts, "text": text, "kind": kind,
                            "secret": kind == "" and "(yes/no" not in text}
        if kind == "none":  # a notice, for example to touch a security key
            return ""
        while not self._answered.wait(0.5):
            if self.closed.is_set():
                return None
        with self._lock:
            self._prompt = None
            answer, self._answer = self._answer, None
        return answer

    def answer(self, prompt_id: int, text: str | None) -> None:
        with self._lock:
            if self._prompt is None or self._prompt["id"] != prompt_id:
                return
        self._give(text)

    def _give(self, text: str | None) -> None:
        self._answer = text
        self._answered.set()

    def cancel(self) -> None:
        busy = self._busy
        if busy is not None:
            busy.cancel()
        self._give(None)

    # ------------------------------------------------------------------ while a machine is open
    def _watch(self, conn: Connection, number: int) -> None:
        seen: dict[int, str] | None = None
        while not self.closed.wait(self.watch_every if conn.alive() else 0.2) and self._watched == number:
            if conn.alive():
                seen = self._look_at_jobs(conn, seen)
                continue
            with self._lock:
                if self._busy or self._watched != number:
                    continue
                self._lost = True
            for wait in RETRY:  # by itself where no password is needed
                if self.closed.wait(wait) or self._watched != number or not self._lost:
                    break
                with self._lock:
                    if self._busy:
                        break
                    self._busy, self._quiet = conn, True
                if self._reopen(conn):
                    break
            while self._lost and self._watched == number and not self.closed.wait(0.5):  # until the user asks
                pass

    def _look_at_jobs(self, conn: Connection, seen: dict[int, str] | None) -> dict[int, str] | None:
        try:
            request = urllib.request.Request(f"{conn.base}/api/jobs?limit=100",
                                             headers={"Authorization": f"Bearer {conn.token}"})
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=10) as r:
                jobs = json.load(r)["jobs"]
        except (OSError, http.client.HTTPException, ValueError, KeyError):
            return seen
        now = {int(j["id"]): str(j["status"]) for j in jobs}
        newest = max(seen or [0])
        for j in jobs if seen is not None else []:
            old = seen.get(j["id"])  # type: ignore[union-attr]
            if old is None and j["id"] < newest:  # an old one that moved into the list because others were deleted
                continue
            if j["status"] in FINAL and old not in (*FINAL, "cancelled"):
                where = f" on {conn.name}" if conn.name else ""
                notify(f"cvlib: {j['kind']} {FINAL[j['status']]}", f"{j.get('name') or 'job'} (#{j['id']}){where}")
        return now

    # ------------------------------------------------------------------ the desktop
    def pick(self, kind: str, multiple: bool) -> list[str]:
        """The desktop's own file window; only for this computer, whose paths the server can open."""
        if self.at_start or not (self.conn and self.conn.local):
            return []
        import webview

        dialog = webview.FileDialog.FOLDER if kind == "folder" else webview.FileDialog.OPEN
        types = (*FILE_TYPES.get(kind, ()), "All files (*.*)") if kind != "folder" else ()
        try:
            found = self.window.create_file_dialog(dialog, directory=self._folder,
                                                   allow_multiple=bool(multiple) and kind != "folder", file_types=types)
        except IndexError:  # pywebview's answer to Cancel with Qt
            found = None
        files = [str(f) for f in ([found] if isinstance(found, str) else found or []) if f]
        if files:
            self._folder = files[0] if kind == "folder" else str(Path(files[0]).parent)
        return files

    def unsaved(self, yes: bool) -> None:
        self.window.confirm_close = bool(yes) and not self.at_start

    def end(self) -> None:
        self.closed.set()
        self.cancel()
        if self.conn:
            self.conn.close()
        if self._closing:
            self._closing.join(10)


class Bridge:
    """``window.pywebview.api``: the functions a page may call. Pages of another machine see it too, so nothing here
    reads files, starts programs or connects somewhere while such a page is shown."""

    def __init__(self, app: App) -> None:
        self._app = app
        for name in ("state", "home", "reconnect", "answer", "cancel", "pick", "unsaved"):
            setattr(self, name, getattr(app, name))

    def connect(self, key: str, name: str, command: str = "") -> None:
        if secrets.compare_digest(str(key).encode(), self._app.start_key.encode()):
            self._app.connect(name, command)

    def forget(self, key: str, name: str) -> None:
        if secrets.compare_digest(str(key).encode(), self._app.start_key.encode()):
            hosts.forget(name)

    def language(self, key: str, lang: str) -> None:
        if secrets.compare_digest(str(key).encode(), self._app.start_key.encode()):
            self._app.language(lang)


def page_script() -> str:
    return (HERE / "page.js").read_text(encoding="utf-8")


def start_page(key: str) -> str:
    page = (HERE / "start.html").read_text(encoding="utf-8")
    return page.replace("/*PAGE.JS*/", page_script()).replace("START_KEY", key).replace("START_LANG", hosts.language())


def _storage() -> Path:
    """Where the pages keep their settings (language, theme). Two windows cannot share one folder."""
    from cvlib.scheduler.proc import FileLock

    for i in range(1, 50):
        folder = cvlib_home() / "app" / f"window{i}"
        lock = FileLock(folder / ".lock")
        if lock.acquire():
            _locks.append(lock)
            break
    return folder


_locks: list[Any] = []


def _check_desktop() -> None:
    if sys.platform.startswith("linux"):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            raise AppError("there is no screen here. Type `cvlib` for the terminal interface, or run "
                           "`cvlib app user@this-machine` on the computer in front of you")
        os.environ.setdefault("QT_API", "pyside6")
        if not _sandbox_possible():
            os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
    try:
        import webview  # noqa: F401
    except ImportError:
        raise AppError('the window needs the app extra: pip install -e ".[app]"') from None


# what Qt loads from the system and small installations lack; it ends the program without a word that helps
QT_NEEDS = {
    "libEGL.so.1": "libegl1", "libGL.so.1": "libgl1", "libnss3.so": "libnss3", "libXcomposite.so.1": "libxcomposite1",
    "libXdamage.so.1": "libxdamage1", "libXrandr.so.2": "libxrandr2", "libXtst.so.6": "libxtst6",
    "libgbm.so.1": "libgbm1",
    "libasound.so.2": "libasound2", "libxkbfile.so.1": "libxkbfile1", "libxkbcommon-x11.so.0": "libxkbcommon-x11-0",
    "libxcb-cursor.so.0": "libxcb-cursor0", "libxcb-icccm.so.4": "libxcb-icccm4", "libxcb-image.so.0": "libxcb-image0",
    "libxcb-keysyms.so.1": "libxcb-keysyms1", "libxcb-render-util.so.0": "libxcb-render-util0",
    "libxcb-shape.so.0": "libxcb-shape0", "libxcb-xkb.so.1": "libxcb-xkb1",
}


def _missing_libraries() -> list[str]:
    import ctypes

    missing = []
    for library, package in QT_NEEDS.items():
        try:
            ctypes.CDLL(library)
        except OSError:
            missing.append(package)
    if "libasound2" in missing and any(Path("/var/lib/dpkg/info").glob("libssl*t64.list")):  # its name since 2024
        missing[missing.index("libasound2")] = "libasound2t64"
    return missing


def _sandbox_possible() -> bool:
    """Whether Linux lets the browser engine lock itself in. Where it does not (Ubuntu 24.04 for programs that were
    not installed with apt, root), the engine ends at once unless it is told to do without."""
    if os.geteuid() == 0:
        return False
    for name, blocked in (("kernel/apparmor_restrict_unprivileged_userns", "1"),
                          ("kernel/unprivileged_userns_clone", "0"), ("user/max_user_namespaces", "0")):
        with contextlib.suppress(OSError):
            if Path("/proc/sys", name).read_text(encoding="ascii").strip() == blocked:
                return False
    return True


def _gui() -> str | None:
    if sys.platform.startswith("linux"):
        with contextlib.suppress(ImportError):
            import PySide6  # noqa: F401

            if missing := _missing_libraries():
                raise AppError("the window needs libraries of the system. Ubuntu, Debian: sudo apt install "
                               + " ".join(missing))
            return "qt"
    return None


def _save_with_qt() -> None:
    """pywebview's own handler for downloads calls a function that Qt 6 no longer has, and proposes a bad name."""
    from webview.platforms import qt

    def save(self: Any, download: Any) -> None:
        name = download.suggestedFileName() or download.downloadFileName()
        folder = next((d for d in (download.downloadDirectory(), Path.home() / "Downloads") if d and Path(d).is_dir()),
                      Path.home())
        path, _ = qt.QFileDialog.getSaveFileName(self, "", str(Path(folder, name)))
        if path:
            download.setDownloadDirectory(str(Path(path).parent))
            download.setDownloadFileName(Path(path).name)
            download.accept()

    if hasattr(qt.BrowserView, "on_download_requested"):
        qt.BrowserView.on_download_requested = save


def run(host: str | None = None, command: str = "", local: bool = False) -> int:
    """Open the window; returns when it is closed."""
    if host:
        hosts.parse_host(host)
    _check_desktop()
    import webview

    gui = _gui()
    webview.settings["ALLOW_DOWNLOADS"] = True
    app = App()
    question = "Something is not saved yet. Close anyway? / 還有未儲存的變更，仍要關閉？"
    app.window = webview.create_window("cvlib", html=start_page(app.start_key), js_api=Bridge(app), width=1440,
                                       height=920, min_size=(800, 560), background_color="#111318", text_select=True,
                                       localization={"global.quitConfirmation": question})

    def loaded() -> None:
        if not app.at_start:
            app.window.run_js(page_script())

    def quiet(args: threading.ExceptHookArgs) -> None:
        # a page that was left while one of its calls was under way is not there to take the answer
        if not issubclass(args.exc_type, webview.errors.JavascriptException):
            threading.__excepthook__(args)

    threading.excepthook = quiet
    app.window.events.loaded += loaded
    app.window.events.closed += app.closed.set
    if local or host:
        app.connect("" if local else host or "", command or (hosts.entry(host).get("command", "") if host else ""))
    if gui == "qt":
        _save_with_qt()
    try:
        webview.start(gui=gui, private_mode=False, storage_path=str(_storage()))
    except webview.errors.WebViewException as e:
        raise AppError(f"the window could not be opened: {e}") from None
    finally:
        app.end()
    return 0

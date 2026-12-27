"""The real window of ``cvlib app``. Needs the ``app`` extra and a screen; CI runs it with ``xvfb-run``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("webview")
if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    pytest.skip("no screen", allow_module_level=True)

SCRIPT = '''
import json, sys, time
import webview
from cvlib.app import window

apps, start, init = [], webview.start, window.App.__init__
window.App.__init__ = lambda self, *a: (init(self, *a), apps.append(self))[0]

def until(what):
    end = time.time() + 60
    while time.time() < end:
        try:
            if what():
                return
        except (webview.errors.JavascriptException, webview.errors.WebViewException):
            pass  # between two pages; or the window needs longer than pywebview waits, on a computer's first start
        time.sleep(0.2)
    raise SystemExit("waited too long")

def drive():
    app, seen = apps[0], {}
    try:
        js = app.window.evaluate_js
        until(lambda: js("!!(document.getElementById('local') && window.pywebview && pywebview.api.connect)"))
        js("document.getElementById('lang').click()")
        until(lambda: js("document.documentElement.lang === 'zh-TW' && !!(window.pywebview && pywebview.api.connect)"))
        js("document.getElementById('local').click()")
        until(lambda: js("!!document.querySelector('nav a[href$=settings]')"))
        until(lambda: js("!!document.querySelector('nav button[aria-label] rect')"))  # the button to switch machines
        seen = {"url": app.window.get_current_url(), "local": js("window.__cvlibApp.local"), "at": app.conn.base,
                "lang": js("document.documentElement.lang")}
    finally:
        print(json.dumps(seen), flush=True)
        app.window.destroy()

webview.start = lambda **kw: start(drive, **kw)
raise SystemExit(window.run())
'''


def test_the_window_opens_a_machine_and_closes(tmp_path):
    env = {**os.environ, "CVLIB_HOME": str(tmp_path), "LANG": "C.UTF-8"}
    try:
        run = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=180,
                             encoding="utf-8", errors="replace")
        assert run.returncode == 0, run.stderr[-3000:]
        assert '"url": "http://127.0.0.1:' in run.stdout and '"local": true' in run.stdout, run.stderr[-3000:]
        assert '"lang": "zh-TW"' in run.stdout  # chosen on the first page
    finally:
        subprocess.run([sys.executable, "-m", "cvlib", "daemon", "stop"], env=env, capture_output=True, check=False)
    assert (Path(tmp_path) / "app" / "window1").is_dir()

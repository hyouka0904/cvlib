"""What the terminal interface remembers between runs, and what the terminal can show."""

from __future__ import annotations

import contextlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from rich.cells import cell_len

from cvlib.tui.i18n import LANGS, system_language
from cvlib.tui.theme import PALETTES
from cvlib.weights.download import cvlib_home

HISTORY_LINES = 500
PLAIN = str.maketrans("·→←…—↑↓❯●×°■↵└’“”，：。；、（）", "-><~-^v>*x #<`'\"\",:.;,()")


def plain(text: str) -> str:
    """``text`` in ASCII, as wide as before."""
    return "".join(c if c.isascii() else "?" * cell_len(c) for c in text.translate(PLAIN))


def terminal_is_ascii() -> bool:
    """Whether this terminal cannot draw more than ASCII: the console font of Linux, or a locale without UTF-8."""
    if value := os.environ.get("CVLIB_ASCII"):
        return value != "0"
    if os.environ.get("TERM") in ("linux", "vt100", "vt220"):
        return True
    if sys.platform == "win32":
        return False
    locale = next((v for k in ("LC_ALL", "LC_CTYPE", "LANG") if (v := os.environ.get(k))), "")
    if not locale:  # often lost over SSH; tmux then replaces every other character itself
        return "TMUX" in os.environ
    return "utf" not in locale.lower()


@dataclass
class Settings:
    theme: str = "dark"
    lang: str = ""
    ascii: bool | None = None  # None: what the terminal can

    @staticmethod
    def path() -> Path:
        return cvlib_home() / "tui.json"

    @classmethod
    def load(cls) -> Settings:
        try:
            data = json.loads(cls.path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        data = data if isinstance(data, dict) else {}
        s = cls()
        if data.get("theme") in PALETTES:
            s.theme = data["theme"]
        if data.get("lang") in LANGS:
            s.lang = data["lang"]
        if isinstance(data.get("ascii"), bool):
            s.ascii = data["ascii"]
        return s

    def save(self) -> None:
        with contextlib.suppress(OSError):  # a full disk must not stop the display
            self.path().write_text(json.dumps(asdict(self)), encoding="utf-8")

    @property
    def plain(self) -> bool:
        return terminal_is_ascii() if self.ascii is None else self.ascii

    @property
    def language(self) -> str:
        """Chinese needs more than ASCII."""
        return "en" if self.plain else self.lang or system_language()


class History:
    """Command lines typed before."""

    def __init__(self) -> None:
        self.path = cvlib_home() / "tui_history"
        try:
            self.lines = self.path.read_text(encoding="utf-8").splitlines()[-HISTORY_LINES:]
        except (OSError, ValueError):
            self.lines = []
        self.at = len(self.lines)

    def add(self, line: str) -> None:
        if line and self.lines[-1:] != [line]:
            self.lines = [*self.lines, line][-HISTORY_LINES:]
            with contextlib.suppress(OSError):
                self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        self.at = len(self.lines)

    def move(self, step: int) -> str | None:
        """The previous (-1) or next (+1) line; an empty one after the newest."""
        at = min(max(self.at + step, 0), len(self.lines))
        if at == self.at:
            return None
        self.at = at
        return self.lines[at] if at < len(self.lines) else ""

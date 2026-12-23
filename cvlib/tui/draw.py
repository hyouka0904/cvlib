"""Text drawings: gradient meters, braille graphs and the banner. Pure functions, no widget."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from functools import lru_cache

from rich.cells import cell_len, chop_cells, set_cell_size
from rich.style import Style
from rich.text import Text

from cvlib.tui.theme import Palette

BANNER = """\
 ██████╗██╗   ██╗██╗     ██╗██████╗
██╔════╝██║   ██║██║     ██║██╔══██╗
██║     ██║   ██║██║     ██║██████╔╝
██║     ╚██╗ ██╔╝██║     ██║██╔══██╗
╚██████╗ ╚████╔╝ ███████╗██║██████╔╝
 ╚═════╝  ╚═══╝  ╚══════╝╚═╝╚═════╝ """.split("\n")
BANNER_ASCII = r"""
  ____ __     __ _      ___  ____
 / ___|\ \   / /| |    |_ _|| __ )
| |     \ \ / / | |     | | |  _ \
| |___   \ V /  | |___  | | | |_) |
 \____|   \_/   |_____||___||____/ """.split("\n")
BANNER_WIDTH = 37
DOTS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))  # rows from the top, left and right column


@lru_cache(4096)
def ink(colour: str | None, bg: str | None = None, bold: bool = False) -> Style:
    return Style(color=colour, bgcolor=bg, bold=bold or None)


def printable(text: str) -> str:
    """``text`` on one line, tabs as spaces and without control characters."""
    return "".join(c if c.isprintable() else " " for c in text.expandtabs(4))


def wrap(text: str, width: int) -> list[str]:
    """Lines of at most ``width`` cells, broken at spaces where there are some."""
    out: list[str] = []
    width = max(width, 2)  # one Chinese character
    for part in text.splitlines() or [""]:
        line = ""
        for word in re.findall(r"\s+|[^\s]+", part.expandtabs(4)):
            while cell_len(line + word) > width:
                if line.strip() and cell_len(word) <= width:
                    out.append(line.rstrip())
                    line, word = "", word.lstrip()
                else:  # longer than a line, or Chinese without spaces
                    head = chop_cells(line + word, width)[0]
                    out.append(head)
                    line, word = "", (line + word)[len(head):]
            line += word
        out.append(line.rstrip())
    return out


def fit(text: str, width: int, right: bool = False) -> str:
    """``text`` in exactly ``width`` cells (a Chinese character takes two); cut with an ellipsis."""
    if width <= 0:
        return ""
    text = "".join(c if c.isprintable() else " " for c in text)
    n = cell_len(text)
    if n > width:
        cut = set_cell_size(text, width - 1).rstrip() + "…" if width > 1 else text
        return set_cell_size(cut, width)
    return " " * (width - n) + text if right else text + " " * (width - n)


def banner(p: Palette, ascii_only: bool = False) -> list[Text]:
    out = []
    for line in BANNER_ASCII if ascii_only else BANNER:
        t = Text(no_wrap=True)
        for i, ch in enumerate(line.ljust(BANNER_WIDTH)):
            t.append(ch, ink(p.at(p.banner, i / BANNER_WIDTH), None, ascii_only))
        out.append(t)
    return out


def meter(value: float | None, width: int, p: Palette, stops: tuple[str, ...] | None = None, ascii_only: bool = False,
          bg: str | None = None) -> Text:
    """A bar whose colour runs along the gradient; ``value`` in 0..1, ``None`` when unknown."""
    full, rest = ("#", "-") if ascii_only else ("■", "■")
    stops = stops or p.load
    v = 0.0 if value is None or not math.isfinite(value) else min(max(value, 0.0), 1.0)
    n = min(width, max(1, round(v * width))) if v > 0 else 0
    if n == width and v < 1:
        n = width - 1  # full only when it is
    t = Text(no_wrap=True)
    empty = p.at((bg, p.dim), 0.4) if bg else p.empty  # visible on the selected row too
    for i in range(width):
        t.append(full if i < n else rest, ink(p.at(stops, i / max(width - 1, 1)) if i < n else empty, bg))
    return t


def resample(values: Sequence[float], n: int) -> list[float]:
    """``n`` values along the whole of ``values``: means of what falls into a column, repeats when there are fewer."""
    m = len(values)
    if m == 0 or n <= 0:
        return []
    out = []
    for i in range(n):
        a, b = i * m / n, (i + 1) * m / n
        lo, hi = int(a), max(int(a) + 1, math.ceil(b))
        part = values[lo:min(hi, m)]
        out.append(sum(part) / len(part))
    return out


class Canvas:
    """A grid of braille cells: 2 x 4 dots per character (one ``*`` or ``#`` per character in ASCII)."""

    def __init__(self, width: int, height: int, ascii_only: bool = False) -> None:
        self.w, self.h, self.ascii = max(width, 0), max(height, 0), ascii_only
        self.bits: dict[tuple[int, int], int] = {}
        self.colour: dict[tuple[int, int], str] = {}

    @property
    def dots(self) -> tuple[int, int]:
        return self.w * 2, self.h * 4

    def dot(self, x: int, y: int, colour: str) -> None:
        """``y`` counts from the bottom."""
        if 0 <= x < self.w * 2 and 0 <= y < self.h * 4:
            row = self.h * 4 - 1 - y
            cell = (x // 2, row // 4)
            self.bits[cell] = self.bits.get(cell, 0) | DOTS[row % 4][x % 2]
            self.colour[cell] = colour

    def lines(self) -> list[Text]:
        out = []
        for y in range(self.h):
            t = Text(no_wrap=True, end="")
            run, colour = "", ""  # neighbours of one colour in one piece
            for x in range(self.w):
                b = self.bits.get((x, y))
                ch = " " if b is None else ("#" if b.bit_count() > 2 else ".") if self.ascii else chr(0x2800 + b)
                c = self.colour.get((x, y), colour)
                if c != colour and run:
                    t.append(run, ink(colour or None))
                    run = ""
                run, colour = run + ch, c
            if run:
                t.append(run, ink(colour or None))
            out.append(t)
        return out


def area(values: Sequence[float], width: int, height: int, p: Palette, ascii_only: bool = False) -> list[Text]:
    """History of a load (0..1), newest at the right edge, filled from the bottom; the colour follows the height."""
    c = Canvas(width, height, ascii_only)
    w, h = c.dots
    recent = list(values)[-w:]
    for i, v in enumerate(recent):
        if not math.isfinite(v):
            continue
        x = w - len(recent) + i
        for y in range(max(1, round(min(max(v, 0.0), 1.0) * h))):
            c.dot(x, y, p.at(p.load, (y // 4 + 0.5) / max(height, 1)))
    return c.lines()


def curves(series: Sequence[tuple[Sequence[tuple[float, float]], str]], width: int, height: int,
           ascii_only: bool = False) -> tuple[list[Text], tuple[float, float] | None]:
    """Line plots of ``(x, y)`` points in one frame. Returns the lines and the range of ``y`` (``None``: no points)."""
    c = Canvas(width, height, ascii_only)
    w, h = c.dots
    clean = [([(x, y) for x, y in pts if math.isfinite(x) and math.isfinite(y)], col) for pts, col in series]
    every = [q for pts, _ in clean for q in pts]
    if not every or not w or not h:
        return c.lines(), None
    x0, x1 = min(q[0] for q in every), max(q[0] for q in every)
    y0, y1 = min(q[1] for q in every), max(q[1] for q in every)
    for pts, colour in clean:
        cols: dict[int, list[float]] = {}
        for x, y in pts:
            cols.setdefault(round((x - x0) / (x1 - x0) * (w - 1)) if x1 > x0 else w // 2, []).append(y)
        last: tuple[int, int] | None = None
        for col in sorted(cols):
            mean = sum(cols[col]) / len(cols[col])
            row = round((mean - y0) / (y1 - y0) * (h - 1)) if y1 > y0 else h // 2
            if last is None:
                c.dot(col, row, colour)
            else:
                steps = max(col - last[0], abs(row - last[1]), 1)
                for k in range(1, steps + 1):
                    c.dot(last[0] + round((col - last[0]) * k / steps), last[1] + round((row - last[1]) * k / steps),
                          colour)
            last = (col, row)
    return c.lines(), (y0, y1)


def number(v: float | None) -> str:
    """A metric in few characters."""
    if v is None:
        return "—"
    if not math.isfinite(v):
        return str(v)
    a = abs(v)
    if v == int(v) and a < 1e5:
        return str(int(v))
    if a >= 1e5 or a < 1e-3:
        return f"{v:.2e}"
    return f"{v:.4g}"


def count(n: float | None) -> str:
    """8940000 -> 8.94M"""
    if n is None:
        return "—"
    for unit, size in (("G", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= size:
            return f"{n / size:.3g}{unit}"
    return f"{n:.3g}"


def size_pair(used: float, total: float) -> str:
    """Bytes as ``18.2/24.0 GB``."""
    unit, div = ("TB", 2**40) if total >= 2**40 else ("GB", 2**30)
    return f"{used / div:.1f}/{total / div:.1f} {unit}"

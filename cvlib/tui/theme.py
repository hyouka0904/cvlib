"""Colours of the terminal interface."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

RGB = tuple[int, int, int]


def rgb(code: str) -> RGB:
    return int(code[1:3], 16), int(code[3:5], 16), int(code[5:7], 16)


def hexa(c: RGB) -> str:
    return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"


@dataclass(frozen=True)
class Palette:
    name: str
    dark: bool
    bg: str
    fg: str
    dim: str
    empty: str  # the unfilled part of a meter
    cursor: str  # background of the selected row
    key: str  # keyboard hints
    gpu: str
    system: str
    queue: str
    run: str
    command: str
    good: str
    warn: str
    bad: str
    load: tuple[str, ...]  # low to high
    progress: tuple[str, ...]
    banner: tuple[str, ...]
    lines: tuple[str, ...]  # curves of compared runs

    def at(self, stops: tuple[str, ...], t: float) -> str:
        """The colour at ``t`` (0..1) of a gradient, in 64 steps."""
        return blend(stops, round(min(max(t, 0.0), 1.0) * 64))


@lru_cache(4096)
def blend(stops: tuple[str, ...], step: int) -> str:
    t = step / 64 * (len(stops) - 1)
    i = min(int(t), max(len(stops) - 2, 0))
    a, b = rgb(stops[i]), rgb(stops[min(i + 1, len(stops) - 1)])
    return hexa(tuple(round(p + (q - p) * (t - i)) for p, q in zip(a, b)))  # type: ignore[arg-type]


_LINES = ("#fab387", "#89b4fa", "#a6e3a1", "#f38ba8", "#cba6f7", "#f9e2af")
PALETTES: dict[str, Palette] = {p.name: p for p in (
    Palette("dark", True, "#10121b", "#cdd6f4", "#8287a0", "#313244", "#31324e", "#f38ba8", "#a6e3a1", "#89dceb",
            "#cba6f7", "#fab387", "#f9e2af", "#a6e3a1", "#f9e2af", "#f38ba8", ("#50dc8c", "#f9e278", "#f35f78"),
            ("#89b4fa", "#cba6f7", "#f582be"), ("#89b4fa", "#cba6f7", "#f582be", "#fab387"), _LINES),
    Palette("light", False, "#f6f7fb", "#2b2f45", "#6a6f87", "#d5d8e4", "#dfe3f5", "#c2255c", "#2b8a3e", "#0b7285",
            "#6741d9", "#c2410c", "#8a6100", "#2b8a3e", "#8a6100", "#c92a2a", ("#2f9e44", "#b7791f", "#d6336c"),
            ("#1c62d1", "#7048e8", "#c2255c"), ("#1c62d1", "#7048e8", "#c2255c", "#d9480f"),
            ("#c2410c", "#1c62d1", "#2b8a3e", "#c2255c", "#7048e8", "#8a6100")),
    Palette("contrast", True, "#000000", "#ffffff", "#d0d0d0", "#505050", "#0000d0", "#ffff00", "#00ff00", "#00ffff",
            "#ff80ff", "#ffb000", "#ffff00", "#00ff00", "#ffff00", "#ff6060", ("#00ff00", "#ffff00", "#ff6060"),
            ("#00ffff", "#ffffff"), ("#00ffff", "#ffff00"),
            ("#ffb000", "#00ffff", "#00ff00", "#ff6060", "#ff80ff", "#ffffff")),
    Palette("mono", True, "#000000", "#e0e0e0", "#a0a0a0", "#404040", "#404040", "#ffffff", "#e0e0e0", "#e0e0e0",
            "#e0e0e0", "#e0e0e0", "#e0e0e0", "#ffffff", "#e0e0e0", "#ffffff", ("#a0a0a0", "#ffffff"),
            ("#a0a0a0", "#ffffff"), ("#c0c0c0", "#ffffff"), ("#ffffff", "#b0b0b0", "#808080")),
)}

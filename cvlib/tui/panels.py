"""The contents of the panels as lines of text, for a given width and height. No widget and no state."""

from __future__ import annotations

import platform
import time
from typing import Any

from rich.text import Text

from cvlib.tui import draw
from cvlib.tui.commands import service_line
from cvlib.tui.data import GpuRow, JobRow, RunView, Snapshot, System
from cvlib.tui.i18n import Translator
from cvlib.tui.settings import plain
from cvlib.tui.theme import Palette


class Pen:
    """Colours, language and character set, handed to every drawing function."""

    def __init__(self, palette: Palette, t: Translator, ascii_only: bool) -> None:
        self.p, self.t, self.ascii = palette, t, ascii_only

    def plain(self, text: Text) -> Text:
        """Without characters the terminal cannot show."""
        if self.ascii:
            safe = plain(text.plain)
            if len(safe) == len(text.plain):
                text.plain = safe
            else:  # wide characters became two: piece by piece, so the colours stay in place
                out = Text(no_wrap=True, end="")
                for part in text.divide(sorted({x for s in text.spans for x in (s.start, s.end)})):
                    out.append(plain(part.plain), part.spans[0].style if part.spans else None)
                return out
        return text

    def line(self, *parts: tuple[str, str] | str | Text, bg: str | None = None) -> Text:
        out = Text(no_wrap=True, end="")
        for part in parts:
            if isinstance(part, Text):
                out.append_text(part)
            elif isinstance(part, str):
                out.append(part, draw.ink(self.p.fg, bg))
            else:
                out.append(part[0], draw.ink(part[1], bg))
        return out

    def keys(self, *pairs: tuple[str, str], width: int = 10**6) -> Text:
        """Keyboard hints; those that do not fit are left out."""
        out = Text(no_wrap=True, end="")
        for key, text in pairs:
            if draw.cell_len(out.plain) + draw.cell_len(key) + draw.cell_len(text) + 1 > width:
                break
            out.append(key, draw.ink(self.p.key, None, True))
            out.append(f" {text}   ", draw.ink(self.p.dim))
        if draw.cell_len(out.plain) > width:
            out.rstrip()
        return out


def duration(seconds: float, t: Translator) -> str:
    s = int(seconds)
    d, h, m = s // 86400, s % 86400 // 3600, s % 3600 // 60
    zh = t.lang == "zh-TW"
    if d:
        return f"{d} 天 {h} 小時" if zh else f"{d}d {h}h"
    if h:
        return f"{h} 小時 {m} 分" if zh else f"{h}h {m:02d}m"
    if m:
        return f"{m} 分 {s % 60} 秒" if zh else f"{m}m {s % 60:02d}s"
    return f"{s} 秒" if zh else f"{s}s"


def percent(v: float | None, width: int = 4) -> str:
    return draw.fit("—" if v is None else f"{int(v * 100)}%", width, right=True)


def header(pen: Pen, service: dict[str, Any] | None, width: int, starting: bool = False) -> list[Text]:
    """The word art with the machine and the state of the queue beside it."""
    p, t = pen.p, pen.t
    art = draw.banner(p, pen.ascii)
    side = [pen.line(), pen.line(t("tagline")), pen.line((t("flow"), p.dim)), pen.line(),
            state(pen, service, starting), pen.line()]
    out = []
    for a, b in zip(art, side):
        row = pen.line("  ", a, "    ", b)
        row.truncate(max(width, 1), overflow="ellipsis")
        out.append(row)
    return out


def state(pen: Pen, service: dict[str, Any] | None, starting: bool = False) -> Text:
    p, t = pen.p, pen.t
    if starting:
        return pen.line(("● ", p.warn), t("service_starting"))
    parts = [("● ", p.good if service else p.bad), service_line(t, service), "   ", (platform.node(), p.system)]
    if service and service.get("kind") == "daemon":
        parts += ["   ", (t("stays"), p.dim)]
    return pen.line(*parts)


def _load_colour(p: Palette, v: float | None) -> str:
    return p.dim if v is None else p.at(p.load, v)


def gpu(pen: Pen, gpus: list[GpuRow], width: int, height: int) -> list[Text]:
    p, t = pen.p, pen.t
    if not gpus:
        return [pen.line((draw.fit(t("no_gpu"), width).rstrip(), p.dim))]
    each = max(height // len(gpus), 1)
    graph = min(each - 2, 6)
    shown = gpus if each >= 2 else gpus[: max(height - 1, 1)] if len(gpus) > height else gpus
    out: list[Text] = []
    for g in shown:
        mem = draw.size_pair(*g.memory) if g.memory else "—"
        temp = "—" if g.temperature is None else f"{g.temperature:.0f}°C"
        bar = max(width - 7 - 1 - 4 - 2 - 14 - 1 - 5, 4)
        out.append(pen.line((f"GPU {g.index:<3}", p.gpu), draw.meter(g.util, bar, p, ascii_only=pen.ascii), " ",
                            (percent(g.util), _load_colour(p, g.util)), "  ", draw.fit(mem, 14), " ",
                            (draw.fit(temp, 5, right=True),
                             _load_colour(p, None if g.temperature is None else (g.temperature - 30) / 60))))
        if each < 2:
            continue
        who = {"job": g.who, "others": t("gpu_others", who=g.who or t("someone")), "reserved": t("gpu_reserved"),
               "free": t("gpu_free")}[g.owner]
        name = f"  {g.name}"
        room = width - 2
        text = draw.fit(who, min(draw.cell_len(who), room))
        out.append(pen.line(("└ ", p.dim), (text, p.run if g.owner == "job" else p.warn if g.owner == "others"
                                            else p.dim),
                            (draw.fit(name, room - draw.cell_len(text)).rstrip(), p.dim)))
        if graph > 0:
            out += draw.area(list(g.history), width, graph, p, pen.ascii)
    if len(shown) < len(gpus):
        out.append(pen.line((t("more", n=len(gpus) - len(shown)), p.dim)))
    return out[:height]


def system(pen: Pen, s: System, width: int, height: int) -> list[Text]:
    p, t = pen.p, pen.t
    rows: list[tuple[str, float | None, str]] = [("CPU", s.cpu, percent(s.cpu, 0).strip() or f"{s.cpu:.0%}")]
    rows[0] = ("CPU", s.cpu, f"{s.cpu:.0%}")
    rows.append((t("memory"), s.memory[0] / max(s.memory[1], 1), draw.size_pair(*s.memory)))
    if s.disk:
        rows.append((t("disk"), s.disk[0] / max(s.disk[1], 1), draw.size_pair(*s.disk)))
    label = max(draw.cell_len(r[0]) for r in rows) + 2
    bar = max(width - label - 2 - 16, 4)
    out = [pen.line((draw.fit(n, label), p.system), draw.meter(v, bar, p, ascii_only=pen.ascii), "  ",
                    (draw.fit(text, 16).rstrip(), _load_colour(p, v))) for n, v, text in rows]
    if height - len(out) >= 4:
        out += [pen.line(), pen.line((t("cpu_history"), p.dim))]
        out += draw.area(list(s.history), width, min(height - len(out), 8), p, pen.ascii)
    return out[:height]


def status_colour(p: Palette, status: str) -> str:
    return {"running": p.run, "queued": p.system, "done": p.good, "failed": p.bad, "paused": p.warn,
            "pausing": p.warn, "cancelling": p.warn}.get(status, p.dim)


def queue(pen: Pen, jobs: list[JobRow], selected: int | None, marked: set[int], top: int, width: int, height: int,
          keys: bool = True) -> list[Text]:
    """A heading, ``height - 2`` jobs from ``top`` on, and the keys."""
    p, t = pen.p, pen.t
    if not jobs:
        return [pen.line((draw.fit(t("no_jobs"), width).rstrip(), p.dim))]
    n = max(len(str(max(j.id for j in jobs))), 3) + 1
    status = 11 if t.lang == "en" else 9
    value, bar = 9, 12 if width >= 70 else 8 if width >= 54 else 0
    name = max(width - n - 2 - status - (bar + 1 if bar else 0) - 5 - value, 6)
    metrics = {j.metric for j in jobs if j.metric}
    head = metrics.pop() if len(metrics) == 1 else t("metric")
    out = [pen.line((draw.fit("#", n, right=True) + "  " + draw.fit(t("name"), name) + draw.fit(t("status"), status)
                     + draw.fit(t("progress") if bar else "%", (bar + 1 if bar else 0) + 4, right=not bar) + " "
                     + draw.fit(head, value, right=True), p.dim))]
    for j in jobs[top:top + max(height - (2 if keys else 1), 1)]:
        bg = p.cursor if j.id == selected else None
        mark = "×" if j.id in marked else " "
        progress = j.progress if j.progress is not None or j.status != "queued" else 0.0
        parts: list[Any] = [(draw.fit(str(j.id), n, right=True), p.dim), (f"{mark} ", p.key),
                            draw.fit(j.name, name - 1) + " ", (draw.fit(t(j.status), status),
                                                               status_colour(p, j.status))]
        if bar:
            parts += [draw.meter(progress, bar, p, p.progress, pen.ascii, bg), " "]
        parts += [(percent(progress), p.dim), " ", draw.fit(draw.number(j.value), value, right=True)]
        out.append(pen.line(*parts, bg=bg))
    if keys:
        out += [pen.line()] * (height - 1 - len(out))
        out.append(pen.keys(("↑↓", t("select")), ("p", t("pause")), ("r", t("resume")), ("x", t("cancel")),
                            ("+/-", t("priority")), ("↵", t("details")), ("Space", t("k_mark")), width=width))
    return out[:height]


def run(pen: Pen, v: RunView | None, width: int, height: int) -> list[Text]:
    """Two curves side by side, the numbers and the end of the log."""
    p, t = pen.p, pen.t
    if v is None:
        return [pen.line((t("no_run"), p.dim))]
    if v.job.status == "failed" and not v.loss:
        lines = [pen.line((x, p.bad)) for x in draw.wrap(draw.printable(v.error or t("failed")), width)]
        lines = lines[:max(height * 2 // 3, 1)]
        return (lines + [pen.line()] + log_lines(pen, v.log, width, height - len(lines) - 1))[:height]
    if not v.loss and not v.values:
        note = t("waiting_gpu", n=v.job.gpus) if v.job.status == "queued" and v.job.gpus else t("no_metrics")
        best = [pen.line((f"{v.job.metric} ", p.dim), (draw.number(v.best), p.good))] if v.best is not None else []
        lines = [*best, pen.line((note if not best else "", p.dim)), pen.line()]
        return (lines + log_lines(pen, v.log, width, height - len(lines)))[:height]
    side = (width - 4) // 2
    rest = 3 if height >= 9 else 2
    tall = max(height - 1 - rest, 1)
    left, lr = draw.curves([(v.loss, p.run)], side, tall, pen.ascii)
    right, vr = draw.curves([(v.values, p.good)], side, tall, pen.ascii)

    def title(name: str, colour: str, span: tuple[float, float] | None) -> Text:
        numbers = f"{draw.number(span[0])} – {draw.number(span[1])}" if span else ""
        numbers = numbers.replace("–", "-") if pen.ascii else numbers
        room = side - draw.cell_len(numbers)
        return pen.line((draw.fit(name, room), colour), (numbers, p.dim)) if room > 4 else pen.line(
            (draw.fit(name, side), colour))

    out = [pen.line(title(t("train_loss"), p.run, lr), "    ", title(t("val", name=v.job.metric), p.good, vr))]
    out += [pen.line(a, "    ", b) for a, b in zip(left, right)]
    facts: list[Any] = []
    if v.epoch is not None:
        facts += [("epoch ", p.dim), f"{v.epoch}{f'/{v.epochs}' if v.epochs else ''}   "]
    if v.lr is not None:
        facts += [("lr ", p.dim), f"{draw.number(v.lr)}   "]
    if v.best is not None:
        facts += [(f"{t('best')} ", p.dim), (draw.number(v.best), p.good), "   "]
    if v.paper is not None:
        facts += [(f"{t('paper')} ", p.dim), (draw.number(v.paper), p.dim)]
    row = pen.line(*facts)
    row.truncate(width)
    out += [pen.line()] if rest == 3 else []
    out += [row, *log_lines(pen, v.log, width, 1)]
    return out[:height]


def log_lines(pen: Pen, lines: list[str], width: int, height: int) -> list[Text]:
    if height <= 0:
        return []
    if not lines:
        return [pen.line((pen.t("no_log"), pen.p.dim))]
    return [pen.line((draw.fit(x, width).rstrip(), pen.p.dim)) for x in lines[-height:]]


def run_title(pen: Pen, v: RunView | None) -> tuple[str, str]:
    """Title and the note at the right."""
    if v is None:
        return pen.t("run"), ""
    note = pen.t("left", t=duration(v.left, pen.t)) if v.left is not None else pen.t(v.job.status)
    return f"#{v.job.id} {v.job.name}", note


def compare(pen: Pen, rep: dict[str, Any], width: int) -> list[Text]:
    """A comparison report (:mod:`cvlib.fairness`): the table, what makes the rows hard to compare, the error types."""
    from cvlib.fairness import ERRORS, name_of, tr

    p, t, lang, rows = pen.p, pen.t, rep["lang"], rep["rows"]
    left = ("task", "metric")
    columns = [("task", t("task"), 15), ("metric", t("metric"), 9), ("score", tr(lang, "score"), 9),
               ("group", tr(lang, "group"), 6), ("paper_score", t("paper"), 6), ("epoch", "epoch", 5),
               ("size_text", t("params"), 7), ("gflops", "GFLOPs", 7), ("speed_text", "ms", 7)]
    for drop in ("task", "epoch", "gflops", "paper_score", "metric"):  # the least needed first
        if width - sum(w + 1 for _, _, w in columns) >= 20:
            break
        columns = [c for c in columns if c[0] != drop]
    name = max(min(width - sum(w + 1 for _, _, w in columns), 40), 12)
    head = [draw.fit(t("name"), name), *(draw.fit(n, w, right=k not in left) for k, n, w in columns)]
    out = [pen.line((" ".join(head), p.dim))]
    for i, r in enumerate(rows):
        label = f"{t('external')} {name_of(r)}" if r["external"] else name_of(r)
        cells: list[Any] = [(draw.fit(label, name), p.lines[i % len(p.lines)])]
        for k, _, w in columns:
            text = "—" if r[k] is None or r[k] == "" else str(r[k])
            if k == "score":
                text = ("* " if r["best"] else "") + text + ("~" if r["trial"] else "")
            cells += [" ", (draw.fit(text, w, right=k not in left), p.good if k == "score" and r["best"] else p.fg)]
        out.append(pen.line(*cells))
    if any(r["trial"] for r in rows):
        out.append(pen.line((f"~ {tr(lang, 'trial')}", p.dim)))
    if rep["checks"]:
        out += [pen.line(), pen.line((tr(lang, "fairness"), p.system))]
        look = {"bad": ("✗" if not pen.ascii else "x", p.bad), "note": ("!", p.warn),
                "ok": ("✓" if not pen.ascii else "ok", p.good)}
        for c in rep["checks"]:
            mark, style = look[c["level"]]
            lines = draw.wrap(f"{c['title']}: {c['text']}", max(width - 3, 10))
            out += [pen.line((draw.fit(mark if k == 0 else "", 3), style), x) for k, x in enumerate(lines)]
            if c["level"] != "ok":
                for g in c["groups"]:
                    out += [pen.line((f"     {x}", p.dim))
                            for x in draw.wrap(f"{g['models']}: {g['value']}", max(width - 5, 10))]
    broken = [r for r in rows if r["errors"]]
    if broken:
        name = max(min(width - 6 * 13, 40), 12)
        w = min(max((width - name) // 6 - 1, 5), 12)
        out += [pen.line(), pen.line((tr(lang, "errors"), p.system))]
        out.append(pen.line((" ".join([" " * name, *(draw.fit(tr(lang, k), w, right=True) for k in ERRORS)]), p.dim)))
        for r in broken:
            out.append(pen.line(draw.fit(name_of(r), name), " ", " ".join(
                draw.fit(f"+{r['errors'][k] * 100:.1f}", w, right=True) for k in ERRORS)))
    return out


def snapshot_counts(pen: Pen, s: Snapshot) -> str:
    c = s.counts
    active = sum(c.get(k, 0) for k in ("running", "pausing", "cancelling"))
    return pen.t("counts", running=active, queued=c.get("queued", 0))


def clock() -> str:
    return time.strftime("%H:%M:%S")

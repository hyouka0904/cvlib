"""The screen: panels, keys and the command line around :mod:`cvlib.tui.data` and :mod:`cvlib.tui.commands`."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from typing import Any

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.geometry import Size
from textual.markup import escape
from textual.theme import Theme
from textual.widget import Widget
from textual.widgets import Input, Static

from cvlib.scheduler import service
from cvlib.tui import commands, draw, panels
from cvlib.tui.commands import CommandError, Context
from cvlib.tui.data import Backend, RunView, Snapshot
from cvlib.tui.i18n import Translator
from cvlib.tui.pages import ComparePage, Confirm, HelpPage, LogPage, NewPage, Page, TextPage, WatchPage
from cvlib.tui.settings import History, Settings, plain
from cvlib.tui.theme import PALETTES, Palette

WIDE, TALL = 120, 34  # from here on: every panel at once, and the word art
LEAST = (80, 24)
PANELS = ("gpu", "system", "queue", "run", "command")


def _theme(p: Palette) -> Theme:
    return Theme(name=f"cvlib-{p.name}", primary=p.system, secondary=p.queue, accent=p.command, warning=p.warn,
                 error=p.bad, success=p.good, foreground=p.fg, background=p.bg, surface=p.bg, panel=p.cursor,
                 dark=p.dark, variables={"input-cursor-background": p.command, "input-cursor-foreground": p.bg,
                                         "input-selection-background": p.cursor, "block-cursor-background": p.cursor,
                                         "block-cursor-foreground": p.fg, "block-cursor-text-style": "none",
                                         "block-cursor-blurred-background": p.cursor,
                                         "block-cursor-blurred-foreground": p.fg,
                                         "scrollbar": p.empty, "scrollbar-background": p.bg})


class Panel(Static, can_focus=True):
    """A framed panel with its number; the application draws what is inside."""

    def __init__(self, name: str, number: int) -> None:
        super().__init__(id=name)
        self.number = number
        self._last: Text | None = None

    def show(self, lines: list[Text]) -> None:
        text = Text("\n", no_wrap=True, end="").join(lines)
        if text != self._last:
            self._last = text
            self.update(text)

    def on_focus(self) -> None:
        self.app.focused_panel(self.id or "")  # type: ignore[attr-defined]

    def on_blur(self) -> None:
        self.app.restyle()  # type: ignore[attr-defined]


class QueuePanel(Panel):
    app: CvlibApp

    def on_key(self, event: events.Key) -> None:
        page = max(self.content_size.height - 3, 1)
        step = {"up": -1, "k": -1, "down": 1, "j": 1, "pageup": -page, "pagedown": page, "home": -10**9,
                "end": 10**9}.get(event.key)
        if step is not None:
            event.stop()
            self.app.select(step)

    def on_mouse_scroll_up(self) -> None:
        self.app.select(-1)

    def on_mouse_scroll_down(self) -> None:
        self.app.select(1)

    def on_click(self, event: events.Click) -> None:
        row = self.app.top + event.get_content_offset_capture(self).y - 1
        jobs = self.app.jobs
        if row >= self.app.top and row < len(jobs):
            again = jobs[row].id == self.app.job_id
            self.app.pick(jobs[row].id)
            if again and event.chain == 2:
                self.app.action_details()


class CommandInput(Input):
    """The command line: ``Tab`` completes, the arrows choose a completion or an earlier line."""

    app: CvlibApp
    BINDINGS = [
        Binding("up", "step(-1)", show=False, priority=True), Binding("down", "step(1)", show=False, priority=True),
        Binding("tab", "complete", show=False, priority=True),
        Binding("escape", "close", show=False, priority=True),
        Binding("ctrl+c", "clear", show=False, priority=True),
    ]

    def __init__(self) -> None:
        super().__init__(id="line", compact=True, select_on_focus=False)
        self.found: list[tuple[str, str, str]] = []
        self.at = 0
        self.chosen = False  # moved with the arrows
        self.browsing = False  # among earlier lines

    def look(self) -> None:
        self.found = [] if self.browsing else commands.suggestions(self.app.ctx, self.value)
        self.at, self.chosen = 0, False
        self.app.draw_command()

    def put(self, value: str) -> None:
        self.value = value
        self.cursor_position = len(value)

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()
        if self.browsing and event.value != self.app.history_line:
            self.browsing = False
        self.look()

    def action_step(self, step: int) -> None:
        if self.found and not self.browsing:
            self.at, self.chosen = (self.at + step) % len(self.found), True
            self.app.draw_command()
            return
        line = self.app.history.move(step)
        if line is not None:
            self.browsing = bool(line)
            self.app.history_line = line
            self.put(line)

    def action_complete(self) -> None:
        if self.found:
            self.put(self.found[self.at][0])

    def action_clear(self) -> None:
        if self.value:
            self.put("")
        else:
            self.app.action_leave()

    def action_close(self) -> None:
        self.put("")
        self.app.action_panel("queue" if self.app.active == "command" else self.app.active)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        line = self.value.strip()
        if self.found and not self.browsing:
            whole = self.value[1:].strip().lower() in commands.COMMANDS
            # half a command name, or a choice from the list
            if self.chosen or (len(line) > 1 and " " not in line and not whole):
                line = self.found[self.at][0]
                name = line[1:].strip()
                needs = commands.COMMANDS.get(name)
                if line.endswith(" ") and needs and not needs.args.startswith("["):
                    self.put(line)  # arguments are missing
                    return
                if self.chosen and " " in line.strip():
                    self.put(line)
                    self.chosen = False
                    return
        self.browsing = False
        self.put("")
        if line.strip("/ "):
            self.app.run_line(line.strip())

    def on_focus(self) -> None:
        self.app.focused_panel("command")
        self.look()

    def on_blur(self) -> None:
        self.found = []
        self.app.restyle()
        self.app.draw_command()


class CvlibApp(App[None]):
    TITLE = "cvlib"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen { background: $background; color: $foreground; layout: vertical; }
    #head { height: 7; padding-top: 0; }
    #tabs { height: 1; padding: 0 1; }
    #body { height: 1fr; }
    #upper { height: 1fr; } #lower { height: 1fr; }
    Panel { width: 1fr; height: 1fr; padding: 0 1; }
    #command { height: 8; padding: 0 1; }
    #prompt { height: 1; } #prompt-mark { width: 2; }
    CommandInput, #new Input { width: 1fr; height: 1; border: none; padding: 0; background: $background; }
    #output { height: 1fr; }
    #keys, #page-keys { height: 1; padding: 0 2; }
    #small { height: 1fr; content-align: center middle; display: none; }
    Pager { height: 1fr; padding: 0 1; }
    Confirm { align: center middle; background: $background 60%; }
    #confirm { width: auto; max-width: 74; min-width: 40; height: auto; padding: 1 2; background: $background; }
    #new { height: 1fr; padding: 1 2; }
    #new-steps { height: 3; } #new-filter { margin-bottom: 1; }
    #new-list { height: 1fr; border: none; padding: 0; background: $background; }
    #new-form { height: auto; } .new-label { height: 1; color: $foreground; }
    #new-form Input { margin-bottom: 1; background: $panel; }
    #new-note { height: auto; max-height: 12; }
    """
    BINDINGS = [
        # first in line, so that the characters after it already reach the command line
        Binding("slash", "type('/')", show=False, priority=True), Binding("n", "new", show=False),
        Binding("c", "compare", show=False), Binding("t", "next_theme", show=False),
        Binding("question_mark", "help", show=False), Binding("q", "leave", show=False),
        Binding("p", "job('pause')", show=False), Binding("r", "job('resume')", show=False),
        Binding("x", "cancel_job", show=False), Binding("l", "log", show=False),
        Binding("plus,equals_sign", "priority(1)", show=False), Binding("minus", "priority(-1)", show=False),
        Binding("space", "mark", show=False), Binding("enter", "details", show=False),
        Binding("ctrl+c", "leave", show=False, priority=False),
        *(Binding(str(i + 1), f"panel('{n}')", show=False) for i, n in enumerate(PANELS)),
    ]

    def __init__(self, db: str | None = None, autostart: bool = True, interval: float = 1.0) -> None:
        self.settings = Settings.load()
        super().__init__()
        for p in PALETTES.values():
            self.register_theme(_theme(p))
        self.backend = Backend(db)
        self.autostart, self.interval = autostart, interval
        self.history, self.history_line = History(), ""
        self.room = Size(*LEAST)  # of the terminal
        self.snap: Snapshot | None = None
        self.view: RunView | None = None
        self.job_id: int | None = None
        self.marked: set[int] = set()
        self.top = 0
        self.active = "queue"  # the panel on a narrow screen
        self.messages: list[tuple[str, bool]] = []  # what the last command said, and whether it is an error
        self.running = 0  # commands that still work
        self.starting = False
        self._poll = threading.Lock()
        self._again = False
        self.ctx = Context(self.backend, self, Translator(self.settings.language))
        self._apply_settings()

    # ------------------------------------------------------------------ settings
    def _apply_settings(self) -> None:
        self.t = self.ctx.t = Translator(self.settings.language)
        self.pen = panels.Pen(PALETTES[self.settings.theme], self.t, self.settings.plain)
        self.theme = f"cvlib-{self.settings.theme}"

    def _changed_settings(self) -> None:
        self.settings.save()
        self._apply_settings()
        if self.is_running:
            self.restyle()
            self.redraw()

    def set_theme(self, name: str) -> None:
        self.settings.theme = name
        self.on_screen(self._changed_settings)

    def set_ascii(self, on: bool) -> None:
        self.settings.ascii = on
        self.on_screen(self._changed_settings)

    def set_language(self, name: str) -> None:
        self.settings.lang = name
        self.on_screen(self._changed_settings)

    # ------------------------------------------------------------------ threads
    def on_screen(self, fn: Callable[..., Any], *args: Any) -> None:
        """Call ``fn`` in the thread of the screen."""
        if threading.get_ident() == self._thread_id:
            fn(*args)
        else:
            self.post_from_thread(fn, *args)

    def post_from_thread(self, fn: Callable[..., Any], *args: Any) -> None:
        with contextlib.suppress(RuntimeError):  # the application has ended meanwhile
            self.call_from_thread(fn, *args)

    # ------------------------------------------------------------------ layout
    def compose(self) -> ComposeResult:
        yield Static(id="head")
        yield Static(id="tabs")
        with Vertical(id="body"):
            with Horizontal(id="upper"):
                yield Panel("gpu", 1)
                yield Panel("system", 2)
            with Horizontal(id="lower"):
                yield QueuePanel("queue", 3)
                yield Panel("run", 4)
        with Vertical(id="command"):
            with Horizontal(id="prompt"):
                yield Static(id="prompt-mark")
                yield CommandInput()
            yield Static(id="output")
        yield Static(id="keys")
        yield Static(id="small")

    @property
    def wide(self) -> bool:
        return self.room.width >= WIDE

    def main(self) -> Any:
        """The first screen, also while a page covers it."""
        return self.screen_stack[0]

    def get(self, selector: str) -> Any:
        return self.main().query_one(selector)

    def on_mount(self) -> None:
        self.room = self.size
        self.arrange()
        self.get("#queue").focus()
        self.redraw()
        self.set_interval(self.interval, self.poll)
        self.poll()
        if self.autostart:
            self.starting = True
            self.run_worker(self._start_service, thread=True)

    def on_resize(self, event: events.Resize) -> None:
        self.room = event.size  # ``App.size`` follows only later
        self.arrange()
        self.call_after_refresh(self.redraw)

    def arrange(self) -> None:
        w, h = self.room
        small = w < LEAST[0] or h < LEAST[1]
        full = self.wide and h >= TALL
        shown = {"#head": full, "#tabs": not full, "#body": True, "#command": True, "#keys": True}
        for sel, on in shown.items():
            self.get(sel).display = on and not small
        notice = self.get("#small")
        notice.display = small
        if small:
            notice.update(self.pen.plain(self.pen.line(self.t("small", w=w, h=h))))
        one = not self.wide
        active = "queue" if self.active == "command" else self.active
        for name in PANELS[:4]:
            self.get(f"#{name}").display = not one or name == active
        self.get("#upper").display = not one or active in ("gpu", "system")
        self.get("#lower").display = not one or active in ("queue", "run")
        busy = self.get("#line").has_focus or bool(self.messages) or self.running
        self.get("#command").styles.height = 8 if full else 8 if busy else 3
        self.restyle()

    def frame(self, w: Widget, colour: str, title: str, note: str = "", number: int = 0, focus: bool = True) -> None:
        """Border, title and the note at the right of a panel."""
        p = self.pen.p
        line = colour if focus else p.at((p.bg, colour), 0.5)
        w.styles.border = ("ascii" if self.pen.ascii else "round", line)
        if self.pen.ascii:
            title, note = plain(title), plain(note)
        key = f"[bold {p.key}]{number}[/] " if number else ""
        room = max(self.room.width // (2 if self.wide and number and number < 5 else 1) - 12, 8)
        title = draw.fit(title, min(draw.cell_len(title), room)) if title else ""
        w.border_title = f"{key}[{colour}]{escape(title)}[/]" if title else ""
        w.border_subtitle = f"[{p.fg}]{escape(note)}[/]" if note else ""
        w.styles.border_subtitle_align = "right"

    def restyle(self) -> None:
        if len(self.screen_stack) == 0 or not self.main().is_mounted:
            return
        p, t, s = self.pen.p, self.t, self.snap
        focused = {n: self.get(f"#{n}").has_focus for n in PANELS[:4]}
        gpus = str(len(s.gpus)) if s and s.gpus else ""
        cores = t("cores", n=s.system.cores) if s else ""
        title, note = panels.run_title(self.pen, self.view)
        self.frame(self.get("#gpu"), p.gpu, t("gpu"), gpus, 1, focused["gpu"])
        self.frame(self.get("#system"), p.system, t("system"), cores, 2, focused["system"])
        self.frame(self.get("#queue"), p.queue, t("queue"), panels.snapshot_counts(self.pen, s) if s else "", 3,
                   focused["queue"])
        self.frame(self.get("#run"), p.run, title, note, 4, focused["run"])
        self.frame(self.get("#command"), p.command, t("command"), t("working") if self.running else "", 5,
                   self.get("#line").has_focus)

    def focused_panel(self, name: str) -> None:
        self.active = name if name != "command" or self.wide else self.active
        self.arrange()
        self.call_after_refresh(self.redraw)

    # ------------------------------------------------------------------ drawing
    def redraw(self, only: tuple[str, ...] = PANELS) -> None:
        pen, s = self.pen, self.snap
        if not self.is_running:
            return
        if self.get("#head").display:
            rows = panels.header(pen, s.service if s else None, self.room.width, self.starting or s is None)
            self._put("#head", Text("\n", end="").join(rows))
        if self.get("#tabs").display:
            tabs = pen.line(("cvlib  ", pen.p.command))
            if not self.wide:
                tabs.append_text(pen.keys(*((str(i + 1), self.t(n)) for i, n in enumerate(PANELS[:4]))))
            tabs.append_text(panels.state(pen, s.service if s else None, self.starting or s is None))
            tabs.truncate(max(self.room.width - 2, 1), overflow="ellipsis")
            self._put("#tabs", tabs)
        if s:
            for name, draw_it in (("gpu", lambda w, h: panels.gpu(pen, s.gpus, w, h)),
                                  ("system", lambda w, h: panels.system(pen, s.system, w, h)),
                                  ("queue", self._queue_lines),
                                  ("run", lambda w, h: panels.run(pen, self.view, w, h))):
                panel = self.get(f"#{name}")
                size = panel.content_size
                if name in only and panel.display and panel.parent.display and size.width > 8 and size.height > 0:
                    panel.show([pen.plain(x) for x in draw_it(size.width, size.height)])
        self.draw_command()

    def _put(self, selector: str, text: Text) -> None:
        w = self.get(selector)
        text = self.pen.plain(text)
        if getattr(w, "_drawn", None) != text:
            w._drawn = text
            w.update(text)

    def _queue_lines(self, width: int, height: int) -> list[Text]:
        jobs = self.jobs
        room = max(height - 2, 1)
        at = next((i for i, j in enumerate(jobs) if j.id == self.job_id), 0)
        self.top = min(max(self.top, at - room + 1), at)
        self.top = max(min(self.top, len(jobs) - room), 0)
        return panels.queue(self.pen, jobs, self.job_id, self.marked, self.top, width, height)

    def draw_command(self) -> None:
        pen, p, t = self.pen, self.pen.p, self.t
        line = self.get(CommandInput)
        line.placeholder = plain(t("prompt")) if pen.ascii else t("prompt")
        self._put("#prompt-mark", pen.line(("❯ ", p.command)))
        size = self.get("#output").size
        rows: list[Text] = []
        if line.has_focus and line.found:
            room = max(size.height - 1, 1)
            start = max(min(line.at - room // 2, len(line.found) - room), 0)
            for i, (_, word, text) in enumerate(line.found[start:start + room], start):
                bg = p.cursor if i == line.at else None
                rows.append(pen.line((f"  {draw.fit(word, 34)}", p.command),
                                     (draw.fit(text, max(size.width - 38, 0)), p.fg if bg else p.dim), bg=bg))
        else:
            width = max(size.width - 2, 10)
            for text, bad in self.messages:
                rows += [pen.line((f"  {x}", p.bad if bad else p.fg)) for x in draw.wrap(text, width)]
            rows = rows[-max(size.height, 1):]
        self._put("#output", Text("\n", end="").join(rows))
        if line.has_focus:
            keys = pen.keys(("Tab", t("k_complete")), ("↑↓", t("select")), ("Enter", t("k_run")), ("Esc", t("k_close")),
                            width=self.room.width - 4)
        else:
            keys = pen.keys(("/", t("k_command")), ("1-5", t("k_panel")), ("n", t("k_new")), ("c", t("k_compare")),
                            ("l", t("log")), ("t", t("k_theme")), ("?", t("k_help")), ("q", t("k_quit")),
                            width=self.room.width - 4)
        self._put("#keys", keys)

    # ------------------------------------------------------------------ data
    @property
    def jobs(self) -> list[Any]:
        return self.snap.jobs if self.snap else []

    def poll(self) -> None:
        """Read everything in a thread; one reading at a time."""
        if not self._poll.acquire(blocking=False):
            self._again = True  # something changed meanwhile: once more afterwards
            return
        self._again = False

        def work() -> None:
            try:
                snap = self.backend.refresh()
                wanted = self.job_id
                if wanted is None or all(j.id != wanted for j in snap.jobs):
                    wanted = snap.jobs[0].id if snap.jobs else None
                view, error = self.backend.view(wanted) if wanted is not None else None, ""
            except Exception as e:  # noqa: BLE001  (a locked database for example: keep the last picture)
                snap, view, wanted, error = None, None, None, str(e) or type(e).__name__
            finally:
                self._poll.release()
            self.post_from_thread(self._polled, snap, view, wanted, error)

        self.run_worker(work, thread=True, exit_on_error=False)

    def _polled(self, snap: Snapshot | None, view: RunView | None, wanted: int | None, error: str) -> None:
        if snap is None:
            self.say(error, True)
            return
        before = self.jobs
        self.snap = snap
        ids = {j.id for j in snap.jobs}
        self.marked &= ids
        if self.job_id not in ids:  # it left the list: the one that took its place
            at = next((i for i, j in enumerate(before) if j.id == self.job_id), 0)
            self.job_id = snap.jobs[min(at, len(snap.jobs) - 1)].id if snap.jobs else None
        if self.job_id == wanted:
            self.view = view
        else:
            self._again = True
        self.restyle()
        self.redraw()
        if self._again:
            self.poll()

    def _start_service(self) -> None:
        error, hint = "", ""
        try:
            if service.status(self.backend.db) is None:
                service.start(self.backend.db)
                hint = service.LOGOUT_HINT if service.logout_kills() else ""
        except Exception as e:  # noqa: BLE001  (the display works without it)
            error = str(e) or type(e).__name__
        self.post_from_thread(self._started, error, hint)

    def _started(self, error: str, hint: str) -> None:
        self.starting = False
        if error or hint:
            self.say(error or self.t("warning", text=hint), bool(error))
        self.poll()

    # ------------------------------------------------------------------ the queue
    def select(self, step: int) -> None:
        if self.jobs:
            at = next((i for i, j in enumerate(self.jobs) if j.id == self.job_id), 0)
            self.pick(self.jobs[min(max(at + step, 0), len(self.jobs) - 1)].id)

    def pick(self, job_id: int) -> None:
        self.on_screen(self._pick, job_id)

    def _pick(self, job_id: int) -> None:
        if job_id != self.job_id:
            self.job_id = job_id
            self.redraw(("queue",))
            self.poll()

    def queued(self, job: Any) -> None:
        self.job_id = job.id
        self.say(self.t("added", id=job.id, name=job.name))
        for w in getattr(job, "warnings", None) or []:
            self.messages.append((self.t("warning", text=w), False))
        self.arrange()
        self.poll()

    def action_job(self, what: str) -> None:
        if self.job_id is not None:
            self.run_line(f"/{what} {self.job_id}", keep=False)

    def action_cancel_job(self) -> None:
        job = next((j for j in self.jobs if j.id == self.job_id), None)
        if job is None:
            return

        def answer(yes: bool | None) -> None:
            if yes:
                self.run_line(f"/cancel {job.id}", keep=False)

        self.push_screen(Confirm(self.t("sure_cancel", id=job.id, name=draw.fit(job.name, 30).rstrip())), answer)

    def action_priority(self, step: int) -> None:
        job = next((j for j in self.jobs if j.id == self.job_id), None)
        if job is not None:
            job.priority += step  # the next key press counts on
            self.run_line(f"/priority {job.id} {job.priority}", keep=False)

    def action_mark(self) -> None:
        if self.job_id is not None:
            self.marked ^= {self.job_id}
            self.say(self.t("marked", n=len(self.marked)))
            self.redraw()

    def action_details(self) -> None:
        if self.job_id is not None:
            self.open_job(self.job_id, "watch")

    def action_log(self) -> None:
        if self.job_id is not None:
            self.open_job(self.job_id, "log")

    # ------------------------------------------------------------------ keys
    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if len(self.screen_stack) > 1 and action in {
                "type", "new", "compare", "next_theme", "help", "leave", "job", "cancel_job", "log", "priority", "mark",
                "details", "panel"}:
            if action == "type":
                return isinstance(self.screen, Page)
            return action == "leave" and not isinstance(self.focused, Input)
        return action != "type" or not isinstance(self.focused, Input)

    def action_type(self, text: str) -> None:
        if isinstance(self.screen, Page):  # a command typed while a page is open closes it
            self.pop_screen()
        line = self.get(CommandInput)
        self.main().set_focus(line)  # at once: the next characters are already on their way
        line.put(text)

    def action_panel(self, name: str) -> None:
        if name == "command":
            self.main().set_focus(self.get(CommandInput))
            return
        self.active = name
        self.arrange()
        self.main().set_focus(self.get(f"#{name}"))

    def action_new(self) -> None:
        self.open_new()

    def action_compare(self) -> None:
        self.run_line("/compare " + " ".join(map(str, sorted(self.marked))), keep=False)

    def action_next_theme(self) -> None:
        names = list(PALETTES)
        self.run_line("/theme " + names[(names.index(self.settings.theme) + 1) % len(names)], keep=False)

    def action_help(self) -> None:
        self.open_help()

    def action_leave(self) -> None:
        self.leave()

    # ------------------------------------------------------------------ commands
    def say(self, text: str, bad: bool = False) -> None:
        self.messages = [(text, bad)]
        self.arrange()
        self.call_after_refresh(self.draw_command)

    def run_line(self, line: str, keep: bool = True) -> None:
        """Run a command line; ``keep`` it for the arrow keys."""
        if keep:
            self.history.add(line)
        if not line.startswith("/"):
            line = f"/{line}"
        name, _ = commands.parse(line)
        cmd = commands.COMMANDS.get(name)
        self.running += 1
        self.messages = [(self.t("working"), False)] if cmd and cmd.slow else []

        def work() -> None:
            lines, error = [], ""
            try:
                lines = commands.execute(self.ctx, line)
            except CommandError as e:
                error = str(e)
            except Exception as e:  # noqa: BLE001  (a mistake of ours must not close the display)
                error = f"{type(e).__name__}: {e}"
            self.on_screen(self._ran, lines, error)

        if cmd and cmd.slow:
            self.arrange()
            self.run_worker(work, thread=True, exit_on_error=False)
        else:
            work()

    def _ran(self, lines: list[str], error: str) -> None:
        self.running -= 1
        self.messages = [(error, True)] if error else [(x, False) for x in lines]
        self.arrange()
        self.call_after_refresh(self.draw_command)
        self.poll()

    # ------------------------------------------------------------------ what a command may ask
    def selected(self) -> int | None:
        return self.job_id

    def open_new(self) -> None:
        self.on_screen(self.push_screen, NewPage())

    def open_job(self, job_id: int, page: str) -> None:
        title = f"#{job_id}"
        self.on_screen(self.push_screen, WatchPage(title, job_id) if page == "watch"
                       else LogPage(f"{title} {self.t('log')}", job_id))

    def open_compare(self, ids: list[int], papers: list[str]) -> None:
        self.on_screen(self.push_screen, ComparePage(self.t("compare"), ids, papers))

    def open_help(self) -> None:
        self.on_screen(self.push_screen, HelpPage(self.t("help_title")))

    def show_text(self, title: str, lines: list[str]) -> None:
        self.on_screen(self.push_screen, TextPage(title, lines))

    def set_filter(self, name: str) -> None:
        self.backend.filter = name

    def leave(self) -> None:
        for child in list(self.ctx.children):  # a download or an import that still runs
            with contextlib.suppress(OSError):
                child.terminate()
        self.on_screen(self.exit)

    @staticmethod
    def split(line: str) -> list[str]:
        return commands.split(line)


def run(db: str | None = None) -> int:
    app = CvlibApp(db)
    try:
        app.run()
    finally:
        app.backend.close()
    return app.return_code or 0

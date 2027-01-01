"""Full-screen pages and dialogs: log, curves, comparison, text, help, confirmation and the new-experiment steps."""

from __future__ import annotations

import contextlib
import re
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen, Screen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from cvlib import catalog
from cvlib.compare import published_weights
from cvlib.tui import draw, panels
from cvlib.tui.commands import COMMANDS, CommandError
from cvlib.tui.settings import plain

if TYPE_CHECKING:
    from cvlib.tui.app import CvlibApp


class Pager(Static, can_focus=True):
    """Lines that scroll with the keys and the wheel."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.rows: list[Text] = []
        self.top = 0
        self.left = 0
        self.follow = False

    def set_rows(self, rows: list[Text]) -> None:
        self.rows = rows
        self.draw_rows()

    @property
    def last(self) -> int:
        return max(len(self.rows) - max(self.content_size.height, 1), 0)

    def draw_rows(self) -> None:
        self.top = self.last if self.follow else min(max(self.top, 0), self.last)
        h = max(self.content_size.height, 1)
        out = Text(no_wrap=True, end="")
        for i, row in enumerate(self.rows[self.top:self.top + h]):
            if i:
                out.append("\n")
            out.append_text(row[self.left:] if self.left else row)
        self.update(out)

    def move(self, step: int) -> None:
        self.top = min(max(self.top + step, 0), self.last)
        self.follow = self.follow and self.top == self.last
        self.draw_rows()

    def on_resize(self) -> None:
        self.draw_rows()

    def on_mouse_scroll_up(self) -> None:
        self.move(-3)

    def on_mouse_scroll_down(self) -> None:
        self.move(3)

    def on_key(self, event: events.Key) -> None:
        page = max(self.content_size.height - 1, 1)
        step = {"up": -1, "k": -1, "down": 1, "j": 1, "pageup": -page, "pagedown": page, "space": page}.get(event.key)
        if step is not None:
            self.move(step)
        elif event.key == "home":
            self.follow = False
            self.top = 0
            self.draw_rows()
        elif event.key == "end":
            self.top = self.last
            self.follow = True
            self.draw_rows()
        elif event.key in ("left", "right"):
            end = max((len(r) for r in self.rows), default=0) - 8  # something stays in sight
            self.left = max(min(self.left + (8 if event.key == "right" else -8), end), 0)
            self.draw_rows()
        else:
            return
        event.stop()


class Choices(OptionList):
    """Textual looks up lines it has not laid out yet when a page key arrives before the first drawing."""

    def action_page_down(self) -> None:
        with contextlib.suppress(KeyError):
            super().action_page_down()

    def action_page_up(self) -> None:
        with contextlib.suppress(KeyError):
            super().action_page_up()


class Page(Screen[None]):
    """A titled pager. ``load`` runs away from the screen's thread, again every second when ``live``."""

    app: CvlibApp
    live = False
    BINDINGS = [Binding("escape,q", "close", show=False)]

    def __init__(self, title: str) -> None:
        super().__init__()
        self.heading = title
        self._busy = False

    def compose(self) -> ComposeResult:
        yield Pager(id="pager")
        yield Static(id="page-keys")

    def on_mount(self) -> None:
        pager = self.query_one(Pager)
        self.app.frame(pager, self.app.pen.p.command, self.heading)
        self.query_one("#page-keys", Static).update(self.app.pen.plain(self.hint()))
        pager.focus()
        pager.set_rows([self.app.pen.line((self.app.t("working"), self.app.pen.p.dim))])
        self.reload()
        if self.live:
            self.set_interval(1.0, self.reload)

    def on_resize(self) -> None:
        self.call_after_refresh(self.reload)

    def hint(self) -> Text:
        t = self.app.t
        return self.app.pen.keys(("↑↓ PgUp PgDn", t("k_scroll")), ("/", t("k_command")), ("Esc", t("k_close")))

    def action_close(self) -> None:
        self.dismiss()

    def reload(self) -> None:
        if self._busy:
            return
        self._busy = True
        size = self.query_one(Pager).content_size

        def work() -> None:
            try:
                data = self.load()
                error = ""
            except Exception as e:  # noqa: BLE001  (shown on the page)
                data, error = None, str(e) or type(e).__name__
            self.app.post_from_thread(self._show, data, error, size)

        self.run_worker(work, thread=True)

    def _show(self, data: Any, error: str, size: Any) -> None:
        self._busy = False
        if not self.is_attached:
            return
        pen, pager = self.app.pen, self.query_one(Pager)
        now = pager.content_size
        rows = [pen.line((error, pen.p.bad))] if error else self.rows(data, max(now.width, 20), max(now.height, 1))
        pager.set_rows([pen.plain(r) for r in rows])

    def load(self) -> Any:
        return None

    def rows(self, data: Any, width: int, height: int) -> list[Text]:
        raise NotImplementedError


class TextPage(Page):
    def __init__(self, title: str, lines: list[str]) -> None:
        super().__init__(title)
        self.lines = lines

    def rows(self, data: Any, width: int, height: int) -> list[Text]:
        return [self.app.pen.line(draw.printable(x)) for x in self.lines]


class LogPage(Page):
    live = True

    def __init__(self, title: str, job_id: int) -> None:
        super().__init__(title)
        self.job_id = job_id

    def on_mount(self) -> None:
        self.query_one(Pager).follow = True
        super().on_mount()

    def hint(self) -> Text:
        t = self.app.t
        return self.app.pen.keys(("↑↓ PgUp PgDn", t("k_scroll")), ("End", t("k_follow")),
                                 ("/", t("k_command")), ("Esc", t("k_close")))

    def load(self) -> Any:
        return self.app.backend.log(self.job_id)

    def rows(self, data: Any, width: int, height: int) -> list[Text]:
        pen = self.app.pen
        return [pen.line(draw.printable(x)) for x in data] or [pen.line((pen.t("no_log"), pen.p.dim))]


class WatchPage(LogPage):
    def on_mount(self) -> None:
        Page.on_mount(self)

    def hint(self) -> Text:
        return Page.hint(self)

    def load(self) -> Any:
        return self.app.backend.run_view(self.job_id, 1)

    def rows(self, data: Any, width: int, height: int) -> list[Text]:
        pen = self.app.pen
        if data is None:
            return []
        title, note = panels.run_title(pen, data)
        self.app.frame(self.query_one(Pager), pen.p.run, title, note)
        others = [(n, s) for n, s in data.others.items() if len(s) > 1]
        big = height if not others else max(height * 3 // 5, 10)
        out = panels.run(pen, data, width, big)
        columns = 3 if width >= 110 else 2
        side = (width - 2 * (columns - 1)) // columns
        for i in range(0, len(others), columns):
            group = others[i:i + columns]
            plots = [draw.curves([(s, pen.p.lines[(i + k) % len(pen.p.lines)])], side, 5, pen.ascii)
                     for k, (_, s) in enumerate(group)]
            out.append(pen.line())
            head: list[Any] = []
            for k, (n, s) in enumerate(group):
                value = draw.number(s[-1][1])
                head += [(draw.fit(n, side - len(value) - 1) + " ", pen.p.lines[(i + k) % len(pen.p.lines)]),
                         (value, pen.p.dim), "  "]
            out.append(pen.line(*head))
            for y in range(5):
                row: list[Any] = []
                for lines, _ in plots:
                    row += [lines[y], "  "]
                out.append(pen.line(*row))
        return out


class ComparePage(Page):
    live = True

    def __init__(self, title: str, ids: list[int], papers: list[str]) -> None:
        super().__init__(title)
        self.ids, self.papers = ids, papers

    def load(self) -> Any:
        from cvlib.fairness import report
        from cvlib.first_steps import mark_compared

        rep = report(self.app.backend.results, self.ids, self.papers, self.app.t.lang)
        mark_compared(self.app.backend.sch, self.ids)
        return rep, [self.app.backend.metric_curve(i) for i in self.ids]

    def rows(self, data: Any, width: int, height: int) -> list[Text]:
        pen = self.app.pen
        p, t = pen.p, pen.t
        rep, curves = data
        rows = rep["rows"]
        out = panels.compare(pen, rep, width)
        metric = next((r["metric"] for r, c in zip(rows, curves) if c), None)
        if metric:
            lines, span = draw.curves(
                [(c, p.lines[i % len(p.lines)]) for i, (r, c) in enumerate(zip(rows, curves)) if r["metric"] == metric],
                width, max(min(height - len(out) - 5, 14), 5), pen.ascii)
            out += [pen.line(), pen.line(t("val", name=metric), (f"   {draw.number(span[0])} - {draw.number(span[1])}"
                                                                 if span else "", p.dim)), *lines]
        return out


class HelpPage(Page):
    def __init__(self, title: str) -> None:
        super().__init__(title)

    def rows(self, data: Any, width: int, height: int) -> list[Text]:
        pen = self.app.pen
        p, t = pen.p, pen.t
        keys = (("/", t("k_command")), ("1-5", t("k_panel")), ("↑↓", t("select")), ("Enter", t("details")),
                ("p r x", f"{t('pause')} / {t('resume')} / {t('cancel')}"), ("+ -", t("priority")), ("l", t("log")),
                ("Space", t("k_mark")), ("n", t("k_new")), ("c", t("k_compare")), ("t", t("k_theme")),
                ("?", t("k_help")), ("q", t("k_quit")))
        out = [pen.line((t("help_keys"), p.system))]
        out += [pen.line((f"  {draw.fit(k, 10)}", p.key), d) for k, d in keys]
        out += [pen.line((f"  {t('help_mouse')}", p.dim)), pen.line(), pen.line((t("help_commands"), p.system))]
        for c in COMMANDS.values():
            head = f"/{c.name} {c.args}".rstrip()
            if draw.cell_len(head) <= 30:
                out.append(pen.line((f"  {draw.fit(head, 31)}", p.command), t(f"c_{c.name}")))
            else:
                parts = textwrap.wrap(head, max(width - 6, 30), subsequent_indent="    ", break_on_hyphens=False)
                out += [pen.line((f"  {x}", p.command)) for x in parts]
                out.append(pen.line(" " * 33 + t(f"c_{c.name}")))
        return out


class Confirm(ModalScreen[bool]):
    app: CvlibApp

    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text

    def compose(self) -> ComposeResult:
        yield Static(id="confirm")

    def on_mount(self) -> None:
        pen, box = self.app.pen, self.query_one(Static)
        self.app.frame(box, pen.p.warn, "")
        text = pen.line(self.text, "\n\n")
        text.append_text(pen.keys(("y", pen.t("yes")), ("n", pen.t("no"))))
        box.update(pen.plain(text))

    def on_key(self, event: events.Key) -> None:
        event.stop()
        if event.key in ("y", "Y", "enter"):
            self.dismiss(True)
        elif event.key in ("n", "N", "escape", "q"):
            self.dismiss(False)


class NewPage(Screen[None]):
    """Task, recipe, data, settings and job, one after the other. Everything works with the keyboard."""

    app: CvlibApp
    BINDINGS = [Binding("escape", "back", show=False, priority=True)]
    STEPS = ("new_task", "new_recipe", "new_data", "new_settings", "new_job")
    FORMS: dict[int, tuple[str, ...]] = {
        2: ("data_train", "data_train_dir", "data_val", "data_val_dir"),
        3: ("epochs", "batch", "lr", "weights_field", "other_sets"),
        4: ("name_field", "gpus", "priority"),
    }
    KEYS = {"epochs": ("schedule.epochs", "epochs"), "batch": ("train.batch", "batch"), "lr": ("optim.lr", "lr"),
            "data_train": ("data.train.ann_file", ""), "data_train_dir": ("data.train.img_dir", ""),
            "data_val": ("data.val.ann_file", ""), "data_val_dir": ("data.val.img_dir", "")}

    def __init__(self) -> None:
        super().__init__()
        self.step = 0
        self.recipes: list[dict[str, Any]] | None = None
        self.wanted = ""
        self.recipe: dict[str, Any] = {}
        self.snapshots: list[dict[str, Any]] = []
        self.data: str | int = "recipe"  # "recipe", "files" or a snapshot id
        self.files = False  # the form with other files is open
        self.values: dict[str, str] = {}
        self.busy = False

    def compose(self) -> ComposeResult:
        with Vertical(id="new"):
            yield Static(id="new-steps")
            yield Input(id="new-filter", compact=True)
            yield Choices(id="new-list", compact=True)
            yield Vertical(id="new-form")
            yield Static(id="new-note")
        yield Static(id="page-keys")

    async def on_mount(self) -> None:
        pen = self.app.pen
        self.app.frame(self.query_one("#new"), pen.p.command, pen.t("new_title"))
        self.query_one("#page-keys", Static).update(pen.plain(pen.keys(
            ("Enter", pen.t("k_next")), ("Esc", pen.t("k_back")), ("↑↓", pen.t("select")))))
        self.run_worker(self._load, thread=True)
        await self.show_step()

    def _load(self) -> None:
        try:
            recipes = [r for r in catalog.list_recipes() if "error" not in r]
            self.app.backend.results.tasks  # noqa: B018  (reads them once, here)
            self.app.post_from_thread(self._loaded, recipes)
        except Exception as e:  # noqa: BLE001
            self.app.post_from_thread(self.note, str(e), True)

    async def _loaded(self, recipes: list[dict[str, Any]]) -> None:
        self.recipes = recipes
        await self.show_step()

    def note(self, text: str, bad: bool = False) -> None:
        if self.is_attached:
            pen = self.app.pen
            self.query_one("#new-note", Static).update(pen.plain(pen.line((text, pen.p.bad if bad else pen.p.dim))))

    # ------------------------------------------------------------------ drawing
    async def show_step(self) -> None:
        pen, t = self.app.pen, self.app.t
        steps = pen.line()
        for i, key in enumerate(self.STEPS):
            colour = pen.p.command if i == self.step else pen.p.good if i < self.step else pen.p.dim
            steps.append_text(pen.line((t(key), colour), "   "))
        chosen = " · ".join(x for x in (self.wanted, self.recipe.get("name", "") if self.step > 1 else "") if x)
        steps.append_text(pen.line("\n", (chosen, pen.p.dim)))
        self.query_one("#new-steps", Static).update(pen.plain(steps))
        self.note("")
        picker, filt = self.query_one(OptionList), self.query_one("#new-filter", Input)
        form = self.query_one("#new-form")
        listing = self.step < 2 or (self.step == 2 and not self.files)
        picker.display, form.display, filt.display = listing, not listing, self.step == 1
        if self.recipes is None:
            self.note(t("working"))
            return
        if listing:
            filt.placeholder = t("filter")
            self.fill_list()
            (filt if self.step == 1 else picker).focus()
            return
        fields = self.FORMS[self.step]
        await form.remove_children()
        for f in fields:
            label = Static(pen.plain(pen.line(t(f))), classes="new-label")
            field = Input(self.values.get(f, ""), placeholder=self.placeholder(f), id=f"f-{f}", compact=True)
            await form.mount(label, field)
        self.query_one(f"#f-{fields[0]}", Input).focus()
        if self.step == 4:
            self.note(self.overview())

    def placeholder(self, field: str) -> str:
        t = self.app.t
        if field in ("epochs", "batch", "lr"):
            value = self.recipe.get(self.KEYS[field][1])
            text = t("unchanged", value="—" if value is None else value)
        elif field == "name_field":
            text = str(self.recipe.get("name", ""))
        elif field == "gpus":
            text = "1" if self.app.backend.sch.cfg.gpus else "0"
        elif field == "priority":
            text = "0"
        elif field == "weights_field":
            start = self.recipe.get("pretrained")
            start = (start.get("source") or start.get("path")) if isinstance(start, dict) else start
            known = published_weights(self.recipe.get("name", ""), self.app.backend.results.paper_file)
            text = str(start) if start else t("weights_known", name=known) if known else t("weights_none")
        else:
            text = ""
        return plain(text) if self.app.pen.ascii else text

    def fill_list(self) -> None:
        pen, t = self.app.pen, self.app.t
        picker = self.query_one(OptionList)
        picker.clear_options()
        rows: list[tuple[str, Text]] = []
        assert self.recipes is not None
        if self.step == 0:
            have = {r["task"] for r in self.recipes}
            rows = [(n, pen.line(draw.fit(n, 18), (x["label"], pen.p.dim)))
                    for n, x in self.app.backend.results.tasks.items() if n in have]
        elif self.step == 1:
            want = self.query_one("#new-filter", Input).value.lower().split()
            for r in self.recipes:
                if r["task"] == self.wanted and all(w in r["id"].lower() for w in want):
                    rows.append((r["id"], pen.line(draw.fit(r["name"], 34), (
                        f"{r['epochs'] or '—'} epochs   batch {r['batch'] or '—'}   {r['img_size'] or '—'} px   "
                        f"{r['id'].split('/', 1)[0]}", pen.p.dim))))
        else:
            paths = [self.recipe.get(k) for k in ("train_set", "val_set") if self.recipe.get(k)]
            path = next((p for p in map(_expand, paths) if not Path(p).exists()), None)
            rows = [("recipe", pen.line(draw.fit(t("data_recipe"), 34), (
                t("data_missing", path=path) if path else t("data_found", path=_expand(paths[0])) if paths else "",
                pen.p.warn if path else pen.p.good)))]
            rows += [(f"s{s['id']}", pen.line(t("data_snapshot", name=s["name"], dataset=s["dataset"],
                                                train=_images(s, "train"), val=_images(s, "val"))))
                     for s in self.snapshots]
            rows.append(("files", pen.line(t("data_path"))))
        picker.add_options([Option(pen.plain(text), id=key) for key, text in rows])
        if rows:
            now = {0: self.wanted, 1: self.recipe.get("id"), 2: self.data if isinstance(self.data, str)
                   else f"s{self.data}"}[self.step]
            picker.highlighted = next((i for i, (k, _) in enumerate(rows) if k == now), 0)

    # ------------------------------------------------------------------ moving
    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "new-filter":
            if self.step == 1 and self.recipes is not None:
                self.fill_list()
        elif event.input.id:
            self.values[event.input.id[2:]] = event.value

    def on_key(self, event: events.Key) -> None:
        focused = self.focused
        if not isinstance(focused, Input) or event.key not in ("up", "down"):
            return
        event.stop()
        if focused.id == "new-filter":
            picker = self.query_one(OptionList)
            (picker.action_cursor_up if event.key == "up" else picker.action_cursor_down)()
        else:
            self.move(focused, -1 if event.key == "up" else 1)

    def move(self, field: Input, step: int) -> bool:
        fields = list(self.query("#new-form Input").results(Input))
        i = fields.index(field) + step
        if 0 <= i < len(fields):
            fields[i].focus()
            return True
        return False

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        if event.input.id == "new-filter":
            self.query_one(OptionList).action_select()
        elif not self.move(event.input, 1):
            await self.next_step()

    async def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        key = str(event.option.id)
        if self.step == 0:
            if key != self.wanted:
                self.wanted, self.recipe, self.data = key, {}, "recipe"
                self.query_one("#new-filter", Input).value = ""
            self.step = 1
            await self.show_step()
        elif self.step == 1:
            self.recipe = next(r for r in self.recipes or [] if r["id"] == key)
            self.step = 2
            self.note(self.app.t("working"))

            def load() -> None:
                try:
                    found = self.app.backend.snapshots(self.wanted)
                except Exception:  # noqa: BLE001  (no list of snapshots: files and the recipe's data remain)
                    found = []
                self.app.post_from_thread(self._with_snapshots, found)

            self.run_worker(load, thread=True)
        elif self.step == 2:
            self.data = int(key[1:]) if key[0] == "s" else key
            if key == "files":
                self.files = True
            else:
                self.step = 3
            await self.show_step()

    async def _with_snapshots(self, found: list[dict[str, Any]]) -> None:
        self.snapshots = found
        if self.is_attached and self.step == 2:
            await self.show_step()

    async def action_back(self) -> None:
        if self.busy:
            return
        if self.step == 0:
            self.dismiss()
            return
        if self.step == 2 and self.files:
            self.files = False
        else:
            self.step -= 1
            self.files = self.step == 2 and self.data == "files"
        await self.show_step()

    async def next_step(self) -> None:
        if self.busy:
            return
        if self.step == 4:
            self.queue_it()
            return
        try:
            self.overrides()
        except CommandError as e:
            self.note(str(e), True)
            return
        self.step, self.files = self.step + 1, False
        await self.show_step()

    # ------------------------------------------------------------------ the job
    def overrides(self) -> list[str]:
        """The recipe settings that differ; ``CommandError`` names the field that is wrong."""
        t, out = self.app.t, []
        if isinstance(self.data, int):
            out += next(s["overrides"] for s in self.snapshots if s["id"] == self.data)
        elif self.data == "files":
            for f in self.FORMS[2]:
                if value := self.values.get(f, "").strip():
                    path = Path(value).expanduser()
                    if not path.exists():
                        raise CommandError(t("data_missing", path=value))
                    out.append(f"{self.KEYS[f][0]}={path.resolve().as_posix()}")
        if self.step >= 3:
            for f in ("epochs", "batch", "lr"):
                if value := self.values.get(f, "").strip():
                    if not re.fullmatch(r"[0-9]+" if f != "lr" else r"[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?", value):
                        raise CommandError(t("not_number", field=t(f), text=value))
                    out.append(f"{self.KEYS[f][0]}={value}")
            for word in self.app.split(self.values.get("other_sets", "")):
                if not re.match(r"^[\w.-]+=", word):
                    raise CommandError(t("other_sets"))
                out.append(word)
        return out

    def overview(self) -> str:
        t, sets = self.app.t, self.overrides()
        weights = self.values.get("weights_field", "").strip()
        lines = [f"{t('recipe')}: {self.recipe['name']}"]
        lines += [f"{t('weights')}: {weights}"] if weights else []
        return "\n".join([*lines, *(f"  {s}" for s in sets)])

    def queue_it(self) -> None:
        t = self.app.t
        try:
            sets, numbers = self.overrides(), {}
            for f in ("gpus", "priority"):
                value = self.values.get(f, "").strip()
                if value and not re.fullmatch(r"-?[0-9]{1,6}", value):
                    raise CommandError(t("not_number", field=t(f), text=value))
                numbers[f] = int(value) if value else None
        except CommandError as e:
            self.note(str(e), True)
            return
        weights = self.values.get("weights_field", "").strip()
        name = self.values.get("name_field", "").strip() or self.recipe["name"]
        path = next(p for rid, p in catalog._files("recipes") if rid == self.recipe["id"])
        self.busy = True
        self.note(t("checking"))

        def work() -> None:
            try:
                job = self.app.backend.sch.add(path, name=name, overrides=sets, **numbers,
                                               extra_args=["--weights", weights] if weights else [])
                self.app.post_from_thread(self._queued, job, "")
            except Exception as e:  # noqa: BLE001  (shown, and the form stays)
                self.app.post_from_thread(self._queued, None, str(e) or type(e).__name__)

        self.run_worker(work, thread=True)

    def _queued(self, job: Any, error: str) -> None:
        self.busy = False
        if error:
            self.note(error, True)
            return
        self.app.queued(job)
        if self.is_attached:
            self.dismiss()


def _expand(path: Any) -> str:
    from cvlib.core.config import expand_vars

    return str(expand_vars(str(path)))


def _images(snapshot: dict[str, Any], part: str) -> Any:
    value = (snapshot.get("counts") or {}).get(part)
    return value.get("images", "?") if isinstance(value, dict) else "?" if value is None else value


Handler = Callable[..., Any]

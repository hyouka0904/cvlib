"""The slash commands: their arguments, what completes them and what they do.

A command works on :class:`Context`, not on widgets: it returns lines to show, and may ask the screen for more
(a dialog, a page) through ``ctx.ui``. A mistake raises ``CommandError`` with the text for the user.
"""

from __future__ import annotations

import contextlib
import io
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from cvlib.custom.errors import Problem
from cvlib.job_kinds import MODEL_KINDS, argument
from cvlib.job_model import model_of_job
from cvlib.scheduler import Job, service
from cvlib.tui.data import FILTERS, Backend
from cvlib.tui.i18n import LANGS, Translator
from cvlib.tui.theme import PALETTES

EXPORT_CHOICES = ("--weights", "--size", "--dynamic", "--opset")
OPTIONS = {
    "train": ("--name", "--gpus", "--priority", "--weights", "--set"),
    "eval": ("--weights", "--limit", "--batch", "--name", "--gpus", "--priority", "--set"),
    "predict": ("--weights", "--conf", "--name", "--gpus", "--priority", "--set"),
    "bench": ("--size", "--iters", "--half", "--name", "--gpus", "--priority", "--set"),
    "export": (*EXPORT_CHOICES, "--name", "--priority", "--set"),
    "external": ("--task", "--ann", "--images", "--masks", "--root", "--scene", "--shape", "--name", "--limit",
                 "--gpus", "--priority",
                 "--set"),
    "sweep": ("--name", "--gpus", "--priority", "--weights", "--set"),
    "study": ("--seeds", "--without", "--vary", "--set", "--stop", "--try", "--name", "--gpus", "--priority"),
    "analyze": ("--limit", "--corruptions", "--strengths", "--seed", "--node", "--samples", "--count", "--conf",
                "--set", "--name", "--gpus", "--priority"),
    "explore": ("--pool", "--features", "--like", "--suggest", "--outliers", "--same", "--limit", "--set", "--name",
                "--gpus", "--priority"),
    "profile": ("--steps", "--set", "--name", "--gpus", "--priority"),
    "preview": ("--count", "--output", "--set"),
}


class CommandError(Exception):
    pass


class UI(Protocol):
    """What a command may ask of the screen."""

    def selected(self) -> int | None: ...
    def pick(self, job_id: int) -> None: ...
    def open_new(self) -> None: ...
    def open_job(self, job_id: int, page: str) -> None: ...
    def open_compare(self, ids: list[int], papers: list[str]) -> None: ...
    def open_help(self) -> None: ...
    def show_text(self, title: str, lines: list[str]) -> None: ...
    def set_theme(self, name: str) -> None: ...
    def set_ascii(self, on: bool) -> None: ...
    def set_language(self, name: str) -> None: ...
    def set_filter(self, name: str) -> None: ...
    def leave(self) -> None: ...


@dataclass
class Context:
    backend: Backend
    ui: UI
    t: Translator
    children: list[subprocess.Popen] = field(default_factory=list)  # one-line commands that still run


@dataclass(frozen=True)
class Command:
    name: str
    args: str
    run: Callable[[Context, list[str]], list[str]]
    complete: Callable[[Context, list[str]], list[tuple[str, str]]] | None = None  # (word, description)
    slow: bool = False  # loads torch or waits: away from the screen's thread


COMMANDS: dict[str, Command] = {}


def command(name: str, args: str = "", complete: Any = None, slow: bool = False) -> Callable[[Any], Any]:
    def register(fn: Any) -> Any:
        COMMANDS[name] = Command(name, args, fn, complete, slow)
        return fn

    return register


def usage(ctx: Context, name: str) -> CommandError:
    return CommandError(ctx.t("usage", text=f"/{name} {COMMANDS[name].args}".rstrip()))


# ---------------------------------------------------------------------------- the line
def split(line: str) -> list[str]:
    """The words of a line. An unfinished quote does not fail; on Windows a backslash is part of a path."""
    lex = shlex.shlex(line, posix=True, punctuation_chars=False)
    lex.whitespace_split = True
    lex.commenters = ""
    if sys.platform == "win32":
        lex.escape = ""
    out: list[str] = []
    try:
        for word in lex:
            out.append(word)
    except ValueError:
        return line.split()
    return out


def parse(line: str) -> tuple[str, list[str]]:
    words = split(line.strip().removeprefix("/"))
    return (words[0].lower(), words[1:]) if words else ("", [])


def execute(ctx: Context, line: str) -> list[str]:
    """Run a line; ``CommandError`` for whatever the user can put right."""
    name, args = parse(line)
    if not name:
        return []
    cmd = COMMANDS.get(name)
    if cmd is None:
        raise CommandError(ctx.t("unknown", name=f"/{name}"))
    try:
        return cmd.run(ctx, args)
    except CommandError:
        raise
    except KeyError as e:
        raise CommandError(str(e.args[0] if e.args else e)) from e
    except (ValueError, OSError, RuntimeError) as e:
        raise CommandError(str(e) or type(e).__name__) from e


def suggestions(ctx: Context, line: str, limit: int = 50) -> list[tuple[str, str, str]]:
    """``(new line, word, description)`` for what may stand at the end of ``line``."""
    if not line.startswith("/"):
        return []
    head, _, word = line.rpartition(" ")
    if not head and " " not in line:
        found = [(f"/{c.name}", ctx.t(f"c_{c.name}")) for c in COMMANDS.values()]
        return [(w + (" " if COMMANDS[w[1:]].args else ""), w, d) for w, d in found if w.startswith(line.lower())]
    name, args = parse(head)
    cmd = COMMANDS.get(name)
    if cmd is None or cmd.complete is None:
        return []
    low = word.lower()
    found = cmd.complete(ctx, args)
    first = [(w, d) for w, d in found if w.lower().startswith(low)]
    rest = [(w, d) for w, d in found if low and low in w.lower() and not w.lower().startswith(low)]
    return [(f"{head} {w}", w, d) for w, d in (first + rest)[:limit] if w != word]


# ---------------------------------------------------------------------------- completion
def _job_words(ctx: Context, statuses: tuple[str, ...] | None = None) -> list[tuple[str, str]]:
    return [(str(j.id), f"{j.name} · {ctx.t(j.status)}") for j in ctx.backend.sch.list(statuses, limit=100)]


def _jobs(*statuses: str) -> Callable[[Context, list[str]], list[tuple[str, str]]]:
    return lambda ctx, args: [w for w in _job_words(ctx, statuses or None) if w[0] not in args]


def _recipes(name: str) -> Callable[[Context, list[str]], list[tuple[str, str]]]:
    def complete(ctx: Context, args: list[str]) -> list[tuple[str, str]]:
        if not args:
            out = [(r, "") for r in ctx.backend.recipes()]
            return out if name in ("train", "sweep") else _job_words(ctx, ("done", "running", "paused")) + out
        if args[-1] == "--weights":
            from cvlib.weights.download import SOURCES

            return [(s, "") for s in SOURCES]
        if args[-1] in ("--dynamic",):
            return [(w, "") for w in ("none", "batch", "size")]
        return [(o, "") for o in OPTIONS[name] if o not in args]

    return complete


def _words(*words: str) -> Callable[[Context, list[str]], list[tuple[str, str]]]:
    return lambda ctx, args: [] if args else [(w, "") for w in words]


# ---------------------------------------------------------------------------- jobs
@contextlib.contextmanager
def _argparse_errors() -> Iterator[None]:
    """``argparse`` prints and exits on a wrong argument; here that becomes a message."""
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(err):
            yield
    except SystemExit as e:
        text = err.getvalue().strip().splitlines()
        message = text[-1] if text else str(e)
        raise CommandError(re.sub(r"^cvlib[\w ]*: error: ", "", message)) from e


def _absolute(arg: str) -> str:
    """Paths typed here are meant from here; the job starts elsewhere."""
    if arg.startswith("-") and "=" not in arg:
        return arg
    key, sep, value = arg.partition("=") if re.match(r"^[\w.-]+=", arg) else ("", "", arg)
    if value.startswith("~") or ("/" in value or "\\" in value or "." in value):
        path = Path(value).expanduser()
        with contextlib.suppress(OSError, ValueError):
            if path.exists():
                return f"{key}{sep}{path.resolve().as_posix() if sep else path.resolve()}"
    return arg


def _take(args: list[str], option: str, ctx: Context, number: bool = False) -> Any:
    """Remove ``option value`` (or ``option=value``) from ``args`` and return the value."""
    for i, a in enumerate(args):
        if a == "--set":
            return None  # what follows are overrides
        if a == option or a.startswith(option + "="):
            if a == option:
                if i + 1 >= len(args):
                    raise CommandError(ctx.t("needs_value", option=option))
                value, n = args[i + 1], 2
            else:
                value, n = a.partition("=")[2], 1
            del args[i:i + n]
            if number:
                try:
                    return int(value)
                except ValueError:
                    raise CommandError(ctx.t("not_number", field=option, text=value)) from None
            return value
    return None


def _recipe_of(ctx: Context, word: str) -> tuple[Path, list[str], str, Job | None]:
    """A recipe by name or path, or the one of a job: recipe, overrides, name, job."""
    if word.lstrip("#").isdigit() and not Path(word).exists():
        job = ctx.backend.sch.get(int(word.lstrip("#")))
        if job.kind not in MODEL_KINDS:
            raise CommandError(f"job {job.id} ({job.kind}) has no recipe with a model")
        return Path(job.recipe), list(job.overrides or []), job.name, job
    path = ctx.backend.recipe_path(word)
    if path is None:
        raise CommandError(ctx.t("no_recipe", name=word))
    return path, [], path.stem, None


def _weights_for(kind: str, job: Job) -> str | None:
    """The weights with which a command goes on from a job."""
    try:
        return model_of_job(job).weights
    except ValueError:
        if kind == "train":  # the same training once more
            return argument(job.extra_args or [], "--weights")
        if kind == "bench":  # the speed does not need a trained model
            return None
        raise


def _split_set(args: list[str]) -> tuple[list[str], list[str]]:
    """The arguments before ``--set`` and the overrides after it (an option ends them, as with argparse)."""
    if "--set" not in args:
        return args, []
    i = args.index("--set")
    end = next((k for k in range(i + 1, len(args)) if args[k].startswith("-")), len(args))
    before, sets = _split_set(args[:i] + args[end:])
    return before, args[i + 1:end] + sets


def _added(ctx: Context, job: Job) -> list[str]:
    ctx.ui.pick(job.id)
    return [ctx.t("added", id=job.id, name=job.name),
            *(ctx.t("warning", text=w) for w in getattr(job, "warnings", None) or [])]


def _queue_job(kind: str) -> Callable[[Context, list[str]], list[str]]:
    def run(ctx: Context, args: list[str]) -> list[str]:
        if not args or args[0].startswith("-"):
            raise usage(ctx, kind)
        recipe, overrides, base, source = _recipe_of(ctx, args[0])
        rest, sets = _split_set(args[1:])
        rest = list(rest)
        name = _take(rest, "--name", ctx)
        gpus, priority = _take(rest, "--gpus", ctx, True), _take(rest, "--priority", ctx, True)
        rest = [_absolute(a) for a in rest]
        if source and not argument(rest, "--weights") and (weights := _weights_for(kind, source)):
            rest += ["--weights", weights]
        from cvlib.cli.main import build_parser

        with _argparse_errors():
            build_parser().parse_args([kind, str(recipe), *rest])
        job = ctx.backend.sch.add(
            recipe, kind=kind, name=name or (base if kind == "train" else f"{base}-{kind}"), gpus=gpus,
            priority=priority, overrides=overrides + [_absolute(s) for s in sets], extra_args=rest)
        return _added(ctx, job)

    return run


for _kind, _args in (("train", "RECIPE [--name N] [--gpus N] [--weights W] [--set key=value …]"),
                     ("eval", "RECIPE|JOB [--weights W] [--limit N] [--set key=value …]"),
                     ("predict", "RECIPE|JOB SOURCE [--weights W] [--conf C]"),
                     ("bench", "RECIPE|JOB [--size N] [--iters N]"),
                     ("export", "RECIPE|JOB [--weights W] [--dynamic batch]")):
    command(_kind, _args, _recipes(_kind), slow=True)(_queue_job(_kind))


@contextlib.contextmanager
def _child(ctx: Context) -> Iterator[Callable[[Any], None]]:
    """Takes the processes that a command starts: they end with the interface."""
    procs: list[Any] = []

    def started(p: Any) -> None:
        procs.append(p)
        ctx.children.append(p)

    try:
        yield started
    finally:
        for p in procs:
            ctx.children.remove(p)


@command("try", "RECIPE [--set key=value …]", _recipes("train"), slow=True)
def _try(ctx: Context, args: list[str]) -> list[str]:
    from cvlib.engine.trial import trial_apart

    if not args or args[0].startswith("-"):
        raise usage(ctx, "try")
    recipe, overrides, _, _ = _recipe_of(ctx, args[0])
    rest, sets = _split_set(args[1:])
    if rest:
        raise usage(ctx, "try")
    with _child(ctx) as started:
        r = trial_apart(recipe, overrides + [_absolute(s) for s in sets], started=started)
    if not r["ok"]:
        raise CommandError(ctx.t("try_bad", text=str(Problem(**r["problems"][0]))))
    return [ctx.t("try_ok"), *(ctx.t("warning", text=n) for n in r["notes"])]


@command("preview", "RECIPE [--count 8] [--output FILE.png] [--set key=value …]", _recipes("preview"), slow=True)
def _preview(ctx: Context, args: list[str]) -> list[str]:
    from cvlib.engine.preview import MAX_COUNT, preview_apart
    from cvlib.home import cvlib_home

    if not args or args[0].startswith("-"):
        raise usage(ctx, "preview")
    recipe, overrides, name, _ = _recipe_of(ctx, args[0])
    rest, sets = _split_set(args[1:])
    count = _take(rest, "--count", ctx, True)
    output = _take(rest, "--output", ctx)
    if rest or (count is not None and not 1 <= count <= MAX_COUNT):
        raise usage(ctx, "preview")
    path = Path(output).expanduser().resolve() if output else \
        cvlib_home() / "previews" / (re.sub(r"[^\w.-]+", "-", name) + ".png")
    with _child(ctx) as started:
        try:
            r = preview_apart(recipe, overrides + [_absolute(s) for s in sets], count or 8, started=started,
                              output=path)
        except ValueError as e:
            raise CommandError(str(e)) from None
    lines = [r["batch"], *(f"{i:>3}  {t['text']}" for i, t in enumerate(r["tiles"], 1)),
             *(ctx.t("warning", text=n) for n in r["notes"])]
    if any(t["image"] for t in r["tiles"]):
        lines.append(ctx.t("preview_file", path=path))
    ctx.ui.show_text("/preview", [x for x in lines if x])
    return []


@command("external", "FILE.yaml | FILE --task T --ann A.json [--images FOLDER] [--set key=value …]",
         lambda ctx, args: [(o, "") for o in OPTIONS["external"] if args and o not in args], slow=True)
def _external(ctx: Context, args: list[str]) -> list[str]:
    from cvlib.cli.main import build_parser, external_spec
    from cvlib.external.jobs import queue

    if not args or args[0].startswith("-"):
        raise usage(ctx, "external")
    rest = [_absolute(a) for a in args]
    gpus, priority = _take(rest, "--gpus", ctx, True), _take(rest, "--priority", ctx, True)
    with _argparse_errors():
        a = build_parser().parse_args(["external", "run", *rest])
    if a.save or a.device or a.errors:
        raise usage(ctx, "external")
    if a.limit is not None and a.limit < 1:
        raise CommandError(ctx.t("not_number", field="--limit", text=str(a.limit)))
    return _added(ctx, queue(ctx.backend.sch, external_spec(a), a.limit, gpus, priority))


@command("sweep", "RECIPE key=v1,v2 [key=v1,v2 …] [--set key=value …]", _recipes("sweep"), slow=True)
def _sweep(ctx: Context, args: list[str]) -> list[str]:
    if not args or args[0].startswith("-"):
        raise usage(ctx, "sweep")
    recipe, overrides, base, _ = _recipe_of(ctx, args[0])
    rest, sets = _split_set(args[1:])
    rest = list(rest)
    name = _take(rest, "--name", ctx) or f"{base}-sweep"
    gpus, priority = _take(rest, "--gpus", ctx, True), _take(rest, "--priority", ctx, True)
    weights = _take(rest, "--weights", ctx)
    grid = {}
    for a in rest:
        key, sep, values = a.partition("=")
        if not sep or not values or key.startswith("-"):
            raise usage(ctx, "sweep")
        grid[key] = values.split(",")
    if not grid:
        raise usage(ctx, "sweep")
    _, jobs = ctx.backend.sch.add_sweep(
        recipe, grid, name=name, gpus=gpus, priority=priority, overrides=overrides + [_absolute(s) for s in sets],
        extra_args=["--weights", _absolute(weights)] if weights else [])
    return [ctx.t("added_many", n=len(jobs), first=jobs[0].id, last=jobs[-1].id)]


def _id(ctx: Context, text: str) -> int:
    if not re.fullmatch(r"#?[0-9]{1,18}", text):
        raise CommandError(ctx.t("bad_id", text=text))
    return int(text.lstrip("#"))


def _ids(ctx: Context, args: list[str]) -> list[int]:
    if args:
        return [_id(ctx, a) for a in args]
    if (one := ctx.ui.selected()) is None:
        raise CommandError(ctx.t("need_job"))
    return [one]


@command("queue", "[all|active|done|failed]", _words(*FILTERS))
def _queue(ctx: Context, args: list[str]) -> list[str]:
    name = args[0].lower() if args else "all"
    if name not in FILTERS or len(args) > 1:
        raise usage(ctx, "queue")
    ctx.ui.set_filter(name)
    return [ctx.t("filter_now", what=ctx.t("active" if name == "active" else name))]


def _change(action: str) -> Callable[[Context, list[str]], list[str]]:
    def run(ctx: Context, args: list[str]) -> list[str]:
        out = []
        for i in _ids(ctx, args):
            job = getattr(ctx.backend.sch, action)(i)
            out.append(ctx.t("job_now", id=job.id, status=ctx.t(job.status)))
        return out

    return run


command("pause", "[JOB …]", _jobs("running", "queued"))(_change("pause"))
command("resume", "[JOB …]", _jobs("paused", "failed", "cancelled"))(_change("resume"))
command("cancel", "[JOB …]", _jobs("running", "queued", "paused", "pausing"))(_change("cancel"))


@command("priority", "JOB N", _jobs("queued", "paused"))
def _priority(ctx: Context, args: list[str]) -> list[str]:
    if len(args) != 2 or not re.fullmatch(r"[+-]?[0-9]{1,9}", args[1]):
        raise usage(ctx, "priority")
    job = ctx.backend.sch.set_priority(_id(ctx, args[0]), int(args[1]))
    return [ctx.t("priority_now", id=job.id, n=job.priority)]


def _page(page: str) -> Callable[[Context, list[str]], list[str]]:
    def run(ctx: Context, args: list[str]) -> list[str]:
        if len(args) > 1:
            raise usage(ctx, page)
        i = _ids(ctx, args)[0]
        ctx.backend.sch.get(i)  # KeyError: no such job
        ctx.ui.open_job(i, page)
        return []

    return run


command("watch", "[JOB]", _jobs())(_page("watch"))
command("log", "[JOB]", _jobs())(_page("log"))


def _comparable(ctx: Context, args: list[str]) -> list[tuple[str, str]]:
    published = ctx.backend.results.paper
    papers = [(n, f"{ctx.t('paper')} {r['published']} {r['metric_label']}") for n, r in published.items()]
    return [w for w in _job_words(ctx, ("done", "running", "paused", "failed", "cancelled")) + papers
            if w[0] not in args]


@command("compare", "[JOB … PUBLISHED_MODEL …] [--export FILE.md|FILE.csv]", _comparable)
def _compare(ctx: Context, args: list[str]) -> list[str]:
    args = list(args)
    target = _take(args, "--export", ctx)
    papers = [a for a in args if a in ctx.backend.results.paper]
    ids = list(dict.fromkeys(_id(ctx, a) for a in args if a not in papers))
    if not ids and not papers:
        ids = [j.id for j in ctx.backend.sch.list(("done", "running"), limit=200)
               if j.kind in ("train", "eval", "external")][:12]
    if not ids and not papers:
        raise CommandError(ctx.t("nothing_to_compare"))
    if target:
        from cvlib.fairness import report, write

        return [ctx.t("wrote", path=write(report(ctx.backend.results, ids, papers, ctx.t.lang), target).resolve())]
    for i in ids:
        ctx.backend.sch.get(i)
    ctx.ui.open_compare(ids, papers)
    return []


# ---------------------------------------------------------------------------- data, models, weights
def _cvlib(ctx: Context, *args: str) -> list[str]:
    """The output of a one-line command, which may take a while."""
    r = subprocess.Popen([sys.executable, "-m", "cvlib", *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    ctx.children.append(r)
    try:
        lines = r.communicate()[0].replace("\r", "\n").strip().splitlines()
    finally:
        ctx.children.remove(r)
    if r.returncode:
        errors = [x for x in lines if "error:" in x] or lines[-1:]
        raise CommandError(errors[-1] if errors else ctx.t("output_failed", code=r.returncode))
    return lines or [ctx.t("output_ok")]


DATA_ACTIONS = ("ls", "practice", "new", "add-images", "import", "train", "export", "snapshot")


@command("data", "[ls | practice | new NAME --labels … | add-images ID FOLDER | import ID PATH --format F | "
                 "train ID RECIPE | export ID FILE | snapshot ID]", _words(*DATA_ACTIONS), slow=True)
def _data(ctx: Context, args: list[str]) -> list[str]:
    args = args or ["ls"]
    if args[0] not in DATA_ACTIONS:
        raise usage(ctx, "data")
    from cvlib.cli.annotate import run
    from cvlib.cli.main import build_parser

    with _argparse_errors():
        parsed = build_parser().parse_args(
            ["annotate", *(["--db", ctx.backend.db] if ctx.backend.db else []), *args])
    out = run(parsed, ctx.backend.sch)
    if out.job is not None:
        ctx.ui.pick(out.job)
    lines = [*out.lines, *(f"warning: {w}" for w in out.warnings)]
    if len(lines) <= 5:
        return lines
    ctx.ui.show_text("/data " + shlex.join(args), lines)
    return []


@command("models", "[TASK or NAME]", lambda ctx, args: [] if args else [(t, "") for t in ctx.backend.results.tasks],
         slow=True)
def _models(ctx: Context, args: list[str]) -> list[str]:
    text = " ".join(args).lower()
    published = ctx.backend.results.paper
    rows = []
    for r in published.values():
        if text and text != r["task"] and text not in r["recipe"].lower() and text not in str(r["name"]).lower():
            continue
        rows.append((r["recipe"], r["task"], str(r["metric_label"]), str(r["published"])))
    for name, path in ctx.backend.recipes().items():
        if path.stem not in published and (text in name.lower()):
            rows.append((name, "", "", ""))
    if not rows:
        raise CommandError(ctx.t("no_recipe", name=text))
    head = (ctx.t("recipe"), ctx.t("task"), ctx.t("metric"), ctx.t("paper"))
    ctx.ui.show_text("/models", table([head, *rows]))
    return []


def table(rows: list[tuple[str, ...]]) -> list[str]:
    from cvlib.tui.draw import cell_len, fit

    widths = [max(cell_len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return ["  ".join(fit(c, w) for c, w in zip(r, widths)).rstrip() for r in rows]


@command("weights", "[list | fetch NAME]", lambda ctx, args: (
    [("list", ""), ("fetch", "")] if not args else _recipes("train")(ctx, ["", "--weights"])
    if args == ["fetch"] else []), slow=True)
def _weights(ctx: Context, args: list[str]) -> list[str]:
    args = args or ["list"]
    if args[0] not in ("list", "fetch") or len(args) != (2 if args[0] == "fetch" else 1):
        raise usage(ctx, "weights")
    lines = _cvlib(ctx, "weights", *args)
    if args[0] == "fetch":
        return lines[-3:]
    ctx.ui.show_text("/weights", lines)
    return []


# ---------------------------------------------------------------------------- machine and settings
def _module_words(ctx: Context, args: list[str]) -> list[tuple[str, str]]:
    if not args:
        return [(w, "") for w in ("ls", "add", "rm", "check")]
    from cvlib.custom.sources import sources

    return [(s.name, str(s.path)) for s in sources()] if args == ["rm"] else []


@command("modules", "[ls | add FILE_OR_FOLDER [--name NAME] | rm NAME | check COMPONENT [--in CHANNELS/STRIDE …] "
                    "[--set key=value …]]", _module_words, slow=True)
def _modules(ctx: Context, args: list[str]) -> list[str]:
    from cvlib.cli.main import build_parser
    from cvlib.custom.report import run

    with _argparse_errors():
        parsed = build_parser().parse_args(["modules", *args])
    lines, _ = run(parsed)
    if len(lines) > 4:
        ctx.ui.show_text(ctx.t("own_modules"), lines)
        return []
    return lines


def _study_words(ctx: Context, args: list[str]) -> list[tuple[str, str]]:
    if not args:
        return [(w, "") for w in ("ls", "add", "check", "parts", "show", "table")]
    if args[0] in ("show", "table") and len(args) == 1:
        return [(str(s.id), s.name) for s, _ in ctx.backend.sch.sweeps()]
    if args[0] in ("add", "check", "parts") and len(args) == 1:
        return [(r, "") for r in ctx.backend.recipes()]
    if args[0] in ("add", "check"):
        return [(o, "") for o in OPTIONS["study"] if o not in args]
    return []


@command("study", "[ls | add RECIPE_OR_FILE [--seeds 3] [--without PART …] [--vary key=v1,v2 …] [--stop] | "
                  "check … | parts RECIPE | show ID | table ID FILE.tex|.md|.csv]", _study_words, slow=True)
def _study(ctx: Context, args: list[str]) -> list[str]:
    from cvlib.cli.main import build_parser
    from cvlib.cli.study import run

    with _argparse_errors():
        parsed = build_parser().parse_args(["study", *args])
    lines, _ = run(parsed, ctx.backend.sch, ctx.t.lang)
    if len(lines) > 3 and parsed.action != "add":
        ctx.ui.show_text("/study", lines)
        return []
    return lines[-1:] if parsed.action == "add" else lines


def _analyze_words(ctx: Context, args: list[str]) -> list[tuple[str, str]]:
    if not args:
        return [(w, "") for w in (*ANALYSES, "compare", "explain", "figure", "corruptions")]
    if args[0] in ("explore", "profile"):
        if len(args) == 1:
            return [(r, "") for r in ctx.backend.recipes()]
        return [(o, "") for o in OPTIONS[args[0]] if o not in args]
    if args[0] in ("robust", "features", "pictures", "compare", "explain"):
        more = args[0] not in ("compare", "explain") and len(args) > 1
        options = [(o, "") for o in OPTIONS["analyze"] if more and o not in args]
        jobs = ctx.backend.sch.list(limit=200)
        return [*((str(j.id), j.name) for j in jobs if j.status == "done" and j.kind in ("train", "eval")), *options]
    return []


def _scene_words(ctx: Context, args: list[str]) -> list[tuple[str, str]]:
    actions = ("ls", "import", "estimate", "practice", "show", "check", "split", "snapshot", "export", "colmap", "rm")
    if not args:
        return [(w, "") for w in actions]
    if args[0] in ("show", "check", "split", "snapshot", "export", "rm") and len(args) == 1:
        from cvlib.scene.scene import list_scenes

        return [(s["name"], f"{s['views']}") for s in list_scenes()]
    return []


@command("scene", "[ls | import FOLDER | estimate FOLDER_OR_VIDEO | practice | show|check|snapshot|rm SCENE | "
                  "split SCENE --every 8 | export SCENE FOLDER | colmap]", _scene_words, slow=True)
def _scene(ctx: Context, args: list[str]) -> list[str]:
    from cvlib.cli.main import build_parser
    from cvlib.cli.scene import run

    with _argparse_errors():
        parsed = build_parser().parse_args(["scene", *(args or ["ls"])])
    if parsed.action == "run-estimate":
        raise usage(ctx, "scene")
    if parsed.action == "estimate":  # it takes long, and this screen has to go on
        if parsed.out:
            raise CommandError("the results are kept in the folder of the job: leave out --out")
        parsed.queue = True
    lines = run(parsed, ctx.backend.sch)
    if len(lines) > 3:
        ctx.ui.show_text("/scene", lines)
        return []
    return lines


ANALYSES = ("robust", "features", "pictures", "explore", "profile")  # jobs


@command("analyze", "[robust|features|pictures JOB … [--limit N] | explore RECIPE|FOLDER …|dataset:N [--pool FOLDER] | "
                    "profile RECIPE [--steps N] | compare JOB JOB | explain JOB IMAGE | "
                    "figure FOLDER FILE.pdf|.svg|.png | corruptions]", _analyze_words, slow=True)
def _analyze(ctx: Context, args: list[str]) -> list[str]:
    from cvlib.cli.analyze import run
    from cvlib.cli.main import build_parser

    with _argparse_errors():
        parsed = build_parser().parse_args(["analyze", *args])
    if parsed.action == "run":
        raise usage(ctx, "analyze")
    if parsed.action in ANALYSES:  # it takes long, and this screen has to go on
        if parsed.out:
            raise CommandError("the results are kept in the folder of the job: leave out --out")
        parsed.queue = True
        if parsed.action == "profile":
            parsed.recipe, found, _, _ = _recipe_of(ctx, parsed.recipe)
            parsed.set = [*found, *map(_absolute, parsed.set)]
        elif parsed.action == "explore":
            parsed.source = [str(Path(s).expanduser()) for s in parsed.source]
            parsed.set = [_absolute(s) for s in parsed.set]
            if len(parsed.source) == 1 and (path := ctx.backend.recipe_path(parsed.source[0])):
                parsed.source = [str(path)]
    lines = run(parsed, ctx.backend.sch)
    if len(lines) > 3:
        ctx.ui.show_text("/analyze", lines)
        return []
    return lines


@command("gpu", slow=True)
def _gpu(ctx: Context, args: list[str]) -> list[str]:
    from cvlib.scheduler.gpu import process_info, query_gpus

    gpus = query_gpus()
    if not gpus:
        return [ctx.t("no_gpu")]
    lines = []
    for g in gpus:
        used, total = g.get("memory_used"), g.get("memory_total")
        lines.append(f"GPU {g['index']}  {g['name']}  {'—' if g['util'] is None else round(g['util'])}%  "
                     f"{'—' if used is None else round(used)}/{'—' if total is None else round(total)} MB")
        for p in g.get("processes") or []:
            info = process_info(p["pid"]) or {}
            mem = p.get("memory")
            lines.append(f"  {p['pid']:>8}  {info.get('user', '?'):<12} {'—' if mem is None else round(mem):>6} MB  "
                         f"{' '.join(info.get('command') or [])[:160]}")
    ctx.ui.show_text("/gpu", lines)
    return []


@command("service", "[status | start [--reserve GPU …] [--max-cpu-jobs N] [--ignore-others] | stop]",
         _words("status", "start", "stop"), slow=True)
def _service(ctx: Context, args: list[str]) -> list[str]:
    action = args[0] if args else "status"
    if action not in ("status", "start", "stop") or (len(args) > 1 and action != "start"):
        raise usage(ctx, "service")
    db = ctx.backend.db
    if action == "stop":
        return [ctx.t("service_stopped" if service.stop(db) else "service_none")]
    info = service.status(db)
    if info is None and action == "start":
        from cvlib.cli.main import build_parser

        with _argparse_errors():
            build_parser().parse_args(["daemon", "run", *args[1:]])
        info = service.start(db, args[1:])
    return [service_line(ctx.t, info)]


def service_line(t: Translator, info: dict[str, Any] | None) -> str:
    if info is None:
        return t("service_off")
    kind = info.get("kind")
    return t("service_on", who=t(f"by_{kind}" if kind in ("daemon", "serve", "queue") else "by_unknown")).strip()


@command("theme", "[" + "|".join(PALETTES) + "|ascii|unicode]", _words(*PALETTES, "ascii", "unicode"))
def _theme(ctx: Context, args: list[str]) -> list[str]:
    name = args[0].lower() if args else ""
    if len(args) != 1 or name not in (*PALETTES, "ascii", "unicode"):
        raise usage(ctx, "theme")
    if name in PALETTES:
        ctx.ui.set_theme(name)
    else:
        ctx.ui.set_ascii(name == "ascii")
    return [ctx.t("theme_now", name=name)]


@command("lang", "[" + "|".join(LANGS) + "]", _words(*LANGS))
def _lang(ctx: Context, args: list[str]) -> list[str]:
    name = {k.lower(): k for k in (*LANGS,)}.get(args[0].lower().replace("_", "-")) if len(args) == 1 else None
    if name is None:
        raise usage(ctx, "lang")
    ctx.ui.set_language(name)
    return [ctx.t("lang_now")]


@command("new")
def _new(ctx: Context, args: list[str]) -> list[str]:
    ctx.ui.open_new()
    return []


@command("guide")
def _guide(ctx: Context, args: list[str]) -> list[str]:
    """The four first steps, with a mark on those that are done."""
    from cvlib.annotate import AnnotationStore

    jobs = ctx.backend.sch.list(limit=1000)
    trained = [j for j in jobs if j.kind == "train"]
    done = [j for j in trained if j.status == "done"]
    have = any(p["items"] for p in AnnotationStore(ctx.backend.db).list_projects())
    last = done[0].id if done else trained[0].id if trained else 1
    lines = [ctx.t("guide_intro"), ""]
    for n, (ok, values) in enumerate(((have, {}), (bool(trained), {}), (bool(done), {"id": last}),
                                      (len(done) > 1, {"id": last})), 1):
        lines += [f"[{'x' if ok else ' '}] {ctx.t(f'guide_{n}', **values)}",
                  *(f"      {x}" for x in ctx.t(f"guide_{n}_how", **values).split("\n")), ""]
    ctx.ui.show_text("/guide", [*lines, ctx.t("guide_end")])
    return []


@command("help")
def _help(ctx: Context, args: list[str]) -> list[str]:
    ctx.ui.open_help()
    return []


@command("exit")
def _exit(ctx: Context, args: list[str]) -> list[str]:
    ctx.ui.leave()
    return []


# the order in which they are listed
_ORDER = ("new", "preview", "try", "train", "eval", "predict", "export", "bench", "external", "sweep", "study",
          "analyze", "scene", "queue", "pause", "resume", "cancel", "priority", "watch", "log", "compare", "data",
          "models", "modules", "weights", "gpu", "service", "theme", "lang", "guide", "help", "exit")
COMMANDS = {n: COMMANDS[n] for n in _ORDER}

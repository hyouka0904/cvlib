"""The terminal interface: pictures at three sizes, every command, and the whole way with the keyboard only."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import pytest

pytest.importorskip("textual")

from rich.cells import cell_len  # noqa: E402
from textual import events  # noqa: E402

from cvlib.compare import Results  # noqa: E402
from cvlib.scheduler import Job, Metric, Scheduler, service  # noqa: E402
from cvlib.scheduler.scheduler import SchedulerConfig  # noqa: E402
from cvlib.tui import commands, data, draw, panels  # noqa: E402
from cvlib.tui.app import CvlibApp  # noqa: E402
from cvlib.tui.commands import CommandError, Context, execute, suggestions  # noqa: E402
from cvlib.tui.data import Backend, GpuRow, JobRow, RunView, Snapshot, System  # noqa: E402
from cvlib.tui.i18n import TEXTS, Translator  # noqa: E402
from cvlib.tui.pages import ComparePage, Confirm, HelpPage, LogPage, NewPage, TextPage, WatchPage  # noqa: E402
from cvlib.tui.settings import History, Settings, terminal_is_ascii  # noqa: E402
from cvlib.tui.theme import PALETTES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs" / "recipes" / "yolox_synthetic_smoke.yaml"
PICTURES = Path(__file__).parent / "data" / "tui"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CVLIB_GPUS", "")
    monkeypatch.setenv("CVLIB_ASCII", "0")
    monkeypatch.setenv("LC_ALL", "en_US.UTF-8")
    return tmp_path / "home"


def picture(app: CvlibApp) -> list[str]:
    return ["".join(s.text for s in strip) for strip in app.screen._compositor.render_strips()]


async def wait_for(pilot, condition, seconds: float = 30.0) -> None:
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "\n".join(picture(pilot.app))
        await pilot.pause(0.05)


def ready(app: CvlibApp) -> bool:
    return app.snap is not None and not app._poll.locked()


async def type_line(pilot, line: str) -> None:
    """Open the command line with ``/`` and type."""
    pilot.app.action_type("/")
    await pilot.pause()
    pilot.app.get("#line").put(line)
    await pilot.pause()
    await pilot.press("enter")


# ---------------------------------------------------------------------------- pictures
def fake_snapshot() -> tuple[Snapshot, RunView]:
    wave = [0.5 + 0.4 * math.sin(i / 9) for i in range(300)]
    gpus = [GpuRow(0, "NVIDIA RTX 4090", .92, (18.2 * 2**30, 24 * 2**30), 71, "job", "#12 yolox_s_coco", deque(wave)),
            GpuRow(1, "NVIDIA RTX 4090", .55, (11.4 * 2**30, 24 * 2**30), 58, "others", "lin", deque(wave[::-1]))]
    jobs = [JobRow(12, "yolox_s_coco", "train", "running", 0, 1, [0], .14, "AP", .224),
            JobRow(13, "我的注意力模組_很長的名稱_第二次實驗_用更大的輸入", "train", "queued", 0, 1, [], None, "AP",
                   None),
            JobRow(11, "fcos_r50_voc", "train", "done", 0, 1, [], 1.0, "AP", .718),
            JobRow(10, "dfine_s_helmet", "train", "failed", 0, 1, [], .33, "AP", None)]
    system = System(.38, 16, (39 * 2**30, 64 * 2**30), (1.6 * 2**40, 1.9 * 2**40), deque(wave))
    snap = Snapshot({"kind": "daemon", "pid": 1, "gpus": [0, 1]}, jobs,
                    {"running": 1, "queued": 1, "done": 1, "failed": 1}, gpus, system)
    loss = [(k * 50.0, 9 * math.exp(-k / 60) + 3) for k in range(300)]
    values = [(k * 1000.0, .25 * (1 - math.exp(-k / 5))) for k in range(15)]
    view = RunView(jobs[0], "", 42, 300, .0098, loss, values, .224, .405, 33120.0,
                   ["epoch 42/300 step 1200 loss=4.812"])
    return snap, view


@pytest.mark.parametrize("lang", ["en", "zh-TW"])
@pytest.mark.parametrize("size", [(80, 24), (120, 40), (200, 60)], ids=lambda s: f"{s[0]}x{s[1]}")
def test_pictures(size, lang, monkeypatch):
    """Compared with the files in ``tests/data/tui`` (``CVLIB_UPDATE_PICTURES=1`` writes them again)."""
    monkeypatch.setattr(panels.platform, "node", lambda: "lab-server")
    snap, view = fake_snapshot()
    settings = Settings(lang=lang)
    settings.save()

    async def go() -> list[str]:
        app = CvlibApp(autostart=False)
        app.poll = lambda: None
        async with app.run_test(size=size) as pilot:
            app._polled(snap, view, 12, "")
            await pilot.pause()
            await pilot.pause()
            return picture(app)

    rows = asyncio.run(go())
    assert {cell_len(r) for r in rows} == {size[0]} and len(rows) == size[1]  # Chinese does not push the frames out
    text = "\n".join(r.rstrip() for r in rows) + "\n"
    file = PICTURES / f"{size[0]}x{size[1]}-{lang}.txt"
    if os.environ.get("CVLIB_UPDATE_PICTURES"):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    assert text == file.read_text(encoding="utf-8")


@pytest.mark.parametrize("width", [20, 56, 80, 137])
@pytest.mark.parametrize("ascii_only", [False, True])
def test_every_line_fits(width, ascii_only):
    snap, view = fake_snapshot()
    snap.jobs[0].name = "tab\tand\x1b[31mcolour\n"
    for name in PALETTES:
        pen = panels.Pen(PALETTES[name], Translator("en" if ascii_only else "zh-TW"), ascii_only)
        for height in (1, 2, 5, 12, 30):
            for lines in (panels.gpu(pen, snap.gpus, width, height), panels.system(pen, snap.system, width, height),
                          panels.queue(pen, snap.jobs, 12, {13}, 0, width, height),
                          panels.run(pen, view, width, height), panels.run(pen, None, width, height)):
                assert len(lines) <= max(height, 1)
                for x in map(pen.plain, lines):
                    if width >= 56:
                        assert cell_len(x.plain) <= width, x.plain
                    assert "\x1b" not in x.plain and "\n" not in x.plain
                    assert not ascii_only or x.plain.isascii()


def test_too_small_says_so_and_recovers():
    async def go() -> None:
        app = CvlibApp(autostart=False)
        async with app.run_test(size=(79, 24)) as pilot:
            await pilot.pause()
            assert any("at least 80 × 24, now 79 × 24" in r for r in picture(app))
            await pilot.resize_terminal(130, 40)
            await wait_for(pilot, lambda: "██████" in picture(app)[0])
            await pilot.resize_terminal(1, 1)
            await pilot.pause()
            for opened in (app.open_help, lambda: app.open_compare([], []), app.open_new):  # no room for one letter
                opened()
                await pilot.pause(.2)
                await pilot.press("pagedown", "pageup", "escape")
                await wait_for(pilot, lambda: len(app.screen_stack) == 1)

    asyncio.run(go())


def test_wrap_needs_no_width():
    assert draw.wrap("ab 中", 0) == ["ab", "中"]


def test_drawings():
    p = PALETTES["dark"]
    assert draw.meter(None, 10, p).plain == draw.meter(0, 10, p).plain
    bar = draw.meter(.999, 10, p, ascii_only=True).plain
    assert bar == "#########-" and draw.meter(1, 10, p, ascii_only=True).plain == "#" * 10
    assert draw.meter(.0001, 10, p, ascii_only=True).plain == "#---------"
    assert draw.meter(float("nan"), 4, p, ascii_only=True).plain == "----"
    assert draw.fit("中文字", 5) == "中文…" and draw.fit("中文字", 4) == "中… "
    assert draw.fit("ab", 4, right=True) == "  ab"
    assert draw.fit("abc", 0) == "" and cell_len(draw.fit("中", 1)) == 1
    lines, span = draw.curves([([], "#ffffff")], 10, 3)
    assert span is None and len(lines) == 3
    lines, span = draw.curves([([(0, 1), (1, float("nan")), (2, 1)], "#ffffff")], 10, 3)
    assert span == (1, 1) and any(x.plain.strip() for x in lines)
    assert draw.curves([([(5, 2)], "#ffffff")], 4, 2)[1] == (2, 2)
    assert [draw.number(v) for v in (None, 3.0, .5, 1e-5, float("inf"))] == ["—", "3", "0.5", "1.00e-05", "inf"]
    assert draw.count(8_940_000) == "8.94M" and draw.count(None) == "—" and draw.count(12) == "12"
    assert draw.wrap("one two three", 7) == ["one two", "three"]
    assert draw.wrap("一二三四五", 4) == ["一二", "三四", "五"] and draw.wrap("", 5) == [""]
    assert all(cell_len(x) <= 10 for x in draw.wrap("a 路徑/" + "x" * 40 + " 中文說明 end", 10))


def test_texts_exist_in_both_languages():
    import string

    for key, (en, zh) in TEXTS.items():
        fields = [{f for _, f, _, _ in string.Formatter().parse(x) if f} for x in (en, zh)]
        assert en and zh and fields[0] == fields[1], key
    for name in commands.COMMANDS:
        assert f"c_{name}" in TEXTS


# ---------------------------------------------------------------------------- settings
def test_settings_survive_a_damaged_file(home):
    s = Settings(theme="light", lang="zh-TW", ascii=False)
    s.save()
    assert Settings.load() == s and s.language == "zh-TW"
    for text in ("{", "[]", '{"theme": "pink", "lang": 3, "ascii": "yes"}'):
        Settings.path().write_text(text)
        assert Settings.load() == Settings()
    assert Settings(lang="zh-TW", ascii=True).language == "en"


def test_what_the_terminal_can_show(monkeypatch):
    def of(**env: str) -> bool:
        for k in ("CVLIB_ASCII", "TERM", "LC_ALL", "LC_CTYPE", "LANG", "TMUX"):
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        return terminal_is_ascii()

    assert of(TERM="linux", LANG="en_US.UTF-8") and not of(TERM="xterm-256color", LANG="en_US.utf8")
    assert of(CVLIB_ASCII="1") and not of(CVLIB_ASCII="0", TERM="linux")
    if sys.platform != "win32":
        assert of(TERM="xterm", LANG="C") and not of(TERM="xterm") and of(TERM="screen", TMUX="x")


def test_history(home):
    h = History()
    assert h.move(-1) is None
    for x in ("/a", "/b", "/b"):
        h.add(x)
    assert [h.move(-1), h.move(-1), h.move(-1), h.move(1), h.move(1)] == ["/b", "/a", None, "/b", ""]
    assert History().lines == ["/a", "/b"]


# ---------------------------------------------------------------------------- commands
class Screen:
    """Stands in for the application."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.job: int | None = None

    def selected(self) -> int | None:
        return self.job

    def __getattr__(self, name: str):
        return lambda *a: self.calls.append((name, *a))


@pytest.fixture
def ctx(tmp_path) -> Context:
    return Context(Backend(str(tmp_path / "q.db")), Screen(), Translator("en"))


def job(ctx: Context, i: int) -> Job:
    return ctx.backend.sch.get(i)


def test_job_commands(ctx, tmp_path, monkeypatch):
    assert execute(ctx, "/train yolox_synthetic_smoke --name a --priority 3 --set train.batch=2 optim.lr=0.1") == [
        "queued job 1: a"]
    j = job(ctx, 1)
    assert (j.kind, j.priority, j.gpus, j.overrides, j.extra_args) == (
        "train", 3, 0, ["train.batch=2", "optim.lr=0.1"], [])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "w.pt").write_bytes(b"x")
    (tmp_path / "pic.jpg").write_bytes(b"x")
    execute(ctx, f'/eval "{RECIPE.as_posix()}" --weights w.pt --limit 5 --gpus=0')
    assert job(ctx, 2).extra_args == ["--weights", str(tmp_path / "w.pt"), "--limit", "5"]  # from here, not from there
    # the model a job trained
    out = Path(j.work_dir)
    out.mkdir(parents=True)
    (out / "last.pt").write_bytes(b"x")
    execute(ctx, "/predict 1 pic.jpg --conf 0.5")
    p = job(ctx, 3)
    assert p.extra_args == [str(tmp_path / "pic.jpg"), "--conf", "0.5", "--weights", str(out / "last.pt")]
    assert p.overrides == j.overrides and p.name == "a-predict"
    execute(ctx, "/export #1 --dynamic batch")
    execute(ctx, "/bench yolox_synthetic_smoke --iters 0")
    assert [job(ctx, i).kind for i in (4, 5)] == ["export", "bench"]
    assert execute(ctx, "/sweep yolox_synthetic_smoke optim.lr=0.1,0.2 train.batch=2,4 --set schedule.epochs=1") == [
        "queued 4 jobs: 6–9"]
    assert job(ctx, 9).overrides == ["schedule.epochs=1", "optim.lr=0.2", "train.batch=4"]


def test_a_job_without_a_trained_model(ctx, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for f in ("w.pt", "pic.jpg"):
        (tmp_path / f).write_bytes(b"x")
    execute(ctx, "/train yolox_synthetic_smoke --name early --weights w.pt")
    for line in ("/eval 1", "/predict 1 pic.jpg", "/export 1"):  # w.pt is where it started, not what it made
        with pytest.raises(CommandError, match="job 1 has no trained model yet"):
            execute(ctx, line)
    given = ["--weights", str(tmp_path / "w.pt")]
    execute(ctx, "/eval 1 --weights w.pt")
    execute(ctx, "/train 1 --name again")  # the same training once more
    execute(ctx, "/bench 1")
    execute(ctx, "/predict 2 pic.jpg")  # an evaluation is about the model it was given
    assert [job(ctx, i).extra_args for i in (2, 3, 4)] == [given, given, []]
    assert job(ctx, 5).extra_args == [str(tmp_path / "pic.jpg"), *given]


def test_the_wizard_offers_a_snapshot_to_every_model_it_can_train(ctx, tmp_path):
    import numpy as np

    from cvlib.annotate import AnnotationStore
    from cvlib.imageio import imwrite

    store = AnnotationStore(ctx.backend.db)
    project = store.create_project("p", ["a"])
    ds = store.create_dataset(project["id"], "d")["id"]
    for i in range(2):
        imwrite(str(tmp_path / f"{i}.png"), np.full((40, 60, 3), i, np.uint8))
    store.add_files(ds, [str(tmp_path / f"{i}.png") for i in range(2)])
    for it in store.list_items(ds)["items"]:
        store.save_annotations(it["id"], [{"shape_type": "bbox", "geometry": [1, 1, 9, 9],
                                           "label_id": project["labels"][0]["id"]}], status="done")
    store.snapshot(ds, "s")
    offered = {t: [s["dataset"] for s in ctx.backend.snapshots(t)]
               for t in ("detect", "instance_seg", "multilabel", "rotated", "keypoint")}
    assert offered == {"detect": ["p/d"], "instance_seg": ["p/d"], "multilabel": ["p/d"], "rotated": ["p/d"],
                       "keypoint": []}


def test_external_command(ctx, tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    gt = {"images": [{"id": 1, "file_name": "a.jpg", "width": 50, "height": 50}],
          "categories": [{"id": 1, "name": "a"}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 2, 9, 9], "area": 81, "iscrowd": 0}]}
    (tmp_path / "v.json").write_text(json.dumps(gt), encoding="utf-8")
    (tmp_path / "r.json").write_text(json.dumps([{"image_id": 1, "category_id": 1, "bbox": [1, 2, 9, 9], "score": 1}]),
                                     encoding="utf-8")
    line = "/external r.json --task detect --ann v.json --name theirs --priority 4"
    assert execute(ctx, line) == ["queued job 1: theirs"]
    j = job(ctx, 1)
    assert (j.kind, j.gpus, j.priority) == ("external", 0, 4) and Path(j.recipe).is_relative_to(tmp_path / "home")
    for bad, message in ((f"{line} --set classes=[b]", "no class b"), ("/external r.json", "--task"),
                         (f"{line} --limit 3", "a limit works for an ONNX model"), ("/external", "usage"),
                         ("/external none.yaml", "cannot read")):
        with pytest.raises(CommandError, match=re.escape(message)):
            execute(ctx, bad)


@pytest.mark.parametrize("line, message", [
    ("/train", "usage: /train RECIPE"), ("/train nothing", "no recipe 'nothing'"),
    ("/train yolox_synthetic_smoke --gpus x", "'x' is not a number"),
    ("/train yolox_synthetic_smoke --name", "--name needs a value"),
    ("/train yolox_synthetic_smoke --wat 1", "unrecognized arguments"),
    ("/train yolox_synthetic_smoke --gpus -1", "gpus must be 0 or more"),
    ("/eval yolox_synthetic_smoke", "--weights"), ("/eval 7", "no job 7"), ("/predict yolox_synthetic_smoke", "source"),
    ("/bench", "usage"), ("/bench yolox_synthetic_smoke --iters many", "invalid int value"),
    ("/export yolox_synthetic_smoke --dynamic all", "invalid choice"),
    ("/sweep yolox_synthetic_smoke", "usage"), ("/sweep yolox_synthetic_smoke lr", "usage"),
    ("/queue other", "usage"), ("/pause", "which job"), ("/pause x", "not a job number"), ("/pause 9", "no job 9"),
    ("/resume 9", "no job 9"), ("/cancel 99999999999999999999", "not a job number"), ("/priority 1", "usage"),
    ("/priority 9 1", "no job 9"), ("/watch 9", "no job 9"), ("/log", "which job"), ("/log 1 2", "usage"),
    ("/compare", "no finished experiment"), ("/compare 9", "no job 9"), ("/compare 1 --export", "needs a value"),
    ("/data wat", "usage"), ("/models nothing-like-this", "no recipe"), ("/weights fetch", "usage"),
    ("/weights wat", "usage"), ("/service start --wat", "unrecognized"),
    ("/service wat", "usage"), ("/modules wat", "invalid choice"), ("/modules add", "path"),
    ("/modules add /no/such.py", "does not exist"), ("/theme pink", "usage"), ("/theme", "usage"),
    ("/lang fr", "usage"), ("/wat", "unknown command /wat"), ("/", ""),
])
def test_mistakes_get_a_message(ctx, line, message):
    if line == "/":
        assert execute(ctx, line) == []
        return
    with pytest.raises(CommandError) as e:
        execute(ctx, line)
    assert message in str(e.value) and "\n" not in str(e.value)
    assert ctx.backend.sch.list() == []


def test_queue_commands(ctx):
    screen: Screen = ctx.ui
    for _ in range(3):
        ctx.backend.sch.add(RECIPE)
    assert execute(ctx, "/pause 1 #2") == ["job 1: paused", "job 2: paused"]
    screen.job = 2
    assert execute(ctx, "/resume") == ["job 2: waiting"]
    assert execute(ctx, "/cancel 3") == ["job 3: cancelled"]
    assert execute(ctx, "/priority 2 +7") == ["job 2: priority 7"]
    assert execute(ctx, "/queue failed") == ["showing: failed"] and execute(ctx, "/queue") == ["showing: all"]
    execute(ctx, "/watch")
    execute(ctx, "/log 1")
    execute(ctx, "/compare 3 1 3")
    execute(ctx, "/compare yolox_s_coco 2")
    for x in ("/new", "/help", "/exit", "/theme light", "/theme ascii", "/lang zh-tw"):
        execute(ctx, x)
    assert screen.calls == [
        ("set_filter", "failed"), ("set_filter", "all"), ("open_job", 2, "watch"), ("open_job", 1, "log"),
        ("open_compare", [3, 1], []), ("open_compare", [2], ["yolox_s_coco"]), ("open_new",), ("open_help",),
        ("leave",), ("set_theme", "light"), ("set_ascii", True), ("set_language", "zh-TW")]


def test_data_models_weights_gpu_service(ctx, tmp_path):
    db = str(tmp_path / "q.db")
    assert execute(ctx, '/data new "my cats" --labels cat dog') == ["project 1, dataset 1"]
    assert execute(ctx, "/data") == ["project 1: my cats [detect] (2 labels, 0 items)", "  dataset 1: default"]
    with pytest.raises(CommandError, match="no dataset 5"):
        execute(ctx, "/data snapshot 5")
    assert execute(ctx, "/data practice")[0] == "dataset 2: Practice shapes, 66 images"
    lines = execute(ctx, "/data train 2 yolox_tiny_coco --weights yolox_tiny")
    job = ctx.backend.sch.list()[0]  # selected, and in the queue that is on the screen
    assert ctx.ui.calls[-1] == ("pick", job.id) and f"queued job {job.id}: " in lines[0]
    assert lines[1] == "starts from yolox_tiny" and "a batch of 128 is more than" in lines[2]
    execute(ctx, "/models keypoint")
    name, title, lines = ctx.ui.calls[-1]
    assert name == "show_text" and title == "/models" and any("simplepose_r50_coco" in x for x in lines)
    own = Path(__file__).parents[1] / "examples" / "own_modules" / "blocks.py"
    assert execute(ctx, "/modules")[0].startswith("no modules yet")
    execute(ctx, f"/modules add '{own}'")
    assert ctx.ui.calls[-1][1] == "own modules" and any("blocks.PoolHead(" in x for x in ctx.ui.calls[-1][2])
    assert execute(ctx, "/modules check blocks.DownBlock --in 32/8 --set out_channels=48") == [
        "output 0: (C=48, stride=16)"]
    assert suggestions(ctx, "/modules rm ")[0][1] == "blocks" and "untouched" in execute(ctx, "/modules rm blocks")[0]
    execute(ctx, "/weights")
    assert any("yolox_s" in x for x in ctx.ui.calls[-1][2])
    with pytest.raises(CommandError):
        execute(ctx, "/weights fetch nothing_like_this")
    assert execute(ctx, "/gpu") == ["no NVIDIA GPU found: jobs run on the CPU"] or ctx.ui.calls[-1][1] == "/gpu"
    lock = service.SchedulerLock(db, "serve")
    assert execute(ctx, "/service") == ["nobody runs the queue: /service start"]
    assert lock.acquire()
    assert execute(ctx, "/service start") == ["cvlib serve runs the queue"]
    with pytest.raises(CommandError, match="stop that program"):
        execute(ctx, "/service stop")
    lock.release()
    assert execute(ctx, "/service stop") == ["no background service is running"]


def test_completion(ctx):
    def words(line: str) -> list[str]:
        return [w for _, w, _ in suggestions(ctx, line)]

    assert words("/pr") == ["/preview", "/predict", "/priority"] and words("/") == [f"/{c}" for c in commands.COMMANDS]
    assert words("train") == [] and words("/wat x") == []
    assert "yolox_synthetic_smoke" in words("/train yolox_syn") and "yolox_synthetic_smoke" in words("/train smoke")
    assert "--weights" in words("/train yolox_s_coco --w") and "yolox_s" in words("/eval yolox_s_coco --weights yolox")
    assert words("/theme li") == ["light"] and words("/data ex") == ["export"] and words("/lang z") == ["zh-TW"]
    ctx.backend.sch.add(RECIPE, name="mine")
    assert suggestions(ctx, "/pause ") == [("/pause 1", "1", "mine · waiting")]
    assert words("/resume ") == []
    for name in commands.COMMANDS:  # none of them stumbles
        for rest in ("", " ", " x", " 1 --", ' "un'):
            suggestions(ctx, f"/{name}{rest}")


def test_words_of_a_line(monkeypatch):
    assert commands.split('a "b c" d=e') == ["a", "b c", "d=e"] and commands.split('a "b') == ["a", '"b']
    monkeypatch.setattr(sys, "platform", "win32")
    assert commands.split(r"C:\data\x.json") == [r"C:\data\x.json"]


# ---------------------------------------------------------------------------- data
def add_run(sch: Scheduler, tmp_path: Path, name: str = "run", status: str = "done", kind: str = "train",
            ap: float = .4, recipe: Path = RECIPE, **kw) -> int:
    with sch.Session.begin() as s:
        j = Job(name=name, kind=kind, status=status, recipe=str(recipe), gpus=0, priority=0, extra_args=[],
                overrides=kw.pop("overrides", []), work_dir="", started_at=1000.0, finished_at=2000.0, **kw)
        s.add(j)
        s.flush()
        j.work_dir = str(tmp_path / "runs" / str(j.id))
        Path(j.work_dir).mkdir(parents=True)
        if kind == "train":
            for k in range(1, 21):
                for n, v in (("loss", 5 / k), ("lr", .01), ("epoch", (k + 1) // 2), ("progress", k / 40)):
                    s.add(Metric(job_id=j.id, step=k, phase="train", name=n, value=v, time=1000 + k * 10.0))
            for step, v in ((10, ap), (20, ap - .1)):
                s.add(Metric(job_id=j.id, step=step, phase="val", name="AP", value=v, time=0))
        return j.id


def test_run_view(tmp_path):
    b = Backend(str(tmp_path / "q.db"))
    i = add_run(b.sch, tmp_path, status="running")
    log = tmp_path / "runs" / str(i) / "job.log"
    log.write_bytes(b"first\n\x1b[31mred\x1b[0m\n 10%\r 50%\r100%\ncaf\xe9\n\n")
    v = b.run_view(i)
    assert (v.epoch, v.epochs, v.lr, v.best, v.paper) == (10, 4, .01, .4, None)
    assert v.loss[0] == (1, 5) and len(v.loss) == 20 and v.values == [(10, .4), (20, .4 - .1)]
    assert v.left == pytest.approx(190 / (19 / 40) * .5)
    assert v.log == ["first", "red", "100%", "caf\ufffd"]
    with b.sch.Session.begin() as s:  # a resumed run repeats a step; its value replaces the old one
        s.add(Metric(job_id=i, step=20, phase="train", name="loss", value=9.0, time=1300.0))
        s.add(Metric(job_id=i, step=20, phase="train", name="progress", value=.25, time=1300.0))
    v = b.run_view(i)
    assert v.loss[-1] == (20, 9.0) and len(v.loss) == 20 and v.left is None  # it starts to count anew
    assert b.run_view(99) is None


def test_an_idle_queue_is_not_read_again(tmp_path, monkeypatch):
    b = Backend(str(tmp_path / "q.db"))
    b.sch.add(RECIPE)
    assert len(b.refresh().jobs) == 1
    calls = []
    read = b._read_jobs
    monkeypatch.setattr(b, "_read_jobs", lambda: calls.append(1) or read())
    b.refresh()
    b.refresh()
    assert calls == []
    b.sch.add(RECIPE)
    assert len(b.refresh().jobs) == 2 and calls == [1]
    b.filter = "failed"
    assert b.refresh().jobs == []
    b.close()


def test_order_and_values_of_the_queue(tmp_path):
    b = Backend(str(tmp_path / "q.db"))
    done = add_run(b.sch, tmp_path, "old", ap=.3)
    low, high = b.sch.add(RECIPE).id, b.sch.add(RECIPE, priority=5).id
    run = add_run(b.sch, tmp_path, "now", "running")
    ev = add_run(b.sch, tmp_path, "ev", kind="eval")
    (tmp_path / "runs" / str(ev) / "result.json").write_text(json.dumps({"metrics": {"AP": .25}}))
    rows = b.refresh().jobs
    assert [r.id for r in rows] == [run, high, low, ev, done]
    assert [(r.value, r.progress) for r in rows] == [(.4, .5), (None, None), (None, None), (.25, 1.0), (.3, 1.0)]
    b.sch.resume(b.sch.cancel(low).id)  # its cached state must not stick
    assert next(r for r in b.refresh().jobs if r.id == low).status == "queued"
    b.close()


def test_a_long_curve_is_thinned_out(monkeypatch):
    monkeypatch.setattr(data, "MAX_POINTS", 100)
    c = data._Curves()
    c.add(Metric(id=k + 1, job_id=1, step=k, phase="train", name="loss", value=float(k), time=k) for k in range(5000))
    pts = c.series("train", "loss")
    assert len(pts) <= 101 and pts[0] == (0, 0.0) and pts[-1] == (4999, 4999.0)


def test_compare_rows(tmp_path):
    sch = Scheduler(tmp_path / "q.db", SchedulerConfig(gpus=[]))
    coco = ROOT / "configs" / "recipes" / "yolox_s_coco.yaml"
    a = add_run(sch, tmp_path, "a", recipe=coco)
    b = add_run(sch, tmp_path, "b", recipe=coco, overrides=["model.scale=m"])
    speed = add_run(sch, tmp_path, "speed", kind="bench", recipe=coco)
    (tmp_path / "runs" / str(speed) / "result.json").write_text(json.dumps(
        {"size": {"params": 9e6, "gflops": 26.8}, "speed": {"latency_ms": 3.2, "device": "cpu"}}))
    small = add_run(sch, tmp_path, "small", kind="bench", recipe=coco)
    with sch.Session.begin() as s:
        s.get(Job, small).extra_args = ["--size", "320"]
    (tmp_path / "runs" / str(small) / "result.json").write_text(
        json.dumps({"size": {"params": 1}, "speed": {"latency_ms": 1}}))
    rows = Results(sch).rows([a, b])
    assert (rows[0]["value"], rows[0]["epoch"], rows[0]["paper"], rows[0]["params"], rows[0]["latency_ms"]) == (
        .4, 5, .405, 9e6, 3.2)
    assert rows[1]["params"] is None  # another network
    with pytest.raises(KeyError):
        Results(sch).rows([99])


def test_a_broken_recipe_does_not_stop_the_display(tmp_path):
    b = Backend(str(tmp_path / "q.db"))
    i = add_run(b.sch, tmp_path, recipe=tmp_path / "gone.yaml")
    assert b.refresh().jobs[0].value is None and b.run_view(i).loss
    assert Results(b.sch).rows([i])[0]["metric"] is None
    b.close()


# ---------------------------------------------------------------------------- the application
def test_keys(tmp_path):
    db = str(tmp_path / "q.db")
    sch = Scheduler(db, SchedulerConfig(gpus=[]))
    for n in ("a", "b", "c"):
        sch.add(RECIPE, name=n)

    async def go() -> None:
        app = CvlibApp(db, autostart=False, interval=.1)
        async with app.run_test(size=(130, 40)) as pilot:
            await wait_for(pilot, lambda: app.job_id == 1)
            await pilot.press("down", "down", "down", "up")
            assert app.job_id == 2
            await pilot.press("p")
            await wait_for(pilot, lambda: sch.get(2).status == "paused")
            await pilot.press("r")
            await wait_for(pilot, lambda: sch.get(2).status == "queued")
            await pilot.press("plus", "plus", "plus", "minus")
            await wait_for(pilot, lambda: sch.get(2).priority == 2)
            await pilot.press("x")
            await pilot.pause()
            assert isinstance(app.screen, Confirm)
            await pilot.press("p", "n")  # other keys do nothing here
            await pilot.pause()
            assert sch.get(2).status == "queued"
            await pilot.press("x")
            await pilot.pause()
            await pilot.press("y")
            await wait_for(pilot, lambda: sch.get(2).status == "cancelled")

            for key, page in (("enter", WatchPage), ("l", LogPage), ("question_mark", HelpPage), ("c", None),
                              ("n", NewPage)):
                await pilot.press(key)
                await pilot.pause()
                if page:
                    assert isinstance(app.screen, page)
                    await pilot.press("escape")
                    await pilot.pause()
                assert len(app.screen_stack) == 1
            assert "no finished experiment" in app.messages[0][0]
            theme = app.settings.theme
            await pilot.press("t")
            assert app.settings.theme != theme and Settings.load().theme == app.settings.theme
            for i, name in enumerate(("gpu", "system", "queue", "run"), 1):
                await pilot.press(str(i))
                assert app.focused.id == name
            await pilot.press("5")
            assert app.focused.id == "line"
            await pilot.press("q", "n", "1")  # text here
            assert app.get("#line").value == "qn1"
            await pilot.press("escape", "q")
            await pilot.pause()
        assert not app.is_running

    asyncio.run(go())


def test_command_line_keys(tmp_path):
    async def go() -> None:
        app = CvlibApp(str(tmp_path / "q.db"), autostart=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await wait_for(pilot, lambda: ready(app))
            line = app.get("#line")
            await pilot.press("slash", "enter")  # nothing chosen, nothing done
            assert line.value == "" and len(app.screen_stack) == 1
            await pilot.press("escape")
            app.post_message(events.Key("slash", "/"))  # typed or pasted at once
            for c in "mod":
                app.post_message(events.Key(c, c))
            await wait_for(pilot, lambda: line.value == "/mod")
            await pilot.press("escape", "slash", "t", "h", "tab")
            assert line.value == "/theme "
            await pilot.press("down", "enter", "enter")  # the second theme
            assert app.settings.theme == "light"
            assert line.value == "" and app.messages == [("colours: light", False)]
            await pilot.press("slash", "l", "a", "n", "enter")
            await pilot.pause()
            assert app.messages[0][1]  # `/lan` + Enter is /lang, which wants a language
            await pilot.press("escape", "5", "up")
            assert line.value == "/lang"
            await pilot.press("up")
            assert line.value == "/theme light"
            await pilot.press("down", "down")
            assert line.value == ""
            await pilot.press("ctrl+c")  # empty: leave
            await pilot.pause()
        assert not app.is_running

    asyncio.run(go())


def test_a_command_typed_over_a_page(tmp_path):
    """The page closes and the whole line reaches the command line, however fast it is typed."""
    async def go() -> None:
        app = CvlibApp(str(tmp_path / "q.db"), autostart=False)
        async with app.run_test(size=(120, 40)) as pilot:
            await wait_for(pilot, lambda: ready(app))
            await type_line(pilot, "/guide")
            await wait_for(pilot, lambda: isinstance(app.screen, TextPage))
            for key in ("slash", *"help", "enter"):  # without waiting in between
                app.post_message(events.Key(key, "/" if key == "slash" else key if len(key) == 1 else None))
            await wait_for(pilot, lambda: isinstance(app.screen, HelpPage))

    asyncio.run(go())


def test_why_a_job_failed_is_shown_whole():
    snap, view = fake_snapshot()
    view.job.status, view.loss, view.error = "failed", [], "killed by the system, most often for lack of memory: " * 3
    lines = panels.run(panels.Pen(PALETTES["dark"], Translator("en"), False), view, 50, 12)
    assert " ".join(x.plain.strip() for x in lines[:4]).count("lack of memory") == 3
    assert all(cell_len(x.plain) <= 50 for x in lines)


def test_mistakes_do_not_close_it(tmp_path, monkeypatch):
    def broken(ctx, args):
        raise ZeroDivisionError("ours")

    monkeypatch.setitem(commands.COMMANDS, "gpu", commands.Command("gpu", "", broken))

    async def go() -> None:
        app = CvlibApp(str(tmp_path / "q.db"), autostart=False)
        async with app.run_test(size=(100, 30)) as pilot:
            await wait_for(pilot, lambda: ready(app))
            for text, want in (("/gpu", "ZeroDivisionError"), ("/train nothing", "no recipe"), ("/wat [x", "unknown"),
                               ("help", "")):
                await type_line(pilot, text)
                await wait_for(pilot, lambda: not app.running)
                if want:
                    assert want in app.messages[0][0] and app.messages[0][1]
            assert isinstance(app.screen, HelpPage)
            await pilot.press("escape")
            monkeypatch.setattr(app.backend, "refresh", lambda: 1 / 0)
            app.poll()
            await wait_for(pilot, lambda: any("division" in m for m, _ in app.messages))
            assert app.is_running

    asyncio.run(go())


def test_mouse(tmp_path):
    db = str(tmp_path / "q.db")
    sch = Scheduler(db, SchedulerConfig(gpus=[]))
    for _ in range(3):
        sch.add(RECIPE)

    async def go() -> None:
        app = CvlibApp(db, autostart=False)
        async with app.run_test(size=(80, 24)) as pilot:
            await wait_for(pilot, lambda: app.job_id == 1)
            await pilot.click("#queue", offset=(10, 4))
            assert app.job_id == 3
            await pilot.click("#queue", offset=(10, 12))  # below the last one
            assert app.job_id == 3

    asyncio.run(go())


def test_pages_with_data(tmp_path):
    db = str(tmp_path / "q.db")
    sch = Scheduler(db, SchedulerConfig(gpus=[]))
    ids = [add_run(sch, tmp_path, n, ap=v) for n, v in (("one [x]", .3), ("two", .4))]
    (tmp_path / "runs" / "1" / "job.log").write_text("\n".join(f"line {i}" for i in range(300)))

    async def go() -> None:
        app = CvlibApp(db, autostart=False, interval=.1)
        async with app.run_test(size=(120, 40)) as pilot:
            await wait_for(pilot, lambda: ready(app))
            await type_line(pilot, "/log 1")
            await wait_for(pilot, lambda: any("line 299" in r for r in picture(app)))  # it follows the end
            await pilot.press("home")
            assert any("line 0 " in r for r in picture(app))
            await pilot.press("escape")
            await type_line(pilot, f"/compare {ids[0]} {ids[1]}")
            await wait_for(pilot, lambda: any(" 40.0 " in r for r in picture(app)))
            assert isinstance(app.screen, ComparePage) and any("Can they be compared?" in r for r in picture(app))
            await pilot.press("escape")
            await type_line(pilot, "/models")
            await wait_for(pilot, lambda: isinstance(app.screen, TextPage))
            await pilot.press("end", "right", "q")
            await pilot.pause()
            assert app.is_running and len(app.screen_stack) == 1  # q closes the page, not the application

    asyncio.run(go())


def test_the_whole_way_with_the_keyboard(home, monkeypatch, synthetic_dataset):
    """New experiment, queue, curve, evaluation, comparison. The screen closes while a job runs and finds it again."""
    shutil.copytree(synthetic_dataset, home / "datasets" / "synthetic")
    monkeypatch.setenv("CVLIB_GPUS", "")
    db = str(home / "cvlib.db")
    sch = Scheduler(db, SchedulerConfig(gpus=[]))

    async def first() -> None:
        app = CvlibApp(interval=.2)
        async with app.run_test(size=(120, 40)) as pilot:
            await wait_for(pilot, lambda: ready(app) and not app.starting, 60)
            assert service.status()["kind"] == "daemon", app.messages
            await pilot.press("n")
            await wait_for(pilot, lambda: isinstance(app.screen, NewPage) and app.screen.recipes is not None)
            page = app.screen
            await pilot.pause()
            await pilot.press("enter")  # detection
            await wait_for(pilot, lambda: page.step == 1)
            await pilot.pause()
            await pilot.press(*"synthetic", "down", "up", "enter")
            await wait_for(pilot, lambda: page.step == 2)
            await wait_for(pilot, lambda: any("found: " in r for r in picture(app)))
            await pilot.press("enter")
            await wait_for(pilot, lambda: page.step == 3 and app.focused is not None and app.focused.id == "f-epochs")
            await pilot.press("x", "enter", "enter", "enter", "enter", "enter")
            await pilot.pause()
            assert page.step == 3  # "x" is no number of epochs
            await pilot.press("escape")
            await wait_for(pilot, lambda: page.step == 2)
            await pilot.pause()
            await pilot.press("enter")
            await wait_for(pilot, lambda: page.step == 3 and app.focused is not None and app.focused.id == "f-epochs")
            await pilot.press("backspace", "1", "enter", "4", "enter", "enter", "enter", *"data.img", "underscore",
                              *"size=128", "enter")
            await wait_for(pilot, lambda: page.step == 4)
            await wait_for(pilot, lambda: app.focused is not None and app.focused.id == "f-name_field")
            await pilot.press(*"first", "enter", "enter", "enter")
            await wait_for(pilot, lambda: len(app.screen_stack) == 1)
            assert "queued job 1: first" in app.messages[0][0]
            j = sch.get(1)
            assert j.name == "first" and j.overrides == ["schedule.epochs=1", "train.batch=4", "data.img_size=128"]
            await wait_for(pilot, lambda: sch.get(1).status != "queued")
            await pilot.press("escape", "q")

    async def second() -> None:
        app = CvlibApp(interval=.2)
        async with app.run_test(size=(120, 40)) as pilot:
            await wait_for(pilot, lambda: sch.get(1).status in ("done", "failed"), 120)
            assert sch.get(1).status == "done", (Path(sch.get(1).work_dir) / "job.log").read_text()[-2000:]
            await wait_for(pilot, lambda: bool(app.view and app.view.loss and app.view.job.status == "done"))
            await pilot.press("enter")
            await wait_for(pilot, lambda: any("training loss" in r for r in picture(app)))
            await pilot.press("escape")
            await type_line(pilot, "/eval 1 --batch 2")
            await wait_for(pilot, lambda: len(sch.list()) == 2)
            await wait_for(pilot, lambda: sch.get(2).status in ("done", "failed"), 120)
            assert sch.get(2).status == "done", (Path(sch.get(2).work_dir) / "job.log").read_text()[-2000:]
            await pilot.press("escape", "c")
            await wait_for(pilot, lambda: isinstance(app.screen, ComparePage))
            await wait_for(pilot, lambda: any("first-eval" in r for r in picture(app)))

    try:
        asyncio.run(first())
        assert service.status() is not None and sch.get(1).status in ("running", "done")
        asyncio.run(second())
    finally:
        service.stop()


@pytest.mark.skipif(sys.platform == "win32", reason="needs a pseudo terminal")
@pytest.mark.parametrize("term, extra", [("xterm-256color", {}), ("tmux-256color", {"TMUX": "x"}),
                                         ("linux", {}), ("xterm", {"NO_COLOR": "1"})])
def test_in_a_real_terminal(tmp_path, home, term, extra):
    """``cvlib`` alone opens it; it draws, answers a key and gives the terminal back."""
    import fcntl
    import pty
    import select
    import struct
    import termios

    env = {**os.environ, "TERM": term, **extra}
    env.pop("CVLIB_ASCII", None)
    lock = service.SchedulerLock(None, "queue")  # so that it starts no service of its own
    assert lock.acquire()
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
    proc = subprocess.Popen([sys.executable, "-m", "cvlib"], stdin=slave, stdout=slave, stderr=slave, env=env,
                            start_new_session=True)
    os.close(slave)
    out, sent, end = b"", False, time.time() + 60
    try:
        while time.time() < end and proc.poll() is None:
            if select.select([master], [], [], .2)[0]:
                try:
                    out += os.read(master, 1 << 16)
                except OSError:
                    break
            if not sent and b"cvlib queue run" in out and b"No experiments" in out:
                os.write(master, b"q")
                sent = True
        assert proc.wait(20) == 0, out[-2000:]
    finally:
        proc.kill()
        os.close(master)
        lock.release()
    assert sent and out.rstrip().endswith((b"\x1b[?1049l", b"l", b"h", b"m", b"u"))
    assert b"\x1b[?1049h" in out and b"\x1b[?1049l" in out
    if term == "linux":
        assert "╭".encode() not in out
    else:
        assert "╭".encode() in out

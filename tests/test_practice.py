"""The practice dataset and the first steps in the terminal."""

from types import SimpleNamespace

import pytest


def test_practice_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path))
    from cvlib.annotate import AnnotationStore
    from cvlib.annotate.practice import practice_dataset
    from cvlib.cli.main import main
    from cvlib.projects import PRACTICE_RECIPE
    from cvlib.scheduler import Scheduler

    store = AnnotationStore()
    d = practice_dataset(store)
    assert d["status_counts"]["done"] == 60 and d["status_counts"]["unlabeled"] == 6
    assert practice_dataset(store)["id"] == d["id"] and len(store.list_projects()) == 1
    assert main(["annotate", "train", str(d["id"]), PRACTICE_RECIPE, "--set", "schedule.epochs=1"]) == 0
    out = capsys.readouterr().out
    assert "queued job 1" in out and "starts from random weights" in out
    job = Scheduler().get(1)
    assert "schedule.epochs=1" in job.overrides and any("snapshots" in o for o in job.overrides)
    assert main(["annotate", "train", str(d["id"]), "no_such_recipe"]) == 2


def test_two_clicks_make_one_practice_dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path))
    from concurrent.futures import ThreadPoolExecutor

    from cvlib.annotate import AnnotationStore
    from cvlib.annotate.practice import practice_dataset

    store = AnnotationStore()
    with ThreadPoolExecutor(3) as pool:
        assert {d["id"] for d in pool.map(lambda _: practice_dataset(store), range(3))} == {1}


def test_the_guide_ticks_what_is_done(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path))
    from cvlib.annotate import AnnotationStore
    from cvlib.annotate.practice import practice_dataset
    from cvlib.tui.commands import Context, execute
    from cvlib.tui.data import Backend
    from cvlib.tui.i18n import Translator

    shown = []

    class Ui:
        def show_text(self, title, lines):
            shown.append(lines)

    ctx = Context(Backend(str(tmp_path / "cvlib.db")), Ui(), Translator("en"))
    execute(ctx, "/guide")
    practice_dataset(AnnotationStore())
    execute(ctx, "/guide")
    ticks = [[x[:3] for x in lines if x.startswith("[")] for lines in shown]
    assert ticks == [["[ ]"] * 4, ["[x]", "[ ]", "[ ]", "[ ]"]]


@pytest.mark.parametrize("by", ["page", "export", "terminal", "terminal export", "command"])
def test_every_interface_ticks_the_same_steps(by, tmp_path, monkeypatch):
    """A comparison counts wherever it was opened, but only one that shows a finished training."""
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path))
    from fastapi.testclient import TestClient

    from cvlib.catalog import find_recipe
    from cvlib.cli.main import main
    from cvlib.projects import PRACTICE_RECIPE
    from cvlib.scheduler import Job, Scheduler
    from cvlib.server import ServerConfig, create_app
    from cvlib.tui.commands import Context, execute
    from cvlib.tui.data import Backend
    from cvlib.tui.i18n import Translator
    from cvlib.tui.pages import ComparePage

    sch = Scheduler()
    with TestClient(create_app(ServerConfig(run_scheduler=False))) as c:
        def ticks() -> str:
            shown: list[str] = []

            class Ui:
                def show_text(self, title, lines):
                    shown.extend(x[1] for x in lines if x.startswith("["))

            execute(Context(Backend(None), Ui(), Translator("en")), "/guide")
            s = c.get("/api/first-steps").json()
            assert ["x" if s[k] else " " for k in ("data", "trained", "finished", "compared")] == shown
            return "".join(shown)

        def finish(i: int) -> None:
            with sch.Session.begin() as s:
                s.get(Job, i).status = "done"

        def train() -> int:
            return sch.add(find_recipe(PRACTICE_RECIPE), "train", gpus=0).id

        assert ticks() == "    "
        one = train()
        assert c.get(f"/api/compare?jobs={one}").status_code == 200
        assert ticks() == " x  "
        finish(one)
        two = train()
        finish(two)
        assert ticks() == " xx "  # two finished trainings are not yet a comparison
        c.get("/api/compare?papers=yolox_s_coco")
        assert ticks() == " xx "
        ctx = Context(Backend(None), None, Translator("en"))
        if by == "page":
            c.get(f"/api/compare?jobs={one}")
        elif by == "export":
            c.get(f"/api/compare/export?jobs={one}")
        elif by == "terminal":
            page = ComparePage("", [one, two], [])
            monkeypatch.setattr(ComparePage, "app", SimpleNamespace(backend=ctx.backend, t=ctx.t))
            page.load()
        elif by == "terminal export":
            execute(ctx, f"/compare {one} --export {(tmp_path / 'r.md').as_posix()}")
        else:
            assert main(["compare", str(one)]) == 0
        assert ticks() == " xxx"

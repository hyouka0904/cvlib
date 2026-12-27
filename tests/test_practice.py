"""The practice dataset and the first steps in the terminal."""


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

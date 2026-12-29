"""cvlib.job_kinds: the check and the command of every kind, without a queue."""

from __future__ import annotations

from pathlib import Path

import pytest

from cvlib.job_kinds import JOB_KINDS, KINDS, MODEL_KINDS, Order, argument
from cvlib.scheduler import Job

DB = "sqlite:///q.db"


def command(kind: str, wd: Path, gpus: int = 1, **more) -> list[str]:
    return KINDS[kind].command(Job(kind=kind, recipe="r.yaml", gpus=gpus, **more), wd, DB)


def test_every_kind_is_a_command_that_exists(tmp_path):
    from cvlib.cli.main import build_parser

    given = {"eval": ["--weights", "w.pt"], "predict": ["a.jpg"], "prelabel": ["--dataset", "1"],
             "track_eval": ["pred.txt"]}
    for kind in JOB_KINDS:
        args = command(kind, tmp_path, extra_args=given.get(kind))
        assert callable(build_parser().parse_args(args).func), kind


@pytest.mark.parametrize("kind", JOB_KINDS)
def test_a_job_without_a_gpu_says_so(tmp_path, kind):
    takes_none = kind in ("export", "track_eval")  # commands without a device
    assert ("cpu" in command(kind, tmp_path, gpus=0, extra_args=["x"])) is not takes_none
    assert "cpu" not in command(kind, tmp_path, extra_args=["x"])


def test_only_a_training_goes_on(tmp_path):
    assert [k for k in JOB_KINDS if KINDS[k].trains] == ["train"]
    assert "--resume" not in command("train", tmp_path, resume=True)  # nothing to go on from
    (tmp_path / "last.pt").touch()
    assert "--resume" in command("train", tmp_path, resume=True) and "--resume" not in command("train", tmp_path)


def test_checks_settle_gpus_and_files(tmp_path):
    truth = tmp_path / "gt.txt"
    truth.touch()
    order = Order(str(truth), extra_args=[str(tmp_path / "x" / ".." / "missing.txt")], gpus=1, has_gpus=True)
    errors, _ = KINDS["track_eval"].check(order)
    assert order.gpus == 0 and order.extra_args == [str(tmp_path.resolve() / "missing.txt")]
    assert errors == [f"'{order.extra_args[0]}' does not exist"]
    for kind in MODEL_KINDS:
        with pytest.raises(ValueError, match="no recipe file"):
            KINDS[kind].check(Order(str(tmp_path / "none.yaml")))
    for kind in ("analyze", "cameras"):
        with pytest.raises(ValueError, match="by its file alone"):
            KINDS[kind].check(Order(str(truth), overrides=["a=1"]))


def test_argument():
    assert argument(["--a", "1", "--weights", "w.pt"], "--weights") == "w.pt"
    assert argument(["--weights=w.pt"], "--weights") == "w.pt"
    assert argument(["--weights"], "--weights") is None and argument([], "--weights") is None

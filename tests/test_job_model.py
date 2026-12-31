"""cvlib.job_model: which model a job is about, from a job and its folder."""

from __future__ import annotations

from pathlib import Path

import pytest

from cvlib.job_model import model_of_job
from cvlib.scheduler import Job


def job(folder: Path, kind: str = "train", **more) -> Job:
    return Job(id=7, kind=kind, name="a", recipe="r.yaml", work_dir=str(folder), overrides=["a=1"], **more)


def test_a_training_is_about_what_it_made(tmp_path):
    training = job(tmp_path, extra_args=["--weights", "yolox_s"])
    with pytest.raises(ValueError, match="job 7 has no trained model yet"):  # not the weights it started from
        model_of_job(training)
    (tmp_path / "last.pt").touch()
    m = model_of_job(training)
    assert (m.recipe, m.overrides, m.weights, m.name) == (Path("r.yaml"), ["a=1"], str(tmp_path / "last.pt"), "a")
    with pytest.raises(ValueError, match="no best.pt yet"):
        model_of_job(training, "best")
    (tmp_path / "best.pt").touch()
    assert model_of_job(training).weights == str(tmp_path / "best.pt")
    assert model_of_job(training, "last").weights == str(tmp_path / "last.pt")


@pytest.mark.parametrize("args", [["--weights", "w.pt"], ["--limit", "3", "--weights=w.pt"]])
def test_other_jobs_are_about_the_model_they_were_given(tmp_path, args):
    assert model_of_job(job(tmp_path, "eval", extra_args=args)).weights == "w.pt"


def test_jobs_without_a_model_are_refused(tmp_path):
    with pytest.raises(ValueError, match="names no weights"):
        model_of_job(job(tmp_path, "eval"))
    with pytest.raises(ValueError, match="has no model that can run here"):
        model_of_job(job(tmp_path, "pipeline", extra_args=["--weights", "w.pt"]))

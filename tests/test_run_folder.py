"""What every interface reads from the folder of a job, also from one that is not finished or damaged."""

import json
from types import SimpleNamespace

import pytest

from cvlib import run_folder
from cvlib.catalog import external_records
from cvlib.compare import Results
from cvlib.pipeline.pose import run_poses


def test_the_best_weights_else_the_last_ones(tmp_path):
    assert run_folder.checkpoint(tmp_path) is None and run_folder.checkpoint(tmp_path / "gone") is None
    (tmp_path / "last.pt").touch()
    assert run_folder.checkpoint(str(tmp_path)) == tmp_path / "last.pt"
    (tmp_path / "best.pt").touch()
    assert run_folder.checkpoint(tmp_path) == tmp_path / "best.pt"


@pytest.mark.parametrize("content", [None, "", '{"kind": "ev', "[1, 2]", "\xff"])
def test_an_unreadable_record_counts_as_not_there(tmp_path, content):
    if content is not None:
        (tmp_path / "result.json").write_bytes(content.encode("latin-1"))
    job = SimpleNamespace(id=1, kind="external", status="done", work_dir=str(tmp_path), recipe="x.yaml", overrides=[])
    assert run_folder.read(tmp_path) == {} and Results.result(job) == {} and external_records(None, [job]) == []
    with pytest.raises(ValueError, match="not a finished pipeline run"):
        run_poses(tmp_path)


def test_a_file_of_the_folder(tmp_path):
    (tmp_path / "report.json").write_text(json.dumps({"metrics": {"AP": 1}}), encoding="utf-8")
    assert run_folder.read(tmp_path, "report.json") == {"metrics": {"AP": 1}}

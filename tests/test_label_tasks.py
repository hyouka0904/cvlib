"""Every kind of project is one class: the light table of cvlib.projects says the same, and nothing asks for a task by
name where the class can answer."""

import re
from pathlib import Path

import pytest

import cvlib.annotate
from cvlib.annotate.store import LABEL_TASKS, AnnotationStore
from cvlib.projects import CLASS_TASKS, PROJECT_TASKS, export_formats, import_formats, project_options


def test_the_table_of_the_interfaces_agrees():
    assert sorted(LABEL_TASKS) == sorted(PROJECT_TASKS)
    options = project_options()["tasks"]
    for name, task in LABEL_TASKS.items():
        assert task.by_file == (name in CLASS_TASKS)
        reports = type(task).readiness is not type(LABEL_TASKS["detect"]).readiness and task.report == "readiness"
        assert options[name]["readiness"] == reports, name


@pytest.mark.parametrize("name", PROJECT_TASKS)
def test_an_empty_dataset_answers(tmp_path, name):
    store = AnnotationStore(tmp_path / "a.db")
    skeleton = {"skeleton": "coco_person"} if name == "keypoint" else {}
    project = store.create_project("p", task=name, labels=[] if name == "keypoint" else ["one", "two"], **skeleton)
    ds = store.create_dataset(project["id"], "d")["id"]
    assert store.stats(ds)["boxes"] == 0 and store.checks(ds)["issues"] == []
    assert store.resolve_predictions(ds, True) == 0
    with pytest.raises(ValueError):
        store.snapshot(ds)
    if name != "action":
        with pytest.raises(ValueError, match="exchanges|format|export"):
            LABEL_TASKS[name].reader("nonsense")
    assert set(import_formats(name)) <= {*export_formats(name), "folders", "coco"}


def test_the_store_names_no_task():
    here = Path(cvlib.annotate.__file__).parent
    names, by = "|".join(PROJECT_TASKS), r"(?:==|!=|in|not in)"
    for file in ("store.py", "formats.py", "versions.py", "settle.py", "folders.py"):
        text = (here / file).read_text(encoding="utf-8")
        found = re.findall(rf'task\w*(?:\.\w+|\["task"\]|\.get\("task"\))? *{by} *\(?"(?:{names})"', text)
        assert not found, f"{file} decides by the name of a task: {found}"

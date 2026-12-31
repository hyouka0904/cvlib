"""What a finished pipeline run left, read without a server, and its tracks in a dataset."""

import json

import pytest

from cvlib.annotate import AnnotationStore
from cvlib.pipeline.results import PipelineRun
from cvlib.tracking.annotation import add_tracks


@pytest.fixture
def run(tmp_path):
    files = tmp_path / "outputs" / "tracks" / "t"
    files.mkdir(parents=True)
    rows = [{"f": f, "t": [[4, 5 + f, 5, 25 + f, 25, 0.9, 0, "t", 0], [9, 40, 5, 60, 25, 0.8, 3, "t", 1],
                           [11, 70, 5, 80, 25, 0.8, 0, "l", -1]]} for f in range(6)]
    (files / "a.jsonl").write_text("\n".join(map(json.dumps, rows)))
    (tmp_path / "secret.json").write_text("{}")
    (tmp_path / "result.json").write_text(json.dumps({
        "sequences": [{"name": "a"}, {"name": "b"}],
        "pipeline": {"nodes": {"t": {"type": "sort"}, "out": {"type": "json_output"}}},
        "nodes": {"t": {"files": {"a": "tracks/t/a.jsonl", "b": "../secret.json"}, "class_names": ["cat"]},
                  "out": {}}}))
    return PipelineRun(tmp_path)


def test_what_a_run_has_and_what_it_does_not(run, tmp_path):
    assert run.sequence("a") == {"name": "a"}
    node, path = run.tracks("a")
    assert node == "t" and path.is_file() and run.class_names(node) == ["cat"]
    for ask, says in ((lambda: run.sequence("c"), "no sequence 'c'"), (lambda: run.tracks("c"), "no tracks of 'c'"),
                      (lambda: run.tracks("a", "out"), "no tracker node 'out'"),
                      (lambda: run.tracks("b"), "no output"),  # a file outside the folder of the run
                      (run.pose, "no keypoints of tracks"), (run.action, "no actions"),
                      (lambda: run.errors("a"), "ground truth"),
                      (lambda: PipelineRun(tmp_path / "outputs"), "not finished")):
        with pytest.raises(KeyError, match=says):
            ask()


def test_tracks_go_into_a_dataset(run, tmp_path):
    from cvlib.tracking.synthetic import SyntheticSequence

    video = SyntheticSequence(5, frames=60).write(tmp_path / "videos")
    store = AnnotationStore(tmp_path / "db.sqlite")
    ds = store.create_dataset(store.create_project("p", ["cat"])["id"], "d")["id"]
    node, path = run.tracks("a")
    out = add_tracks(store, ds, video, path, run.class_names(node), job=7)
    assert out["tracks"] == 2 and out["id_offset"] == 0
    names = {lb["id"]: lb["name"] for lb in store.get_dataset(ds)["project"]["labels"]}
    anns = store.get_annotations(out["item_id"])
    assert {names[a["label_id"]] for a in anns} == {"cat", "class3"}  # the run gave the last class no name
    assert all(a["status"] == "pending" for a in anns) and store.get_item(out["item_id"])["labeled_by"] == ""
    again = add_tracks(store, ds, video, path, run.class_names(node), include_lost=True)
    assert again["item_id"] == out["item_id"] and again["tracks"] == 3  # in place of the first result
    assert len(store.get_annotations(out["item_id"])) == again["keyframes"]

    action = store.create_dataset(store.create_project("q", ["run"], task="action")["id"], "d")["id"]
    with pytest.raises(ValueError, match="action segments, not boxes"):
        add_tracks(store, action, video, path, [])

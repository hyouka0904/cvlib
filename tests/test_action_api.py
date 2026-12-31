"""Action projects: labelling track segments, the split by recording, snapshots, training on one, and the server
routes that find and serve recognised actions."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import pytest
from conftest import ACTION_SMOKE, write_pose_run

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from cvlib.annotate.actions import choose_validation, recordings  # noqa: E402
from cvlib.scheduler.db import Job  # noqa: E402
from cvlib.scheduler.scheduler import SchedulerConfig  # noqa: E402
from cvlib.server import ServerConfig, create_app  # noqa: E402
from cvlib.tracking.synthetic_action import ACTIONS, SyntheticActionSequence  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    cfg = ServerConfig(scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"),
                       run_scheduler=False, static_dir=tmp_path / "no-gui", annotate_dir=tmp_path / "ann")
    with TestClient(create_app(cfg)) as c:
        yield c


def add_job(client, tmp_path: Path, seeds: list[int], kind: str = "pipeline") -> tuple[int, list]:
    """A finished pose job on videos named after their seeds (the 'videos' are small files with distinct bytes)."""
    seqs = [SyntheticActionSequence(s) for s in seeds]
    folder = tmp_path / "videos"
    folder.mkdir(exist_ok=True)
    for q in seqs:
        (folder / f"{q.name}.mp4").write_bytes(f"video {q.seed}".encode())
    sch = client.app.state.scheduler
    with sch.Session.begin() as s:
        job = Job(name="poses", kind=kind, recipe=str(tmp_path / "pose.yaml"), work_dir="", status="done", gpus=0)
        s.add(job)
        s.flush()
        job.work_dir = str(tmp_path / "jobs" / str(job.id))
        jid, wd = job.id, Path(job.work_dir)
    write_pose_run(wd, seqs, folder)
    return jid, seqs


def new_dataset(client) -> tuple[int, dict[str, int]]:
    p = client.post("/api/annotate/projects", json={"name": "act", "task": "action", "labels": ACTIONS}).json()
    return p["datasets"][0]["id"], {lb["name"]: lb["id"] for lb in p["labels"]}


def label_all(client, ds: int, ids: dict[str, int], jid: int, seqs: list) -> None:
    for q in seqs:
        for g in q.segments():
            r = client.post(f"/api/annotate/datasets/{ds}/actions/segments",
                            json={"job_id": jid, "sequence": q.name, "track_id": g["track_id"], "label_id":
                                  ids[g["action"]], "start_frame": g["start_frame"], "end_frame": g["end_frame"]})
            assert r.status_code == 201, r.text


def test_segments_are_saved_checked_and_reopened(client, tmp_path):
    jid, (q,) = add_job(client, tmp_path, [300])
    ds, ids = new_dataset(client)
    url = f"/api/annotate/datasets/{ds}/actions/segments"
    body = {"job_id": jid, "sequence": q.name, "track_id": 1, "start_frame": 10, "end_frame": 19,
            "label_id": ids["grow"]}
    before = client.get(url, params={"job_id": jid, "sequence": q.name}).json()
    assert before == {"source": None, "segments": []}
    assert client.post(url, json={**body, "track_id": 9}).status_code == 422
    assert client.get(f"/api/annotate/datasets/{ds}/actions").json()["sources"] == []  # nothing is left behind
    seg = client.post(url, json=body).json()
    # both ends belong to a segment: 19 is taken, 20 is free
    r = client.post(url, json={**body, "start_frame": 19, "end_frame": 30})
    assert r.status_code == 422 and "already 'grow' on frames 10-19" in r.json()["detail"]
    nxt = client.post(url, json={**body, "start_frame": 20, "end_frame": 30, "label_id": ids["shrink"]})
    assert nxt.status_code == 201
    assert client.post(url, json={**body, "track_id": 2}).status_code == 201  # another track is independent
    one = client.post(url, json={**body, "start_frame": 40, "end_frame": 40})
    assert one.status_code == 201  # a single frame
    assert client.post(url, json={**body, "start_frame": 50, "end_frame": 49}).status_code == 422
    r = client.post(url, json={**body, "start_frame": 50, "end_frame": q.n})
    assert r.status_code == 422 and "reach outside track 1" in r.json()["detail"]
    assert client.post(url, json={**body, "start_frame": 50, "end_frame": 52, "label_id": 99}).status_code == 422
    # edit: may touch its neighbour, not enter it
    put = f"/api/annotate/actions/segments/{seg['id']}"
    edit = {k: body[k] for k in ("track_id", "label_id", "start_frame", "end_frame")}
    assert client.put(put, json={**edit, "start_frame": 8}).json()["start_frame"] == 8
    assert client.put(put, json={**edit, "end_frame": 20}).status_code == 422
    got = client.get(url, params={"job_id": jid, "sequence": q.name}).json()
    assert got["source"]["state"] == "ok" and got["source"]["node"] == "json"
    assert [(s["track_id"], s["start_frame"], s["end_frame"]) for s in got["segments"]] == \
        [(1, 8, 19), (1, 20, 30), (1, 40, 40), (2, 10, 19)]
    assert client.delete(put, headers={"X-Annotator": "Eve"}).status_code == 204  # taking one out is labelling too
    assert [p["name"] for p in client.get(f"/api/annotate/datasets/{ds}/people").json() if p["labeled"]] == ["Eve"]
    assert client.get(url, params={"job_id": jid, "sequence": q.name}).json()["segments"][0]["start_frame"] == 20
    # a removed class's id is not given to a new one while segments still use it
    pid = client.get(f"/api/annotate/datasets/{ds}").json()["project"]["id"]
    labels = client.get(f"/api/annotate/projects/{pid}").json()["labels"]
    kept = [lb for lb in labels if lb["name"] not in ("shrink", "grow")]
    after = client.patch(f"/api/annotate/projects/{pid}", json={"labels": [*kept, {"name": "new"}]}).json()["labels"]
    assert after[-1]["id"] > max(ids["shrink"], ids["grow"])
    over = client.get(f"/api/annotate/datasets/{ds}/actions").json()
    assert {"kind": "unknown_label", "count": 3} in over["warnings"]
    assert all(w["seconds"] == 1.6 for w in over["warnings"] if w["kind"] == "short")


def test_action_projects_take_no_files_and_other_jobs_are_refused(client, tmp_path):
    ds, ids = new_dataset(client)
    assert client.post(f"/api/annotate/datasets/{ds}/folder", json={"path": str(tmp_path)}).status_code == 422
    assert client.post(f"/api/annotate/datasets/{ds}/upload", files={"files": ("a.png", b"x")}).status_code == 422
    assert client.post(f"/api/annotate/datasets/{ds}/prelabel", json={"recipe": "x"}).status_code == 422
    assert client.get(f"/api/annotate/datasets/{ds}/export").status_code == 422
    jid, (q,) = add_job(client, tmp_path, [300], kind="train")
    body = {"job_id": jid, "sequence": q.name, "track_id": 1, "start_frame": 10, "end_frame": 19,
            "label_id": ids["grow"]}
    r = client.post(f"/api/annotate/datasets/{ds}/actions/segments", json=body)
    assert r.status_code == 422 and "not a pipeline" in r.json()["detail"]
    boxes = client.post("/api/annotate/projects", json={"name": "b", "labels": ["x"]}).json()["datasets"][0]["id"]
    assert client.get(f"/api/annotate/datasets/{boxes}/actions").status_code == 422


def test_pose_jobs_lists_the_runs_that_can_be_labelled(client, tmp_path):
    jid, seqs = add_job(client, tmp_path, [300, 301])
    assert client.get("/api/pose-jobs").json() == [
        {"id": jid, "name": client.get(f"/api/jobs/{jid}").json()["name"], "node": "json", "tracker": "tracker",
         "skeleton": "kite", "sequences": [{"name": q.name, "frames": q.n, "fps": q.fps} for q in seqs]}]


def test_recordings_join_content_path_and_group():
    src = [{"id": 1, "video_sha256": "a", "video_path": "/x/1.mp4", "group": ""},
           {"id": 2, "video_sha256": "a", "video_path": "/copy/1.mp4", "group": ""},  # the same bytes elsewhere
           {"id": 3, "video_sha256": "b", "video_path": "/copy/1.mp4", "group": "take 1"},  # replaced file
           {"id": 4, "video_sha256": "c", "video_path": "/y/cut.mp4", "group": " take 1 "},  # joined by hand
           {"id": 5, "video_sha256": "", "video_path": "/z/5.mp4", "group": ""},
           {"id": 6, "video_sha256": "", "video_path": "/z/6.mp4", "group": ""}]
    assert recordings(src) == {1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 3}


def test_validation_choice_covers_the_classes():
    # class 1 only exists in recordings 1 and 2: one of them on each side
    per = {1: Counter({1: 3, 2: 3}), 2: Counter({1: 3, 2: 3}), **{i: Counter({2: 6}) for i in range(3, 9)}}
    for seed in range(5):
        val = choose_validation(per, 0.25, seed)
        assert len(val) == 2 and len(val & {1, 2}) == 1
        assert val == choose_validation(per, 0.25, seed)
    assert len(choose_validation({1: Counter({1: 1}), 2: Counter({2: 1})}, 0.9, 0)) == 1


def test_snapshot_splits_by_video_and_survives_the_job(client, tmp_path):
    jid, seqs = add_job(client, tmp_path, [300, 301, 302, 303])
    again, _ = add_job(client, tmp_path, [300, 301])  # the same videos tracked a second time
    ds, ids = new_dataset(client)
    label_all(client, ds, ids, jid, seqs)
    with_first = client.post(f"/api/annotate/datasets/{ds}/snapshots", json={"val_fraction": 0})
    assert with_first.status_code == 422
    label_all(client, ds, ids, again, seqs[:2])
    over = client.get(f"/api/annotate/datasets/{ds}/actions").json()
    assert len(over["sources"]) == 6 and over["recordings"] == 4 and over["segments"] == 36
    assert not [w for w in over["warnings"] if w["kind"] in ("changed", "recordings")]
    for seed in range(4):
        snap = client.post(f"/api/annotate/datasets/{ds}/snapshots", json={"val_fraction": 0.5, "seed": seed}).json()
        d = {k: json.loads((Path(snap["path"]) / f"{k}.json").read_text()) for k in ("train", "val")}
        paths = {k: {s["video"] for s in v["sources"]} for k, v in d.items()}
        assert paths["train"] and paths["val"] and not paths["train"] & paths["val"]
        assert not {s["group"] for s in d["train"]["sources"]} & {s["group"] for s in d["val"]["sources"]}
        assert sum(len(v["segments"]) for v in d.values()) == 36
    shares = {"val_fraction": 0.2, "test_fraction": 0.2}
    three = client.post(f"/api/annotate/datasets/{ds}/snapshots", json=shares).json()
    held = [{s["video"] for s in json.loads((Path(three["path"]) / f"{k}.json").read_text())["sources"]}
            for k in ("train", "val", "test")]
    assert [len(h) for h in held] == [2, 1, 1] and len(set.union(*held)) == 4
    # the snapshot has its own copy of the tracks: the same windows after the job's files are gone
    from cvlib.data.action import ActionDataset, SequenceConfig

    cfg = SequenceConfig(window=12, stride=4)
    file = Path(snap["path"]) / "train.json"
    first = ActionDataset(file, cfg)
    shutil.rmtree(client.app.state.scheduler.get(jid).work_dir)
    shutil.rmtree(client.app.state.scheduler.get(again).work_dir)
    second = ActionDataset(file, cfg)
    assert len(first) == len(second) > 0 and all((a == b).all() for a, b in zip(first.x, second.x))
    r = client.post(f"/api/annotate/datasets/{ds}/snapshots", json={"val_fraction": 0.5})
    assert r.status_code == 422 and "is gone" in r.json()["detail"]
    job = client.post(f"/api/annotate/snapshots/{snap['id']}/train", json={"recipe": str(ACTION_SMOKE)})
    assert job.status_code == 201, job.text
    assert {"num_classes=4", "num_keypoints=5"} <= set(job.json()["overrides"])
    # a detector cannot train on it, and says why
    r = client.post(f"/api/annotate/snapshots/{snap['id']}/train", json={"recipe": "builtin/recipes/yolox_s_coco.yaml"})
    assert r.status_code == 422 and "action" in r.text


def test_a_changed_pose_result_needs_a_look(client, tmp_path):
    jid, seqs = add_job(client, tmp_path, [300, 301])
    ds, ids = new_dataset(client)
    label_all(client, ds, ids, jid, seqs)
    poses = Path(client.app.state.scheduler.get(jid).work_dir) / "outputs" / "poses.jsonl"
    lines = [json.loads(x) for x in poses.read_text().splitlines()]
    poses.write_text("".join(json.dumps({**r, "note": 1}) + "\n" for r in lines))  # the job ran again
    over = client.get(f"/api/annotate/datasets/{ds}/actions").json()
    assert {s["state"] for s in over["sources"]} == {"changed"}
    r = client.post(f"/api/annotate/datasets/{ds}/snapshots", json={"val_fraction": 0.5})
    assert r.status_code == 422 and "has changed" in r.json()["detail"]
    for s in over["sources"]:
        assert client.patch(f"/api/annotate/actions/sources/{s['id']}", json={"accept": True}).json()["state"] == "ok"
    assert client.post(f"/api/annotate/datasets/{ds}/snapshots", json={"val_fraction": 0.5}).status_code == 201
    # now track 3 is not in the result any more
    poses.write_text("".join(json.dumps({**r, "keypoints": [o for o in r["keypoints"] if o["track_id"] != 3]}) + "\n"
                             for r in lines))
    r = client.patch(f"/api/annotate/actions/sources/{over['sources'][0]['id']}", json={"accept": True})
    assert r.status_code == 422 and "track 3" in r.json()["detail"]
    # one recording cannot be split; joining the two by hand makes them one
    client.patch(f"/api/annotate/actions/sources/{over['sources'][0]['id']}", json={"group": "same take"})
    client.patch(f"/api/annotate/actions/sources/{over['sources'][1]['id']}", json={"group": "same take"})
    assert client.get(f"/api/annotate/datasets/{ds}/actions").json()["recordings"] == 1


def test_recognised_actions_are_found_from_the_pose_job(client, tmp_path, action_trained):
    from cvlib.pipeline.runner import run_pipeline
    from cvlib.pipeline.spec import PipelineSpec

    work, _ = action_trained
    jid, seqs = add_job(client, tmp_path, [301, 302])
    r = client.post("/api/pipeline/templates/recognize-actions",
                    json={"pose_job": jid, "action_recipe": str(ACTION_SMOKE), "action_weights": str(work / "best.pt"),
                          "threshold": 0.5})
    assert r.status_code == 200, r.text
    q = client.post("/api/pipeline/run", json={"spec": r.json()["spec"], "job_name": "actions"})
    assert q.status_code == 201, q.text
    aid = q.json()["jobs"][0]["id"]
    assert [x["status"] for x in client.get(f"/api/jobs/{jid}/tracking/actions").json()] == ["queued"]
    sch = client.app.state.scheduler
    job = sch.get(aid)
    run_pipeline(PipelineSpec.load(job.recipe), job.work_dir, device="cpu", log=lambda *_: None)
    with sch.Session.begin() as s:
        s.get(Job, aid).status = "done"
    (row,) = client.get(f"/api/jobs/{jid}/tracking/actions").json()
    assert row["id"] == aid and row["stale"] is False and row["outputs"][0]["csv"] == "actions.csv"
    got = client.get(f"/api/jobs/{aid}/actions", params={"sequence": seqs[1].name}).json()
    assert [t["track_id"] for t in got["tracks"]] == [1, 2, 3] and got["meta"]["rules"]["threshold"] == 0.5
    assert got["meta"]["source"]["job"] == jid
    assert "windows" not in client.get(f"/api/jobs/{aid}/actions", params={"windows": False}).json()["tracks"][0]
    assert client.get(f"/api/jobs/{jid}/actions").status_code == 404
    poses = Path(sch.get(jid).work_dir) / "outputs" / "poses.jsonl"
    poses.write_text(poses.read_text() + "\n")
    assert client.get(f"/api/jobs/{jid}/tracking/actions").json()[0]["stale"] is True


def test_accepting_a_new_result_takes_over_the_new_video(client, tmp_path):
    jid, seqs = add_job(client, tmp_path, [300, 301])
    ds, ids = new_dataset(client)
    label_all(client, ds, ids, jid, seqs)
    # the second video became a copy of the first one and the job ran again
    names = [tmp_path / "videos" / f"{q.name}.mp4" for q in seqs]
    names[1].write_bytes(names[0].read_bytes())
    poses = Path(client.app.state.scheduler.get(jid).work_dir) / "outputs" / "poses.jsonl"
    poses.write_text(poses.read_text() + "\n")
    over = client.get(f"/api/annotate/datasets/{ds}/actions").json()
    assert over["recordings"] == 2
    for s in over["sources"]:
        assert client.patch(f"/api/annotate/actions/sources/{s['id']}", json={"accept": True}).status_code == 200
    assert client.get(f"/api/annotate/datasets/{ds}/actions").json()["recordings"] == 1


def test_recordings_have_the_same_name_in_every_snapshot(client, tmp_path):
    jid, seqs = add_job(client, tmp_path, [300, 301, 302])
    names = []
    for part in (seqs, seqs[1:]):
        ds, ids = new_dataset(client)
        label_all(client, ds, ids, jid, part)
        snap = client.post(f"/api/annotate/datasets/{ds}/snapshots", json={"val_fraction": 0.5}).json()
        names.append({s["video"]: s["group"] for f in ("train", "val")
                      for s in json.loads((Path(snap["path"]) / f"{f}.json").read_text())["sources"]})
    assert len(set(names[0].values())) == 3 and names[1].items() <= names[0].items()


def test_a_refused_first_segment_keeps_what_was_saved_meanwhile(client, tmp_path):
    jid, (q,) = add_job(client, tmp_path, [300])
    ds, ids = new_dataset(client)
    label_all(client, ds, ids, jid, [q])
    over = client.get(f"/api/annotate/datasets/{ds}/actions").json()
    client.app.state.annotations.drop_empty_source(over["sources"][0]["id"])
    assert client.get(f"/api/annotate/datasets/{ds}/actions").json()["segments"] == over["segments"] > 0


def test_one_snapshot_of_two_datasets(client, tmp_path):
    ds, ids = new_dataset(client)
    jid, seqs = add_job(client, tmp_path, [300, 301, 302])
    label_all(client, ds, ids, jid, seqs[:2])
    project = client.get(f"/api/annotate/datasets/{ds}").json()["project_id"]
    more = client.post(f"/api/annotate/projects/{project}/datasets", json={"name": "more"}).json()["id"]
    label_all(client, more, ids, jid, seqs[1:])
    snap = client.post(f"/api/annotate/datasets/{ds}/snapshots", json={"val_fraction": 0.3, "also": [more]}).json()
    c = snap["counts"]
    assert c["datasets"] == [ds, more]
    assert c["train"]["sources"] + c["val"]["sources"] == 3  # the video in both is taken once
    assert c["train"]["segments"] + c["val"]["segments"] == sum(len(q.segments()) for q in seqs)


def test_two_people_label_the_same_videos(client, tmp_path, capsys):
    from cvlib.cli.main import main

    ds, ids = new_dataset(client)
    jid, seqs = add_job(client, tmp_path, [300, 301, 302, 303])
    url = "/api/annotate"
    added = client.post(f"{url}/datasets/{ds}/actions/sources", json={"job_id": jid}).json()
    assert [x["sequence"] for x in added] == [q.name for q in seqs]
    assert client.post(f"{url}/datasets/{ds}/actions/sources", json={"job_id": jid, "sequences": ["?"]}
                       ).status_code == 422
    r = client.post(f"{url}/datasets/{ds}/assign", json={"names": ["Ann", "Bo"]}).json()
    assert r["assigned"] == {"Ann": 2, "Bo": 2}
    second = client.post(f"{url}/datasets/{ds}/second", json={"share": 0.5, "assignee": "Cy"}).json()["id"]
    theirs = client.get(f"{url}/datasets/{second}/actions").json()["sources"]
    assert len(theirs) == 2 and all(s["assignee"] == "Cy" and not s["segments"] for s in theirs)

    q = next(q for q in seqs if q.name == theirs[0]["sequence"])
    grow, other = ids["grow"], next(v for k, v in ids.items() if k != "grow")

    def add(d, a, b, label, who, track=1):
        r = client.post(f"{url}/datasets/{d}/actions/segments", headers={"X-Annotator": who}, json={
            "job_id": jid, "sequence": q.name, "track_id": track, "start_frame": a, "end_frame": b, "label_id": label})
        assert r.status_code == 201, r.text
        return r.json()

    add(ds, 5, 14, grow, "Ann")
    add(ds, 20, 29, grow, "Ann")
    seg = add(second, 6, 14, grow, "Cy")
    add(second, 18, 27, other, "Cy")
    mine = next(s for s in client.get(f"{url}/datasets/{ds}/actions").json()["sources"] if s["sequence"] == q.name)
    his = seg["source_id"]
    compare = {"other": second}
    assert client.get(f"{url}/datasets/{ds}/agreement", params=compare).json()["waiting"] == 2
    assert client.get(f"{url}/actions/sources/{mine['id']}/differences", params={"other": his}).status_code == 422
    for i, who in ((mine["id"], "Ann"), (his, "Cy")):
        assert client.patch(f"{url}/actions/sources/{i}", json={"finished": True}, headers={"X-Annotator": who}
                            ).json()["finished"]
    client.put(f"{url}/actions/segments/{seg['id']}", headers={"X-Annotator": "Di"}, json={
        "track_id": 1, "start_frame": 5, "end_frame": 14, "label_id": grow})  # a correction of finished work
    people = {p["name"]: p for p in client.get(f"{url}/datasets/{second}/people").json()}
    assert people["Cy"] == {"name": "Cy", "assigned": 2, "finished": 1, "labeled": 1, "reviewed": 0}
    assert "Di" not in people

    rep = client.get(f"{url}/datasets/{ds}/agreement", params=compare).json()
    assert rep["items"] == 1 and rep["shapes"]["f1"] == 0.5 and rep["files"][0]["job"] == jid
    assert rep["pairs"][0]["count"] == 1 and rep["pairs"][0]["first"] == "grow"
    got = client.get(f"{url}/actions/sources/{mine['id']}/differences", params={"other": his}).json()
    assert [r["differs"] for r in got["rows"]] == [False, True]
    a, b = ([x["id"] for x in got[k]["annotations"]] for k in ("first", "second"))
    settle = f"{url}/actions/sources/{mine['id']}/settle"
    r = client.post(settle, json={"other": his, "take": {"first": a, "second": b[1:]}})
    assert r.status_code == 422 and "overlap" in r.text  # 18-27 and 20-29 of one track
    r = client.post(settle, json={"other": his, "take": {"first": a[:1], "second": b[1:]}},
                    headers={"X-Annotator": "Di"})
    assert r.json()["item"]["reviewed_by"] == "Di"
    params = {"job_id": jid, "sequence": q.name}
    segs = client.get(f"{url}/datasets/{ds}/actions/segments", params=params).json()["segments"]
    assert [(s["start_frame"], s["label_id"]) for s in segs] == [(5, grow), (18, other)]
    after = client.get(f"{url}/datasets/{ds}/agreement", params=compare).json()
    assert after["shapes"] == rep["shapes"] and after["files"][0]["settled"]
    client.delete(settle)
    assert main(["annotate", "settle", str(ds), str(second), "--take", "second", "--by", "Di"]) == 0
    assert "1 files settled" in capsys.readouterr().out
    segs = client.get(f"{url}/datasets/{ds}/actions/segments", params=params).json()["segments"]
    assert [(s["start_frame"], s["label_id"]) for s in segs] == [(5, grow), (18, other)]

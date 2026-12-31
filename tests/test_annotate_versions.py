"""A save on top of somebody else's change is refused, and databases do not share the files of their items."""

import zlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cvlib.annotate import AnnotationStore
from cvlib.annotate.versions import Conflict, Watch
from cvlib.scheduler.scheduler import SchedulerConfig
from cvlib.server.app import ServerConfig, create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(ServerConfig(db=str(tmp_path / "db.sqlite"),
                                  scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path)))
    with TestClient(app) as c:
        yield c


def picture(tmp_path):
    import cv2

    p = tmp_path / "a.png"
    cv2.imwrite(str(p), np.zeros((20, 30, 3), np.uint8))
    return p


def item(c, tmp_path, task, path=None, **kw):
    store = c.app.state.annotations
    ds = store.create_dataset(store.create_project("p", task=task, **kw)["id"], "d")["id"]
    store.add_files(ds, [path or picture(tmp_path)])
    return store.list_items(ds)["items"][0]["id"]


def test_second_save_is_refused(client, tmp_path):
    i = item(client, tmp_path, "detect", labels=["cat"])
    url = f"/api/annotate/items/{i}"
    start = client.get(url).json()["version"]

    def save(x, who=None, base=None, **kw):
        head = {k: v for k, v in (("X-Annotator", who), ("X-Base", base)) if v}
        return client.put(url + "/annotations", headers=head, json={
            "annotations": [{"geometry": [x, 1, 5, 5], "label_id": 1}], **kw})

    first = save(1, "%E5%B0%8F%E6%98%8E", start)
    assert first.status_code == 200
    late = save(2, "Bo", start)
    assert late.status_code == 409 and late.headers["x-changed-by"] == "%E5%B0%8F%E6%98%8E"
    assert "小明" in late.json()["detail"]
    data = client.get(url).json()
    assert data["annotations"][0]["geometry"][0] == 1 and data["version"] == first.json()["version"]
    assert save(1, "Bo", start).status_code == 409  # even what is there now: Bo has not seen it
    assert save(3, "Bo", data["version"]).status_code == 200
    assert save(4).status_code == 200  # a script without a version
    # a job wrote: nobody is blamed; a new status or a new assignee is no other label
    now = client.get(url).json()["version"]
    client.app.state.annotations.assign(client.get(url).json()["item"]["dataset_id"], ["Bo"])
    client.post("/api/annotate/items/status", json={"ids": [i], "status": "done"})
    assert client.get(url).json()["version"] == now
    client.app.state.annotations.save_annotations(i, [])
    late = save(5, "Bo", now)
    assert late.status_code == 409 and late.headers["x-changed-by"] == ""
    assert client.get("/api/annotate/items/999").status_code == 404


def test_a_save_without_a_server(tmp_path):
    store = AnnotationStore(tmp_path / "db.sqlite")
    ds = store.create_dataset(store.create_project("p", ["cat"])["id"], "d")["id"]
    store.add_files(ds, [picture(tmp_path)])
    i = store.list_items(ds)["items"][0]["id"]
    watch, start = Watch(store), store.version(i)

    def save(x, name, base):
        return watch.save(i, None, name, base, lambda: store.save_annotations(
            i, [{"geometry": [x, 1, 5, 5], "label_id": 1}], "done"))

    out = save(1, " Ann ", start)
    assert out["version"] == store.version(i) != start and out["item"]["labeled_by"] == "Ann"
    with pytest.raises(Conflict) as e:
        save(2, "Bo", start)
    with pytest.raises(ValueError, match="at most"):
        save(3, "x" * 200, out["version"])
    assert e.value.by == "Ann" and store.get_annotations(i)[0]["geometry"][0] == 1  # neither wrote anything
    assert save(4, "Bo", out["version"])["item"]["labeled_by"] == "Ann"  # a correction does not take it over


def test_masks(client, tmp_path):
    def body(v):
        return zlib.compress(np.full((20, 30), v, np.uint8).tobytes())

    i = item(client, tmp_path, "semantic_seg", labels=["a", "b"])
    url = f"/api/annotate/items/{i}"
    v0 = client.get(url).json()["version"]
    r = client.put(url + "/mask?layer=pending", content=body(1), headers={"X-Base": v0})
    v1 = r.json()["version"]
    assert v1 != v0
    assert client.put(url + "/mask", content=body(1), headers={"X-Base": v0}).status_code == 409
    v2 = client.put(url + "/mask", content=body(1), headers={"X-Base": v1}).json()["version"]
    assert v2 == client.get(url).json()["version"]

    i = item(client, tmp_path, "panoptic", labels=["a", "b"])
    url = f"/api/annotate/items/{i}"
    both = zlib.compress(np.concatenate([np.ones((20, 30), np.uint8), np.zeros((20, 30), np.uint8)]).tobytes())
    v = [client.put(url + "/segments", params={"segments": f'{{"1": {k}}}'}, content=both).json()["version"]
         for k in (1, 2)]
    assert v[0] != v[1]  # the same pixels, another class


def test_frames_of_a_video_are_checked_one_by_one(client, tmp_path):
    import cv2

    p = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    for _ in range(4):
        w.write(np.zeros((24, 32, 3), np.uint8))
    w.release()
    i = item(client, tmp_path, "vos", p)
    url = f"/api/annotate/items/{i}/frame"
    body = zlib.compress(np.ones((24, 32), np.uint8).tobytes())
    base = [client.get(f"{url}/{f}/mask").headers["x-version"] for f in (0, 1)]
    assert client.put(f"{url}/0/mask", content=body, headers={"X-Base": base[0]}).status_code == 200
    assert client.put(f"{url}/1/mask", content=body, headers={"X-Base": base[1]}).status_code == 200
    assert client.put(f"{url}/0/mask", content=body, headers={"X-Base": base[0]}).status_code == 409
    assert client.request("DELETE", f"{url}/0/mask").json()["version"] == base[0]


def test_every_database_has_its_files(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("CVLIB_HOME", str(home))
    assert AnnotationStore().files_dir == home / "annotate"
    assert AnnotationStore(str(home / "cvlib.db")).files_dir == home / "annotate"
    a, b = (AnnotationStore(tmp_path / n) for n in ("a.db", "b.db"))
    assert a.files_dir == tmp_path / "a.db.files" and b.files_dir == tmp_path / "b.db.files"
    masks = []
    for k, s in enumerate((a, b)):
        ds = s.create_dataset(s.create_project("p", task="semantic_seg", labels=["x", "y"])["id"], "d")["id"]
        s.add_files(ds, [picture(tmp_path)])
        s.save_item_mask(1, np.full((20, 30), k + 1, np.uint8))
        masks.append(s)
    assert [int(s.read_item_mask(1).max()) for s in masks] == [1, 2]
    # a database from before keeps finding its files
    a.files_dir.rename(home / "annotate2")
    assert AnnotationStore(tmp_path / "a.db").files_dir == home / "annotate"


def test_exploring_reads_the_database_of_the_queue(tmp_path, monkeypatch):
    from cvlib.analysis import AnalysisError, jobs
    from cvlib.scheduler import Scheduler

    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    db = tmp_path / "other.db"
    s = AnnotationStore(db)
    ds = s.create_dataset(s.create_project("p", labels=["x"])["id"], "d")["id"]
    s.add_files(ds, [picture(tmp_path)])
    sch = Scheduler(str(db), SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"))
    spec = jobs.parse({"analysis": "explore", "dataset": ds})
    with pytest.raises(AnalysisError):
        jobs.check(spec)  # the default database has no such data set
    job = jobs.queue(sch, spec)
    assert jobs.load(job.recipe).db.endswith("other.db")

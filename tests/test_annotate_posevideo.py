"""Keypoints of tracked objects in videos: saving per frame, importing pose tracks again and again without losing a
person's work, Track IDs, and the ways out (COCO, snapshots, pose tracks)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from cvlib.annotate import AnnotationStore
from cvlib.annotate.formats import bundle_from_bytes, export, import_annotations
from cvlib.annotate.posevideo import _merge_frame, touched
from cvlib.data.keypoints import TEMPLATES
from cvlib.pipeline.pose import CONVENTIONS, POSE_FORMAT, open_poses, read_pose_series

K = 5
SK = {**TEMPLATES["kite5"], "name": "kite"}


def video(path: Path, frames: int = 8) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for f in range(frames):
        w.write(np.full((120, 160, 3), 20 * f, np.uint8))
    w.release()
    return path


def poses(folder: Path, clip: Path, tracks: dict[int, dict[int, tuple[float, float]]], score: float = 0.9,
          frames: int = 8, stride: int = 1) -> Path:
    """A pose file: ``tracks[id][frame] = (x, y)``, a 30 x 40 box whose points lie on its diagonal."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for f in range(0, frames, stride):
        obs = []
        for tid, at in tracks.items():
            if f in at:
                x, y = at[f]
                obs.append({"track_id": tid, "class": 0, "name": "kite", "state": "tracked", "score": 0.8,
                            "track_box": [x, y, x + 30, y + 40], "det_box": [x, y, x + 30, y + 40],
                            "box": [x, y, 30, 40], "keypoints": [
                                {"name": n, "x": x + 5 * i, "y": y + 6 * i, "score": 0.05 if i == 4 else score}
                                for i, n in enumerate(SK["keypoints"])]})
        lines.append(json.dumps({"sequence": clip.stem, "frame": f, "time": f / 10, "keypoints": obs}))
    (folder / "poses.jsonl").write_text("\n".join(lines) + "\n")
    (folder / "poses.meta.json").write_text(json.dumps({
        "format": POSE_FORMAT, "by_track": True, "skeleton": SK, "conventions": CONVENTIONS, "sequences": [
            {"name": clip.stem, "path": str(clip), "frames": len(lines), "fps": 10.0, "width": 160, "height": 120,
             "is_video": True, "start": 0, "stride": stride, "end": frames}]}))
    return folder / "poses.jsonl"


@pytest.fixture
def proj(tmp_path):
    store = AnnotationStore(tmp_path / "db.sqlite", tmp_path / "files")
    p = store.create_project("kites", [{"name": "kite", "skeleton": SK}], task="keypoint")
    return store, store.create_dataset(p["id"], "v")["id"], video(tmp_path / "clip.mp4")


LEFT = {f: (10.0 + f, 10.0) for f in range(8)}
RIGHT = {f: (100.0 - f, 60.0) for f in range(8)}


def at(store, item, frame):
    return {a["track_id"]: a for a in store.get_annotations(item, frame)}


def edit(a: dict, **points) -> dict:
    """The instance with point ``p<i>`` set to ``(x, y, v, state)``."""
    attrs = {k: list(v) for k, v in a["attributes"].items()}
    for key, (x, y, v, state) in points.items():
        i = int(key[1:])
        attrs["keypoints"][3 * i:3 * i + 3], attrs["kp_state"][i] = [x, y, v], state
    return {**a, "attributes": attrs}


def test_corrections_survive_saving_and_importing_again(proj, tmp_path):
    store, ds, clip = proj
    r = store.import_poses(ds, open_poses(poses(tmp_path / "a", clip, {1: LEFT, 2: RIGHT})))
    item = r["videos"][0]["item_id"]
    assert (r["new_instances"], r["predicted_points"], r["low_confidence_points"]) == (16, 64, 16)
    assert store.get_item(item)["n_pending"] == 16 and store.get_item(item)["status"] == "in_progress"
    idx = store.keypoint_frames(item)
    assert [f["frame"] for f in idx["frames"]] == list(range(8)) and idx["frames"][0]["pending"] == 8
    assert idx["tracks"] == [{"track_id": t, "first": 0, "last": 7, "instances": 8, "pending": 32} for t in (1, 2)]

    # frame 3: move a point of track 1, reject one, set one occluded, accept one; delete track 2 there
    one = edit(at(store, item, 3)[1], p0=(20, 21, 2, "manual"), p1=(0, 0, 0, "rejected"), p2=(24, 25, 1, "manual"),
               p3=(30, 31, 2, ""))
    gone = {**at(store, item, 3)[2], "attributes": {"_deleted": True}}
    res = store.save_annotations(item, [one, gone], frame=3)
    assert len(res["annotations"]) == 2 and len(store.get_annotations(item)) == 16  # other frames are untouched
    assert store.get_item(item)["n_ann"] == 15 and store.get_item(item)["n_pending"] == 14
    # frame 5: a person's own instance the model does not find
    own = {"shape_type": "keypoints", "geometry": [60, 5, 20, 20], "label_id": one["label_id"], "track_id": 9,
           "attributes": {"keypoints": [65, 9, 2] + [0] * 12}}
    store.save_annotations(item, [*store.get_annotations(item, 5), own], frame=5)

    # another model: moved by 2 px, other track numbers, nothing on frame 7, a new object
    a = {f: (x + 2, y) for f, (x, y) in LEFT.items() if f != 7}
    b = {f: (x - 2, y) for f, (x, y) in RIGHT.items() if f != 7}
    r = store.import_poses(ds, open_poses(poses(tmp_path / "b", clip, {7: a, 1: b, 4: {6: (60.0, 5.0)}}, 0.7)))
    assert r["videos"][0]["item_id"] == item and len(store.list_items(ds)["items"]) == 1
    kept = at(store, item, 3)
    assert kept[1]["attributes"]["keypoints"][:12] == [20, 21, 2, 0, 0, 0, 24, 25, 1, 30, 31, 2]
    assert kept[1]["attributes"]["kp_state"] == ["manual", "rejected", "manual", "", ""]
    assert kept[2]["attributes"].get("_deleted")  # a deleted prediction does not come back
    assert at(store, item, 5)[9]["attributes"]["keypoints"][:3] == [65, 9, 2]
    fresh = at(store, item, 0)
    assert sorted(fresh) == [1, 2]  # the IDs people see stay, whatever the new run calls the tracks
    assert fresh[1]["geometry"] == [12, 10, 30, 40] and fresh[1]["attributes"]["kp_conf"][0] == 0.7
    assert store.get_annotations(item, 7) == []  # untouched predictions follow the new run
    assert sorted(at(store, item, 6)) == [1, 2, 4]

    store.set_status([item], "done")
    with pytest.raises(ValueError, match="marked done"):
        store.import_poses(ds, open_poses(tmp_path / "a" / "poses.jsonl"))
    with pytest.raises(ValueError, match="annotations of frame 3"):
        store.save_annotations(item, [dict(own, frame=4)], frame=3)


def test_track_ids_are_swapped_and_joined(proj, tmp_path):
    store, ds, clip = proj
    late = {f: p for f, p in RIGHT.items() if f >= 5}
    early = {f: p for f, p in RIGHT.items() if f < 4}
    item = store.import_poses(ds, open_poses(poses(tmp_path / "a", clip, {1: LEFT, 2: early, 3: late}))
                              )["videos"][0]["item_id"]
    assert store.swap_track(item, 3, 2) == 7  # joins 3 to 2, and 2 (frames 0-3) becomes 3 ...
    assert store.swap_track(item, 3, 2, 0, 3) == 4  # ... so the range matters
    assert {t["track_id"]: (t["first"], t["last"], t["instances"]) for t in store.keypoint_frames(item)["tracks"]} == {
        1: (0, 7, 8), 2: (0, 7, 7)}
    store.swap_track(item, 1, 2, 6)  # an ID switch from frame 6 on
    assert at(store, item, 5)[1]["geometry"][0] == 15 and at(store, item, 6)[2]["geometry"][0] == 16
    with pytest.raises(ValueError, match="no instance"):
        store.swap_track(item, 8, 1)
    with pytest.raises(ValueError, match="another number"):
        store.swap_track(item, 1, 1)
    # the changed IDs survive a new import too
    store.import_poses(ds, open_poses(poses(tmp_path / "b", clip, {5: LEFT, 6: RIGHT})))
    assert at(store, item, 6)[2]["geometry"][0] == 16 and sorted(at(store, item, 4)) == [1, 2]


def test_a_frame_never_gets_the_same_track_twice():
    from cvlib.annotate.store import AnnotationStore as A

    rows = {0: [{"track_id": 4, "x": 0}, {"_track": 4}], 1: [{"_track": 4}, {"_track": 5}]}
    A._assign_tracks(rows, {}, {4})
    assert [[a["track_id"] for a in f] for f in rows.values()] == [[4, 5], [5, 6]]


def test_untouched_means_nobody_looked():
    blank = {"source": "model", "attributes": {"keypoints": [0] * 15, "kp_state": [""] * 5, "kp_conf": [None] * 5}}
    assert not touched(blank)
    assert not touched(edit(blank, p0=(1, 1, 2, "pending")))
    for change in ((1, 1, 2, ""), (1, 1, 1, "manual"), (0, 0, 0, "rejected")):
        assert touched(edit(blank, p0=change))
    assert touched({**blank, "source": "manual"}) and touched({**blank, "attributes": {"_deleted": True}})
    from collections import Counter

    n = Counter()
    assert _merge_frame([{**blank, "geometry": [0, 0, 5, 5]}], [], 0.2, n) == ([], []) and n["removed_instances"] == 1


def test_export_snapshot_and_reimport(proj, tmp_path, synthetic_kpt):
    store, ds, clip = proj
    item = store.import_poses(ds, open_poses(poses(tmp_path / "a", clip, {1: LEFT, 2: RIGHT})))["videos"][0]["item_id"]
    with pytest.raises(ValueError, match="need finished videos"):
        export(store, ds, "pose")
    for f in (2, 4):
        store.save_annotations(item, [edit(at(store, item, f)[1], p0=(20, 21, 2, "manual"), p1=(22, 23, 1, "")),
                                      at(store, item, f)[2]], frame=f)
    stats = store.stats(ds)["keypoints"]
    assert stats["items"]["videos"] == 1 and stats["instances"]["total"] == 0  # not marked done yet
    store.set_status([item], "done")
    stats = store.stats(ds)["keypoints"]
    assert (stats["instances"]["usable"], stats["instances"]["pending_only"], stats["items"]["frames"]) == (2, 14, 8)

    data, name = export(store, ds, "coco")
    assert name == "kite_keypoints.zip"
    z = zipfile.ZipFile(io.BytesIO(data))
    coco = json.loads(z.read("kite_keypoints.json"))
    assert {im["file_name"] for im in coco["images"]} >= {"clip.mp4/000002.jpg"} and "images/clip.mp4/000002.jpg" in \
        z.namelist()
    done = [a for a in coco["annotations"] if a["num_keypoints"]]
    assert [a["track_id"] for a in done] == [1, 1] and done[0]["keypoints"][:9] == [20, 21, 2, 22, 23, 1, 0, 0, 0]

    # a second store takes the export back onto the same video
    other = AnnotationStore(tmp_path / "o.sqlite", tmp_path / "ofiles")
    p = other.create_project("kites", [{"name": "kite", "skeleton": SK}], task="keypoint")
    ds2 = other.create_dataset(p["id"], "v")["id"]
    other.add_files(ds2, [clip])
    res = import_annotations(other, ds2, "coco", bundle_from_bytes(data, name))
    assert res["unmatched"] == [] and res["annotations"] == 16
    back = at(other, other.list_items(ds2)["items"][0]["id"], 2)
    assert back[1]["attributes"]["keypoints"][:3] == [20, 21, 2]

    # training: only frames with a confirmed point; a second video may be the validation part, never half of one
    clip2 = video(tmp_path / "two.mp4")
    item2 = store.import_poses(ds, open_poses(poses(tmp_path / "c", clip2, {1: LEFT})))["videos"][0]["item_id"]
    store.resolve_keypoint_pending(ds, True, 0.5, [item2])
    store.set_status([item2], "done")
    snap = store.snapshot(ds, val_fraction=0.3)
    parts = [json.loads((Path(snap["path"]) / f"{s}.json").read_text()) for s in ("train", "val")]
    assert sorted(len(p["images"]) for p in parts) == [2, 8]
    assert all(len({im["item_id"] for im in p["images"]}) == 1 for p in parts)
    assert all(Path(im["file_name"]).is_file() for p in parts for im in p["images"])


def test_pose_tracks_go_back_to_the_pipelines(proj, tmp_path):
    store, ds, clip = proj
    item = store.import_poses(ds, open_poses(poses(tmp_path / "a", clip, {1: LEFT}, stride=2)))["videos"][0]["item_id"]
    store.save_annotations(item, [edit(at(store, item, 4)[1], p0=(20, 21, 2, "manual"))], frame=4)
    data, _ = export(store, ds, "pose", None, True)
    (tmp_path / "out").mkdir()
    zipfile.ZipFile(io.BytesIO(data)).extractall(tmp_path / "out")
    run = open_poses(tmp_path / "out" / "poses.jsonl")
    assert (run.sequences[0]["stride"], run.sequences[0]["frames"], run.sequences[0]["fps"]) == (2, 4, 10.0)
    s = read_pose_series(run.path)["clip"][1]
    assert s["frames"] == [0, 2, 4, 6] and s["keypoints"][2][0] == [20, 21, 1.0]
    assert s["keypoints"][2][1][2] == 0.9 and s["keypoints"][2][4] == [0, 0, 0.0]  # pending: the model's score
    # only confirmed points without the option
    store.set_status([item], "done")
    data, _ = export(store, ds, "pose")
    lines = zipfile.ZipFile(io.BytesIO(data)).read("poses.jsonl").decode().splitlines()
    assert sum(len(json.loads(x)["keypoints"]) for x in lines) == 1
    # and what was exported can be imported again
    store.set_status([item], "in_progress")
    assert store.import_poses(ds, run)["updated_instances"] == 4


def test_prelabel_fills_video_frames(proj, tmp_path, kpt_trained):
    from cvlib.annotate.prelabel import prelabel_keypoints

    store, ds, clip = proj
    store.add_files(ds, [clip])
    item = store.list_items(ds)["items"][0]["id"]
    label = store.get_dataset(ds)["project"]["labels"][0]["id"]
    for f in (1, 6):
        store.save_annotations(item, [{"shape_type": "keypoints", "geometry": [10, 10, 40, 40], "label_id": label,
                                       "track_id": 1, "attributes": {"keypoints": [15, 15, 2] + [0] * 12}}], frame=f)
    work = kpt_trained[0] if isinstance(kpt_trained, tuple) else kpt_trained
    recipe = Path(__file__).resolve().parents[1] / "configs" / "recipes" / "resnet18_kpt_synthetic_smoke.yaml"
    r = prelabel_keypoints(store, ds, recipe, str(Path(work) / "best.pt"), conf=0.0, mode="all", device="cpu")
    assert (r["videos"], r["frames"], r["instances"], r["kept_points"]) == (1, 2, 2, 2)
    a = store.get_annotations(item, 6)[0]["attributes"]
    assert a["keypoints"][:3] == [15, 15, 2] and a["kp_state"][1:] == ["pending"] * 4


def test_api_and_cli(tmp_path, monkeypatch, capsys):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from cvlib.cli.main import main
    from cvlib.scheduler.scheduler import SchedulerConfig
    from cvlib.server import ServerConfig, create_app

    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    clip = video(tmp_path / "clip.mp4")
    file = poses(tmp_path / "a", clip, {1: LEFT, 2: RIGHT})
    db = str(tmp_path / "s.db")
    with TestClient(create_app(ServerConfig(db=db, scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"),
                                            run_scheduler=False, annotate_dir=tmp_path / "ann"))) as c:
        p = c.post("/api/annotate/projects", json={"name": "k", "task": "keypoint", "skeleton": SK,
                                                   "labels": ["kite"]}).json()
        ds = p["datasets"][0]["id"]
        assert main(["annotate", "--db", db, "import", str(ds), str(file), "--format", "pose"]) in (0, None)
        item = json.loads(capsys.readouterr().out)["videos"][0]["item_id"]
        url = f"/api/annotate/items/{item}"
        got = c.get(url, params={"frame": 3}).json()
        assert [a["frame"] for a in got["annotations"]] == [3, 3]
        assert c.put(f"{url}/annotations", params={"frame": 3}, json={"annotations": got["annotations"][:1]}
                     ).status_code == 200
        assert len(c.get(url).json()["annotations"]) == 15
        assert c.post(f"{url}/tracks", json={"track_id": 1, "to": 2, "start": 6}).json() == {"changed": 4}
        assert c.post(f"{url}/tracks", json={"track_id": 77, "to": 2}).status_code == 422
        assert len(c.get(f"{url}/keypoint-frames").json()["frames"]) == 8
        assert c.post(f"/api/annotate/datasets/{ds}/poses", json={"job_id": 99}).status_code == 404
        r = c.get(f"/api/annotate/datasets/{ds}/export", params={"format": "pose", "all": True, "pending": True})
        assert r.status_code == 200 and zipfile.ZipFile(io.BytesIO(r.content)).namelist() == [
            "poses.jsonl", "poses.meta.json"]

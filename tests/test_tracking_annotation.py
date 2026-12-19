"""Tracking results in the annotation tool: keyframe compression, merging, MOT import/export round trip."""

from __future__ import annotations

import json
import zipfile
from io import BytesIO

import numpy as np
import pytest

from cvlib.annotate import AnnotationStore
from cvlib.annotate.formats import export, import_annotations
from cvlib.annotate.video import is_outside, shapes_at, tracks
from cvlib.tracking.annotation import keyframe_tracks, merge_tracks, read_track_rows
from cvlib.tracking.mot import parse_mot
from cvlib.tracking.synthetic import SyntheticSequence


def _zip(files: dict[str, str]) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return buf.getvalue()


def test_keyframes_reproduce_tracker_output(tmp_path):
    # track 7: linear motion (2 keys), then a curve, a gap on frames 30-34 and a second run;
    # track 9: ends at frame 20 (an outside marker on 21)
    rows = []
    for f in range(0, 50):
        t = []
        if not 30 <= f < 35:
            x = 2.0 * f if f < 15 else 30 + (f - 15) ** 2 * 0.5
            t.append([7, x, 10, x + 20, 40, 0.9, 1, "t", 0])
        if f <= 20:
            t.append([9, 100, 100, 110, 120, 0.4, 0, "t", 1])
        if f == 3:
            t.append([11, 0, 0, 5, 5, 0.3, 0, "l", -1])  # lost: a prediction only, not kept by default
        rows.append({"f": f, "t": t})
    path = tmp_path / "tracks.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    frames, points = read_track_rows(path)
    assert frames == list(range(50)) and set(points) == {7, 9}
    anns = keyframe_tracks(frames, points, lambda c: 100 + c, first_id=5, tol=0.5)
    assert all(a["status"] == "pending" and a["source"] == "tracker" for a in anns)
    by = tracks(anns)
    assert set(by) == {5, 6}  # renumbered in id order
    assert {a["label_id"] for a in by[5]} == {101} and {a["label_id"] for a in by[6]} == {100}
    assert len(by[5]) < 50 / 2, "keyframes are a fraction of the frames"
    for f in range(50):
        shown = {a["track_id"]: a["geometry"] for a in shapes_at(anns, f)}
        want = {}
        for tid, x1, y1, x2, y2, *_rest in rows[f]["t"]:
            if tid != 11:
                want[{7: 5, 9: 6}[tid]] = [x1, y1, x2 - x1, y2 - y1]
        assert set(shown) == set(want), f
        for k in want:
            assert np.allclose(shown[k], want[k], atol=0.5 + 1e-6), (f, k)
    assert [a["frame"] for a in by[6] if is_outside(a)] == [21]
    assert [a["frame"] for a in by[5] if is_outside(a)] == [30]

    # with a stride the gaps between processed frames are not breaks
    stride = keyframe_tracks([0, 5, 10, 15], {1: [(0, [0, 0, 5, 5], 1, 0), (5, [5, 0, 5, 5], 1, 0),
                                                   (10, [10, 0, 5, 5], 1, 0)]}, lambda c: 1)
    assert [(a["frame"], is_outside(a)) for a in stride] == [(0, False), (10, False), (15, True)]
    assert shapes_at(stride, 7)[0]["geometry"] == pytest.approx([7, 0, 5, 5])


def test_merge_keeps_people_work():
    manual = [{"frame": 0, "geometry": [0, 0, 5, 5], "label_id": 1, "track_id": 3, "source": "manual",
               "status": "accepted"}]
    accepted = [{"frame": 0, "geometry": [9, 9, 5, 5], "label_id": 1, "track_id": 4, "source": "tracker",
                 "status": "accepted"}]
    old = [{"frame": 0, "geometry": [1, 1, 5, 5], "label_id": 1, "track_id": 5, "source": "tracker",
            "status": "pending"}]
    new = [{"frame": 1, "geometry": [2, 2, 5, 5], "label_id": 1, "track_id": 1, "source": "tracker",
            "status": "pending"}, {"frame": 1, "geometry": [7, 2, 5, 5], "label_id": 1, "track_id": 2,
                                   "source": "tracker", "status": "pending"}]
    out, offset = merge_tracks(manual + accepted + old, new)
    assert offset == 4
    assert out[:2] == manual + accepted  # untouched
    assert [a["track_id"] for a in out[2:]] == [5, 6]  # the old pending result is replaced


def test_mot_import_export_round_trip(tmp_path):
    seq = SyntheticSequence(seed=3, frames=60, width=160, height=120, name="clip")
    seq.write(tmp_path / "data")
    gt_text = (tmp_path / "data" / "clip" / "gt" / "gt.txt").read_text()
    store = AnnotationStore(tmp_path / "a.db", files_dir=tmp_path / "files")
    p = store.create_project("mot", [])
    ds = store.create_dataset(p["id"], "clips")["id"]
    store.add_files(ds, [tmp_path / "data" / "clip.mp4"])
    labels = (tmp_path / "data" / "labels.txt").read_text()
    res = import_annotations(store, ds, "mot", {"clip/gt/gt.txt": gt_text.encode(), "labels.txt": labels.encode(),
                                                "other/gt/gt.txt": b"1,1,0,0,5,5,1,1,1\n"})
    assert res["items"] == 1 and res["unmatched"] == ["other/gt/gt.txt"]
    assert [lb["name"] for lb in store.get_project(p["id"])["labels"]] == labels.split()
    data, _ = export(store, ds, "mot")
    z = zipfile.ZipFile(BytesIO(data))
    back = parse_mot(z.read("clip/gt/gt.txt").decode(), 60)
    orig = parse_mot(gt_text, 60)
    for f in range(60):
        o = orig.at(f)
        o = o.select(o.scores != 0)  # ignored ground truth is not imported
        b = back.at(f)
        assert sorted(o.ids.tolist()) == sorted(b.ids.tolist()), f
        oi, bi = np.argsort(o.ids), np.argsort(b.ids)
        assert np.allclose(o.boxes[oi], b.boxes[bi], atol=0.02)
        assert (o.classes[oi] == b.classes[bi]).all()
    assert z.read("labels.txt").decode().split() == labels.split()

    # appending keeps the item's tracks and moves the imported ids past them
    import_annotations(store, ds, "mot", {"clip.txt": b"1,1,0,0,5,5,1,1,1\n"}, mode="append")
    anns = store.get_annotations(store.list_items(ds)["items"][0]["id"])
    top = max(orig.ids())
    assert {a["track_id"] for a in anns} == set(orig.ids()) | {top + 1}

    with pytest.raises(ValueError, match="past the end"):
        import_annotations(store, ds, "mot", {"clip.txt": b"61,1,0,0,5,5,1,1,1\n"})
    with pytest.raises(ValueError, match="class 9"):
        import_annotations(store, ds, "mot", {"clip.txt": b"1,1,0,0,5,5,1,9,1\n"})


def test_an_id_repeated_on_a_frame_keeps_one_box():
    from cvlib.tracking.annotation import keyframe_tracks

    pts = {1: [(f, [f * 2.0, 0, 10, 10], 1.0, 0) for f in range(6)] + [(2, [50.0, 50, 10, 10], 0.5, 0)]}
    rows = keyframe_tracks(range(6), pts, lambda c: 1, first_id=None, tol=0.01)
    frames = [a["frame"] for a in rows]
    assert len(frames) == len(set(frames)), "one keyframe per frame and track"
    assert not any(a["attributes"] for a in rows) and [a["geometry"] for a in rows] == [[0, 0, 10, 10], [10, 0, 10, 10]]


@pytest.mark.parametrize("line", ["inf,1,0,0,5,5", "1,nan,0,0,5,5", "1,1,0,0,inf,5", "1,1,0,0,5,5,1,nan"])
def test_mot_lines_with_non_finite_numbers_are_refused(line):
    with pytest.raises(ValueError, match="finite"):
        parse_mot(line)

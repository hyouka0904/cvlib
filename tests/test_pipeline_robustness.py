"""Malformed pipeline files and overrides fail with a PipelineError (not a crash), the detection cache survives
damaged entries, and videos that share a name in one folder get separate sequences."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from cvlib.pipeline.cache import DetectionCache
from cvlib.pipeline.nodes import VideoInput, VideoInputParams
from cvlib.pipeline.spec import PipelineError, PipelineSpec
from cvlib.tracking.base import FrameDetections
from cvlib.tracking.mot import parse_mot, subsample
from cvlib.tracking.synthetic import SyntheticSequence

GOOD = {"version": 1, "name": "x", "nodes": {"tracker": {"type": "sort", "params": {}, "inputs": {},
                                                          "position": [1, 2]}}}


@pytest.mark.parametrize("version", ["two", 1.5, True, [1]])
def test_a_version_that_is_not_a_whole_number_is_an_error(version):
    with pytest.raises(PipelineError, match="version"):
        PipelineSpec.from_dict({**GOOD, "version": version})


@pytest.mark.parametrize("pos", ["here", [1], [1, "a"], [True, 2], {"x": 1}, None])
def test_a_malformed_position_is_dropped(pos):
    d = {**GOOD, "nodes": {"tracker": {**GOOD["nodes"]["tracker"], "position": pos}}}
    s = PipelineSpec.from_dict(d)
    assert "position" not in s.to_dict()["nodes"]["tracker"] or s.to_dict()["nodes"]["tracker"]["position"] is None


@pytest.mark.parametrize("override", ["nodes.tracker=3", "nodes.tracker.type.x=1", "nodes.tracker.params=1",
                                      "nodes=1"])
def test_malformed_overrides_are_errors(override):
    with pytest.raises(PipelineError):
        PipelineSpec.from_dict(GOOD).with_overrides([override])


def _entry(cache: DetectionCache, key: str = "k") -> None:
    w = cache.writer(key, {"masks": False})
    for f, n in ((0, 2), (3, 0), (6, 1)):
        w.add(f, FrameDetections(np.ones((n, 4), np.float32), np.ones(n, np.float32), np.zeros(n, np.int64)), None)
    w.commit()


def test_cache_round_trip_and_damaged_entries(tmp_path):
    cache = DetectionCache(tmp_path)
    _entry(cache)
    got = cache.load("k")
    assert got is not None and len(got.get(0)[0].boxes) == 2 and len(got.get(3)[0].boxes) == 0
    assert len(got.get(6)[0].boxes) == 1
    npz = tmp_path / "k" / "detections.npz"
    data = dict(np.load(npz))
    np.savez(npz, **{**data, "counts": np.array([2, 0, 5])})  # counts no longer add up to the boxes
    assert cache.load("k") is None
    npz.write_bytes(b"not a zip")
    assert cache.load("k") is None
    shutil.rmtree(tmp_path / "k")
    _entry(cache)
    np.savez(npz, **{k: v for k, v in data.items() if k != "labels"})  # an array missing
    assert cache.load("k") is None


def test_subsample_keeps_only_the_frames_read():
    seq = parse_mot("\n".join(f"{f + 1},1,0,0,5,5,1,1,1" for f in range(20)), 20)
    assert sorted(subsample(seq, 4, 15, 3).data) == [4, 7, 10, 13]
    assert sorted(subsample(seq).data) == list(range(20)) and subsample(seq, 2, 99, 5).frames == 20


def test_videos_with_the_same_name_get_separate_sequences(tmp_path):
    video = SyntheticSequence(1, frames=60).write(tmp_path / "src")
    d = tmp_path / "videos"
    d.mkdir()
    shutil.copy(video, d / "clip.mp4")
    shutil.copy(video, d / "clip.avi")
    shutil.copy(video, d / "other.mp4")
    node = VideoInput("video", VideoInputParams(path=str(d)), None)  # type: ignore[arg-type]
    names = [s.name for s in node.sequences()]
    assert sorted(names) == ["clip_avi", "clip_mp4", "other"]


def test_a_start_past_the_end_of_the_video_is_caught_before_running(tmp_path):
    from cvlib.pipeline.spec import CheckContext

    video = SyntheticSequence(1, frames=60).write(tmp_path)
    ctx = CheckContext(PipelineSpec.from_dict(GOOD), True, {})
    issues = VideoInput.check("video", VideoInputParams(path=str(video), start=100), ctx)
    assert [i.level for i in issues] == ["error"] and "past the end" in issues[0].message
    assert VideoInput.check("video", VideoInputParams(path=str(video), start=59), ctx) == []


@pytest.mark.parametrize("name", ["../x.jsonl", "/x.jsonl", "..\\x.jsonl", "C:x.jsonl", "\\x.jsonl", "a/../../x.jsonl"])
def test_output_names_cannot_leave_the_run_folder_on_any_platform(name):
    from cvlib.pipeline.nodes import _safe_name

    assert _safe_name(name, "out", "filename", (".jsonl",)), name
    assert not _safe_name("sub/results.jsonl", "out", "filename", (".jsonl",))

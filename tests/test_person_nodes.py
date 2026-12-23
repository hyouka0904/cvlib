"""Actions from the pixels of tracked people and interactions of two: the kits' data and their pipeline nodes."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import write_pose_run
from test_kit_tasks import RECIPES, ROOT, home  # noqa: F401  (a fixture)

from cvlib.cli.main import main
from cvlib.data.action import SequenceConfig
from cvlib.kits.interaction import InteractionDataset, find_pairs, pair_windows
from cvlib.kits.video import ClipConfig, ClipTransform, VideoDataset, person_crop
from cvlib.pipeline.action_nodes import read_actions
from cvlib.pipeline.runner import run_pipeline
from cvlib.pipeline.spec import validate
from cvlib.pipeline.templates import template
from cvlib.tracking.synthetic_action import SyntheticActionSequence, write_action_dataset

QUICK = ["schedule.epochs=1"]


def series(x: float, n: int = 20, first: int = 0, k: int = 3) -> dict:
    pts = [[x, 10.0, 0.9], [x + 10, 30.0, 0.9], [x + 20, 50.0, 0.9]][:k]
    return {"frames": list(range(first, first + n)), "state": ["tracked"] * n, "box": [[x, 10.0, 20.0, 40.0]] * n,
            "score": [0.9] * n, "keypoints": [pts] * n}


def test_clip_positions():
    c = ClipConfig({"frames": 4, "stride": 5, "test_clips": 3})
    assert c.span(30) == 16 and c.positions(10, 100, 30) == [10, 15, 20, 25] and c.positions(90, 100, 30)[-1] == 100
    assert c.test_starts(0, 35, 30) == [0, 10, 20] and c.test_starts(5, 10, 30) == [5]
    assert ClipConfig({"frames": 3, "fps": 5}).positions(0, 99, 25) == [0, 5, 10]
    with pytest.raises(ValueError, match="unknown setting size"):
        ClipConfig({"size": 3})


def test_crop_follows_the_person_and_stays_in_the_image():
    boxes = np.array([0, 10]), np.array([[10.0, 10, 30, 50], [50.0, 10, 70, 50]])
    assert person_crop(boxes, [0, 10], 1.0, (100, 100, 3)) == (10, 0, 70, 60)
    x0, y0, x1, y1 = person_crop(boxes, [9, 10], 2.0, (60, 60, 3))
    assert 0 <= x0 < x1 <= 60 and 0 <= y0 < y1 <= 60


def test_action_snapshot_gives_clips_of_the_person(tmp_path):
    write_action_dataset(tmp_path, {"train": [1, 2]})
    with pytest.raises(ValueError, match="is gone"):
        VideoDataset({"ann_file": str(tmp_path / "train.json")}, ClipConfig(None), ClipTransform((32, 32), {}, True),
                     None)
    for seed in (1, 2):
        SyntheticActionSequence(seed).write(tmp_path)
    clip = ClipConfig({"frames": 4, "fps": 5, "test_clips": 2})
    ds = VideoDataset({"ann_file": str(tmp_path / "train.json")}, clip, ClipTransform((32, 32), {}, True), None)
    assert len(ds) == 12 and len(ds.classes) == 4 and ds[0][0].shape == (3, 4, 32, 32)
    val = VideoDataset({"ann_file": str(tmp_path / "train.json")}, clip, ClipTransform((32, 32), {}, False), None)
    assert val[0][0].shape == (2, 3, 4, 32, 32)
    crop = val.load(val.rows[0])[0][0]
    assert max(crop.shape[:2]) < 320  # not the whole frame


def test_pairs_need_the_same_class_at_the_same_time():
    def seg(track, a, b, c=1, source=1):
        return {"source": source, "track_id": track, "start_frame": a, "end_frame": b, "category_id": c}

    pairs, alone = find_pairs([seg(1, 0, 20), seg(2, 5, 25), seg(3, 0, 20, c=2), seg(4, 0, 20, source=2),
                               seg(5, 18, 60)])
    assert [(p["tracks"], p["start_frame"], p["end_frame"]) for p in pairs] == [((1, 2), 5, 20)] and alone == 3


def test_a_pair_shares_centre_and_scale():
    cfg = SequenceConfig(fps=10, window=8, stride=4, min_valid=0.5)
    near = pair_windows(series(0), series(40), 3, 10.0, cfg)
    far = pair_windows(series(0), series(400), 3, 10.0, cfg)
    assert [w.start_frame for w in near] == [0, 4, 8, 12] and near[-1].end_frame == 19
    assert near[0].x.shape == (3, 8, 6) and near[0].valid_ratio == 1
    assert near[0].x[0, 0, 3] - near[0].x[0, 0, 0] == pytest.approx(1.0)  # 40 px apart, 40 px tall
    assert near[0].distance == pytest.approx(1) and far[0].distance == pytest.approx(10)
    assert pair_windows(series(0, 5), series(9, 5, 5), 3, 10.0, cfg) == []  # never seen together


def test_graph_partition():
    from cvlib.modules.stgcn import spatial_partition

    a = spatial_partition(4, [[0, 1], [1, 2], [2, 3]])  # the centre is point 1
    assert np.allclose(a.sum(0).sum(0), 1)
    assert a[1, 1, 2] > 0 and a[2, 2, 1] > 0 and a[0, 1, 2] == 0
    assert spatial_partition(3, []).sum() == 3  # no edges: every point by itself


def test_interactions_do_not_depend_on_the_order_of_the_people(home):  # noqa: F811
    from cvlib.graph.shapes import Shape
    from cvlib.modules.stgcn import STGCN, STGCNArgs

    data = InteractionDataset(home / "datasets/synthetic_interaction/train.json", SequenceConfig(window=16), None)
    assert data.pairs == data.alone  # the third kite of a video has another class
    net = STGCN([Shape(3)], STGCNArgs(keypoints=5, edges=data.skeleton.edges, width=8, layers=6)).eval()
    x = data[0][0][None]
    assert torch.allclose(net(x), net(torch.cat([x[..., 5:], x[..., :5]], 3)), atol=1e-5)


def test_clip_action_pipeline(home, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("CVLIB_HOME", str(home))
    data = tmp_path / "data"
    write_action_dataset(data, {"train": [1, 2], "val": [3]})
    for seed in (1, 2, 3):
        SyntheticActionSequence(seed).write(data)
    sets = [*QUICK, "pretrained=null", "train.batch=4", "data.img_size=32", "clip={frames: 4, fps: 4, test_clips: 1}",
            f"data.train={{ann_file: '{(data / 'train.json').as_posix()}'}}",
            f"data.val={{ann_file: '{(data / 'val.json').as_posix()}'}}"]
    recipe = RECIPES / "r2plus1d_r18_synthetic_smoke.yaml"
    assert main(["train", str(recipe), "--work-dir", str(tmp_path / "m"), "--device", "cpu", "--set", *sets]) == 0
    seq = SyntheticActionSequence(3)
    poses = write_pose_run(tmp_path / "poses", [seq], data)
    spec = template("recognize-actions", pose_path=str(poses), action_recipe=str(recipe), threshold=0.0,
                    action_weights=str(tmp_path / "m/best.pt"), action_device="cpu").to_dict()
    assert spec["nodes"]["action"]["type"] == "clip_action_model"
    spec["nodes"]["action"]["params"]["overrides"] = [s for s in sets if s.startswith(("data.img", "clip"))]
    from cvlib.pipeline.spec import PipelineSpec

    spec = PipelineSpec.from_dict(spec)
    assert not [i for i in validate(spec, deep=True) if i.level == "error"]
    run_pipeline(spec, tmp_path / "run", device="cpu", log=lambda *_: None)
    rows = read_actions(tmp_path / "run/outputs/actions.jsonl")
    assert len(rows) == 3 and all(any(w["probs"] for w in r["windows"]) for r in rows)
    for r in rows:
        covered = sum(s["end_frame"] - s["start_frame"] + 1 for s in r["segments"])
        assert covered == r["last_frame"] - r["first_frame"] + 1
    meta = json.loads((tmp_path / "run/outputs/actions.meta.json").read_text())
    assert len(meta["classes"]) == 4 and meta["sequence"]["fps"] == 4
    (data / "action-003.mp4").unlink()
    assert "is gone" in str(validate(spec, deep=True)[0])


def test_interaction_pipeline(home, tmp_path):  # noqa: F811
    recipe = RECIPES / "stgcn_interaction_synthetic_smoke.yaml"
    assert main(["train", str(recipe), "--work-dir", str(tmp_path / "m"), "--device", "cpu", "--set", *QUICK]) == 0
    src = home / "datasets/synthetic_interaction"
    tracks = json.loads((src / "poses/val-000.json").read_text())["tracks"]
    full = {int(t): {**s, "track_box": s["box"], "skip_reason": [None] * 30} for t, s in tracks.items()}
    seq = SimpleNamespace(name="val-000", n=30, fps=10.0, w=640, h=200, series=lambda: full)
    poses = write_pose_run(tmp_path / "poses", [seq], tmp_path)
    spec = template("recognize-actions", pose_path=str(poses), action_recipe=str(recipe), threshold=0.0,
                    action_weights=str(tmp_path / "m/best.pt"), action_device="cpu")
    assert spec.to_dict()["nodes"]["action"]["type"] == "interaction_model"
    assert not [i for i in validate(spec, deep=True) if i.level == "error"]
    run_pipeline(spec, tmp_path / "run", device="cpu", log=lambda *_: None)
    rows = {r["track_id"]: r for r in read_actions(tmp_path / "run/outputs/actions.jsonl")}
    assert {s["partner"] for s in rows[1]["segments"] if s["action"]} == {2}
    assert {s["partner"] for s in rows[2]["segments"] if s["action"]} == {1}
    assert [s["reason"] for s in rows[3]["segments"]] == ["alone"]  # far away from both


def test_ntu_files(tmp_path):
    def frame(bodies):
        out = [str(bodies)]
        for b in range(bodies):
            out += [f"7200000{b} 0 1 1 1 1 0 0.1 0.2 2", "25"]
            out += [f"0 0 3 100 100 {300 + 200 * b + j} {200 + 5 * j} 0 0 0 1 2" for j in range(25)]
        return out

    text = "\n".join(["3", *frame(2), *frame(2), *frame(1)]) + "\n"
    (tmp_path / "s").mkdir()
    for name in ("S001C001P001R001A050", "S001C001P003R001A058", "S001C001P001R001A001"):
        (tmp_path / "s" / f"{name}.skeleton").write_text(text)
    subprocess.run([sys.executable, str(Path(ROOT) / "scripts/convert_ntu_skeletons.py"), str(tmp_path / "s"),
                    str(tmp_path / "out")], check=True)
    cfg = SequenceConfig(fps=30, window=2, stride=2)
    train = InteractionDataset(tmp_path / "out/train.json", cfg, None)
    assert train.pairs == 1 and train.classes[0]["name"] == "punching" and train.skeleton.num_keypoints == 25
    assert InteractionDataset(tmp_path / "out/val.json", cfg, None).rows[0][1] == 8  # handshaking

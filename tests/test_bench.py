from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from cvlib.api import detector_from_recipe
from cvlib.cli.main import main
from cvlib.engine.bench import count_flops, count_params, measure_speed
from cvlib.engine.provenance import provenance, recipe_hash
from cvlib.engine.report import build_tables, load_records, save_record

ROOT = Path(__file__).resolve().parents[1]


def tiny_detector():
    return detector_from_recipe({"model": str(ROOT / "configs/models/yolox.yaml"), "scale": "nano",
                                 "num_classes": 3, "postprocess": {"type": "YOLOXPostprocess"}},
                                with_criterion=False)


def test_flops_and_params_do_not_change_state():
    det = tiny_detector()
    before = {k: v.clone() for k, v in det.state_dict().items()}
    flops = count_flops(det, 64)
    assert flops > 0 and count_params(det.model) > 0
    assert all(torch.equal(before[k], v) for k, v in det.state_dict().items())
    assert count_flops(det, 128) > 3.5 * flops  # convolutions scale with the input area


def test_flops_count_attention():
    rec = {"model": str(ROOT / "configs/models/rtdetr_r18vd.yaml"), "num_classes": 3,
           "graph_overrides": {"decoder": {"num_queries": 10}}, "postprocess": {"type": "RTDETRPostprocess"}}
    det = detector_from_recipe(rec, with_criterion=False)
    aifi = det.model.nodes["aifi"]
    with torch.utils.flop_counter.FlopCounterMode(display=False) as fc:
        for m in aifi.modules():
            if isinstance(m, torch.nn.MultiheadAttention):
                m.train()
        aifi(torch.zeros(1, 256, 4, 4))
    assert fc.get_total_flops() > 0
    assert count_flops(det, 64) > 0


def test_measure_speed():
    r = measure_speed(tiny_detector(), size=64, warmup=1, iters=3)
    assert r.latency_ms >= r.model_ms > 0 and r.iters == 3 and r.device == "cpu"


def test_provenance_and_recipe_hash():
    p = provenance({"a": 1, "b": [1, 2]}, seed=3)
    assert p["seed"] == 3 and p["env"]["torch"] == torch.__version__
    assert recipe_hash({"a": 1, "b": 2}) == recipe_hash({"b": 2, "a": 1})


def test_report_tables(tmp_path):
    env = {"env": {"git": {"commit": "0123456789abcdef"}}}
    size = {"params": 9e6, "gflops": 26.8, "input": 640}
    save_record(tmp_path / "a.json", {"kind": "eval", "name": "m1", "dataset": "val", "provenance": env,
                                      "metrics": {"AP": 0.405, "AP50": 0.6}, "size": size})
    speed = {"device": "cpu", "dtype": "float32", "size": 640, "latency_ms": 10.0, "latency_p50_ms": 9.9,
             "latency_p90_ms": 11.0, "model_ms": 9.0, "fps": 100.0}
    save_record(tmp_path / "b.json", {"kind": "bench", "name": "m1", "speed": speed})
    (tmp_path / "other.json").write_text("[1, 2]")
    text = build_tables(load_records([tmp_path]))
    assert "| m1 | val | 40.5 | 60.0 |" in text and "01234567" in text
    assert "## Speed: cpu / float32" in text and "| m1 | 640 | 10.00 |" in text


def test_cli_bench_and_report(tmp_path, capsys):
    out = tmp_path / "r.json"
    rc = main(["bench", str(ROOT / "configs/recipes/yolox_synthetic_smoke.yaml"), "--size", "64", "--warmup", "1",
               "--iters", "2", "--device", "cpu", "--save", str(out), "--name", "smoke"])
    assert rc == 0
    rec = json.loads(out.read_text())
    assert rec["kind"] == "bench" and rec["size"]["gflops"] > 0 and rec["speed"]["iters"] == 2
    assert main(["report", str(tmp_path), "--output", str(tmp_path / "t.md")]) == 0
    assert "smoke" in (tmp_path / "t.md").read_text()


def test_write_json_atomic_replaces_whole_files(tmp_path, monkeypatch):
    """Training reports are rewritten while the GUI reads them: the new content appears at once, no temporary file
    is left, and when the replace keeps failing (Windows, a reader holds the file) the file is still written."""
    import json
    import os

    from cvlib.engine.report import write_json_atomic

    f = tmp_path / "keypoints.json"
    write_json_atomic(f, {"a": 1})
    write_json_atomic(f, {"a": 2, "b": [1, 2]})
    assert json.loads(f.read_text()) == {"a": 2, "b": [1, 2]}
    assert [p.name for p in tmp_path.iterdir()] == ["keypoints.json"]

    def locked(*_a, **_k):
        raise PermissionError("in use")

    monkeypatch.setattr(os, "replace", locked)
    monkeypatch.setattr("time.sleep", lambda *_: None)
    write_json_atomic(f, {"a": 3})
    assert json.loads(f.read_text()) == {"a": 3} and [p.name for p in tmp_path.iterdir()] == ["keypoints.json"]


def test_p90_is_not_below_ninety_percent(monkeypatch):
    from cvlib.engine import bench

    clock = iter(range(10**6))
    monkeypatch.setattr(bench.time, "perf_counter", lambda: next(clock) ** 2 / 1000)  # every run slower than the last
    r = measure_speed(tiny_detector(), size=64, warmup=0, iters=2)
    assert r.latency_p90_ms > r.latency_ms  # of two runs the slower one, not the fastest


def test_drawing_skips_invalid_boxes_and_unknown_labels():
    import numpy as np

    from cvlib.detectors.base import Detections
    from cvlib.viz import draw_detections

    img = np.zeros((32, 32, 3), np.uint8)
    nan = Detections(torch.tensor([[float("nan"), 0, 5, 5]]), torch.ones(1), torch.zeros(1).long())
    assert np.array_equal(draw_detections(img, nan), img)
    far = Detections(torch.tensor([[4.0, 4.0, 1e12, 1e12]]), torch.ones(1), torch.tensor([7]))
    assert draw_detections(img, far, class_names=["a"]).any()


def test_cli_bench_uses_the_models_own_input(tmp_path, capsys):
    """A keypoint model takes 192x256 crops and an action model windows; both were measured at 640x640 (the action
    model failed)."""
    def bench(recipe):
        assert main(["bench", str(ROOT / "configs/recipes" / recipe), "--warmup", "0", "--iters", "1",
                     "--device", "cpu", "--save", str(tmp_path / f"{recipe}.json")]) == 0
        return json.loads(capsys.readouterr().out)

    kpt = bench("simplepose_r18_coco.yaml")
    assert kpt["size"]["input"] == [192, 256] == kpt["speed"]["size"]
    assert 5 < kpt["size"]["gflops"] < 7
    act = bench("pose_tcn_action.yaml")
    assert act["size"]["input"] == [17, 16] and 0 < act["size"]["gflops"] < 0.1
    text = build_tables(load_records([tmp_path]))
    assert "| 192x256 |" in text


def test_cli_export_of_a_keypoint_model_says_it_cannot(tmp_path):
    with pytest.raises(SystemExit, match="cannot be exported to ONNX"):
        main(["export", str(ROOT / "configs/recipes/simplepose_r18_coco.yaml"), "-o", str(tmp_path / "x.onnx")])


def test_a_trial_run_on_a_few_images_does_not_verify_a_paper_number(tmp_path):
    """A subset of COCO val2017 keeps the file name of the full set: the table says how many images it had, and the
    leaderboard compares only the full set with the paper."""
    from cvlib.server.catalog import leaderboard

    paper = tmp_path / "paper.yaml"
    paper.write_text("protocols:\n  detect: {metric: AP, dataset: instances_val2017, images: 5000}\n"
                     "models:\n  - {name: M, family: yolo, recipe: m_coco, weights: m, published: 40.5, input: 640}\n")
    rec = {"kind": "eval", "name": "m_coco", "recipe": "configs/recipes/m_coco.yaml", "dataset": "instances_val2017",
           "metrics": {"AP": 0.405}}
    results = tmp_path / "results"
    for images in ({"images": 24}, {}, {"images": 5000, "dataset": "instances_val"}):
        save_record(results / "m.json", {**rec, **images})
        row = leaderboard(results, paper)[0]
        assert row["measured"] is None and not row["verified"], images
    save_record(results / "m.json", {**rec, "images": 24})
    assert "instances_val2017 (24 images)" in build_tables(load_records([results]))
    save_record(results / "m.json", {**rec, "images": 5000})
    row = leaderboard(results, paper)[0]
    assert row["measured"] == 40.5 and row["verified"]

"""The code every task kit shares (cvlib.kits), tried with multi-label classification: training, resume, evaluation
record and report, prediction, the server's endpoints and the refusals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cvlib.cli.main import main
from cvlib.core.config import load_recipe
from cvlib.engine.predictor import weights_spec
from cvlib.imageio import imread
from cvlib.kits.multilabel import AsymmetricLoss, average_precision, multilabel_metrics
from cvlib.tasks import check_recipe

ROOT = Path(__file__).resolve().parents[1]
RECIPE = str(ROOT / "configs/recipes/resnet18_multilabel_synthetic_smoke.yaml")


def data_args(root: Path) -> list[str]:
    return [f"data.{s}.{k}={root / v}" for s in ("train", "val")
            for k, v in (("ann_file", f"{s}.json"), ("img_dir", s))]


@pytest.fixture(scope="module")
def trained(synthetic_dataset, tmp_path_factory):
    wd = tmp_path_factory.mktemp("multilabel")
    args = data_args(synthetic_dataset) + ["data.img_size=48", "train.batch=6"]
    assert main(["train", RECIPE, "--work-dir", str(wd), "--device", "cpu", "--set", *args, "schedule.epochs=2"]) == 0
    return wd, args


def test_training_writes_a_report_and_a_checkpoint_that_knows_its_task(trained):
    wd, _ = trained
    rep = json.loads((wd / "report.json").read_text(encoding="utf-8"))
    assert rep["task"] == "multilabel" and rep["best_metric"] == "mAP" and rep["epoch"] == 2
    assert rep["num_samples"] == 4 and len(rep["samples"]) == 4
    assert all(imread(str(wd / s["image"])) is not None for s in rep["samples"])
    ckpt = torch.load(wd / "best.pt", weights_only=True)
    assert ckpt["task"] == "multilabel" and [c["name"] for c in ckpt["classes"]] == ["square", "circle", "triangle"]
    assert ckpt["best_value"] == pytest.approx(max(
        v for line in (wd / "metrics.jsonl").read_text().splitlines()
        for k, v in json.loads(line).items() if k == "mAP" or k.endswith("/mAP")), abs=1e-6)


def test_resume_goes_on_and_refuses_another_class_map(trained, synthetic_dataset, tmp_path, capsys):
    wd, args = trained
    run = ["train", RECIPE, "--work-dir", str(tmp_path / "w"), "--device", "cpu", "--resume",
           str(wd / "last.pt"), "--set"]
    assert main([*run, *args, "schedule.epochs=3"]) == 0
    assert torch.load(tmp_path / "w/last.pt", weights_only=True)["epoch"] == 3
    other = json.loads((synthetic_dataset / "train.json").read_text())
    other["categories"][0]["name"] = "hexagon"
    (tmp_path / "t.json").write_text(json.dumps(other))
    capsys.readouterr()
    changed = [f"data.{s}.ann_file={tmp_path / 't.json'}" for s in ("train", "val")]
    assert main([*run, *args, *changed]) == 2
    assert "cannot resume" in capsys.readouterr().err


def test_eval_record_and_prediction(trained, synthetic_dataset, tmp_path, capsys):
    wd, args = trained
    save = tmp_path / "e" / "result.json"
    assert main(["eval", RECIPE, "--weights", str(wd / "best.pt"), "--save", str(save), "--device", "cpu",
                 "--workers", "0", "--set", *args]) == 0
    rec = json.loads(save.read_text())
    assert rec["kind"] == "eval" and rec["task"] == "multilabel" and rec["images"] == 4
    assert 0 <= rec["metrics"]["mAP"] <= 1
    assert json.loads((save.parent / "report.json").read_text())["metrics"] == rec["metrics"]
    img = synthetic_dataset / "val/00000.jpg"
    assert main(["predict", RECIPE, str(img), "--weights", str(wd / "best.pt"), "--output", str(tmp_path / "o.jpg"),
                 "--save", str(tmp_path / "o.json"), "--conf", "0", "--device", "cpu", "--set", *args]) == 0
    out = json.loads((tmp_path / "o.json").read_text())
    assert {x["name"] for x in out["results"][0]["labels"]} == {"square", "circle", "triangle"}
    assert imread(str(tmp_path / "o.jpg")).shape == imread(str(img)).shape
    capsys.readouterr()
    for bad in (["predict", RECIPE, str(tmp_path / "none.jpg"), "--weights", str(wd / "best.pt")],
                ["eval", RECIPE, "--weights", str(tmp_path / "none.pt"), "--set", *args]):
        assert main(bad) == 2
        assert capsys.readouterr().err.startswith("error: ")


def test_a_checkpoint_of_another_task_is_refused(trained, cls_trained, synthetic_dataset, capsys):
    other = next(p for p in ([cls_trained] if isinstance(cls_trained, Path) else cls_trained) if isinstance(p, Path))
    other = other if other.suffix == ".pt" else other / "best.pt"
    assert weights_spec(str(other)) == {"path": str(other)}
    assert main(["predict", RECIPE, str(synthetic_dataset / "val/00000.jpg"), "--weights", str(other)]) == 2
    assert "'classify' checkpoint" in capsys.readouterr().err


def test_checks_name_what_does_not_fit(synthetic_dataset):
    rec = load_recipe(RECIPE, data_args(synthetic_dataset))
    assert check_recipe(rec) == ([], [])
    assert "ONNX" in check_recipe(rec, "export")[0][0]
    assert "ClassificationCriterion" in check_recipe({**rec, "criterion": {"type": "ClassificationCriterion"}})[0][0]
    assert "augment pipeline is yolox" in check_recipe({**rec, "augment": {"pipeline": "yolox"}})[0][0]


def test_bench_measures_the_network(capsys):
    assert main(["bench", RECIPE, "--iters", "1", "--warmup", "0", "--device", "cpu", "--size", "32"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["size"]["input"] == [3, 32, 32] and out["speed"]["latency_ms"] > 0


def test_server_lists_tasks_serves_the_report_and_predicts(trained, synthetic_dataset, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from cvlib.server.app import ServerConfig, create_app

    monkeypatch.setenv("CVLIB_HOME", str(tmp_path))
    wd, args = trained
    recipe = "builtin/recipes/resnet18_multilabel_synthetic_smoke.yaml"
    with TestClient(create_app(ServerConfig(db=str(tmp_path / "db.sqlite"), run_scheduler=False))) as c:
        tasks = {t["name"]: t for t in c.get("/api/tasks").json()}
        assert tasks["multilabel"]["metric"] == "mAP" and tasks["multilabel"]["inputs"] == "image"
        assert tasks["action"]["inputs"] == "poses" and not tasks["detect"]["kit"]
        body = {"recipe": recipe, "kind": "train", "overrides": args}
        assert c.post("/api/jobs", json=body).status_code == 201
        assert c.post("/api/jobs", json={**body, "kind": "export"}).status_code == 422
        with (synthetic_dataset / "val/00001.jpg").open("rb") as f:
            r = c.post("/api/predict", files={"file": f}, data={"recipe": recipe, "weights": str(wd / "best.pt")})
        assert r.status_code == 200, r.text
        out = r.json()
        assert out["task"] == "multilabel" and out["output"]["image_jpg"]
        assert len(out["output"]["tables"][0]["rows"]) == 3


def test_asymmetric_loss_is_cross_entropy_without_focusing_and_ignores_easy_negatives():
    x = torch.randn(5, 4)
    y = [{"labels": torch.rand(4) > 0.5} for _ in range(5)]
    truth = torch.stack([t["labels"] for t in y]).float()
    want = torch.nn.functional.binary_cross_entropy_with_logits(x, truth, reduction="none").sum(1).mean()
    assert AsymmetricLoss(0, 0, 0)(x, y)["loss"] == pytest.approx(float(want), rel=1e-5)
    easy = AsymmetricLoss()(torch.full((1, 3), -4.0), [{"labels": torch.zeros(3, dtype=torch.bool)}])["loss"]
    assert float(easy) == 0.0  # probability 0.018 is below the margin


def test_average_precision_and_f1():
    assert average_precision(np.array([0.9, 0.8, 0.1]), np.array([True, False, True])) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision(np.array([0.9]), np.array([False])) is None
    truth = np.array([[True, False], [True, True]])
    m, ap = multilabel_metrics(np.array([[0.9, 0.6], [0.8, 0.7]]), truth)
    assert ap == [1.0, 1.0] and m["mAP"] == 1.0
    assert m["OF1"] == pytest.approx(2 * 0.75 / 1.75) and m["CF1"] == pytest.approx(2 * 0.75 / 1.75)


def test_pose3d_reports_a_damaged_file_and_missing_keypoints(tmp_path):
    from cvlib.kits.pose3d import PoseFile, coco_to_h36m

    whole = tmp_path / "a.npz"
    np.savez(whole, pose2d=np.zeros((50, 17, 2)))
    damaged = tmp_path / "b.npz"
    damaged.write_bytes(whole.read_bytes()[:300])
    with pytest.raises(ValueError, match="not a dataset file"):
        PoseFile(damaged)
    with pytest.raises(ValueError, match="no keypoint .*left_hip"):
        coco_to_h36m(np.zeros((1, 3)), ["nose"])

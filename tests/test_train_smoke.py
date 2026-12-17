"""End-to-end CPU smoke test: train, evaluate, checkpoint and resume."""

from __future__ import annotations

from pathlib import Path

import torch

from cvlib.engine.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]


def recipe(ds: Path) -> dict:
    return {
        "model": str(ROOT / "configs/models/yolox.yaml"),
        "scale": "tiny",
        "criterion": {"type": "YOLOXCriterion"},
        "postprocess": {"type": "YOLOXPostprocess", "score_thr": 0.001},
        "data": {
            "img_size": 96, "num_workers": 0,
            "train": {"ann_file": str(ds / "train.json"), "img_dir": str(ds / "train")},
            "val": {"ann_file": str(ds / "val.json"), "img_dir": str(ds / "val")},
        },
        "augment": {"mosaic_prob": 0.5, "mixup_prob": 0.5},
        "optim": {"type": "SGD", "lr": 0.01, "base_batch": 64},
        "schedule": {"epochs": 2, "warmup_epochs": 1, "no_aug_epochs": 1},
        "train": {"batch": 4, "device_batch": 2, "amp": "fp32", "eval_interval": 2, "save_interval": 0,
                  "log_interval": 1, "tensorboard": False},
    }


def test_train_eval_and_resume(synthetic_dataset, tmp_path):
    torch.set_num_threads(2)
    t = Trainer(recipe(synthetic_dataset), tmp_path / "run", device="cpu")
    assert (t.device_batch, t.accumulate, t.effective_batch) == (2, 2, 4)
    metrics = t.train()
    assert set(["AP", "AP50"]) <= set(metrics)
    assert (tmp_path / "run" / "last.pt").exists()
    assert (tmp_path / "run" / "metrics.jsonl").read_text().strip()
    steps = t.step
    assert steps == 2 * t.steps_per_epoch

    r = recipe(synthetic_dataset)
    r["schedule"]["epochs"] = 3
    t2 = Trainer(r, tmp_path / "run", device="cpu", resume=tmp_path / "run" / "last.pt")
    assert t2.epoch == 2 and t2.step == steps
    t2.train()
    assert t2.epoch == 3

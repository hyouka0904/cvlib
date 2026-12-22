"""End-to-end CPU smoke test: train, evaluate, checkpoint and resume."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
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
    info = json.loads((tmp_path / "run" / "run_info.json").read_text())
    assert {"env", "recipe_sha256", "seed", "effective_batch"} <= set(info)
    assert (tmp_path / "run" / "recipe.yaml").exists()
    errors = json.loads((tmp_path / "run" / "errors.json").read_text())
    assert set(errors["dap"]) == {"cls", "loc", "both", "dupe", "bkg", "miss"}
    assert errors["ap50"] == pytest.approx(metrics["AP50"], abs=0.02)
    steps = t.step
    assert steps == 2 * t.steps_per_epoch

    r = recipe(synthetic_dataset)
    r["schedule"]["epochs"] = 3
    t2 = Trainer(r, tmp_path / "run", device="cpu", resume=tmp_path / "run" / "last.pt")
    assert t2.epoch == 2 and t2.step == steps
    # last.pt is written before the epoch's evaluation; the resumed run must know that evaluation's best
    assert t2.best_ap == pytest.approx(metrics["AP"])
    t2.train()
    assert t2.epoch == 3


def test_rtdetr_train_eval(synthetic_dataset, tmp_path):
    torch.set_num_threads(2)
    r = {
        "model": str(ROOT / "configs/models/rtdetr_r18vd.yaml"),
        "input": {"color": "rgb", "scale": 1 / 255, "resize": "stretch"},
        "criterion": {"type": "RTDETRCriterion"},
        "postprocess": {"type": "RTDETRPostprocess", "num_top_queries": 30},
        "graph_overrides": {"decoder": {"num_queries": 30, "num_denoising": 10}},
        "data": {
            "img_size": 96, "num_workers": 0,
            "train": {"ann_file": str(synthetic_dataset / "train.json"), "img_dir": str(synthetic_dataset / "train")},
            "val": {"ann_file": str(synthetic_dataset / "val.json"), "img_dir": str(synthetic_dataset / "val")},
        },
        "augment": {"pipeline": "detr"},
        "optim": {"type": "AdamW", "lr": 1e-4, "base_batch": 4, "weight_decay": 1e-4,
                  "group_lr_mult": {"backbone": 0.1}},
        "schedule": {"type": "constant", "epochs": 1, "warmup_steps": 2, "no_aug_epochs": 0},
        "train": {"batch": 4, "amp": "fp32", "clip_grad": 0.1, "multi_scale": [64, 96, 128], "eval_interval": 1,
                  "save_interval": 0, "log_interval": 1, "tensorboard": False},
    }
    t = Trainer(r, tmp_path / "run", device="cpu")
    mults = {g["lr_mult"] for g in t.optimizer.param_groups}
    assert mults == {0.1, 1.0}
    metrics = t.train()
    assert "AP" in metrics and t.step == t.steps_per_epoch
    for g in t.optimizer.param_groups:
        assert abs(g["lr"] - 1e-4 * g["lr_mult"]) < 1e-12


def test_num_classes_mismatch_is_reported(synthetic_dataset, tmp_path):
    r = recipe(synthetic_dataset)
    r["num_classes"] = 99
    with pytest.raises(ValueError, match="num_classes"):
        Trainer(r, tmp_path / "run", device="cpu")


def test_dfine_train_with_no_aug_restart(synthetic_dataset, tmp_path):
    torch.set_num_threads(2)
    r = {
        "model": str(ROOT / "configs/models/dfine_n.yaml"),
        "input": {"color": "rgb", "scale": 1 / 255, "resize": "stretch"},
        "criterion": {"type": "DFINECriterion"},
        "postprocess": {"type": "RTDETRPostprocess", "num_top_queries": 30},
        "graph_overrides": {"decoder": {"num_queries": 30, "num_denoising": 10}},
        "data": {
            "img_size": 96, "num_workers": 0,
            "train": {"ann_file": str(synthetic_dataset / "train.json"), "img_dir": str(synthetic_dataset / "train")},
            "val": {"ann_file": str(synthetic_dataset / "val.json"), "img_dir": str(synthetic_dataset / "val")},
        },
        "augment": {"pipeline": "detr"},
        "optim": {"type": "AdamW", "lr": 4e-4, "base_batch": 4, "weight_decay": 1e-4,
                  "group_lr_mult": {"backbone": 0.5}},
        "schedule": {"type": "constant", "epochs": 2, "warmup_steps": 2, "no_aug_epochs": 1},
        "train": {"batch": 4, "amp": "fp32", "clip_grad": 0.1, "multi_scale": [64, 96, 128],
                  "multi_scale_in_no_aug": False, "ema_ramp": 10, "ema_restart_decay": 0.99,
                  "no_aug_reload_best": True, "eval_interval": 1, "save_interval": 0, "log_interval": 1,
                  "tensorboard": False},
    }
    t = Trainer(r, tmp_path / "run", device="cpu")
    assert t.ema.ramp == 10
    seen_sizes = []
    orig = t._rescale_batch

    def spy(images, targets):
        out = orig(images, targets)
        seen_sizes.append((t.epoch, out[0].shape[-1]))
        return out

    t._rescale_batch = spy
    metrics = t.train()
    assert "AP" in metrics
    assert (tmp_path / "run" / "best.pt").exists()
    assert t.ema.decay == 0.99
    assert t.train_data.post.strong is False
    assert seen_sizes and all(epoch == 0 for epoch, _ in seen_sizes)  # no multi-scale in the no-aug epoch


def test_fcos_train_eval_keep_ratio(synthetic_dataset, tmp_path):
    torch.set_num_threads(2)
    r = {
        "model": str(ROOT / "configs/models/fcos_r50_fpn.yaml"),
        "input": {"color": "rgb", "scale": 1 / 255, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
                  "resize": "keep_ratio"},
        "criterion": {"type": "FCOSCriterion"},
        "postprocess": {"type": "FCOSPostprocess", "score_thr": 0.05},
        "data": {
            "img_size": [96, 128], "num_workers": 0,
            "train": {"ann_file": str(synthetic_dataset / "train.json"), "img_dir": str(synthetic_dataset / "train")},
            "val": {"ann_file": str(synthetic_dataset / "val.json"), "img_dir": str(synthetic_dataset / "val")},
        },
        "augment": {"pipeline": "yolox", "mosaic_prob": 0.0, "mixup_prob": 0.0, "hsv_prob": 0.0},
        "optim": {"type": "SGD", "lr": 0.01, "base_batch": 4, "nesterov": False, "weight_decay": 1e-4},
        "schedule": {"type": "multistep", "epochs": 1, "milestones": [1], "warmup_steps": 2, "no_aug_epochs": 0},
        "train": {"batch": 4, "amp": "fp32", "ema": False, "freeze_nodes": ["stem", "res2"], "eval_interval": 1,
                  "save_interval": 0, "log_interval": 1, "tensorboard": False},
    }
    t = Trainer(r, tmp_path / "run", device="cpu")
    frozen = t.detector.model.nodes["res2"].blocks[0].branch2a.conv.weight.clone()
    metrics = t.train()
    assert "AP" in metrics and t.step == t.steps_per_epoch
    assert torch.equal(frozen, t.detector.model.nodes["res2"].blocks[0].branch2a.conv.weight)


def test_rtmdet_train_two_stages(synthetic_dataset, tmp_path):
    torch.set_num_threads(2)
    r = {
        "model": str(ROOT / "configs/models/rtmdet.yaml"),
        "scale": "tiny",
        "graph_overrides": {"head": {"exp_on_reg": False}},
        "input": {"color": "bgr", "scale": 1.0, "mean": [103.53, 116.28, 123.675], "std": [57.375, 57.12, 58.395]},
        "criterion": {"type": "RTMDetCriterion"},
        "postprocess": {"type": "RTMDetPostprocess", "score_thr": 0.001},
        "data": {
            "img_size": 96, "num_workers": 0,
            "train": {"ann_file": str(synthetic_dataset / "train.json"), "img_dir": str(synthetic_dataset / "train")},
            "val": {"ann_file": str(synthetic_dataset / "val.json"), "img_dir": str(synthetic_dataset / "val")},
        },
        "augment": {"pipeline": "rtmdet", "resize_ratio": [0.5, 2.0], "mixup_cache": 4},
        "optim": {"type": "AdamW", "lr": 0.004, "base_batch": 4, "weight_decay": 0.05},
        "schedule": {"type": "flat_cosine", "epochs": 2, "flat_epochs": 1, "warmup_steps": 2, "no_aug_epochs": 1},
        "train": {"batch": 4, "amp": "fp32", "ema": True, "ema_decay": 0.9998, "eval_interval": 2,
                  "save_interval": 0, "log_interval": 1, "tensorboard": False},
    }
    t = Trainer(r, tmp_path / "run", device="cpu")
    metrics = t.train()
    assert "AP" in metrics and t.step == 2 * t.steps_per_epoch
    assert not t.train_data.enable_mosaic  # second (large-scale jitter) stage reached


def test_steps_per_epoch_matches_the_loop():
    from cvlib.engine.base import steps_per_epoch

    assert steps_per_epoch(64, 16, 1, 1) == 4
    assert steps_per_epoch(70, 16, 1, 1) == 4  # the partial last batch is dropped
    assert steps_per_epoch(64, 16, 1, 3) == 2  # 3 + a leftover batch
    assert steps_per_epoch(40, 16, 1, 4) == 1  # fewer batches than accumulate: still one step
    assert steps_per_epoch(10, 16, 1, 1) == 1  # smaller than a batch: one partial batch
    assert steps_per_epoch(64, 8, 2, 2) == 2  # 32 per rank, 4 batches


def test_epoch_shorter_than_accumulation_still_trains(synthetic_dataset, tmp_path):
    """12 images, device batch 16 and accumulate 5: one batch per epoch, which used to never step."""
    torch.set_num_threads(2)
    r = recipe(synthetic_dataset)
    r["data"].pop("val")
    r["augment"] = {"mosaic_prob": 0.0, "mixup_prob": 0.0}
    r["schedule"] = {"epochs": 2, "warmup_epochs": 0, "no_aug_epochs": 0}
    r["train"].update(batch=80, device_batch=16)
    t = Trainer(r, tmp_path / "run", device="cpu")
    assert t.accumulate == 5 and t.steps_per_epoch == 1
    before = [p.detach().clone() for p in t.detector.parameters()]
    t.train()
    assert t.step == 2
    assert any(not torch.equal(a, b) for a, b in zip(before, t.detector.parameters(), strict=True))
    assert all(p.grad is None for p in t.detector.parameters())  # nothing left over for a next epoch


def test_cli_train_starts_from_given_weights(synthetic_dataset, tmp_path, monkeypatch, capsys):
    """``cvlib train --weights`` (the GUI's initial weights) replaces the recipe's pretrained weights."""
    import yaml

    from cvlib.cli.main import main

    r = recipe(synthetic_dataset)
    r["train"]["max_steps"] = 1
    r["pretrained"] = {"path": str(tmp_path / "missing.pt")}
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(r))
    r2 = {k: v for k, v in r.items() if k != "pretrained"}
    start = Trainer(r2, tmp_path / "a", device="cpu").save_checkpoint("start.pt")
    monkeypatch.setattr(Trainer, "train", lambda self: {"trained": True})
    assert main(["train", str(tmp_path / "r.yaml"), "--work-dir", str(tmp_path / "b"), "--device", "cpu",
                 "--weights", str(start)]) == 0
    out = capsys.readouterr().out
    assert "pretrained: " in out and "missing 0" in out
    saved = yaml.safe_load((tmp_path / "b" / "recipe.yaml").read_text())
    assert saved["pretrained"] == {"path": str(start)}


def test_best_checkpoint_of_an_earlier_run_is_not_reloaded(synthetic_dataset, tmp_path):
    r = recipe(synthetic_dataset)
    r["train"]["no_aug_reload_best"] = True
    t = Trainer(r, tmp_path, device="cpu")
    with torch.no_grad():
        next(t.detector.parameters()).fill_(7.0)
    t.save_checkpoint("best.pt")
    fresh = Trainer(r, tmp_path, device="cpu")  # the same folder again, from the start
    before = next(fresh.detector.parameters()).clone()
    fresh._enter_no_aug_phase()
    assert torch.equal(next(fresh.detector.parameters()), before)
    fresh.best_ap = 0.1  # this run has written a best.pt
    fresh._enter_no_aug_phase()
    assert float(next(fresh.detector.parameters()).flatten()[0].detach()) == 7.0


def test_resume_continues_the_numpy_random_stream(synthetic_dataset, tmp_path):
    import numpy as np

    t = Trainer(recipe(synthetic_dataset), tmp_path, device="cpu")
    np.random.rand(10)
    path = t.save_checkpoint("last.pt")
    expected = np.random.rand(5)
    Trainer(recipe(synthetic_dataset), tmp_path, device="cpu", resume=path)
    assert np.array_equal(np.random.rand(5), expected)

"""DDP helpers on CPU with the gloo backend (two processes)."""

from __future__ import annotations

import os
import socket
import sys

import pytest
import torch
import torch.distributed as torch_dist
import torch.multiprocessing as mp


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, world: int, port: int, out) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank),
                      WORLD_SIZE=str(world), LOCAL_RANK=str(rank))
    from cvlib.engine import dist

    dist.init_from_env()
    mean = dist.all_reduce_mean(torch.tensor([float(rank)]))
    gathered = dist.all_gather_objects({"rank": rank})
    out.put((rank, float(mean), [g["rank"] for g in gathered]))
    torch_dist.destroy_process_group()


@pytest.mark.skipif(sys.platform == "win32", reason="multi-process training is Linux-only")
def test_gloo_helpers():
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_worker, args=(r, 2, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    results = sorted(q.get(timeout=120) for _ in procs)
    for p in procs:
        p.join(timeout=60)
    assert results == [(0, 0.5, [0, 1]), (1, 0.5, [0, 1])]


def _train_worker(rank: int, world: int, port: int, data: str, work: str, out) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank),
                      WORLD_SIZE=str(world), LOCAL_RANK=str(rank))
    from pathlib import Path

    import numpy as np

    from cvlib.engine.trainer import Trainer

    torch.set_num_threads(1)
    root, ds, run = Path(__file__).resolve().parents[1], Path(data), Path(work)

    def trainer(epochs: int, resume: Path | None = None) -> Trainer:
        return Trainer({
            "model": str(root / "configs/models/yolox.yaml"), "scale": "nano",
            "criterion": {"type": "YOLOXCriterion"}, "postprocess": {"type": "YOLOXPostprocess", "score_thr": 0.001},
            "data": {"img_size": 64, "num_workers": 0,
                     "train": {"ann_file": str(ds / "train.json"), "img_dir": str(ds / "train")},
                     "val": {"ann_file": str(ds / "val.json"), "img_dir": str(ds / "val")}},
            "schedule": {"epochs": epochs, "warmup_epochs": 0, "no_aug_epochs": 1},
            "train": {"batch": 16, "amp": "fp32", "eval_interval": 10, "save_interval": 0, "tensorboard": False,
                      "no_aug_reload_best": True}}, run, device="cpu", resume=resume)

    def weights(t: Trainer) -> float:
        return float(sum(p.detach().double().abs().sum() for p in t.detector.parameters()))

    t = trainer(2)
    if rank == 0:  # left by an earlier run in this folder: must not be reloaded in the no-aug epoch
        kept = [p.detach().clone() for p in t.detector.parameters()]
        with torch.no_grad():
            for p in t.detector.parameters():
                p.fill_(7.0)
        t.save_checkpoint("best.pt")
        with torch.no_grad():
            for p, k in zip(t.detector.parameters(), kept):
                p.copy_(k)
    start = weights(t)
    t.train()
    result = {"plan": (t.device_batch, t.drop_last, t.steps_per_epoch), "step": t.step, "start": start,
              "end": weights(t)}
    torch_dist.barrier()
    resumed = trainer(3, run / "last.pt")
    result["resumed"] = (resumed.epoch, resumed.step, weights(resumed))
    result["random"] = float(np.random.rand())
    out.put((rank, result))
    torch_dist.destroy_process_group()


@pytest.mark.skipif(sys.platform == "win32", reason="multi-process training is Linux-only")
def test_two_processes_train_a_small_dataset_and_resume(synthetic_dataset, tmp_path):
    """12 images on two processes with a device batch of 8: each has only a partial batch."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_train_worker, args=(r, 2, port, str(synthetic_dataset), str(tmp_path), q))
             for r in range(2)]
    for p in procs:
        p.start()
    try:
        res = dict(q.get(timeout=120) for _ in procs)
    finally:
        for p in procs:
            p.join(timeout=30)
            p.kill()
    for r in res.values():
        assert r["plan"] == (8, False, 1) and r["step"] == 2  # one step per epoch, none lost
        assert r["resumed"][:2] == (2, 2)
        assert abs(r["end"] - r["start"]) < 0.5 * r["start"]  # not the earlier run's weights (all 7.0)
    assert res[0]["end"] == pytest.approx(res[1]["end"], rel=1e-9)  # the processes stay in step
    assert res[0]["resumed"][2] == pytest.approx(res[1]["resumed"][2], rel=1e-9)
    assert res[0]["random"] != res[1]["random"]  # and do not draw the same augmentations after a resume

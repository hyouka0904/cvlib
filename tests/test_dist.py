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

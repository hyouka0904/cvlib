"""Segment Anything as a labelling assistant: a tiny random model stands in for the official weights."""

from __future__ import annotations

import zlib

import numpy as np
import pytest
import torch

from cvlib.assist import SamAssistant
from cvlib.assist import sam as S

TINY = {"size": 128, "dim": 32, "depth": 2, "heads": 2, "global_blocks": (1,), "prompt_dim": 32, "hidden": 32}


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    torch.manual_seed(0)
    monkeypatch.setitem(S.VARIANTS, "sam_vit_b", TINY)
    path = tmp_path / "sam.pth"
    torch.save(S.Sam(**TINY).state_dict(), path)
    return path


def test_the_official_checkpoint_layout_is_kept():
    """Parameter names and sizes of ViT-B (compared with Meta's package when this was written)."""
    with torch.device("meta"):
        sd = S.Sam().state_dict()
    assert len(sd) == 314 and sum(v.numel() for v in sd.values()) == 93_735_728
    assert sd["image_encoder.blocks.2.attn.rel_pos_h"].shape == (127, 64)  # a global block
    assert sd["image_encoder.blocks.3.attn.rel_pos_h"].shape == (27, 64)
    assert sd["mask_decoder.transformer.layers.0.cross_attn_token_to_image.q_proj.weight"].shape == (128, 256)


def test_masks_have_the_image_size_and_an_image_is_encoded_once(tiny):
    a = SamAssistant(weights=tiny, device="cpu", keep=1)
    reads = []
    image = np.random.default_rng(0).integers(0, 255, (50, 90, 3), np.uint8)

    def read():
        reads.append(1)
        return image

    m, score = a.segment("a", read, [[10, 10, 1]])
    assert m.shape == (50, 90) and m.dtype == bool and np.isfinite(score)
    a.segment("a", read, [[10, 10, 1], [40, 20, 0]])
    a.segment("a", read, [], [5, 5, 60, 40])
    assert len(reads) == 1
    a.segment("b", read, [[1, 1, 1]])
    a.segment("a", read, [[1, 1, 1]])  # pushed out by "b"
    assert len(reads) == 3
    with pytest.raises(ValueError, match="click or a box"):
        a.model.segment(a.model.embed(image), np.zeros((0, 2)), np.zeros(0))
    with pytest.raises(RuntimeError, match="checkpoint file"):
        S.build_sam("sam_vit_h")


def test_assist_endpoint(tiny, tmp_path, monkeypatch, synthetic_seg):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from cvlib.scheduler.scheduler import SchedulerConfig
    from cvlib.server import ServerConfig, create_app

    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    cfg = {"scheduler": SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"), "run_scheduler": False,
           "static_dir": tmp_path / "x", "annotate_dir": tmp_path / "ann", "db": str(tmp_path / "s.db")}
    with TestClient(create_app(ServerConfig(**cfg, sam_weights=str(tiny)))) as c:
        p = c.post("/api/annotate/projects", json={"name": "p", "task": "semantic_seg", "dataset": "d",
                                                   "labels": [{"name": "a"}, {"name": "b"}]}).json()
        ds = p["datasets"][0]["id"]
        folder = next(synthetic_seg.rglob("*.jpg")).parent
        c.post(f"/api/annotate/datasets/{ds}/folder", json={"path": str(folder)})
        it = c.get(f"/api/annotate/datasets/{ds}/items").json()["items"][0]
        url = f"/api/annotate/items/{it['id']}/assist"
        r = c.post(url, json={"points": [[5, 5, 1]]})
        assert r.status_code == 200, r.text
        assert (int(r.headers["x-width"]), int(r.headers["x-height"])) == (it["width"], it["height"])
        assert set(zlib.decompress(r.content)) <= {0, 1}
        assert len(zlib.decompress(r.content)) == it["width"] * it["height"]
        assert c.get(f"/api/annotate/items/{it['id']}/mask").headers["x-exists"] == "0"  # nothing stored
        for bad in ({}, {"points": [[1, 1, 2]]}, {"box": [9, 9, 3, 20]}):
            assert c.post(url, json=bad).status_code == 422
        assert c.post("/api/annotate/items/999/assist", json={"points": [[1, 1, 1]]}).status_code == 404
    (tmp_path / "bad.pth").write_bytes(b"no")
    cfg["db"] = str(tmp_path / "s.db")
    with TestClient(create_app(ServerConfig(**cfg, sam_weights=str(tmp_path / "missing.pth")))) as c:
        r = c.post(url, json={"points": [[5, 5, 1]]})
        assert r.status_code == 503 and "--sam-weights" in r.json()["detail"]

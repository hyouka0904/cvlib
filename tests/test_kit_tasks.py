"""Every task kit from data to prediction with its shipped smoke recipe, and the maths of each task."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from cvlib.cli.main import main
from cvlib.core.config import load_recipe
from cvlib.imageio import imread
from cvlib.kits import kit_class
from cvlib.tasks import TASKS, check_recipe, recipe_task

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "configs/recipes"
# task -> (smoke recipe, overrides that make it quick, an input to predict on, extra predict arguments)
SMOKE: dict[str, tuple[str, list[str], str, list[str]]] = {
    "retrieval": ("resnet18_embed", ["train.batch=8"], "synthetic_cls/images/val_00000.jpg", []),
    "anomaly": ("patchcore_r18", ["pretrained=null"], "synthetic_anomaly/test/spot/000.png", []),
    "depth": ("midas_small", ["pretrained=null", "data.img_size=64", "train.batch=2"],
              "synthetic_depth/val/images/000.png", []),
    "flow": ("raft", [], "synthetic_flow/val/00000_img1.png",
             ["--second", "@/datasets/synthetic_flow/val/00000_img2.png"]),
    "video": ("r2plus1d_r18", ["pretrained=null", "data.img_size=32", "clip.frames=4", "clip.test_clips=1"],
              "synthetic_video/val/left/00.mp4", []),
    "interaction": ("stgcn_interaction", [], "", []),
}


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    """A cvlib home with the synthetic datasets in the places the recipes name."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import make_synthetic_cls
        import make_synthetic_kits as kits
    finally:
        sys.path.pop(0)
    home = tmp_path_factory.mktemp("kits_home")
    data = home / "datasets"
    make_synthetic_cls.make_cls_split(data / "synthetic_cls", "train", 12, 32, 0)
    make_synthetic_cls.make_cls_split(data / "synthetic_cls", "val", 9, 32, 1)
    for name, make in kits.MAKERS.items():
        make(data / f"synthetic_{name}", 0.34, 0)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("CVLIB_HOME", str(home))
        yield home


def test_every_kit_task_has_a_smoke_run():
    assert set(SMOKE) | {"multilabel"} == {t.name for t in TASKS.values() if t.kit}


@pytest.mark.parametrize("task", sorted(SMOKE))
def test_train_evaluate_predict(task, home, tmp_path, capsys):
    name, quick, source, extra = SMOKE[task]
    recipe = str(RECIPES / f"{name}_synthetic_smoke.yaml")
    rec = load_recipe(recipe, quick)
    assert recipe_task(rec).name == task and check_recipe(rec) == ([], [])
    wd = tmp_path / "run"
    kit = kit_class(TASKS[task].kit)
    sets = ["--set", *quick, *(["schedule.epochs=1"] if kit.trains else [])]
    assert main(["train", recipe, "--work-dir", str(wd), "--device", "cpu", *sets]) == 0, capsys.readouterr().err
    report = json.loads((wd / "report.json").read_text(encoding="utf-8"))
    assert report["task"] == task and kit.best in report["metrics"]
    assert set(report["metrics"]) <= set(kit.metric_info)
    assert all(np.isfinite(v) for v in report["metrics"].values())
    assert report["samples"] and all(imread(str(wd / s["image"])) is not None for s in report["samples"])
    weights = ["--weights", str(wd / "best.pt"), "--device", "cpu"]
    save = tmp_path / "eval" / "result.json"
    assert main(["eval", recipe, *weights, "--workers", "0", "--save", str(save), *sets]) == 0, capsys.readouterr().err
    again = json.loads(save.read_text())["metrics"]
    if report["best_epoch"] == report["epoch"]:
        assert again == pytest.approx(report["metrics"], abs=2e-3)  # the checkpoint holds the whole model
    if not source:  # runs in a pipeline: tests/test_person_nodes.py
        assert main(["predict", recipe, str(home / "x.jpg"), *weights]) == 2
        return
    src = home / "datasets" / source
    out = tmp_path / f"out{'.mp4' if src.suffix == '.mp4' else '.jpg'}"
    args = [str(home / a[2:]) if a.startswith("@/") else a for a in extra]
    assert main(["predict", recipe, str(src), *weights, "--output", str(out), "--save", str(tmp_path / "out.json"),
                 *args, *sets]) == 0, capsys.readouterr().err
    pred = json.loads((tmp_path / "out.json").read_text())
    assert pred["task"] == task and pred["results"] and out.stat().st_size > 0
    assert main(["bench", recipe, "--iters", "1", "--warmup", "0", "--device", "cpu", *sets]) == 0


# ---------------------------------------------------------------------------- retrieval


def test_ranking_metrics_and_proxy_anchor_loss():
    from cvlib.kits.retrieval import ProxyAnchorLoss, ranking_metrics

    hit, ap = ranking_metrics(np.array([0.9, 0.8, 0.7, 0.1]), np.array([False, True, False, True]))
    assert hit.tolist() == [False, True, True, True] and ap == pytest.approx((1 / 2 + 2 / 4) / 2)
    loss = ProxyAnchorLoss(3, 8, alpha=4, margin=0.1)
    x = torch.randn(5, 8)
    y = torch.tensor([0, 0, 1, 1, 1])
    got = loss(x, [{"labels": v[None]} for v in y])["loss"]
    cos = torch.nn.functional.cosine_similarity(x[:, None], loss.proxies[None], dim=2)
    want = 0.0
    for c in range(3):  # the paper's formula, written out
        pos, neg = cos[y == c, c], cos[y != c, c]
        want += (torch.log(1 + torch.exp(-4 * (pos - 0.1)).sum()) / 2 if len(pos) else 0)
        want += torch.log(1 + torch.exp(4 * (neg + 0.1)).sum()) / 3
    assert got.item() == pytest.approx(want.item(), rel=1e-5)


def test_the_proxies_learn_at_their_own_rate(home):
    from cvlib.api import detector_from_recipe
    from cvlib.engine.base import build_optimizer

    rec = load_recipe(RECIPES / "resnet18_embed_synthetic_smoke.yaml")
    rec["criterion"].update(num_classes=3, dim=128)
    det = detector_from_recipe(rec)
    groups = {g["lr_mult"]: sum(p.numel() for p in g["params"])
              for g in build_optimizer(det, rec["optim"], 32).param_groups}
    assert groups[100.0] == 3 * 128


# ---------------------------------------------------------------------------- anomaly


def test_auroc_threshold_and_coreset():
    from cvlib.kits.anomaly import auroc, best_threshold
    from cvlib.modules.patchcore import coreset

    y = np.array([False, False, True, True])
    assert auroc(np.array([1.0, 2, 3, 4]), y) == 1.0 and auroc(np.array([1.0, 3, 2, 4]), y) == 0.75
    assert auroc(np.ones(4), y) == 0.5 and auroc(np.ones(2), np.array([True, True])) is None
    assert best_threshold(np.array([1.0, 2, 3, 4]), y) == (2.5, 1.0)
    assert best_threshold(np.ones(4), y)[1] == pytest.approx(2 / 3)  # equal scores cannot be split
    x = torch.cat([torch.zeros(50, 4), torch.ones(1, 4) * 9, -torch.ones(1, 4) * 9]) + torch.arange(52)[:, None] * 1e-4
    chosen = coreset(x, 3)
    assert chosen.amax() > 8 and chosen.amin() < -8  # the rare patches are kept


def test_patchcore_scores_are_distances_to_the_nearest_normal_patch():
    from cvlib.graph.shapes import Shape
    from cvlib.modules.patchcore import PatchCoreHead, PatchCoreHeadArgs

    head = PatchCoreHead([Shape(8), Shape(16)], PatchCoreHeadArgs(dim=12))
    a, b = torch.randn(1, 8, 6, 6), torch.randn(1, 16, 3, 3)
    f = head(a, b)
    assert f.shape == (1, 12, 6, 6)
    flat = f.permute(0, 2, 3, 1).reshape(-1, 12)
    head.fit(flat[:20], 1.0)
    d = head(a, b)[0, 0].flatten()
    assert torch.allclose(d[:20], torch.zeros(20), atol=2e-2)
    want = torch.stack([(flat[:20] - v).norm(dim=1).min() for v in flat[20:]])
    assert torch.allclose(d[20:], want, atol=2e-2)


# ---------------------------------------------------------------------------- depth


def test_depth_alignment_and_loss_ignore_scale_and_shift():
    from cvlib.kits.depth import AffineInvariantDepthLoss, align, depth_metrics

    rng = np.random.default_rng(0)
    depth = rng.uniform(1, 8, (20, 30)).astype(np.float32)
    depth[:3] = 0
    inv = np.where(depth > 0, 1 / np.maximum(depth, 1e-3), 0)
    m = depth_metrics(align(inv * 37 + 5, depth, 10), depth)
    assert m["abs_rel"] < 1e-4 and m["delta1"] == 1
    loss = AffineInvariantDepthLoss()
    t = [{"depth": torch.from_numpy(depth)}]
    good = loss(torch.from_numpy(inv * 37 + 5).float()[None, None], t)["loss"]
    assert good.item() < 1e-4 < loss(torch.from_numpy(depth)[None, None], t)["loss"].item()
    none = loss(torch.rand(1, 1, 20, 30, requires_grad=True), [{"depth": torch.zeros(20, 30)}])["loss"]
    none.backward()  # an image without ground truth trains nothing
    assert none.item() == 0


def test_depth_files(tmp_path):
    import cv2

    from cvlib.kits.depth import depth_pairs, read_depth

    cv2.imwrite(str(tmp_path / "a.png"), np.full((4, 5), 2560, np.uint16))
    np.save(tmp_path / "b.npy", np.array([[1.5, np.nan]]))
    assert read_depth(tmp_path / "a.png", 256).max() == 10
    assert read_depth(tmp_path / "b.npy", 256).tolist() == [[1.5, 0]]
    (tmp_path / "list.txt").write_text("x.jpg a.png 518.8\ny.jpg None 1\n")
    assert depth_pairs({"ann_file": str(tmp_path / "list.txt")}) == [(tmp_path / "x.jpg", tmp_path / "a.png")]
    with pytest.raises(ValueError, match="img_dir and depth_dir"):
        depth_pairs({"img_dir": str(tmp_path)})


# ---------------------------------------------------------------------------- optical flow


def test_flow_files_and_layouts(tmp_path):
    import cv2

    from cvlib.kits.flow import find_pairs, read_flow, write_flo

    flow = np.random.default_rng(0).uniform(-9, 9, (6, 8, 2)).astype(np.float32)
    write_flo(tmp_path / "a.flo", flow)
    assert np.array_equal(read_flow(tmp_path / "a.flo")[0], flow)
    (tmp_path / "bad.flo").write_bytes((tmp_path / "a.flo").read_bytes()[:40])
    with pytest.raises(ValueError, match="cut off"):
        read_flow(tmp_path / "bad.flo")
    png = np.zeros((6, 8, 3), np.uint16)
    png[..., 2], png[..., 1], png[..., 0] = flow[..., 0] * 64 + 32768, flow[..., 1] * 64 + 32768, 1
    png[0, 0, 0] = 0
    cv2.imwrite(str(tmp_path / "k.png"), png)
    got, ok = read_flow(tmp_path / "k.png")
    assert np.abs(got - flow).max() < 1 / 32 and not ok[0, 0] and ok.sum() == 47
    pfm = np.dstack([flow, np.zeros((6, 8), np.float32)])[::-1].astype("<f4").tobytes()
    (tmp_path / "t.pfm").write_bytes(b"PF\n8 6\n-1.0\n" + pfm)
    assert np.array_equal(read_flow(tmp_path / "t.pfm")[0], flow)

    past = tmp_path / "optical_flow/TRAIN/A/0000/into_past/left"
    left = tmp_path / "frames_cleanpass/TRAIN/A/0000/left"
    for d in (past, left):
        d.mkdir(parents=True)
    for n in ("0006", "0007"):
        (left / f"{n}.png").touch()
        (past / f"OpticalFlowIntoPast_{n}_L.pfm").touch()
    assert [(a.name, b.name) for a, b, _ in find_pairs({"root": str(tmp_path), "format": "things"})] == \
        [("0007.png", "0006.png")]


def test_flow_augmentation_moves_the_vectors_with_the_images():
    from cvlib.kits.flow import FlowAugment

    rng = np.random.default_rng(0)
    big = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8).repeat(8, 0).repeat(8, 1)
    a, b = big[20:276, 20:340], big[14:270, 24:344]  # everything moves by (-4, +6)
    flow = np.broadcast_to(np.float32((-4, 6)), (256, 320, 2)).copy()
    aug = FlowAugment((128, 128), {"scale": [0.0, 0.0], "erase": 0, "hsv": False, "hflip": 0.5, "vflip": 0.5})
    for sparse in (False, True):
        for _ in range(6):
            x, y, f, ok = aug(a, b, flow, np.ones((256, 320), bool), sparse)
            u, v = np.round(f[ok].mean(0)).astype(int)
            h = slice(max(-v, 0) + 8, 120 - max(v, 0)), slice(max(-u, 0) + 8, 120 - max(u, 0))
            moved = y[h[0].start + v:h[0].stop + v, h[1].start + u:h[1].stop + u].astype(int)
            assert np.abs(moved - x[h].astype(int)).mean() < 12  # 85 for unrelated pixels


def test_flow_of_any_image_size(home):
    from cvlib.kits.run import KitModel

    m = KitModel(load_recipe(RECIPES / "raft_synthetic_smoke.yaml"), None, "cpu")
    a = np.random.default_rng(0).integers(0, 256, (50, 131, 3), dtype=np.uint8)
    assert m.predict([a, a]).arrays["flow"].shape == (50, 131, 2)
    with pytest.raises(ValueError, match="differ in size"):
        m.predict([a, a[:40]])

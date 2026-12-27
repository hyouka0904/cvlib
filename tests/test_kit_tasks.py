"""Every task kit from data to prediction with its shipped smoke recipe, and the maths of each task."""

from __future__ import annotations

import importlib.util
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
    "rotated": ("rotated_fcos", [], "synthetic_rotated/images/val_000.png", []),
    "panoptic": ("panoptic_deeplab", [], "synthetic_panoptic/images/val_000.jpg", []),
    "pose3d": ("lifting_mlp", [], "", []),
    "vos": ("stcn", [], "synthetic_vos/val00.mp4", ["--mask", "@/datasets/synthetic_vos/masks/val00/00000.png"]),
    "ocr": ("crnn", [], "synthetic_ocr/words/val_0000.png", []),
    "multitask": ("multitask", [], "synthetic_multitask/images/val_000.png", []),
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
    assert set(SMOKE) | {"multilabel", "own"} == {t.name for t in TASKS.values() if t.kit}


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
    resume = ["--resume", str(wd / "last.pt")]
    assert main(["train", recipe, "--work-dir", str(wd), "--device", "cpu", *resume, *sets]) == 0
    if kit.onnx_outputs:
        image = imread(str(home / "datasets" / source)) if source.endswith(("png", "jpg")) else None
        _exported(task, recipe, quick, str(wd / "best.pt"), image, home, tmp_path)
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


def test_a_multilabel_file_answers_as_the_model_does(tmp_path, home):
    image = np.random.default_rng(0).integers(0, 255, (90, 70, 3), np.uint8)
    _exported("multilabel", str(RECIPES / "resnet18_multilabel_synthetic_smoke.yaml"),
              ["pretrained=null", "data.img_size=64"], None, image, home, tmp_path)


def _exported(task, recipe, quick, weights, image, home, tmp_path):
    """The ONNX file, read with NumPy and OpenCV alone, against the model: with a fixed input and a free one."""
    if not all(importlib.util.find_spec(m) for m in ("onnxruntime", "onnxscript")):
        return
    from cvlib.export.runtime import OnnxModel
    from cvlib.kits.run import KitModel

    kind, given = kit_class(TASKS[task].kit), ["--weights", weights] if weights else []
    torch.manual_seed(0)
    m = KitModel(load_recipe(recipe, quick), weights, "cpu", 1e-3)
    for dynamic in ("none", "size"):
        out = tmp_path / f"{dynamic}.onnx"
        args = ["export", recipe, *given, "-o", str(out), "--dynamic", dynamic, "--check", "--set", *quick]
        if dynamic == "size" and not kind.free_size:
            with pytest.raises(SystemExit, match="input size belongs to a model"):
                main(args)
            return
        torch.manual_seed(0)  # the same model without weights
        assert main(args) == 0
        rt = OnnxModel(out)
        assert rt.task == task and rt.input["name"] == kind.onnx_input
        if m.kit.names():
            assert list(rt.names) == m.kit.names()
        with torch.no_grad():
            _compare(task, dynamic, m, rt, image, home)


def _compare(task, dynamic, m, rt, image, home):
    from cvlib.data.classification import ClsValTransform

    kit, det, dev = m.kit, m.det, torch.device("cpu")
    if task in ("multilabel", "retrieval"):
        from cvlib.data.classification import cls_crop, cls_resize

        how = (kit._resize(),) if task == "multilabel" else (cls_resize(kit.recipe), cls_crop(kit.recipe))
        x = torch.from_numpy(ClsValTransform(kit.size, *how)(image, 0, {})[0])[None]
        want = det(x)[0]
        np.testing.assert_allclose(rt.predict(image), want.sigmoid() if task == "multilabel" else want, atol=1e-4)
    elif task == "interaction":
        x = kit.example()
        np.testing.assert_allclose(rt.run(x.numpy())[0], det(x).softmax(1), atol=1e-4)
    elif task == "pose3d":
        points = np.random.default_rng(0).uniform(50, 400, (3, kit.skeleton.num_keypoints, 2)).astype(np.float32)
        np.testing.assert_allclose(rt.lift(points, (640, 480)), kit.lift(det, points, (640, 480), dev), atol=0.05)
        with pytest.raises(ValueError, match=r"lift\(\)"):
            rt.predict(np.zeros((8, 8, 3), np.uint8))
    elif task == "video":
        rng = np.random.default_rng(0)
        frames = [rng.integers(0, 255, (50, 70, 3), np.uint8) for _ in range(7)]
        np.testing.assert_allclose(rt.predict(frames), kit.predict_clip(det, frames, dev), atol=1e-4)
    elif task == "flow":
        other = imread(str(home / "datasets/synthetic_flow/val/00000_img2.png"))
        got, want = rt.predict([image, other]), m.predict([image, other]).arrays["flow"]
        assert got.shape == want.shape
        if dynamic == "size":
            np.testing.assert_allclose(got, want, atol=0.02)
    elif task == "ocr":
        text, score = rt.predict(image)
        want = kit.read(det, image, dev)
        if dynamic == "size" or not kit.keep_ratio:
            assert text == want[0] and score == pytest.approx(want[1], abs=1e-3)
    elif task == "depth":
        got, want = rt.predict(image), m.predict(image).arrays["inverse_depth"]
        assert got.shape == want.shape and np.abs(got - want).max() < 1e-2 * max(1, want.max())
    elif task == "multitask":
        got, want = rt.predict(image), m.predict(image).arrays
        assert (got["classes"] == want["class_index"]).mean() > 0.999
        np.testing.assert_allclose(got["depth"], want["depth"], rtol=1e-2)
    elif task == "anomaly":
        got, want = rt.predict(image), m.predict(image)
        assert got["score"] == pytest.approx(want.data["score"], abs=1e-3)
        assert got["threshold"] == pytest.approx(want.data["threshold"])
        np.testing.assert_allclose(got["map"], want.arrays["map"], atol=1e-3)
    elif task == "panoptic":
        got, want = rt.predict(image), m.predict(image)
        assert [(s["thing"], rt.names[s["class"]]) for s in got["segments"]] == \
            [(s["thing"], s["name"]) for s in want.data["segments"]]
        assert (got["ids"] == want.arrays["segment_ids"]).mean() > 0.999
    else:
        got, want = rt.predict(image, 1e-3), m.predict(image).data["detections"]
        assert len(got["scores"]) == len(want) > 0
        np.testing.assert_allclose(got["scores"], [d["score"] for d in want], atol=1e-3)
        np.testing.assert_allclose(got["boxes"][:, :4], [d["obb"][:4] for d in want], atol=0.05)


def test_a_task_that_no_file_can_hold_says_why(tmp_path, capsys):
    pytest.importorskip("onnxscript")
    assert main(["export", str(RECIPES / "stcn_synthetic_smoke.yaml"), "-o", str(tmp_path / "x.onnx")]) == 2
    assert "cannot be exported to ONNX: it compares every frame" in capsys.readouterr().err
    assert "growing memory" in check_recipe(load_recipe(RECIPES / "stcn_synthetic_smoke.yaml"), "export")[0][0]
    for name in ("crnn", "patchcore_r18", "mask_rcnn"):  # a job in the queue is not refused beforehand
        assert check_recipe(load_recipe(RECIPES / f"{name}_synthetic_smoke.yaml"), "export") == ([], [])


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
    rec["num_classes"] = 3  # as a snapshot sets it: an embedding has no classes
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


# ---------------------------------------------------------------------------- rotated boxes


def test_rotated_boxes_and_iou():
    from cvlib.ops.rotated import corners, from_polygon, normalize, rotated_iou, rotated_nms

    b = np.array([[50, 40, 30, 10, np.deg2rad(30)]])
    assert np.allclose(from_polygon(corners(b)[0]), b[0], atol=1e-3)
    assert np.allclose(normalize(np.array([[0, 0, 10, 30, 0.0]])), [[0, 0, 30, 10, -np.pi / 2]])
    square = np.array([[0, 0, 2, 2, 0.0]])
    octagon = 8 * (np.sqrt(2) - 1)  # a square and the same one turned by 45 degrees share an octagon
    turned = rotated_iou(square, square + [0, 0, 0, 0, np.pi / 4])[0, 0]
    assert turned == pytest.approx(octagon / (8 - octagon), abs=1e-4)
    assert rotated_iou(square, square + [1, 0, 0, 0, 0])[0, 0] == pytest.approx(1 / 3)
    keep = rotated_nms(np.concatenate([square] * 3), np.array([0.5, 0.9, 0.8]), np.array([0, 0, 1]), 0.1)
    assert keep.tolist() == [1, 2]


def test_rotated_targets_and_loss():
    from cvlib.kits.rotated import assign, kld_loss, side_distances

    box = torch.tensor([[100.0, 100, 60, 20, np.pi / 2]])  # upright on the picture: 20 wide, 60 high
    dist, _ = side_distances(torch.tensor([[95.0, 120]]), box)
    assert torch.allclose(dist[0, 0], torch.tensor([50.0, 15, 10, 5]), atol=1e-4)
    points = torch.tensor([[100.0, 100], [100, 100], [100, 111], [115, 100]])
    strides = torch.tensor([8.0, 16, 8, 8])
    assert assign(points, strides, [1, 3], box, 1.5).tolist() == [0, -1, 0, -1]  # 30 pixels fit stride 8, not 16
    same = kld_loss(box, box + torch.tensor([[0, 0, 0, 0, np.pi]]))
    assert same.abs().max() < 1e-4
    near, far = kld_loss(box + 2, box), kld_loss(box + 20, box)
    assert 0 < near < far < 1


def test_rotated_average_precision():
    from cvlib.kits.rotated import average_precision, rotated_ap

    assert average_precision(np.array([1, 0, 1]), 2, False) == pytest.approx(0.5 + 0.5 * 2 / 3)
    assert average_precision(np.array([1, 0, 1]), 2, True) == pytest.approx((6 + 5 * 2 / 3) / 11)
    box = np.float32([[10, 10, 8, 4, 0], [40, 10, 8, 4, 0]])
    im = {"boxes": box, "labels": np.array([0, 0]), "hard": np.array([False, True])}
    det = {"boxes": np.concatenate([box, box[:1]]), "scores": np.array([0.8, 0.9, 0.7]), "labels": np.zeros(3, int)}
    # the difficult box is not counted; the second box on the same object is wrong
    assert rotated_ap([det], [im], 2, 0.5, False) == [1.0, None]


def test_tiled_dota_files(tmp_path):
    import cv2

    from cvlib.kits.rotated import RotatedDataset, tiles

    assert tiles(100, 250, 100, 20) == [(0, 0, 100, 100), (80, 0, 180, 100), (150, 0, 250, 100)]
    assert tiles(50, 60, 100, 20) == [(0, 0, 60, 50)]
    (tmp_path / "images").mkdir()
    (tmp_path / "labelTxt").mkdir()
    cv2.imwrite(str(tmp_path / "images/a.png"), np.zeros((100, 250, 3), np.uint8))
    (tmp_path / "labelTxt/a.txt").write_text("imagesource:x\ngsd:0.1\n200 10 220 10 220 20 200 20 ship 0\n"
                                             "10 10 30 10 30 40 10 40 plane 1\n")
    cfg = {"img_dir": str(tmp_path / "images"), "ann_dir": str(tmp_path / "labelTxt")}
    ds = RotatedDataset(cfg, (64, 64), {"size": 100, "overlap": 20}, None)
    assert [c["name"] for c in ds.classes] == ["plane", "ship"] and len(ds) == 3
    x, target, meta = ds[2]
    assert x.shape == (3, 64, 64) and meta["offset"] == (150, 0) and target["labels"].tolist() == [1]
    assert np.allclose(target["boxes"][0, :4], np.array([60, 15, 20, 10]) * 0.64)
    with pytest.raises(ValueError, match="not in the recipe's list: ship"):
        RotatedDataset({**cfg, "classes": ["plane"]}, (64, 64), None, None)


def test_rotated_augmentation_keeps_boxes_on_the_object(home):
    import cv2

    from cvlib.kits.rotated import RotatedDataset
    from cvlib.ops.rotated import corners

    root = home / "datasets/synthetic_rotated"
    ds = RotatedDataset({"ann_file": str(root / "train.json"), "img_dir": str(root / "images")}, (128, 160), None,
                        {"rotate": 1.0, "degrees": 40})
    inside = []
    for i in range(len(ds)):
        x, t, _ = ds[i]
        img = x.numpy().transpose(1, 2, 0)
        for p, c in zip(corners(t["boxes"].numpy()), t["labels"]):
            mask = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(mask, [np.round(p).astype(np.int32)], 1)
            color = np.array(((60, 200, 250), (240, 140, 60))[int(c)])
            inside.append((np.abs(img[mask > 0] - color).max(1) < 60).mean())
    assert np.median(inside) > 0.85


# ---------------------------------------------------------------------------- panoptic


def test_panoptic_targets_lead_back_to_the_segments():
    from cvlib.kits.panoptic import make_targets, match_segments, panoptic_map, quality

    ids = np.zeros((64, 96), np.uint16)
    ids[:40], ids[40:] = 1, 2
    ids[5:25, 10:30], ids[5:25, 30:50], ids[50:, 80:] = 3, 4, 5  # two touching objects of one class, and a crowd
    segs = [{"class": 2, "crowd": False}, {"class": 3, "crowd": False}, {"class": 0, "crowd": False},
            {"class": 0, "crowd": False}, {"class": 1, "crowd": True}]
    t = make_targets(ids, segs, {0, 1})
    assert t["semantic"][55, 90] == 255 and not t["known"][55, 90] and t["small"][10, 20] and not t["small"][0, 0]
    assert t["offset"][:, 5, 10].tolist() == [9.5, 9.5] and t["center"].max() == 1
    logits = torch.nn.functional.one_hot(torch.where(t["known"], t["semantic"], 3), 4).permute(2, 0, 1) * 9.0
    pred, got = panoptic_map(torch.cat([logits, t["center"][None], t["offset"]]), {0, 1})
    assert [s["class"] for s in got] == [0, 0, 2, 3] and [s["thing"] for s in got] == [True, True, False, False]
    q = quality(match_segments(pred, got, ids, segs, 4))
    assert q[[0, 2], 0].tolist() == [1, 1] and np.isnan(q[1, 0])  # the crowd is neither missed nor found
    assert q[3, 0] == pytest.approx(1 - 14 * 16 / (24 * 96))  # ground covers the crowd region of another class


def test_panoptic_quality_counts():
    from cvlib.kits.panoptic import match_segments, quality

    gt, pred = np.zeros((10, 10), int), np.zeros((10, 10), np.int32)
    gt[:4], gt[4:8] = 1, 2
    pred[:3], pred[3:6], pred[8:] = 1, 2, 3
    cls = {"class": 0, "crowd": False}
    s = match_segments(pred, [cls] * 3, gt, [cls] * 2, 1)
    # 1-1: 30 / 40; 2 overlaps 20 of 50; the third lies on unknown pixels and does not count
    assert s[0].tolist() == [0.75, 1, 1, 1]
    assert quality(s)[0].tolist() == [0.375, 0.75, 0.5]


# ---------------------------------------------------------------------------- several tasks


def test_uncertainty_weighting():
    from cvlib.kits.multitask import UncertaintyWeightedLoss

    crit = UncertaintyWeightedLoss()
    logits, inverse = torch.randn(1, 3, 8, 8), torch.full((1, 1, 8, 8), 0.5)
    t = [{"mask": torch.ones(8, 8), "depth": torch.full((8, 8), 4.0)}]
    out = crit((logits, inverse), t)
    ce = torch.nn.functional.cross_entropy(logits, torch.ones(1, 8, 8).long())
    assert out["loss"].item() == pytest.approx(ce.item() + 0.25 / 2, abs=1e-5)
    out["loss"].backward()
    assert torch.allclose(crit.log_var.grad, torch.tensor([0.5 - ce.item(), 0.5 - 0.125]), atol=1e-5)
    nothing = [{"mask": torch.full((8, 8), 255.0), "depth": torch.zeros(8, 8)}]
    assert crit((logits, inverse), nothing)["loss"] == 0


def test_zoom_moves_the_depth(home):
    from cvlib.kits.multitask import MultiTaskDataset

    root = home / "datasets/synthetic_multitask"
    cfg = {"ann_file": str(root / "train.json"), "depth_dir": str(root / "depth")}

    class Zoom:
        def __call__(self, image, maps, fill):
            return image, maps, 2.0

    plain, zoomed = MultiTaskDataset(cfg, None, (128, 160)), MultiTaskDataset(cfg, Zoom(), (128, 160))
    assert torch.allclose(plain[0][1]["depth"], zoomed[0][1]["depth"] * 2)
    assert plain[1][1]["depth"].max() == 0  # the image without a map


# ---------------------------------------------------------------------------- text


def test_text_decoding_and_distance():
    from cvlib.kits.ocr import alphanumeric, ctc_decode, edit_distance

    path = [0, 1, 1, 0, 1, 2, 2, 0]
    text, score = ctc_decode(torch.nn.functional.one_hot(torch.tensor(path), 3) * 20.0, "ab")
    assert text == "aab" and score == pytest.approx(1, abs=1e-3)
    assert ctc_decode(torch.tensor([[9.0, 0, 0]] * 4), "ab") == ("", 0.0)
    assert [edit_distance(*p) for p in (("kitten", "sitting"), ("", "abc"), ("abc", "abc"))] == [3, 3, 0]
    assert alphanumeric("It's 5 o'Clock") == "its5oclock"


def test_text_label_files(tmp_path):
    from cvlib.kits.ocr import read_labels

    f = tmp_path / "a.txt"
    f.write_text('\ufeffw/1.png\tTwo words\nw/2.png, "Say ""\nw/3.png plain\n\n', encoding="utf-8")
    assert read_labels({"ann_file": str(f)}) == [(tmp_path / "w/1.png", "Two words"), (tmp_path / "w/2.png", 'Say "'),
                                                 (tmp_path / "w/3.png", "plain")]
    f.write_text("./2/1/115_Lube_45484.jpg 45484\n")
    assert read_labels({"ann_file": str(f), "format": "mjsynth"})[0][1] == "Lube"
    f.write_text("x.png\n")
    with pytest.raises(ValueError, match="line 1 has no text"):
        read_labels({"ann_file": str(f)})


def test_training_texts_that_cannot_be_learned_are_left_out(home, tmp_path, capsys):
    from cvlib.kits.ocr import OCRKit

    f = tmp_path / "t.txt"
    f.write_text("a.png\tABC\nb.png\t" + "ab" * 20 + "\nc.png\t!!\n")
    kit = OCRKit({"model": "x", "charset": "abc"})
    train, val = (kit.dataset({"ann_file": str(f)}, t) for t in (True, False))
    kit.adopt(train, val)
    assert [t for _, t in train.rows] == ["abc"] and len(val) == 3 and kit.recipe["num_classes"] == 4
    assert "2 training texts are left out" in capsys.readouterr().out
    with pytest.raises(ValueError, match="other characters"):
        kit.load_state({"charset": "xyz"})


def test_words_are_found_and_ordered():
    from cvlib.kits.ocr import cut_word, reading_order, text_boxes

    region, link = np.zeros((60, 100), np.float32), np.zeros((60, 100), np.float32)
    for x in (10, 22):  # two characters of one word, joined by a gap
        region[10:18, x:x + 8] = 0.9
    link[12:16, 16:24] = 0.9
    region[10:18, 60:68] = 0.9  # another word
    region[40:48, 10:40] = 0.5  # nothing sure
    boxes = sorted(text_boxes(region, link, 0.7, 0.4, 0.4), key=lambda b: b[0][0])
    assert len(boxes) == 2 and np.ptp(boxes[0][:, 0]) > 18
    order = reading_order([b + np.float32(d) for b, d in zip(
        [boxes[1], boxes[0], boxes[0]], ([0, 3], [0, 0], [0, 25]))])
    assert order == [1, 0, 2]
    img = np.zeros((40, 60, 3), np.uint8)
    img[10:20, 20:50] = 255
    assert cut_word(img, np.float32([[20, 10], [50, 10], [50, 20], [20, 20]])).shape == (10, 30, 3)


def test_packed_checkpoint(tmp_path):
    import zipfile

    from cvlib.weights.convert import read_state_dict

    torch.save({"state_dict": {"a": torch.ones(2)}}, tmp_path / "m.pth")
    with zipfile.ZipFile(tmp_path / "m.zip", "w") as z:
        z.write(tmp_path / "m.pth", "folder/m.pth")
    assert read_state_dict(tmp_path / "m.zip")["a"].tolist() == [1, 1]
    assert read_state_dict(tmp_path / "m.pth")["a"].tolist() == [1, 1]


# ---------------------------------------------------------------------------- video object segmentation


def test_region_and_outline_scores():
    from cvlib.kits.vos import outline, outline_agreement, region_overlap

    a, b, none = (np.zeros((100, 100), bool) for _ in range(3))
    a[20:60, 20:60], b[20:60, 40:80] = True, True
    assert region_overlap(a, b) == pytest.approx(1 / 3) and region_overlap(none, none) == 1
    assert outline(a).sum() == 4 * 40
    assert outline_agreement(a, a) == 1 and outline_agreement(none, none) == 1 and outline_agreement(a, none) == 0
    assert outline_agreement(a, np.roll(a, 2, 1)) == 1 and outline_agreement(a, np.roll(a, 3, 1)) < 1  # radius 2


def test_memory_reads_the_matching_place():
    from cvlib.modules.stcn import STCN, soft_aggregate

    keys = torch.eye(8) * 20  # eight places with their own key
    query = keys[:, [3, 5]].view(8, 1, 2)
    values = torch.arange(16.0).view(2, 1, 8)
    for k in (0, 2):
        assert torch.allclose(STCN.read(keys, query, values, k)[:, 0, 0], torch.tensor([[3.0, 5], [11, 13]]), atol=1e-3)
    p = soft_aggregate(torch.tensor([[0.9], [0.1]])).softmax(0)[:, 0]
    assert p[1] > 0.9 and p.sum() == pytest.approx(1)


def test_masks_of_the_first_frame(tmp_path, home):
    from PIL import Image

    from cvlib.kits.vos import read_object_mask

    m = np.zeros((4, 4), np.uint8)
    m[0, 0], m[1, 1], m[2, 2] = 255, 3, 1
    Image.fromarray(m, mode="L").save(tmp_path / "ids.png")
    assert read_object_mask(tmp_path / "ids.png").tolist() == [[0] * 4, [0, 3, 0, 0], [0, 0, 1, 0], [0] * 4]
    Image.fromarray((m == 3).astype(np.uint8) * 255, mode="L").save(tmp_path / "white.png")
    assert read_object_mask(tmp_path / "white.png").sum() == 1
    Image.fromarray(np.stack([m == 3] * 3, 2).astype(np.uint8) * 200).save(tmp_path / "colour.png")
    assert read_object_mask(tmp_path / "colour.png").sum() == 1
    recipe = str(RECIPES / "stcn_synthetic_smoke.yaml")
    assert main(["predict", recipe, str(home / "datasets/synthetic_vos/val00.mp4"), "--device", "cpu"]) == 2


def test_memory_keeps_the_first_frame():
    from cvlib.api import detector_from_recipe
    from cvlib.kits.vos import Propagator

    net = detector_from_recipe(load_recipe(RECIPES / "stcn_synthetic_smoke.yaml"), with_criterion=False).eval()
    p = Propagator(net, torch.device("cpu"), every=1, max_frames=3)
    img, mask = np.random.default_rng(0).integers(0, 255, (50, 70, 3), np.uint8), np.zeros((50, 70), np.uint8)
    mask[10:30, 10:30], mask[35:45, 40:60] = 4, 9
    p.start(img, mask)
    first = p.keys[0]
    for _ in range(5):
        out = p.step(img)
        assert out.shape == (50, 70) and set(np.unique(out)) <= {0, 4, 9}
    assert len(p.keys) == 3 and p.keys[0] is first


# ---------------------------------------------------------------------------- 3-D pose


def test_aligned_joint_error():
    from cvlib.kits.pose3d import align, joint_error

    rng = np.random.default_rng(0)
    gt = rng.normal(size=(4, 17, 3)) * 300
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    moved = 0.7 * gt @ q + [10, 20, 30]
    assert joint_error(moved, gt).min() > 50
    assert np.allclose(align(moved, gt), gt, atol=1e-6)
    mirrored = gt * [-1, 1, 1]  # a mirror image is not a rotation
    assert joint_error(align(mirrored, gt), gt).min() > 10
    assert joint_error(gt + [3, 4, 0], gt) == pytest.approx(5)


@torch.no_grad()
def test_pose_statistics_and_lifting_of_a_picture(home, monkeypatch):
    from cvlib.api import detector_from_recipe
    from cvlib.data.keypoints import Skeleton
    from cvlib.kits import pose3d

    recipe = load_recipe(RECIPES / "lifting_mlp_synthetic_smoke.yaml")
    kit = pose3d.Pose3DKit(recipe)
    with pytest.raises(ValueError, match="statistics"):
        kit.predict(None, np.zeros((10, 10, 3), np.uint8), torch.device("cpu"))
    ds = kit.dataset(recipe["data"]["train"], True)
    kit.adopt(ds, None)
    x, t, _ = ds[3]
    assert x.shape == (2, 17, 1) and np.allclose(kit.norm.pose(t["pose"].numpy()[..., 0].T), ds.data.pose3d[3],
                                                    atol=0.1)
    again = pose3d.Pose3DKit(load_recipe(RECIPES / "lifting_mlp_synthetic_smoke.yaml"))
    again.load_state(json.loads(json.dumps(kit.state())))
    assert torch.allclose(ds[3][0], pose3d.LiftingDataset(ds.data, again)[3][0])
    net = detector_from_recipe(kit.recipe, with_criterion=False).eval()
    assert all(Path(p["recipe"]).is_file() for p in pose3d.default_person().values())

    coco = load_recipe(RECIPES / "simplepose_r18_coco.yaml")["skeleton"]
    people = np.random.default_rng(0).uniform(20, 180, (3, 17, 3)).astype(np.float32)
    model = type("M", (), {"names": Skeleton.from_dict(coco).keypoints})
    kit._person = type("P", (), {"model": model, "__call__": lambda s, im: [([1, 2, 30, 40], p) for p in people]})()
    p = kit.predict(net, np.zeros((200, 300, 3), np.uint8), torch.device("cpu"))
    first = {k["name"]: k for k in p.data["people"][0]["keypoints"]}
    assert len(p.data["people"]) == 3 and first["hip"]["position"] == [0, 0, 0]
    assert first["left_wrist"]["x"] == pytest.approx(float(people[0, 9, 0]), abs=0.01)
    size = p.image.shape
    kit._person = type("P", (), {"model": model, "__call__": lambda s, im: []})()
    none = kit.predict(net, np.zeros((200, 300, 3), np.uint8), torch.device("cpu"))
    assert none.data == {"people": []} and none.image.shape == size


def test_pose_files_are_checked(tmp_path, home):
    from cvlib.kits.pose3d import PoseFile

    good = dict(np.load(home / "datasets/synthetic_pose3d/val.npz"))
    for change, message in (({"pose2d": good["pose2d"][:, :5]}, "pose2d has the shape"),
                            ({"size": None}, "has no size"),
                            ({"action": good["action"] + 5}, "not in actions"),
                            ({"pose3d": good["pose3d"] * np.nan}, "not a number")):
        np.savez(tmp_path / "x.npz", **{k: v for k, v in {**good, **change}.items() if v is not None})
        with pytest.raises(ValueError, match=message):
            PoseFile(tmp_path / "x.npz")
    (tmp_path / "x.npz").write_text("no archive")
    with pytest.raises(ValueError, match="not a dataset file"):
        PoseFile(tmp_path / "x.npz")


def test_person_section_is_checked():
    recipe = load_recipe(RECIPES / "lifting_mlp_h36m.yaml")
    assert check_recipe(recipe, "predict") == ([], [])
    recipe["person"]["detector"]["weights"] = "no_such_model"
    assert "no_such_model" in check_recipe(recipe, "predict")[0][0]
    del recipe["person"]["detector"]
    assert "person.detector needs" in check_recipe(recipe, "predict")[0][0]

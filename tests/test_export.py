from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from cvlib.api import detector_from_recipe  # noqa: E402
from cvlib.cli.main import main  # noqa: E402
from cvlib.core.config import load_recipe  # noqa: E402
from cvlib.export.onnx import check_onnx, export_onnx  # noqa: E402


def _tiny(recipe: str):
    torch.manual_seed(0)
    rec = load_recipe(f"configs/recipes/{recipe}.yaml")
    rec.pop("pretrained", None)
    return detector_from_recipe(rec, with_criterion=False).eval()


@pytest.mark.parametrize("recipe,outputs", [("yolox_nano_coco", ["predictions"]),
                                            ("rtdetr_synthetic_smoke", ["labels", "boxes", "scores"]),
                                            ("dfine_synthetic_smoke", ["labels", "boxes", "scores"]),
                                            ("fcos_synthetic_smoke", ["boxes", "scores"]),
                                            ("rtmdet_synthetic_smoke", ["boxes", "scores"])])
def test_export_matches_pytorch(tmp_path, recipe, outputs):
    det = _tiny(recipe)
    path = export_onnx(det, tmp_path / "m.onnx", 128)
    diffs = check_onnx(det, path, 128)
    assert list(diffs) == outputs
    if "labels" in diffs:
        # random weights give near-tied scores, so top-k may order tied queries differently;
        # compare the sets of (label, box) instead of positions
        _same_detections(det, path)
    else:
        assert max(diffs.values()) < 1e-2


def _same_detections(det, path):
    import onnxruntime as ort

    from cvlib.export.onnx import ExportWrapper

    x = torch.rand(1, 3, 128, 128, generator=torch.Generator().manual_seed(1)) * 255
    with torch.no_grad():
        labels, boxes, scores = ExportWrapper(det)(x)
    o_labels, o_boxes, o_scores = ort.InferenceSession(str(path)).run(None, {"images": x.numpy()})
    assert torch.allclose(scores.sort(descending=True).values, torch.from_numpy(o_scores).sort(descending=True).values,
                          atol=1e-4)
    ref = torch.cat([labels[0, :, None].float(), boxes[0]], 1)
    got = torch.cat([torch.from_numpy(o_labels[0, :, None]).float(), torch.from_numpy(o_boxes[0])], 1)
    assert torch.cdist(got, ref).min(1).values.max() < 0.5  # pixels


def test_cli_export(tmp_path, capsys):
    out = tmp_path / "nano.onnx"
    assert main(["export", "configs/recipes/yolox_nano_coco.yaml", "-o", str(out), "--size", "96", "--check"]) == 0
    assert out.exists()
    assert "max abs diff" in capsys.readouterr().out


# ---------------------------------------------------------------- every task, run without PyTorch
def _export(tmp_path, recipe, weights=None, overrides=None, dynamic="none", size=None):
    from cvlib.export.onnx import describe, load_for_export
    from cvlib.export.runtime import OnnxModel

    det, rec, trained_size, _ = load_for_export(recipe, weights, overrides)
    size = size or trained_size
    path = export_onnx(det, tmp_path / "m.onnx", size, dynamic=dynamic, meta=describe(det, rec, size))
    return det, OnnxModel(path), path, size


def _raw_output(kind, g):
    """A head's raw output with random, well separated scores at strides 8 and 16 of a 128 px input."""
    from cvlib.modules.yolox_seg import SegHeadOutput

    grids = [(16, 8), (8, 16)]
    if kind == "yolox_seg":
        preds = [torch.randn(1, 5 + 3, n, n, generator=g) for n, _ in grids]
        return SegHeadOutput(preds, [s for _, s in grids], 3, [torch.randn(1, 4, n, n, generator=g) for n, _ in grids],
                             torch.randn(1, 4, 32, 32, generator=g), 4)
    pts = torch.cat([torch.stack(torch.meshgrid(torch.arange(n), torch.arange(n), indexing="xy"), -1).view(-1, 2) * s
                     + s / 2 for n, s in grids])
    n, per = len(pts), [a * a for a, _ in grids]
    out = {"cls_logits": torch.randn(1, n, 3, generator=g), "image_size": (128, 128)}
    if kind == "rtmdet":
        return out | {"points": pts, "distances": torch.rand(1, n, 4, generator=g) * 40, "num_points_per_level": per}
    half = torch.cat([torch.full((c, 2), s * 4.0) for c, (_, s) in zip(per, grids)])
    return out | {"anchors": torch.cat([pts - half, pts + half], 1), "num_anchors_per_level": per,
                  "bbox_regression": torch.rand(1, n, 4, generator=g) + 0.1,
                  "bbox_ctrness": torch.randn(1, n, 1, generator=g)}


@pytest.mark.parametrize("kind", ["yolox_seg", "fcos", "rtmdet"])
def test_runtime_decodes_detections_like_cvlib(kind):
    """Thresholds, class-wise NMS, un-letterboxing and mask assembly in NumPy give cvlib's detections."""
    from cvlib.core.registry import POSTPROCESS
    from cvlib.export.runtime import OnnxModel

    post = POSTPROCESS.build({"type": {"yolox_seg": "YOLOXSegPostprocess", "fcos": "FCOSPostprocess",
                                       "rtmdet": "RTMDetPostprocess"}[kind],
                              "score_thr": 0.6, "nms_iou": 0.5, "max_det": 25})
    model = OnnxModel.__new__(OnnxModel)
    model.input = {"width": 128, "height": 128, "resize": "letterbox"}
    model.meta = {"outputs": post.deploy_outputs, "nms_iou": 0.5, "max_det": 25}
    size, ratio = (90, 140), (128 / 140, 128 / 140)
    for seed in range(5):
        raw = _raw_output(kind, torch.Generator().manual_seed(seed))
        out = post.deploy(raw)
        got = model._detections([o.numpy() for o in out], size, ratio, 0.6)
        ref = post(raw)[0].unresize(ratio)
        assert len(ref) > 5
        np.testing.assert_allclose(got["scores"], ref.scores.numpy(), atol=1e-5)
        np.testing.assert_allclose(got["boxes"], ref.boxes.numpy(), atol=1e-3)
        assert got["labels"].tolist() == ref.labels.tolist()
        if kind == "yolox_seg":
            want = ref.image_masks(ratio, size).numpy()
            assert want.any() and (got["masks"] != want).mean() < 1e-3


def test_classifier_and_segmenter_run_from_the_file_alone(tmp_path, cls_trained, seg_trained, synthetic_cls,
                                                          synthetic_seg):
    from cvlib.engine.predictor import ClassifierPredictor, SegmentationPredictor
    from cvlib.imageio import imread

    recipe = "configs/recipes/resnet18_cls_synthetic_smoke.yaml"
    weights = str(cls_trained[0] / "best.pt")
    _, model, path, size = _export(tmp_path, recipe, weights, dynamic="size")
    p = ClassifierPredictor(recipe, weights, device="cpu")
    image = np.random.default_rng(1).integers(0, 255, (50, 41, 3), np.uint8)
    np.testing.assert_allclose(model.predict(image), p.classify([image])[0].probs.numpy(), atol=1e-5)
    assert model.names == p.names and model.input["dynamic"] == "size"
    diffs = check_onnx(p.det, path, (size[0] + 32, size[1] + 64), batch=3)  # another shape than the traced one
    assert max(diffs.values()) < 1e-4

    recipe = "configs/recipes/resnet18_seg_synthetic_smoke.yaml"
    weights = str(seg_trained[0] / "best.pt")
    _, model, _, _ = _export(tmp_path, recipe, weights)
    p = SegmentationPredictor(recipe, weights, device="cpu")
    image = imread(str(next((synthetic_seg / "val").rglob("*.jpg"), None) or next(synthetic_seg.rglob("*.jpg"))))
    index, conf = p.segment(image)
    probs = model.predict(image)
    assert probs.shape[1:] == image.shape[:2] and (probs.argmax(0) == index).mean() > 0.999
    np.testing.assert_allclose(probs.max(0), conf, atol=0.02)  # OpenCV and PyTorch interpolate with other rounding
    assert [c["id"] for c in model.meta["classes"]] == [c["id"] for c in p.classes]


def test_keypoints_and_actions_run_from_the_file_alone(tmp_path, kpt_trained, action_trained):
    from cvlib.engine.predictor import ActionPredictor, KeypointPredictor

    recipe = "configs/recipes/resnet18_kpt_synthetic_smoke.yaml"
    weights = str(kpt_trained[0] / "best.pt")
    _, model, _, _ = _export(tmp_path, recipe, weights, ["postprocess.shift=1.5"], dynamic="batch")
    p = KeypointPredictor(recipe, weights, ["postprocess.shift=1.5"], device="cpu")
    image = np.random.default_rng(2).integers(0, 255, (120, 160, 3), np.uint8)
    boxes = [[10, 20, 60, 30], [100, 5, 90, 110], [-10, 60, 40, 80]]
    got = model.predict(image, boxes=boxes)
    np.testing.assert_allclose(got, np.stack(p.predict(image, boxes)), atol=1e-3)
    assert model.predict(image, boxes=[]).shape == (0, 5, 3)
    assert model.meta["skeleton"]["keypoints"] == p.names
    with pytest.raises(ValueError, match="instance boxes"):
        model.predict(image)

    recipe = "configs/recipes/pose_tcn_action_synthetic_smoke.yaml"
    weights = str(action_trained[0] / "best.pt")
    det, model, _, size = _export(tmp_path, recipe, weights)
    a = ActionPredictor(recipe, weights, device="cpu")
    windows = np.random.default_rng(3).normal(0, 0.3, (4, 3, *size)).astype(np.float32)
    np.testing.assert_allclose(model.run(windows)[0], a.classify(list(windows)), atol=1e-5)  # batch 1, four calls
    assert model.meta["sequence"]["window"] == size[0]
    with pytest.raises(ValueError, match="dynamic batch"):
        export_onnx(det, tmp_path / "y.onnx", size, dynamic="size")


def test_runtime_needs_no_pytorch():
    """The reference runtime can be copied into a program that has only NumPy, OpenCV and ONNX Runtime."""
    import ast

    tree = ast.parse(Path("cvlib/export/runtime.py").read_text(encoding="utf-8"))
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not names & {"torch", "torchvision", "cvlib"}


def test_mask_rcnn_has_a_fixed_number_of_rows(tmp_path):
    """Whatever the picture shows: the rows after the last object have score 0, and none of them is reported."""
    from cvlib.export.onnx import describe, load_for_export
    from cvlib.export.runtime import OnnxModel

    det, recipe, size, _ = load_for_export("configs/recipes/mask_rcnn_synthetic_smoke.yaml", None, None)
    head = next(m for m in det.modules() if hasattr(m, "fixed_proposals"))
    torch.manual_seed(1)
    with torch.no_grad():  # scores and boxes that differ, unlike those of a new model
        for layer, std in ((head.rpn_score, 50), (head.cls, 50), (head.reg, 1)):
            layer.weight.normal_(0, std)
    det.postprocess.score_thr = 0.5
    model = OnnxModel(export_onnx(det, tmp_path / "m.onnx", size, meta=describe(det, recipe, size)))
    image = np.random.default_rng(0).integers(0, 255, (*size, 3), np.uint8)
    x = torch.from_numpy(image.transpose(2, 0, 1)[None].astype(np.float32))
    want = det.predict(x)[0]
    n = len(want.boxes)
    boxes, scores, labels, masks = model.run(x.numpy())
    assert 0 < n < len(scores[0]) and (scores[0][n:] == 0).all()
    np.testing.assert_allclose(scores[0][:n], want.scores, atol=1e-4)
    far = np.abs(boxes[0][:n, None] - want.boxes.numpy()[None]).max(2)
    far += 1e3 * (labels[0][:n, None] != want.labels.numpy())
    pair = far.argmin(0)  # rows whose scores are nearly the same may have changed places
    assert sorted(pair) == list(range(n)) and far.min(0).max() < 1e-2
    np.testing.assert_allclose(masks[0][pair], want.masks, atol=1e-3)
    got = model.predict(image, conf=0)
    assert got["masks"].shape == (n, *size)
    assert (got["masks"][pair] == want.image_masks(1.0, size).numpy()).mean() > 0.999
    assert len(model.predict(image, conf=1.1)["masks"]) == 0
    with pytest.raises(ValueError, match="fixed number of images"):
        export_onnx(det, tmp_path / "d.onnx", size, dynamic="batch")


def test_fixed_size_heads_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="one input size"):
        main(["export", "configs/recipes/fcos_synthetic_smoke.yaml", "-o", str(tmp_path / "x.onnx"),
              "--dynamic", "size"])

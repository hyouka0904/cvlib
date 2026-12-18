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

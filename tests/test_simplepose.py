"""Official human keypoint weights: the MXNet reader, the converter, the deconvolution head, the heatmap shift and the
pipeline check. No download: the weight files are written here."""

import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from cvlib.data.keypoints import KptConfig, KptTransform, Skeleton
from cvlib.detectors.keypoint import KeypointPostprocess
from cvlib.weights.mxnet import parse_params, read_params

RECIPES = Path(__file__).resolve().parents[1] / "configs" / "recipes"
RECIPE = RECIPES / "simplepose_r18_coco.yaml"


def params_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    """What ``mxnet.nd.save`` writes for float32 arrays."""
    out = struct.pack("<QQQ", 0x112, 0, len(arrays))
    for a in arrays.values():
        out += struct.pack("<IiI", 0xF993FAC9, 0, a.ndim) + struct.pack(f"<{a.ndim}q", *a.shape)
        out += struct.pack("<iii", 1, 0, 0) + a.astype("<f4").tobytes()
    out += struct.pack("<Q", len(arrays))
    for n in arrays:
        out += struct.pack("<Q", len(n)) + n.encode()
    return out


class Block(nn.Module):
    def __init__(self, c_in, c, s):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(c_in, c, 3, s, 1, bias=False), nn.BatchNorm2d(c)
        self.conv2, self.bn2 = nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
        self.downsample = nn.Sequential(nn.Conv2d(c_in, c, 1, s, bias=False), nn.BatchNorm2d(c)) \
            if s != 1 or c_in != c else None

    def forward(self, x):
        y = self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x)))))
        return torch.relu(y + (x if self.downsample is None else self.downsample(x)))


class Reference(nn.Module):
    """The published network, with the children numbered as in the published file."""

    def __init__(self):
        super().__init__()
        def layer(a, c, s):
            return nn.Sequential(Block(a, c, s), Block(c, c, 1))

        self.resnet = nn.Sequential(nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(),
                                    nn.MaxPool2d(3, 2, 1), layer(64, 64, 1), layer(64, 128, 2), layer(128, 256, 2),
                                    layer(256, 512, 2))
        up = []
        for c in (512, 256, 256):
            up += [nn.ConvTranspose2d(c, 256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU()]
        self.deconv_layers = nn.Sequential(*up)
        self.final_layer = nn.Conv2d(256, 17, 1)

    def forward(self, x):
        return self.final_layer(self.deconv_layers(self.resnet(x)))


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    torch.manual_seed(0)
    ref = Reference().eval()
    norms = {n for n, m in ref.named_modules() if isinstance(m, nn.BatchNorm2d)}
    arrays = {}
    for k, v in ref.state_dict().items():
        mod, _, leaf = k.rpartition(".")
        if leaf == "num_batches_tracked":
            continue
        leaf = {"weight": "gamma", "bias": "beta"}.get(leaf, leaf) if mod in norms else leaf
        arrays[f"{mod}.{leaf}"] = v.numpy()
    path = tmp_path_factory.mktemp("gluon") / "simple_pose.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("simple_pose.params", params_bytes(arrays))
    return ref, path


def test_published_layout_gives_the_same_heatmaps(published):
    from cvlib.engine.predictor import KeypointPredictor

    ref, path = published
    pred = KeypointPredictor(RECIPE, f"{path}:simplepose_gluon", device="cpu")
    assert not pred.report.missing and not pred.report.unexpected and not pred.report.shape_mismatch
    x = torch.randn(2, 3, 256, 192)
    with torch.no_grad():
        want = ref(x)
        got = pred.det.model(x)
    got = got[0] if isinstance(got, (list, tuple)) else got
    assert got.shape == (2, 17, 64, 48)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


def test_params_reader_reports_damaged_files():
    data = params_bytes({"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": np.ones(1, np.float32)})
    out = parse_params(data)
    assert list(out) == ["a", "b"] and out["a"].tolist() == [[0, 1, 2], [3, 4, 5]]
    for bad in (data[:-3], data[:40], b"PK" + data, b""):
        with pytest.raises(ValueError):
            parse_params(bad)


def test_zip_needs_exactly_one_params_file(tmp_path):
    with zipfile.ZipFile(tmp_path / "w.zip", "w") as z:
        z.writestr("readme.txt", "x")
    with pytest.raises(ValueError, match="0 .params files"):
        read_params(tmp_path / "w.zip")


def test_shift_is_undone_between_targets_and_decoding():
    """Training targets leave out what the postprocess adds, so fine-tuning keeps the points where they are."""
    recipe = {"data": {"input_size": [192, 256]}, "postprocess": {"shift": -2.75}}
    cfg = KptConfig.from_recipe(recipe)
    assert cfg.shift == -2.75 and cfg.to_dict()["shift"] == -2.75
    sk = Skeleton.from_dict({"name": "p", "keypoints": ["a"], "edges": []})
    # a point on a cell centre of the shifted grid: cell 10 -> (10.5 * 4 - 2.75)
    p = 10.5 * 4 - 2.75
    inst = {"bbox": [19.2, 25.6, 153.6, 204.8], "keypoints": [[p, p, 2]]}
    _, target, meta = KptTransform(cfg, sk, (48, 64))(np.zeros((256, 192, 3), np.uint8), inst)
    assert np.allclose(meta["matrix"], [[1, 0, 0], [0, 1, 0]], atol=1e-9)
    assert np.unravel_index(target["heatmaps"][0].argmax(), (64, 48)) == (10, 10)
    got = KeypointPostprocess(shift=-2.75)(torch.from_numpy(target["heatmaps"])[None], (192, 256))[0].points[0]
    assert np.allclose(got, p, atol=1e-6)


def test_pipeline_accepts_official_keypoint_weights(monkeypatch, published, tmp_path):
    """The keypoint node refused every official weight as 'backbone weights without classes'."""
    from cvlib.pipeline.spec import validate
    from cvlib.pipeline.templates import template
    from cvlib.weights.download import SOURCES

    _, path = published
    monkeypatch.setattr("cvlib.weights.download.fetch", lambda *a, **k: path)
    assert "simplepose_r18_coco" in SOURCES
    (tmp_path / "a.png").write_bytes(b"")
    spec = template("detect-keypoints", images=str(tmp_path / "a.png"), keypoint_recipe=str(RECIPE),
                    keypoint_weights="simplepose_r18_coco", recipe=str(RECIPES / "yolox_nano_coco.yaml"),
                    weights="yolox_nano")
    for deep in (False, True):
        assert not [i for i in validate(spec, deep=deep) if i.node == "keypoints" and i.level == "error"]
    # weights of a backbone only are still refused when a recipe names no skeleton
    spec = template("detect-keypoints", images=str(tmp_path / "a.png"), keypoint_weights="resnet18_imagenet_tv",
                    keypoint_recipe=str(RECIPES / "resnet18_kpt.yaml"))
    assert any("backbone weights" in i.message for i in validate(spec, deep=False) if i.node == "keypoints")


def test_multi_class_hint_reads_the_recipes_skeleton(tmp_path, published):
    from cvlib.pipeline.spec import validate
    from cvlib.pipeline.templates import template

    _, path = published
    (tmp_path / "a.png").write_bytes(b"")
    spec = template("detect-keypoints", images=str(tmp_path / "a.png"), keypoint_recipe=str(RECIPE),
                    keypoint_weights=f"{path}:simplepose_gluon", recipe=str(RECIPES / "yolox_nano_coco.yaml"),
                    weights="yolox_nano")
    msgs = [i.message for i in validate(spec, deep=True) if i.level == "warning"]
    assert any("'person' is class 0" in m for m in msgs)


def test_a_plain_coco_category_matches_the_official_recipe():
    """COCO's files have no ``flip_pairs`` and no ``sigmas``: ``cvlib eval`` refused them for a COCO model."""
    import yaml

    from cvlib.data.keypoints import COCO_KEYPOINTS, COCO_SIGMAS, compare_skeletons

    sk = Skeleton.from_dict(yaml.safe_load(RECIPE.read_text(encoding="utf-8"))["skeleton"])
    cat = {"id": 1, "name": "person", "keypoints": list(COCO_KEYPOINTS), "skeleton": [[16, 14], [2, 3]]}
    got = Skeleton.from_category(cat)
    errors, warnings = compare_skeletons(sk, got)
    assert not errors and not any("sigmas" in w for w in warnings)
    assert got.sigmas == list(COCO_SIGMAS) and [1, 2] in got.flip_pairs
    # what the file says stays: no pairs, no sigmas
    said = Skeleton.from_category({**cat, "flip_pairs": [], "sigmas": None})
    assert said.flip_pairs == [] and said.sigmas is None
    assert Skeleton.from_category({"name": "p", "keypoints": ["left_a", "right_a", "b"]}).sigmas is None

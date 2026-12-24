"""cvlib.engine.preview: what the training sends into the model, for the tasks of cvlib and for the user's own."""

from __future__ import annotations

import base64
import json

import cv2
import numpy as np
import pytest
import torch
from conftest import CLS_SMOKE, NOISE, ROOT, SEG_SMOKE, cls_sets, seg_sets

from cvlib.cli.main import main
from cvlib.core.config import load_recipe
from cvlib.custom import sources
from cvlib.engine import preview as P
from cvlib.engine.trial import trainer_class
from cvlib.imageio import imread

EXAMPLES = ROOT / "examples" / "own_training"
YOLOX = ROOT / "configs" / "recipes" / "yolox_synthetic_smoke.yaml"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    sources.add_source(EXAMPLES / "curves.py")
    (tmp_path / "noise.yaml").write_text(
        "{experiment: noise.Noise, train: {batch: 5}, schedule: {epochs: 1}, optim: {type: SGD, lr: 0.1}}")
    f = tmp_path / "noise.py"
    f.write_text(NOISE, encoding="utf-8")
    sources.add_source(f)


@pytest.fixture
def case(request, synthetic_cls, synthetic_seg, synthetic_dataset):
    if request.param == "classify":
        return CLS_SMOKE, cls_sets(synthetic_cls)
    if request.param == "semantic_seg":
        return SEG_SMOKE, seg_sets(synthetic_seg)
    if request.param == "detect":
        return YOLOX, [f"data.{s}.{k}={v}" for s in ("train", "val") for k, v in
                       (("ann_file", synthetic_dataset / f"{s}.json"), ("img_dir", synthetic_dataset / s))]
    return request.getfixturevalue("tmp_path") / "noise.yaml", []


ALL = pytest.mark.parametrize("case", ["classify", "semantic_seg", "detect", "own"], indirect=True)
BUILT_IN = pytest.mark.parametrize("case", ["classify", "semantic_seg", "detect"], indirect=True)


@ALL
def test_pictures_with_what_they_are_labelled(case):
    out = P.preview(load_recipe(*case), 5)
    assert len(out.tiles) == 5 and out.batch
    for t in out.tiles:
        assert t.image.ndim == 3 and t.image.dtype == np.uint8 and t.image.std() > 1
    sheet = out.sheet(columns=3)
    assert sheet.shape[1] % 3 == 0 and sheet.shape[0] > 2 * 24
    back = out.to_dict()["tiles"][0]
    image = cv2.imdecode(np.frombuffer(base64.b64decode(back["image"]), np.uint8), cv2.IMREAD_COLOR)
    np.testing.assert_array_equal(image, out.tiles[0].image)


def test_the_text_names_the_classes(synthetic_cls):
    recipe = load_recipe(CLS_SMOKE, cls_sets(synthetic_cls))
    names = {t.text for t in P.preview(recipe, 16).tiles}
    assert names <= {c["name"] for c in json.loads((synthetic_cls / "train.json").read_text())["categories"]}


def test_an_experiment_without_pictures():
    out = P.preview(load_recipe(EXAMPLES / "fit_picture.yaml"), 3)
    assert len(out.tiles) == 3 and out.sheet() is None and all(t.text for t in out.tiles)
    out = P.preview(load_recipe(EXAMPLES / "blobs.yaml"), 3)
    assert out.tiles == [] and "makes everything itself" in out.notes[0]


@BUILT_IN
def test_it_is_the_code_of_the_training(case, monkeypatch):
    """Whatever the trainer does to a batch shows: its own loader and its own last step before the model."""
    recipe = load_recipe(*case)
    cls = trainer_class(recipe)
    real, seen = cls._prepare, []

    def dark(self, images, targets):
        images, targets = real(self, images, targets)
        seen.append(len(images))
        return images * 0, targets

    monkeypatch.setattr(cls, "_prepare", dark)
    made = []
    loader = cls._train_loader
    monkeypatch.setattr(cls, "_train_loader", lambda self: made.append(1) or loader(self))
    tiles = P.preview(recipe, 3).tiles
    assert seen and made == [1]
    if case[0] == CLS_SMOKE:  # nothing is drawn over the picture there
        assert all(not t.image.any() for t in tiles)


def test_nothing_changes_outside(synthetic_cls, tmp_path):
    recipe = load_recipe(CLS_SMOKE, cls_sets(synthetic_cls))
    recipe["lora"] = {"rank": 2, "layers": ["model.*"]}
    recipe["distill"] = {"teacher": {"recipe": "none.yaml", "path": "none.pt"}, "output": 1.0}
    before = json.dumps(recipe, sort_keys=True)
    torch.manual_seed(5)
    want = torch.rand(3)
    torch.manual_seed(5)
    P.preview(recipe, 2)
    assert torch.equal(torch.rand(3), want)
    assert json.dumps(recipe, sort_keys=True) == before


def test_values_that_are_not_finite(synthetic_seg, monkeypatch):
    recipe = load_recipe(SEG_SMOKE, seg_sets(synthetic_seg))
    cls = trainer_class(recipe)
    real = cls._prepare

    def broken(self, images, targets):
        images, targets = real(self, images, targets)
        images = images.clone().float()
        images[1, 0, 0, 0] = float("nan")
        return images, targets

    monkeypatch.setattr(cls, "_prepare", broken)
    assert "sample 2: input holds values that are not finite" in P.preview(recipe, 2).notes


def test_command(synthetic_cls, tmp_path, capsys):
    sets = cls_sets(synthetic_cls)
    out = tmp_path / "a" / "p.png"
    assert main(["preview", str(CLS_SMOKE), "--set", *sets, "--count", "3", "--output", str(out)]) == 0
    assert "a batch: " in capsys.readouterr().out and imread(out).std() > 1
    assert main(["preview", str(CLS_SMOKE), "--json", "--count", "2", "--set", *sets]) == 0
    assert len(json.loads(capsys.readouterr().out)["tiles"]) == 2
    for count in ("0", "65"):
        assert main(["preview", str(CLS_SMOKE), "--count", count, "--set", *sets]) == 1
    assert "1 to 64" in capsys.readouterr().err
    assert main(["preview", str(CLS_SMOKE), "--json", "--set", "data.train.root=/nowhere"]) == 1
    assert json.loads(capsys.readouterr().out)["problem"]["message"]


def test_apart(synthetic_cls):
    sets = cls_sets(synthetic_cls)
    assert len(P.preview_apart(CLS_SMOKE, sets, 2)["tiles"]) == 2
    with pytest.raises(ValueError, match="nowhere"):
        P.preview_apart(CLS_SMOKE, ["data.train.root=/nowhere"], 2)
    with pytest.raises(ValueError, match="longer than 0 s"):
        P.preview_apart(CLS_SMOKE, sets, 2, timeout=0.01)


def test_a_file_that_is_no_recipe(tmp_path):
    (tmp_path / "notes.txt").write_text("just some words")
    with pytest.raises(ValueError, match="notes.txt is no recipe"):
        load_recipe(tmp_path / "notes.txt")
    (tmp_path / "best.pt").write_bytes(bytes(range(256)))
    with pytest.raises(ValueError, match="best.pt is no recipe"):
        load_recipe(tmp_path / "best.pt")

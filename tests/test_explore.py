"""cvlib.analysis.explore: planted copies are found in the data of a classifier, a segmenter, a detector, an experiment
of the user's, folders and a data set of the annotation pages; nothing is changed."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml
from conftest import CLS_SMOKE, NOISE, ROOT, SEG_SMOKE, cls_sets, seg_sets

from cvlib.analysis import AnalysisError, explore, jobs
from cvlib.annotate import AnnotationStore
from cvlib.cli.main import main
from cvlib.custom import sources
from cvlib.imageio import imread, imwrite

YOLOX = ROOT / "configs" / "recipes" / "yolox_synthetic_smoke.yaml"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def scene(rng: np.random.Generator) -> np.ndarray:
    im = cv2.resize(rng.integers(40, 160, (6, 8, 3), np.uint8), (160, 120), interpolation=cv2.INTER_CUBIC)
    for _ in range(4):
        cv2.circle(im, tuple(int(v) for v in rng.integers(10, 110, 2)), int(rng.integers(6, 24)),
                   tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    return im


def changed(im: np.ndarray, how: str) -> np.ndarray:
    if how == "small":
        return cv2.resize(im, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    if how == "bright":
        return cv2.convertScaleAbs(im, alpha=1.1, beta=15)
    if how == "jpeg":
        return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], cv2.IMREAD_COLOR)
    return im


@pytest.fixture
def folders(tmp_path):
    rng = np.random.default_rng(0)
    out = {}
    for name, n in (("a", 24), ("b", 10), ("new", 6)):
        out[name] = tmp_path / name
        out[name].mkdir()
        for i in range(n):
            imwrite(out[name] / f"{i:02}.png", scene(rng))
    for i, how in enumerate(("same", "small", "bright", "jpeg")):
        imwrite(out["b"] / f"copy {how}.png", changed(imread(out["a"] / f"{i:02}.png"), how))
    return out


def go(out: Path, **spec) -> dict:
    parsed = jobs.parse({"analysis": "explore", "workers": 0, **spec})
    jobs.check(parsed)
    return jobs.run(parsed, out, "cpu")


def pairs(d: dict) -> set[tuple[str, ...]]:
    return {tuple(f"{d['items'][i]['split']}/{d['items'][i]['key']}" for i in g["items"]) for g in d["groups"]}


def test_copies_in_folders(folders, tmp_path):
    before = {p: p.read_bytes() for f in folders.values() for p in f.iterdir()}
    d = go(tmp_path / "out", folders=[str(folders["a"]), str(folders["b"])])
    assert pairs(d) == {("a/00.png", "b/copy same.png"), ("a/01.png", "b/copy small.png"),
                        ("a/02.png", "b/copy bright.png"), ("a/03.png", "b/copy jpeg.png")}
    assert d["leaked"] == {"a": {"b": 4}, "b": {"a": 4}}
    assert d["outliers"] == [] == d["suggested"] == d["blank"]
    assert {p: p.read_bytes() for f in folders.values() for p in f.iterdir()} == before
    rows = list(csv.DictReader((tmp_path / "out" / "duplicates.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 8 and {Path(r["path"]) for r in rows} <= set(before)
    assert (tmp_path / "out" / d["sheets"]["files"][0]).is_file()
    assert json.loads((tmp_path / "out" / "explore.json").read_text())["groups"] == d["groups"]


def test_what_to_label_next_and_what_is_like_it(folders, tmp_path):
    imwrite(folders["new"] / "copy.png", imread(folders["a"] / "05.png"))
    white = np.full((120, 160, 3), 250, np.uint8)
    white[:, 80:] = 215
    imwrite(folders["new"] / "white.png", white)
    imwrite(folders["new"] / "blank.png", np.full((120, 160, 3), 90, np.uint8))
    d = go(tmp_path / "out", folders=[str(folders["a"])], pool=str(folders["new"]), suggest=3,
           like=str(folders["b"] / "copy small.png"))
    keys = [d["items"][s["item"]]["key"] for s in d["suggested"]]
    assert keys[0] == "white.png" and len(keys) == 3 and not {"copy.png", "blank.png"} & set(keys)
    far = [s["distance"] for s in d["suggested"]]
    assert far == sorted(far, reverse=True)
    assert d["items"][d["outliers"][0]["item"]]["key"] == "white.png"
    assert [d["items"][i]["key"] for i in d["blank"]] == ["blank.png"]
    assert d["items"][d["like"]["items"][0]["item"]]["key"] == "01.png"
    assert (tmp_path / "out" / "suggested.txt").read_text().splitlines()[0] == str(folders["new"] / "white.png")
    assert go(tmp_path / "o2", folders=[str(folders["a"])], pool=str(folders["new"]), suggest=99)["suggested"][-1]
    imwrite(folders["new"] / "white too.png", white)
    d = go(tmp_path / "o3", folders=[str(folders["a"])], pool=str(folders["new"]), suggest=99)
    keys = [d["items"][s["item"]]["key"] for s in d["suggested"]]
    assert sorted(keys) == [*(f"{i:02}.png" for i in range(6)), "white too.png"]  # one of the two, no blank, no copy


def test_classification_with_another_label(synthetic_cls, tmp_path):
    root = tmp_path / "data"
    shutil.copytree(synthetic_cls, root)
    train, val = (json.loads((root / f"{s}.json").read_text()) for s in ("train", "val"))
    first = train["images"][0]["file_name"]  # images/…
    copied = val["images"][0]
    shutil.copy(root / first, root / copied["file_name"])
    d = go(tmp_path / "out", recipe=str(CLS_SMOKE), set=cls_sets(root))
    assert d["leaked"] == {"train": {"val": 1}, "val": {"train": 1}}
    both = {Path(first).name, Path(copied["file_name"]).name}
    assert any(both <= {Path(k.split(" [")[0]).name for k in g} for g in pairs(d))
    assert all(it["text"] for it in d["items"])


def coco(root: Path) -> list[str]:
    return [f"data.{s}.{k}={v}" for s in ("train", "val")
            for k, v in (("ann_file", root / f"{s}.json"), ("img_dir", root / s))]


def test_detection(synthetic_dataset, tmp_path):
    root = tmp_path / "data"
    shutil.copytree(synthetic_dataset, root)
    shutil.copy(root / "train" / "00000.jpg", root / "val" / "00001.jpg")
    (root / "train" / "00002.jpg").write_text("no picture")
    d = go(tmp_path / "out", recipe=str(YOLOX), set=coco(root))
    (pair,) = [g for g in pairs(d) if any(k.startswith("val/") for k in g)]
    assert "00000.jpg" in pair[0] and "00001.jpg" in pair[1]
    assert any("1 samples were left out" in n and "00002.jpg" in n for n in d["notes"])


def test_segmentation(synthetic_seg, tmp_path):
    root = tmp_path / "data"
    shutil.copytree(synthetic_seg, root)
    a, b = (sorted((root / "images").glob(f"*{s}*")) for s in ("train", "val"))
    x, y = next((x, y) for x in a for y in b if imread(x).shape == imread(y).shape)
    for p, q in ((x, y), *((root / "masks" / f"{p.stem}.png" for p in (x, y)),)):
        shutil.copy(p, q)
    d = go(tmp_path / "out", recipe=str(SEG_SMOKE), set=seg_sets(root))
    assert d["leaked"]["val"] == {"train": 1}


def test_an_experiment_of_the_users(tmp_path):
    f = tmp_path / "noise.py"
    f.write_text(NOISE, encoding="utf-8")
    sources.add_source(f)
    recipe = tmp_path / "noise.yaml"
    recipe.write_text(yaml.safe_dump({"experiment": "noise.Noise", "train": {"batch": 5}, "schedule": {"epochs": 1},
                                      "optim": {"type": "SGD", "lr": 0.1}}), encoding="utf-8")
    d = go(tmp_path / "out", recipe=str(recipe))
    assert pairs(d) == {("train/train 7", "val/val 4")}
    assert [s["count"] for s in d["splits"]] == [12, 12]


def test_a_data_set_of_the_annotation_pages(folders, tmp_path):
    store = AnnotationStore()
    p = store.create_project("p", [{"name": "ball"}])
    ds = store.create_dataset(p["id"], "d")
    store.add_files(ds["id"], sorted(folders["a"].iterdir()) + sorted(folders["b"].iterdir()))
    items = store.list_items(ds["id"], limit=100)["items"]
    store.set_status([it["id"] for it in items if "/a/" in Path(it["path"]).as_posix()], "done")
    d = go(tmp_path / "out", dataset=ds["id"], suggest=4)
    assert d["splits"] == [{"name": "labelled", "count": 24, "pool": False},
                           {"name": "unlabelled", "count": 14, "pool": True}]
    assert len(d["groups"]) == 4
    chosen = [d["items"][s["item"]] for s in d["suggested"]]
    ids = {it["id"]: it["name"] for it in items}
    assert len(chosen) == 4 and all(ids[c["item"]] == c["key"] and "copy" not in c["key"] for c in chosen)


def test_with_the_features_of_a_model(folders, cls_trained, tmp_path):
    from cvlib.analysis.evaluating import model_of

    m = jobs.model_in(model_of(str(cls_trained[0]))).model_dump()
    d = go(tmp_path / "out", folders=[str(folders["a"]), str(folders["b"])], model=m)
    assert d["features"]["node"] and d["features"]["dims"] == 512
    assert len(d["groups"]) == 4  # copies come from the pixels all the same
    here = next(i for i, it in enumerate(d["items"]) if it["key"] == "copy same.png")
    assert d["items"][d["neighbours"][here][0]]["key"] == "00.png"
    with pytest.raises(AnalysisError, match="part"):
        go(tmp_path / "o2", folders=[str(folders["a"])], model=m, node="no_such_part")


def test_numbers_that_are_no_pictures_must_be_nearly_equal():
    rng = np.random.default_rng(0)
    pose = rng.normal(size=(2, 17, 8)).astype(np.float32)
    near = pose + 0.15 * rng.normal(size=pose.shape).astype(np.float32)
    items = [explore.Item(str(i), "train", a) for i, a in enumerate((pose, near, pose.copy(), pose * 0 + 1))]
    groups, _, blank = explore.groups_of(items, 0.95)
    assert groups == [[0, 2]] and blank == [3]


def test_a_chain_of_small_steps_is_no_single_group():
    a = np.linspace(0, 1, 40)
    x = np.stack([np.cos(a), np.sin(a)], 1)
    small = [np.concatenate([v, -v]).astype(np.float32) for v in x]
    groups, close, _ = explore.groups_of([explore.Item(str(i), "t", s) for i, s in enumerate(small)], 0.98)
    assert len(groups) > 1 and sum(map(len, groups)) <= 40
    assert all(s >= 0.98 for s in close.values())


@pytest.mark.parametrize("spec, message", [
    ({}, "only one"), ({"folders": ["/nowhere"]}, "no folder"), ({"recipe": "none.yaml"}, "no recipe"),
    ({"dataset": 7}, "no data set 7"), ({"folders": ["."], "pool": "."}, "found twice"),
    ({"folders": ["."], "like": "none.png"}, "no picture"), ({"folders": ["."], "node": "x"}, "node"),
    ({"folders": ["."], "set": ["a=1"]}, "no.* is named"), ({"folders": ["."], "same": 2}, "same"),
    ({"folders": ["."], "features": "clip"}, "features")])
def test_what_is_refused(spec, message, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(AnalysisError, match=message):
        go(tmp_path / "out", **spec)


def test_command(folders, tmp_path, capsys):
    out = tmp_path / "out"
    a, b, new = (str(folders[k]) for k in ("a", "b", "new"))
    (folders["a"] / "broken.jpg").write_text("no picture")
    assert main(["analyze", "explore", a, b, "--pool", new, "--suggest", "2", "--limit", "30", "--workers", "0",
                 "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "spread evenly" in text and "worth labelling next" in text and "broken.jpg" in text
    assert main(["analyze", "explore", str(tmp_path / "none"), "--out", str(out)]) == 2
    with torch.no_grad():
        assert main(["analyze", "explore", a, "--workers", "0", "--out", str(out)]) == 0

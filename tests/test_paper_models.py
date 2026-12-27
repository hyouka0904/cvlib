"""Paper baselines and the tools that compare them: ImageNet ResNets, dilated-ResNet segmenters, test-time averaging,
COCO's top-down keypoint protocol, trial runs, the leaderboard of every task and its batch queue."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml

from cvlib.api import detector_from_recipe
from cvlib.core.config import load_recipe
from cvlib.data.transforms import center_crop

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "configs" / "recipes"


def paper():
    return yaml.safe_load((ROOT / "benchmarks" / "paper.yaml").read_text(encoding="utf-8"))


def test_every_paper_entry_names_an_existing_recipe_source_and_protocol():
    from cvlib.tasks import TASKS
    from cvlib.weights.download import SOURCES

    data = paper()
    for m in data["models"]:
        recipe = load_recipe(RECIPES / f"{m['recipe']}.yaml")
        assert m["weights"] in SOURCES, m
        task = m.get("task", "detect")
        assert task in data["protocols"] and task in TASKS
        assert yaml.safe_load(Path(recipe["model"]).read_text(encoding="utf-8")).get("task", "detect") == task, m
    assert len({m["recipe"] for m in data["models"]}) == len(data["models"])


def test_center_crop_ratio_and_interpolation():
    img = np.random.default_rng(0).integers(0, 255, (300, 400, 3), np.uint8)
    out = center_crop(img, (224, 224), crop_ratio=1.0, interpolation="bicubic")[0]
    from PIL import Image

    want = np.asarray(Image.fromarray(img).resize((299, 224), Image.Resampling.BICUBIC))
    assert out.shape == (224, 224, 3)
    assert np.abs(out.astype(int) - want[:, (299 - 224) // 2:][:, :224].astype(int)).mean() < 12
    a = center_crop(img, (224, 224), crop_ratio=0.5)[0]
    assert a.shape == (224, 224, 3) and not np.array_equal(a, center_crop(img, (224, 224), crop_ratio=0.95)[0])


def test_class_name_files():
    from cvlib.data.names import ade20k_classes, imagenet_classes

    names = imagenet_classes()
    assert len(names) == 1000 and names[0] == ("n01440764", "tench") and names == sorted(names)
    ade = ade20k_classes()
    assert len(set(ade)) == 150 and ade[0] == "wall" and ade[12] == "person"
    assert [c["name"] for c in load_recipe(RECIPES / "deeplabv3_r50_ade20k.yaml")["classes"]] == ade


@pytest.mark.parametrize("name", ["fcn_r101_voc", "deeplabv3_r50_ade20k"])
def test_dilated_segmenter_trains_with_an_auxiliary_loss(name):
    recipe = load_recipe(RECIPES / f"{name}.yaml")
    recipe["num_classes"] = 5
    det = detector_from_recipe(recipe)
    x = torch.rand(2, 3, 64, 96) * 255
    det.train()
    out = det.model(det.normalize(x))
    assert [tuple(o.shape) for o in out] == [(2, 5, 64, 96)] * 2
    target = [{"mask": torch.randint(0, 5, (64, 96))} for _ in range(2)]
    both = det.criterion(out, target)
    main = det.criterion(out[0], target)
    total = lambda d: float(d["loss"].detach())  # noqa: E731
    assert total(both) > total(main) > 0
    det.eval()
    with torch.no_grad():
        assert tuple(det.model(det.normalize(x)).shape) == (2, 5, 64, 96)


def test_dilation_keeps_the_resolution_and_weight_names():
    a = detector_from_recipe({**load_recipe(RECIPES / "fcn_r101_voc.yaml"), "num_classes": 21}, with_criterion=False)
    convs = {n: m for n, m in a.model.named_modules() if isinstance(m, torch.nn.Conv2d)}
    dil = {m.dilation[0] for n, m in convs.items() if ".res5." in n and m.kernel_size == (3, 3)}
    assert dil == {2, 4}  # the first block of a stage uses half of its dilation


def test_segment_logits_average_scales_and_mirrored_images():
    from cvlib.engine.segment import segment_logits, test_time_settings

    class Net:
        def normalize(self, x):
            return x / 255

        def model(self, x):  # symmetric: a per-pixel function
            return torch.cat([x[:, :1] * 3, -x[:, :1]], 1)

    x = torch.rand(1, 3, 32, 48) * 255
    one = segment_logits(Net(), x).softmax(1)
    assert torch.allclose(segment_logits(Net(), x, (1.0,), True).exp(), one, atol=1e-5)
    multi = segment_logits(Net(), x, (0.5, 1.0, 2.0), True).exp()
    assert multi.shape == one.shape and torch.allclose(multi.sum(1), torch.ones(1, 32, 48), atol=1e-4)
    assert test_time_settings({}) == {"scales": (1.0,), "flip": False}
    with pytest.raises(ValueError, match="scales"):
        test_time_settings({"eval": {"scales": [9]}})


def test_seg_dataset_script(tmp_path):
    voc, ade = tmp_path / "voc", tmp_path / "ade"
    for d in ("JPEGImages", "SegmentationClass", "ImageSets/Segmentation"):
        (voc / d).mkdir(parents=True)
    img = np.zeros((4, 4, 3), np.uint8)
    cv2.imwrite(str(voc / "JPEGImages/a.jpg"), img)
    cv2.imwrite(str(voc / "SegmentationClass/a.png"), np.array([[0, 1, 20, 255]] * 4, np.uint8))
    (voc / "ImageSets/Segmentation/val.txt").write_text("a\nmissing\n")
    for d in ("images", "annotations"):
        (ade / d / "validation").mkdir(parents=True)
    cv2.imwrite(str(ade / "images/validation/b.jpg"), img)
    cv2.imwrite(str(ade / "annotations/validation/b.png"), np.array([[0, 1, 150, 7]] * 4, np.uint8))
    for kind, src, n, row in (("voc", voc, 21, [1, 2, 21, 0]), ("ade20k", ade, 150, [0, 1, 150, 7])):
        out = tmp_path / f"out_{kind}"
        script = str(ROOT / "scripts/seg_dataset.py")
        subprocess.run([sys.executable, script, kind, str(src), str(out), "--splits", "val"], check=True,
                       capture_output=True)
        data = json.loads((out / "val.json").read_text())
        assert len(data["images"]) == 1 and len(data["categories"]) == n
        mask = cv2.imread(str(out / data["images"][0]["mask_file"]), cv2.IMREAD_UNCHANGED)
        assert mask[0].tolist() == row


# ---------------------------------------------------------------------------- keypoints


class FakePose:
    """Returns the ground truth moved by ``off`` pixels, and one low-confidence joint."""

    def __init__(self, skeleton, gt, off=0.0):
        self.skeleton, self.gt, self.off = skeleton, gt, off

    def predict(self, image, boxes, flip=False):
        assert flip
        out = []
        for b in boxes:
            k = np.asarray(self.gt[min(range(len(self.gt)), key=lambda i: abs(self.gt[i][0][0] - b[0]))], float).copy()
            k[:, :2] += self.off
            k[:, 2] = 0.9
            out.append(k)
        return out


def coco_people(tmp_path):
    from cvlib.data.keypoints import Skeleton

    sk = Skeleton.from_dict(load_recipe(RECIPES / "simplepose_r18_coco.yaml")["skeleton"])
    rng = np.random.default_rng(0)
    gts = [np.concatenate([rng.uniform(x, x + 60, (17, 1)), rng.uniform(20, 180, (17, 1)), np.full((17, 1), 2)], 1)
           for x in (10, 200)]
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((200, 300, 3), np.uint8))
    anns = [{"id": i + 1, "image_id": 1, "category_id": 1, "bbox": [x, 20, 60, 160], "area": 5000, "iscrowd": 0,
             "keypoints": g.reshape(-1).tolist(), "num_keypoints": 17} for i, (g, x) in enumerate(zip(gts, (10, 200)))]
    data = {"images": [{"id": 1, "file_name": "a.png", "width": 300, "height": 200}], "annotations": anns,
            "categories": [{"id": 1, "name": "person", "keypoints": sk.keypoints}]}
    (tmp_path / "k.json").write_text(json.dumps(data))
    return sk, gts, tmp_path / "k.json", data


def test_coco_topdown_protocol_scores_detections_and_drops_duplicates(tmp_path):
    from cvlib.engine.keypoint import evaluate_coco_topdown

    sk, gts, ann, _ = coco_people(tmp_path)
    boxes = [{"image_id": 1, "category_id": 1, "bbox": [x, 20, 60, 160], "score": s}
             for x, s in ((10, 0.9), (11, 0.6), (200, 0.8))]
    m, res = evaluate_coco_topdown(FakePose(sk, gts), ann, tmp_path, boxes)
    assert m["OKS_AP"] == pytest.approx(1.0) and len(res) == 2  # the second box of person 1 gives the same pose
    m, _ = evaluate_coco_topdown(FakePose(sk, gts), ann, tmp_path, boxes[:2])
    assert m["OKS_AR"] == pytest.approx(0.5)  # a person without a box is a miss
    m, res = evaluate_coco_topdown(FakePose(sk, gts), ann, tmp_path, [])
    assert m["OKS_AP"] == 0 and res == []


def test_flip_test_swaps_sides_and_undoes_the_shift():
    from cvlib.engine.keypoint import predict_crops

    class Net(torch.nn.Module):
        """Heatmaps = the first channel of the image at stride 4, once per keypoint pair."""

        def __init__(self, shift):
            super().__init__()
            self.postprocess = type("P", (), {"shift": shift})()

        def normalize(self, x):
            return x

        def model(self, x):  # keypoint 0 = channel 0, keypoint 1 = channel 1; mirrored images swap their meaning
            h = x[:, :2, 2::4, 2::4]
            return h if x[0, 2, 0, 0] < x[0, 2, 0, -1] else h[:, [1, 0]]

    x = torch.zeros(1, 3, 64, 64)
    x[0, 2] = torch.linspace(0, 1, 64)
    x[0, 0, 20:24, 8:12] = 1
    x[0, 1, 40:44, 48:52] = 1
    _, a, _ = predict_crops(Net(0.0), x, torch.device("cpu"))
    _, b, conf = predict_crops(Net(0.0), x, torch.device("cpu"), flip_pairs=[(0, 1)])
    assert np.allclose(a, b) and np.allclose(conf, 1)


def test_keypoint_evaluation_applies_the_postprocess_shift():
    """predict_crops ignored postprocess.shift: every point of the official human models was 2.75 px off."""
    from cvlib.engine.keypoint import predict_crops

    recipe = load_recipe(RECIPES / "simplepose_r18_coco.yaml")
    recipe["num_keypoints"] = 17
    x = torch.rand(1, 3, 256, 192) * 255
    det = detector_from_recipe(recipe, with_criterion=False).eval()
    _, moved, _ = predict_crops(det, x, torch.device("cpu"))
    det.postprocess.shift = 0.0
    _, plain, _ = predict_crops(det, x, torch.device("cpu"))
    assert np.allclose(moved - plain, -2.75)


# ---------------------------------------------------------------------------- leaderboard


def record(path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"kind": "eval", **kw}))


def test_leaderboard_uses_each_tasks_own_protocol(tmp_path):
    from cvlib.catalog import leaderboard

    pf = ROOT / "benchmarks" / "paper.yaml"
    res = tmp_path / "results"
    record(res / "a.json", recipe="resnet50_imagenet.yaml", dataset="val", images=50000, metrics={"top1": 0.803})
    record(res / "b.json", recipe="resnet18_imagenet.yaml", dataset="val", images=100, metrics={"top1": 0.9})
    record(res / "c.json", recipe="fcn_r101_voc.yaml", dataset="val", images=1449, metrics={"mIoU": 0.9})
    kpt = {"recipe": "simplepose_r18_coco.yaml", "dataset": "person_keypoints_val2017", "images": 5000}
    record(res / "d.json", **kpt, metrics={"OKS_AP": 0.75})  # boxes of the ground truth: another protocol
    rows = {r["recipe"]: r for r in leaderboard(res, pf)}
    assert rows["resnet50_imagenet"]["measured"] == 80.3 and rows["resnet50_imagenet"]["verified"]
    assert rows["resnet18_imagenet"]["measured"] is None and rows["resnet18_imagenet"]["trial"]["images"] == 100
    assert rows["fcn_r101_voc"]["measured"] is None  # published on a hidden test set
    assert rows["simplepose_r18_coco"]["measured"] is None
    record(res / "d.json", **kpt, metrics={"OKS_AP": 0.68}, protocol="coco")
    assert {r["recipe"]: r for r in leaderboard(res, pf)}["simplepose_r18_coco"]["verified"]


def test_job_results_reach_the_leaderboard(tmp_path):
    from types import SimpleNamespace

    from cvlib.catalog import job_records

    def job(i, **kw):
        d = tmp_path / str(i)
        record(d / "result.json", recipe="yolox_s_coco.yaml", metrics={"AP": 0.4})
        return SimpleNamespace(**{"id": i, "kind": "eval", "status": "done", "overrides": [], "work_dir": str(d),
                                  "recipe": str(RECIPES / "yolox_s_coco.yaml"), **kw})

    jobs = [job(1), job(2, status="failed"), job(3, overrides=["data.img_size=320"]),
            job(4, overrides=["data.num_workers=0"]), job(5, kind="train"), job(6, recipe=str(tmp_path / "x.yaml"))]
    assert [r["_job"] for r in job_records(jobs)] == [1, 4]


def test_queue_evaluations_of_several_models(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from cvlib.scheduler.scheduler import SchedulerConfig
    from cvlib.server.app import ServerConfig, create_app

    home = tmp_path / "home"
    monkeypatch.setenv("CVLIB_HOME", str(home))
    coco = home / "datasets" / "coco"
    (coco / "annotations").mkdir(parents=True)
    (coco / "val2017").mkdir()
    (coco / "annotations" / "instances_val2017.json").write_text("{}")
    (coco / "annotations" / "person_keypoints_val2017.json").write_text(json.dumps(coco_people(coco)[3]))
    cfg = ServerConfig(db=str(tmp_path / "s.db"), scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"),
                       run_scheduler=False, static_dir=tmp_path / "none")
    with TestClient(create_app(cfg)) as c:
        body = {"recipes": ["yolox_s_coco", "simplepose_r18_coco", "resnet18_imagenet"], "limit": 7}
        r = c.post("/api/leaderboard/run", json=body)
        assert r.status_code == 201, r.text
        jobs, errors = r.json()["jobs"], r.json()["errors"]
        assert [j["kind"] for j in jobs] == ["eval", "eval"], errors
        assert [e["recipe"] for e in errors] == ["resnet18_imagenet"] and "validation data" in errors[0]["error"]
        a, b = (j["extra_args"] for j in jobs)
        assert a == ["--weights", "yolox_s", "--limit", "7"]
        det = b[b.index("--det-recipe") + 1]
        assert Path(det).is_file() and b[-2:] == ["--limit", "7"]
        r = c.post("/api/leaderboard/run", json={"recipes": ["resnet18_imagenet"], "kind": "bench"})
        assert [j["kind"] for j in r.json()["jobs"]] == ["bench"]  # speed needs no data
        assert c.post("/api/leaderboard/run", json={"recipes": ["nope"]}).status_code == 422
        assert c.post("/api/leaderboard/run", json={"recipes": []}).status_code == 422


def test_eval_limit_takes_images_from_the_whole_set(tmp_path, capsys):
    from cvlib.cli.main import main
    from cvlib.evaluation import _limited

    subset, n = _limited(list(range(10)), 3)
    assert n == 3 and [subset[i] for i in range(3)] == [0, 3, 6]
    assert _limited([1, 2], None) == ([1, 2], 2) and _limited([1, 2], 9) == ([1, 2], 2)
    assert main(["eval", str(RECIPES / "yolox_s_coco.yaml"), "--weights", "x", "--limit", "0"]) == 2

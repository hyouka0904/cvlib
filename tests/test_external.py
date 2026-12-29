"""Models from outside cvlib: their predictions and ONNX files get the scores cvlib gives, wrong files are refused."""

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from conftest import CLS_SMOKE, KPT_SMOKE, ROOT, SEG_SMOKE, cls_sets, kpt_sets, seg_sets

from cvlib.cli.main import main
from cvlib.external import ExternalError
from cvlib.external.run import check, evaluate, make_record
from cvlib.external.spec import TASKS, dump_spec, load_spec, parse_spec, template

DET_SMOKE = ROOT / "configs" / "recipes" / "yolox_seg_synthetic_smoke.yaml"


# ---------------------------------------------------------------------------- the same model, inside and outside
def _record(path: Path) -> dict:
    return json.loads((path / "result.json").read_text(encoding="utf-8"))


def _same_scores(tmp_path, recipe, weights, sets, options, task, file, ranked=True):
    """``cvlib eval``, its predictions through ``cvlib external``, and the exported file through ONNX Runtime.
    ``ranked=False``: the scores are too close together for the same order in another runtime."""
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    data = [] if not sets else ["--set", *sets]
    assert main(["eval", str(recipe), "--weights", str(weights), "--device", "cpu", "--workers", "0", "--predictions",
                 str(tmp_path / file), "--save", str(tmp_path / "a" / "result.json"), *data]) == 0
    inside = _record(tmp_path / "a")
    common = ["--task", task, *options]
    assert main(["external", "run", str(tmp_path / file), *common, "--save", str(tmp_path / "b" / "result.json")]) == 0
    assert main(["export", str(recipe), "--weights", str(weights), "-o", str(tmp_path / "m.onnx"), *data]) == 0
    assert main(["external", "run", str(tmp_path / "m.onnx"), *common, "--save", str(tmp_path / "c" / "result.json")
                 ]) == 0
    for name in "bc":
        rec = _record(tmp_path / name)
        assert rec["external"]["from"] == {"b": "predictions", "c": "onnx"}[name] and rec["recipe"] is None
        assert rec["images"] == inside["images"] and rec["dataset"] == inside["dataset"]
        for k, v in inside["metrics"].items():
            if k != "val_loss" and (ranked or name == "b"):
                limit = 0.02 if "px" in k else 1e-5 if name == "b" else 1e-3  # predictions are written rounded
                assert rec["metrics"][k] == pytest.approx(v, abs=limit), (name, k)
    speed = _record(tmp_path / "c")["speed"]
    assert speed["latency_ms"] >= speed["model_ms"] > 0
    return inside


def test_classifier_scores_are_the_same(tmp_path, cls_trained, synthetic_cls):
    inside = _same_scores(tmp_path, CLS_SMOKE, cls_trained[0] / "best.pt", cls_sets(synthetic_cls),
                          ["--ann", str(synthetic_cls / "val.json"), "--images", str(synthetic_cls)], "classify",
                          "p.json")
    assert (tmp_path / "b" / "classification.json").is_file() and 0 < inside["metrics"]["top1"] <= 1


def test_segmenter_scores_are_the_same(tmp_path, seg_trained, synthetic_seg):
    inside = _same_scores(tmp_path, SEG_SMOKE, seg_trained[0] / "best.pt", seg_sets(synthetic_seg),
                          ["--ann", str(synthetic_seg / "val.json")], "semantic_seg", "masks")
    assert inside["metrics"]["mIoU"] > 0.1
    report = json.loads((tmp_path / "c" / "segmentation.json").read_text(encoding="utf-8"))
    assert (tmp_path / "c" / report["samples"][0]["pred_file"]).is_file()


def test_keypoint_scores_are_the_same(tmp_path, kpt_trained, synthetic_kpt):
    inside = _same_scores(tmp_path, KPT_SMOKE, kpt_trained[0] / "best.pt", kpt_sets(synthetic_kpt),
                          ["--ann", str(synthetic_kpt / "val.json")], "keypoint", "p.json")
    assert inside["metrics"]["PCK"] > 0.1 and inside["instances"] > inside["images"]


@pytest.fixture(scope="module")
def det_trained(synthetic_dataset, tmp_path_factory):
    from cvlib.core.config import load_recipe
    from cvlib.engine.trainer import Trainer

    work = tmp_path_factory.mktemp("det_run")
    Trainer(load_recipe(DET_SMOKE, [*det_sets(synthetic_dataset), "schedule.epochs=1", "train.batch=6"]), work,
            device="cpu").train()
    return work


def det_sets(data: Path) -> list[str]:
    return [f"data.{s}.{k}={v}" for s in ("train", "val")
            for k, v in (("ann_file", data / f"{s}.json"), ("img_dir", data / s))] + [
                "data.img_size=128", "postprocess.score_thr=0"]


def test_detector_scores_are_the_same(tmp_path, det_trained, synthetic_dataset, capsys):
    """Every detection of an instance segmentation model, not only the summary."""
    d = synthetic_dataset
    _same_scores(tmp_path, DET_SMOKE, det_trained / "best.pt", det_sets(d),
                 ["--ann", str(d / "val.json"), "--images", str(d / "val")], "instance_seg", "p.json", ranked=False)
    from cvlib.external.evalset import EvalSet
    from cvlib.external.run import _imread, open_model

    inside = json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))["results"]
    ev = EvalSet(parse_spec(det_spec(d, onnx=str(tmp_path / "m.onnx"), task="instance_seg"), tmp_path))
    model = open_model(ev, "cpu")
    for i, _, path in ev.images[:2]:
        want = [r for r in inside if r["image_id"] == i]
        got = model.detect(_imread(path), i)
        assert len(want) == len(got) > 0
        same = 0
        for r in want:
            same += any(r["category_id"] == g["category_id"] and abs(r["score"] - g["score"]) < 1e-4
                        and np.abs(np.subtract(r["bbox"], g["bbox"])).max() < 0.02 for g in got)
        assert same >= 0.9 * len(want)  # equal scores may be cut or suppressed in another order


def test_a_half_loaded_model_is_not_exported(tmp_path, det_trained, capsys):
    """The recipe names no class count and its data is not here: the head of 80 classes would stay random."""
    assert main(["export", str(DET_SMOKE), "--weights", str(det_trained / "best.pt"), "-o", str(tmp_path / "m.onnx"),
                 "--set", "data=null"]) != 0
    assert "do not fit the model with 80 classes" in capsys.readouterr().err


# ---------------------------------------------------------------------------- detections
def det_spec(data: Path, **more) -> dict:
    return {"task": "detect", "name": "m", "data": {"ann_file": str(data / "val.json"), "img_dir": str(data / "val")},
            **more}


@pytest.fixture(scope="module")
def det_data(synthetic_dataset, tmp_path_factory) -> Path:
    """The synthetic data without the images that show nothing."""
    folder = tmp_path_factory.mktemp("det")
    gt = json.loads((synthetic_dataset / "val.json").read_text(encoding="utf-8"))
    used = {a["image_id"] for a in gt["annotations"]}
    gt["images"] = [im for im in gt["images"] if im["id"] in used]
    (folder / "val.json").write_text(json.dumps(gt), encoding="utf-8")
    shutil.copytree(synthetic_dataset / "val", folder / "val")
    return folder


def perfect(data: Path) -> list[dict]:
    gt = json.loads((data / "val.json").read_text(encoding="utf-8"))
    return [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 0.9,
             "segmentation": a["segmentation"]} for a in gt["annotations"]]


def score(tmp_path: Path, spec: dict, content, name="r.json"):
    path = tmp_path / name
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return evaluate(parse_spec({**spec, "predictions": str(path)}, tmp_path))


def test_perfect_detections(tmp_path, det_data):
    rows, spec = perfect(det_data), det_spec(det_data)
    res = score(tmp_path, spec, rows)
    assert res.metrics["AP"] == pytest.approx(1) and res.images == 3 and res.empty == 0
    assert res.errors["ap50"] == pytest.approx(1)
    masks = score(tmp_path, {**spec, "task": "instance_seg"}, rows)  # polygons
    assert masks.metrics["mask_AP"] > 0.99
    # file names instead of ids, positions instead of category ids
    gt = json.loads((det_data / "val.json").read_text(encoding="utf-8"))
    names = {im["id"]: im["file_name"] for im in gt["images"]}
    order = {c["id"]: k for k, c in enumerate(sorted(gt["categories"], key=lambda c: c["id"]))}
    other = [{**{k: v for k, v in r.items() if k != "image_id"}, "file": f"/somewhere/val/{names[r['image_id']]}",
              "category_id": order[r["category_id"]]} for r in rows]
    assert score(tmp_path, {**spec, "labels": "index"}, other).metrics["AP"] == pytest.approx(1)
    # a model with its own class order and one class more
    classes = [None, *reversed([c["name"] for c in sorted(gt["categories"], key=lambda c: c["id"])])]
    n = len(order)
    turned = [{**r, "category_id": n - order[r["category_id"]]} for r in rows]
    extra = [{**turned[0], "category_id": 0, "score": 1.0}]
    assert score(tmp_path, {**spec, "classes": classes}, turned + extra).metrics["AP"] == pytest.approx(1)


def test_wrong_detections_are_refused(tmp_path, det_data):
    rows, spec = perfect(det_data), det_spec(det_data)
    first = rows[0]["image_id"]

    def refused(content, match, **more):
        with pytest.raises(ExternalError, match=match):
            score(tmp_path, {**spec, **more}, content)

    without = [r for r in rows if r["image_id"] != first]
    refused(without, "1 of 3 images have no prediction")
    refused({"results": without, "images": sorted({r["image_id"] for r in without})}, "covers 2 of 3 images")
    assert score(tmp_path, {**spec, "allow_empty": True}, without).empty == 1
    ids = sorted({r["image_id"] for r in rows})
    assert score(tmp_path, spec, {"results": without, "images": ids}).empty == 1
    refused([{**rows[0], "image_id": 999}, *rows], "not in the evaluation data: 999")
    refused([{**r, "category_id": r["category_id"] - 1} for r in rows], "labels: index")
    refused([{**rows[0], "category_id": 77}, *rows], "class numbers are not in the evaluation data: 77")
    refused([{**r, "bbox": [v / 128 for v in r["bbox"]]} for r in rows], "between 0 and 1")
    refused([{**rows[0], "score": float("nan")}], "score is nan")
    refused([{**rows[0], "score": 10**400}], "not a number")
    refused([{**rows[0], "bbox": [1, 2, 1e200, 3]}], "expected \\[x, y, width, height\\]")
    refused([{**rows[0], "segmentation": {"size": [1e999, 5], "counts": [1]}}], "size must be", task="instance_seg")
    refused([{**rows[0], "bbox": [1, 2, 3]}], "expected \\[x, y, width, height\\]")
    refused([{**rows[0], "bbox": [9, 9, -3, 2]}], "negative size")
    refused(rows, "no class 'x'|no class x", classes=["x"])
    refused("{not json", "not readable JSON")
    refused({"a": 1}, "expected a list of results")
    refused([1], "expected a mapping")
    refused([{k: v for k, v in rows[0].items() if k != "segmentation"}], "no segmentation", task="instance_seg")
    refused([{**rows[0], "segmentation": {"size": [5, 5], "counts": [25]}}], "the mask is 5x5", task="instance_seg")
    # text that is not a mask must not reach pycocotools
    for bad in ("zzzz~~~~", "\x01", "0", "PPPPPPPPPPPPPPPP"):
        refused([{**rows[0], "segmentation": {"size": [128, 128], "counts": bad}}], "counts", task="instance_seg")


def test_corners_given_as_sizes_are_noticed(tmp_path):
    rng = np.random.default_rng(0)
    images = [{"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 100} for i in range(1, 21)]
    boxes = [[float(x), float(y), 20.0, 20.0] for x, y in rng.uniform(40, 78, (20, 2))]
    data = {"images": images, "categories": [{"id": 1, "name": "a"}], "annotations": [
        {"id": i + 1, "image_id": i + 1, "category_id": 1, "bbox": b, "area": 400, "iscrowd": 0}
        for i, b in enumerate(boxes)]}
    (tmp_path / "val.json").write_text(json.dumps(data), encoding="utf-8")
    spec = {"task": "detect", "name": "m", "data": {"ann_file": str(tmp_path / "val.json")}}
    rows = [{"image_id": i + 1, "category_id": 1, "bbox": b, "score": 0.5} for i, b in enumerate(boxes)]
    assert score(tmp_path, spec, rows).metrics["AP"] == pytest.approx(1)
    with pytest.raises(ExternalError, match="corners"):
        score(tmp_path, spec, [{**r, "bbox": [b[0], b[1], b[0] + b[2], b[1] + b[3]]} for r, b in zip(rows, boxes)])


# ---------------------------------------------------------------------------- classes, masks, keypoints
def test_class_files(tmp_path, synthetic_cls):
    data = {"task": "classify", "name": "c", "data": {"ann_file": str(synthetic_cls / "val.json"),
                                                     "img_dir": str(synthetic_cls)}}
    gt = json.loads((synthetic_cls / "val.json").read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in gt["categories"]}
    files = {im["id"]: im["file_name"] for im in gt["images"]}
    truth = {files[a["image_id"]]: names[a["category_id"]] for a in gt["annotations"]}
    order = [names[i] for i in sorted(names)]

    def table(rows) -> str:
        out = tmp_path / "t.csv"
        with out.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        return out.read_text(encoding="utf-8")

    rows = [["file", "label"], *truth.items()]
    res = score(tmp_path, data, table(rows), "a.csv")
    assert res.metrics["top1"] == 1 and "top5" not in res.metrics
    turned = order[::-1]
    scores = [["file", *turned], *([f, *(0.8 if c == n else 0.1 for n in turned)] for f, c in truth.items())]
    assert score(tmp_path, data, table(scores), "a.csv").metrics["top1"] == 1
    assert score(tmp_path, data, dict(truth)).metrics["top1"] == 1
    as_index = [{"file": f, "label": order.index(c)} for f, c in truth.items()]
    assert score(tmp_path, {**data, "labels": "index"}, as_index).metrics["top1"] == 1
    for content, match in ((table(rows[:-1]), "1 of 9 images have no prediction"),
                           (table([*rows, ["nope.jpg", order[0]]]), "not in the evaluation data: nope.jpg"),
                           (table([*rows, rows[1]]), "a second prediction"),
                           (table([[*rows[0]], *([f, "zebra"] for f in truth)]), "not classes of the data: zebra"),
                           (table([["file", *turned[:-1]], *([f, 0, 1] for f in truth)]), "does not know the class"),
                           (table([["file", *turned], *([f, 0, "x", 1] for f in truth)]), "could not convert"),
                           (table([["a", "b"], [1, 2]]), "first line must name the columns")):
        with pytest.raises(ExternalError, match=match):
            score(tmp_path, data, content, "a.csv")
    with pytest.raises(ExternalError, match="labels: index"):
        score(tmp_path, data, as_index)


def test_mask_folders(tmp_path, synthetic_seg):
    from cvlib.data.segmentation import read_mask, write_mask

    gt = json.loads((synthetic_seg / "val.json").read_text(encoding="utf-8"))
    spec = {"task": "semantic_seg", "name": "s", "data": {"ann_file": str(synthetic_seg / "val.json")},
            "predictions": str(tmp_path / "m")}
    ids = sorted(c["id"] for c in gt["categories"])

    def write(change, name=lambda im: Path(im["file_name"]).stem):
        for im in gt["images"]:
            write_mask(tmp_path / "m" / f"{name(im)}.png", change(read_mask(synthetic_seg / im["mask_file"])))

    write(lambda m: np.where(m == 0, ids[0], m).astype(np.uint8))
    assert evaluate(parse_spec(spec, tmp_path)).metrics["mIoU"] == 1
    lut = np.zeros(256, np.uint8)
    lut[ids] = range(len(ids))
    write(lambda m: lut[m])
    with pytest.raises(ExternalError, match="labels: index"):
        evaluate(parse_spec(spec, tmp_path))
    assert evaluate(parse_spec({**spec, "labels": "index"}, tmp_path)).metrics["mIoU"] == 1
    write(lambda m: m[:-1])
    with pytest.raises(ExternalError, match="must have the image's size"):
        evaluate(parse_spec(spec, tmp_path))
    next((tmp_path / "m").glob("*.png")).unlink()
    with pytest.raises(ExternalError, match="1 of 6 images have no mask"):
        evaluate(parse_spec(spec, tmp_path))


def test_keypoint_files(tmp_path, synthetic_kpt):
    from cvlib.external.evalset import EvalSet

    spec = {"task": "keypoint", "name": "k", "data": {"ann_file": str(synthetic_kpt / "val.json")}}
    ev = EvalSet(parse_spec({**spec, "predictions": "x"}, tmp_path))
    rows = [{"ann_id": a, "keypoints": it["keypoints"].tolist()} for a, it in ev.instances.items()]
    assert score(tmp_path, spec, rows).metrics["PCK"] == 1
    lost = [{**rows[0], "keypoints": None}, *rows[1:]]
    assert score(tmp_path, spec, lost).metrics["PCK"] < 1
    for content, match in ((rows[1:], "labelled instances have no result"),
                           ([*rows, rows[0]], "a second result"),
                           ([{**rows[0], "ann_id": 10**6}, *rows], "no annotation"),
                           ([{**rows[0], "keypoints": [1, 2, 3]}, *rows], "skeleton has 5"),
                           ([*rows, {"image_id": 1, "keypoints": [0] * 15, "score": 1}], "some results have an ann_id"),
                           ([], "no results")):
        with pytest.raises(ExternalError, match=match):
            score(tmp_path, spec, content)


def test_coco_keypoint_results_are_scored_like_cvlib_does(tmp_path):
    """Results without ann_id: COCO keypoint AP over all persons, the protocol of the papers."""
    kp = [f"p{i}" for i in range(3)]
    data = {"images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
            "categories": [{"id": 1, "name": "person", "keypoints": kp, "skeleton": [], "sigmas": [0.05] * 3}],
            "annotations": [{"id": 5, "image_id": 1, "category_id": 1, "bbox": [10, 10, 50, 50], "area": 2500,
                             "iscrowd": 0, "num_keypoints": 3, "keypoints": [12, 12, 2, 40, 40, 2, 55, 20, 2]}]}
    (tmp_path / "v.json").write_text(json.dumps(data), encoding="utf-8")
    spec = {"task": "keypoint", "name": "k", "data": {"ann_file": str(tmp_path / "v.json")}}
    row = {"image_id": 1, "category_id": 1, "score": 0.9, "keypoints": [12, 12, 0.4, 40, 40, 0.4, 55, 20, 0.4]}
    res = score(tmp_path, spec, [row])
    assert res.metrics["OKS_AP"] == pytest.approx(1) and res.protocol == "coco"
    parsed = parse_spec({**spec, "predictions": str(tmp_path / "r.json")}, tmp_path)
    assert make_record(parsed, res)["metric"] == "OKS_AP"


# ---------------------------------------------------------------------------- foreign ONNX files
def _graph(tmp_path: Path, outputs: dict[str, np.ndarray], size=(64, 64), layout="nchw", more=()) -> str:
    """A file that ignores its image and gives fixed outputs."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    shape = [1, 3, *size] if layout == "nchw" else [1, *size, 3]
    zero = numpy_helper.from_array(np.array(0, np.float32), "zero")
    nodes = [helper.make_node("ReduceMean", ["images"], ["mean"], keepdims=0), helper.make_node("Mul", ["mean", "zero"],
                                                                                              ["none"])]
    init, outs = [zero], []
    for k, v in outputs.items():
        init.append(numpy_helper.from_array(v, f"c_{k}"))
        if v.dtype == np.float32:
            nodes.append(helper.make_node("Add", [f"c_{k}", "none"], [k]))
        else:
            nodes.append(helper.make_node("Identity", [f"c_{k}"], [k]))
        outs.append(helper.make_tensor_value_info(k, helper.np_dtype_to_tensor_dtype(v.dtype), v.shape))
    ins = [helper.make_tensor_value_info("images", TensorProto.FLOAT, shape),
           *(helper.make_tensor_value_info(n, TensorProto.INT64, [1, 2]) for n in more)]
    model = helper.make_model(helper.make_graph(nodes, "g", ins, outs, init),
                              opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    path = tmp_path / "f.onnx"
    onnx.save(model, str(path))
    return str(path)


@pytest.fixture
def one_image(tmp_path) -> dict:
    """A 200 x 100 image with two boxes; at 64 x 64 with centred padding the scale is 0.32 and the offset 16."""
    import cv2

    cv2.imwrite(str(tmp_path / "a.png"), np.full((100, 200, 3), 90, np.uint8))
    boxes = [[20, 10, 50, 40], [100, 30, 80, 60]]
    data = {"images": [{"id": 7, "file_name": "a.png", "width": 200, "height": 100}],
            "categories": [{"id": 3, "name": "cat"}, {"id": 8, "name": "dog"}],
            "annotations": [{"id": k, "image_id": 7, "category_id": c, "bbox": b, "area": b[2] * b[3], "iscrowd": 0,
                             "segmentation": [[b[0], b[1], b[0] + b[2], b[1], b[0] + b[2], b[1] + b[3], b[0],
                                               b[1] + b[3]]]}
                            for k, (b, c) in enumerate(zip(boxes, (3, 8)), 1)]}
    (tmp_path / "val.json").write_text(json.dumps(data), encoding="utf-8")
    corners = np.array([[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in boxes], np.float32) * 0.32
    corners += np.array([0, 16, 0, 16], np.float32)
    return {"spec": {"task": "detect", "name": "m", "data": {"ann_file": str(tmp_path / "val.json")}}, "xyxy": corners,
            "cxcywh": np.concatenate([(corners[:, :2] + corners[:, 2:]) / 2, corners[:, 2:] - corners[:, :2]], 1)}


def test_detection_output_formats(tmp_path, one_image):
    x, c = one_image["xyxy"], one_image["cxcywh"]
    p = np.array([[0.9, 0.1], [0.05, 0.8]], np.float32)
    logit = np.log(p / (1 - p))
    one = np.ones((2, 1), np.float32)
    cases = {
        "yolo": ({"o": np.concatenate([c, p], 1).T[None]}, {}),
        "yolo ": ({"o": np.concatenate([c, p], 1)[None]}, {"activation": "none"}),
        "yolo_obj": ({"o": np.concatenate([c, one, p], 1)[None]}, {}),
        "boxes_scores": ({"scores": p[None], "boxes": x[None]}, {}),
        "boxes_scores ": ({"boxes": x[None], "scores": p.T[None]}, {"boxes": "boxes"}),
        "detr": ({"pred_logits": logit[None], "pred_boxes": c[None] / 64}, {}),
        "boxes_scores_labels": ({"labels": np.array([[0, 1]]), "boxes": x[None], "scores": np.array([[.9, .8]])}, {}),
        "boxes_scores_labels ": ({"boxes": x, "labels": np.array([0, 1]), "scores": np.array([.9, .8])}, {}),
        "detections": ({"o": np.concatenate([x, [[.9, 0], [.8, 1]]], 1)[None].astype(np.float32)}, {}),
        "detections ": ({"o": np.concatenate([[[0], [0]], x, [[0, .9], [1, .8]]], 1).astype(np.float32)},
                        {"columns": [None, "x1", "y1", "x2", "y2", "class", "score"]}),
    }
    for fmt, (outputs, extra) in cases.items():
        outputs = {k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in outputs.items()}
        spec = {**one_image["spec"], "onnx": _graph(tmp_path, outputs), "input": {"resize": "letterbox_center"},
                "output": {"format": fmt.strip(), **extra}}
        res = evaluate(parse_spec(spec, tmp_path), device="cpu")
        assert res.metrics["AP50"] == pytest.approx(1), fmt
        assert res.metrics["AP"] > 0.9, fmt
        assert res.size["input"] == 64 and check(parse_spec(spec, tmp_path))["model"]["from_cvlib"] is False


def test_masks_of_a_foreign_model(tmp_path, one_image):
    """Prototype masks and whole-input masks land on the right pixels of the image."""
    x, c = one_image["xyxy"], one_image["cxcywh"]
    p = np.array([[0.9, 0.1], [0.05, 0.8]], np.float32)
    ys, xs = np.mgrid[0:64, 0:64] + 0.5
    full = np.stack([(xs > b[0]) & (xs < b[2]) & (ys > b[1]) & (ys < b[3]) for b in x]).astype(np.float32)
    protos = full.reshape(2, 16, 4, 16, 4).mean((2, 4)) * 20 - 10
    base = {**one_image["spec"], "task": "instance_seg", "input": {"resize": "letterbox_center"}}
    coef = np.eye(2, dtype=np.float32)
    out = {"o": np.concatenate([c, p, coef], 1).T[None].astype(np.float32), "protos": protos[None].astype(np.float32)}
    res = evaluate(parse_spec({**base, "onnx": _graph(tmp_path, out), "output": {"format": "yolo"}}, tmp_path))
    assert res.metrics["AP50"] == pytest.approx(1) and res.metrics["mask_AP50"] == pytest.approx(1)
    out = {"boxes": x, "labels": np.array([0, 1]), "scores": np.array([.9, .8], np.float32), "masks": full[:, None]}
    res = evaluate(parse_spec({**base, "onnx": _graph(tmp_path, out), "output": {"format": "boxes_scores_labels"}},
                              tmp_path))
    assert res.metrics["mask_AP"] > 0.8


def test_wrong_onnx_descriptions_are_explained(tmp_path, one_image):
    c, x = one_image["cxcywh"], one_image["xyxy"]
    p = np.array([[4.0, -2.0], [-3.0, 3.0]], np.float32)
    yolo = np.concatenate([c, p], 1).T[None].astype(np.float32)

    def refused(outputs, match, **more):
        inp = more.pop("input", {})
        spec = {**one_image["spec"], "onnx": _graph(tmp_path, outputs, **more.pop("graph", {})), "input": inp, **more}
        with pytest.raises(ExternalError, match=match):
            check(parse_spec(spec, tmp_path))

    refused({"o": yolo}, "output.activation")
    refused({"o": yolo}, "output.format yolo would fit", output={"format": "yolo_obj"}, classes=["cat", "dog"])
    refused({"o": yolo[:, :5]}, "does not hold 4 values and 2 classes")
    refused({"o": yolo}, "no output 'nope'", output={"boxes": "nope"})
    refused({"o": yolo}, "input.size is 32x32", input={"size": 32})
    refused({"o": yolo}, "layout nhwc", graph={"layout": "nhwc"})
    refused({"boxes": x, "labels": np.array([1, 2]), "scores": np.array([.9, .8], np.float32)}, "class numbers 2",
            output={"format": "boxes_scores_labels"})
    refused({"boxes": np.array(1, np.float32), "scores": p}, "needs an output with boxes",
            output={"format": "boxes_scores"})
    refused({"o": yolo}, "needs an output with boxes", output={"format": "boxes_scores"})
    with pytest.raises(ExternalError, match="was not written by 'cvlib export'"):
        check(parse_spec({**one_image["spec"], "onnx": _graph(tmp_path, {"o": yolo})}, tmp_path))
    (tmp_path / "bad.onnx").write_bytes(b"nothing")
    with pytest.raises(ExternalError, match="cannot be loaded"):
        check(parse_spec({**one_image["spec"], "onnx": "bad.onnx", "input": {}}, tmp_path))


def test_size_input_of_detr_models(tmp_path, one_image):
    out = {"labels": np.array([[0, 1]]), "boxes": one_image["xyxy"][None], "scores": np.array([[.9, .8]], np.float32)}
    spec = {**one_image["spec"], "onnx": _graph(tmp_path, out, more=["orig_target_sizes"]),
            "input": {"resize": "letterbox_center"}, "output": {"format": "boxes_scores_labels"}}
    assert evaluate(parse_spec(spec, tmp_path)).metrics["AP50"] == pytest.approx(1)


def test_foreign_classifier_and_segmenter(tmp_path):
    import cv2

    cv2.imwrite(str(tmp_path / "x.png"), np.zeros((40, 60, 3), np.uint8))
    for n in ("ant", "bee"):
        (tmp_path / "set" / n).mkdir(parents=True)
        cv2.imwrite(str(tmp_path / "set" / n / "1.png"), np.zeros((40, 60, 3), np.uint8))
    spec = {"task": "classify", "name": "c", "data": {"root": str(tmp_path / "set")}, "input": {}}
    out = {"o": np.array([[1.0, 9.0, 3.0]], np.float32)}
    res = evaluate(parse_spec({**spec, "onnx": _graph(tmp_path, out), "classes": ["bee", None, "ant"]}, tmp_path))
    assert res.metrics["top1"] == 0.5 and res.report["predictions"][0]["pred"] == 0  # ant, not the class it lacks
    with pytest.raises(ExternalError, match="gives 3 classes but the data has 2"):
        evaluate(parse_spec({**spec, "onnx": _graph(tmp_path, out)}, tmp_path))
    # segmentation: left half class 1, right half class 2, on a 40 x 60 image
    root = tmp_path / "seg"
    for d in ("images", "masks"):
        (root / d).mkdir(parents=True)
    mask = np.ones((40, 60), np.uint8)
    mask[:, 30:] = 2
    cv2.imwrite(str(root / "images" / "a.png"), np.zeros((40, 60, 3), np.uint8))
    cv2.imwrite(str(root / "masks" / "a.png"), mask)
    (root / "classes.json").write_text(json.dumps({"classes": [{"id": 1, "name": "l"}, {"id": 2, "name": "r"}]}),
                                       encoding="utf-8")
    seg = {"task": "semantic_seg", "name": "s", "data": {"root": str(root)}, "input": {}}
    half = np.zeros((1, 2, 16, 16), np.float32)
    half[0, 0, :, :8], half[0, 1, :, 8:] = 5, 5
    assert evaluate(parse_spec({**seg, "onnx": _graph(tmp_path, {"o": half})}, tmp_path)).metrics["mIoU"] == 1
    numbers = half.argmax(1).astype(np.int64)
    assert evaluate(parse_spec({**seg, "onnx": _graph(tmp_path, {"o": numbers})}, tmp_path)).metrics["mIoU"] == 1


def test_foreign_keypoint_formats(tmp_path):
    import cv2

    from cvlib.data.keypoints import crop_matrix, crop_region, transform_points

    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((100, 100, 3), np.uint8))
    gt = np.array([[30.0, 30.0], [60.0, 40.0]])
    data = {"images": [{"id": 1, "file_name": "a.png", "width": 100, "height": 100}],
            "categories": [{"id": 1, "name": "k", "keypoints": ["a", "b"], "skeleton": []}],
            "annotations": [{"id": 5, "image_id": 1, "category_id": 1, "bbox": [20, 20, 60, 40], "area": 2400,
                             "iscrowd": 0, "num_keypoints": 2, "keypoints": [30, 30, 2, 60, 40, 2]}]}
    (tmp_path / "v.json").write_text(json.dumps(data), encoding="utf-8")
    m = crop_matrix(crop_region([20, 20, 60, 40], 48 / 64), (48, 64))
    pts = transform_points(m, gt).astype(np.float32)
    ys, xs = np.mgrid[0:64, 0:48] + 0.5
    heat = np.stack([np.exp(-((xs - u) ** 2 + (ys - v) ** 2) / 8) for u, v in pts]).astype(np.float32)[None]
    sx = np.stack([np.exp(-((np.arange(96) / 2 - u) ** 2) / 8) for u, _ in pts]).astype(np.float32)[None]
    sy = np.stack([np.exp(-((np.arange(128) / 2 - v) ** 2) / 8) for _, v in pts]).astype(np.float32)[None]
    base = {"task": "keypoint", "name": "k", "data": {"ann_file": str(tmp_path / "v.json")}, "input": {}}
    for fmt, out, more in (("heatmap", {"o": heat}, {}), ("simcc", {"x": sx, "y": sy}, {}),
                           ("points", {"o": pts[None]}, {}),
                           ("points", {"o": pts[None] / np.array([48, 64], np.float32)}, {"coords": "normalized"})):
        spec = {**base, "onnx": _graph(tmp_path, out, (64, 48)), "output": {"format": fmt, **more}}
        res = evaluate(parse_spec(spec, tmp_path))
        assert res.metrics["mean_error_px"] < 1 and res.metrics["PCK@0.05"] == 1, fmt


# ---------------------------------------------------------------------------- description, records, jobs
def test_descriptions(tmp_path, capsys):
    for task in TASKS:
        for onnx in (False, True)[: 1 if task in ("novel_view", "shape") else 2]:
            path = tmp_path / "d.yaml"
            path.write_text(template(task, onnx), encoding="utf-8")
            spec = load_spec(path)
            assert spec.task == task and Path(spec.file).is_absolute()
            kept = tmp_path / "kept.yaml"
            kept.write_text(dump_spec(spec), encoding="utf-8")
            assert load_spec(kept) == spec
    assert main(["external", "template", "detect"]) == 0 and "predictions:" in capsys.readouterr().out
    good = {"task": "detect", "name": "m", "data": {"ann_file": "a.json"}, "predictions": "r.json"}
    for change, match in (({"onnx": "m.onnx"}, "either predictions"), ({"predictions": None}, "either predictions"),
                          ({"input": {"size": 0}}, "positive"), ({"colour": 1}, "colour: no such setting"),
                          ({"data": {}}, "ann_file"), ({"task": "x"}, "task"), ({"input": {}}, "do nothing for"),
                          ({"classes": ["a", "a"]}, "different names"),
                          ({"predictions": None, "onnx": "m", "output": {"format": "heatmap"}}, "does not exist for")):
        with pytest.raises(ExternalError, match=match):
            parse_spec({**good, **change}, tmp_path)
    with pytest.raises(ExternalError, match="mapping"):
        parse_spec([1], tmp_path)
    assert main(["external", "run", str(tmp_path / "none.json")]) == 2 and "--task" in capsys.readouterr().err
    assert main(["external", "run", str(tmp_path / "none.yaml")]) == 2 and "cannot read" in capsys.readouterr().err


def test_an_external_record_never_counts_as_a_reproduction(tmp_path):
    """Even with the paper's data set, size, metric and recipe name."""
    from cvlib import catalog
    from cvlib.engine.report import build_tables, load_records, save_record

    paper = ROOT / "benchmarks" / "paper.yaml"
    rec = {"kind": "eval", "name": "yolox_s", "recipe": "configs/recipes/yolox_s_coco.yaml", "weights": "x",
           "dataset": "instances_val2017", "images": 5000, "metrics": {"AP": 0.405}, "task": "detect", "metric": "AP"}
    save_record(tmp_path / "r" / "own.json", rec)
    row = next(r for r in catalog.leaderboard(tmp_path / "r", paper) if r["recipe"] == "yolox_s_coco")
    assert row["verified"]
    save_record(tmp_path / "r" / "own.json", {**rec, "external": {"from": "predictions"}})
    row = next(r for r in catalog.leaderboard(tmp_path / "r", paper) if r["recipe"] == "yolox_s_coco")
    assert row["measured"] is None and row["trial"] is None and not row["verified"]
    assert "yolox_s (external)" in build_tables(load_records([tmp_path / "r"]))
    assert catalog.external_records(tmp_path / "r", [])[0]["name"] == "yolox_s"


def test_external_jobs(tmp_path, det_data, monkeypatch):
    """Queued through the API, run by the scheduler, shown with the other experiments."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cvlib.compare import Results
    from cvlib.scheduler.scheduler import SchedulerConfig
    from cvlib.server import ServerConfig, create_app

    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    app = create_app(ServerConfig(db=str(tmp_path / "s.db"), run_scheduler=False, results_dir=tmp_path / "none",
                                  scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs")))
    (tmp_path / "r.json").write_text(json.dumps(perfect(det_data)), encoding="utf-8")
    spec = det_spec(det_data, predictions=str(tmp_path / "r.json"), name="other / model")
    with TestClient(app) as client:
        info = client.post("/api/external/check", json={"spec": spec}).json()
        assert info["images"] == 3 and info["metric"] == "AP"
        bad = client.post("/api/external", json={"spec": {**spec, "classes": ["x"]}})
        assert bad.status_code == 422 and "no class x" in bad.json()["detail"]
        assert not list((tmp_path / "home" / "external").glob("*.yaml"))  # a refused description is not kept
        assert client.post("/api/external", json={}).status_code == 422
        job = client.post("/api/external", json={"spec": spec}).json()
        assert job["kind"] == "external" and job["gpus"] == 0 and job["name"] == "other / model"
        again = client.post("/api/jobs", json={"recipe": job["recipe"], "kind": "external"})
        assert again.status_code == 201
        client.post(f"/api/jobs/{again.json()['id']}/cancel")
        sch = app.state.scheduler
        end = time.time() + 120
        while sch.get(job["id"]).status in ("queued", "running") and time.time() < end:
            sch.tick()
            time.sleep(0.1)
        done = client.get(f"/api/jobs/{job['id']}").json()
        assert done["status"] == "done" and done["task"] == "detect" and "result.json" in done["artifacts"]
        rows = client.get("/api/external").json()
        assert len(rows) == 1 and rows[0]["metrics"]["AP"] == pytest.approx(1) and rows[0]["_job"] == job["id"]
        assert client.get("/api/external/template?task=detect").text.startswith("task: detect")
        assert client.get("/api/external/template?task=cooking").status_code == 422
    row = Results(app.state.scheduler).rows([job["id"]])[0]
    assert row["external"] and row["value"] == pytest.approx(1) and row["paper"] is None and row["task"] == "detect"


def test_evaluation_data_to_choose_from(tmp_path, synthetic_dataset, monkeypatch):
    from cvlib import catalog
    from cvlib.external.jobs import data_sets
    from cvlib.scheduler import Scheduler
    from cvlib.scheduler.scheduler import SchedulerConfig

    recipe = tmp_path / "recipes" / "mine.yaml"
    recipe.parent.mkdir()
    d = synthetic_dataset
    recipe.write_text(yaml.safe_dump({"model": str(ROOT / "configs/models/yolox.yaml"), "data": {
        "val": {"ann_file": str(d / "val.json"), "img_dir": str(d / "val")}}}), encoding="utf-8")
    monkeypatch.setattr(catalog, "config_roots", lambda: {"user": tmp_path})
    sch = Scheduler(str(tmp_path / "s.db"), SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"))
    found = data_sets(sch.Session)
    assert [f["task"] for f in found] == ["detect"] and Path(found[0]["data"]["ann_file"]) == d / "val.json"

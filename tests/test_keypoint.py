"""Keypoint estimation core: skeletons, crop geometry, flip, targets / decoding, metrics, training, CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cvlib.data.keypoints import (
    TEMPLATES,
    KeypointDataset,
    KptConfig,
    KptTransform,
    Skeleton,
    SkeletonError,
    check_skeleton,
    compare_skeletons,
    crop_matrix,
    crop_region,
    decode_heatmaps,
    heatmap_targets,
    invert_affine,
    keypoint_errors,
    oks,
    oks_ap,
    pck_summary,
    scan_keypoints,
    transform_points,
    warp_crop,
)
from cvlib.engine.keypoint import keypoint_report, match_detections

KITE = Skeleton.from_dict(TEMPLATES["kite5"])


# ---------------------------------------------------------------------------- skeleton


def test_templates_valid_and_coco_flip_pairs():
    person = Skeleton.from_dict(TEMPLATES["coco_person"])
    assert person.num_keypoints == 17 and len(person.sigmas) == 17
    names = person.keypoints
    pairs = {(names[a], names[b]) for a, b in person.flip_pairs}
    assert ("left_eye", "right_eye") in pairs and ("left_ankle", "right_ankle") in pairs and len(pairs) == 8
    assert KITE.flip_index() == [0, 2, 1, 3, 4]


def test_category_round_trip_is_one_based():
    cat = KITE.to_category(3)
    assert cat["skeleton"][0] == [1, 2] and cat["flip_pairs"] == [[2, 3]]
    assert Skeleton.from_category(cat).to_dict() == {**KITE.to_dict(), "name": "kite"}


@pytest.mark.parametrize("bad, msg", [
    ({"keypoints": ["a", "a"]}, "repeat"),
    ({"keypoints": ["a", "b"], "edges": [[0, 2]]}, "outside"),
    ({"keypoints": ["a", "b", "c"], "flip_pairs": [[0, 1], [1, 2]]}, "two flip pairs"),
    ({"keypoints": ["a", "b"], "sigmas": [0.1]}, "sigmas"),
    ({"keypoints": []}, "at least one"),
])
def test_invalid_skeletons(bad, msg):
    with pytest.raises(SkeletonError, match=msg):
        Skeleton.from_dict(bad)


def test_category_edge_out_of_range_names_one_based():
    with pytest.raises(SkeletonError, match="1..2"):
        Skeleton.from_category({"name": "x", "keypoints": ["a", "b"], "skeleton": [[0, 1]]})


def test_compare_skeletons_names_the_difference():
    a = KITE
    errors, _ = compare_skeletons(a, Skeleton(["top", "left", "right", "bottom"]), "the model", "the project")
    assert errors and "lacks centre" in errors[0]
    reordered = Skeleton(["top", "right", "left", "bottom", "centre"], flip_pairs=[[1, 2]])
    errors, _ = compare_skeletons(a, reordered)
    assert "another order" in errors[0] and "left is #1 vs #2" in errors[0]
    errors, _ = compare_skeletons(a, Skeleton(a.keypoints, a.edges, [], None))
    assert "flip pairs differ" in errors[0] and "left↔right" in errors[0]
    errors, warnings = compare_skeletons(a, Skeleton(a.keypoints, [[0, 1]], a.flip_pairs))
    assert not errors and "edges" in warnings[0]
    with pytest.raises(SkeletonError):
        check_skeleton(a, Skeleton(["x"]))


# ---------------------------------------------------------------------------- geometry


def test_crop_region_keeps_aspect_and_centre():
    cx, cy, w, h = crop_region([10, 20, 40, 20], aspect=0.75, padding=1.25)
    assert (cx, cy) == (30, 30) and w == pytest.approx(50) and w / h == pytest.approx(0.75)


@pytest.mark.parametrize("rot, flip", [(0, False), (25, False), (0, True), (-40, True)])
def test_crop_round_trip_exact(rot, flip):
    m = crop_matrix((83.3, -12.0, 70.0, 93.3), (48, 64), rot, flip)
    pts = np.array([[0.0, 0.0], [199.5, 99.25], [-30.0, 300.0]])
    assert np.allclose(transform_points(invert_affine(m), transform_points(m, pts)), pts)


def test_crop_maps_box_to_input_and_pixels_align():
    # a box whose padded region equals the image: the warp must be the identity (no half-pixel drift)
    img = np.random.default_rng(0).integers(0, 255, (40, 40, 3)).astype(np.uint8)
    m = crop_matrix(crop_region([4, 4, 32, 32], 1.0, 1.25), (40, 40))
    assert np.allclose(m, [[1, 0, 0], [0, 1, 0]])
    assert np.array_equal(warp_crop(img, m, (40, 40)), img)
    # a 2x upscale: pixel (3, 5) of the image (centre 3.5, 5.5) lands at input centre (7, 11)
    m2 = crop_matrix((10.0, 10.0, 20.0, 20.0), (40, 40))
    assert np.allclose(transform_points(m2, [[3.5, 5.5]]), [[7.0, 11.0]])


def test_box_outside_image_and_non_square_map_back():
    """A box partly outside a 100x200 image: crop, then map an input point back."""
    img = np.zeros((100, 200, 3), np.uint8)
    img[95:100, 0:5] = 255  # bright corner
    box = [-20.0, 80.0, 40.0, 40.0]
    m = crop_matrix(crop_region(box, 48 / 64, 1.25), (48, 64))
    crop = warp_crop(img, m, (48, 64))
    assert crop.shape == (64, 48, 3)
    p = transform_points(m, [[2.5, 97.5]])[0]  # centre of the bright block
    assert crop[int(p[1]), int(p[0])].max() > 200
    assert np.allclose(transform_points(invert_affine(m), [p]), [[2.5, 97.5]])


def test_flip_swaps_left_and_right():
    cfg = KptConfig((32, 32), 1.0, 1.0)
    inst = {"bbox": [0, 0, 32, 32], "keypoints": np.array(
        [[18, 2, 2], [6, 10, 2], [26, 14, 1], [18, 30, 2], [16, 16, 0]], np.float32)}
    t = KptTransform(cfg, KITE, (8, 8), train=True, scale=(1, 1), rot=0, rot_prob=0, shift=0, hflip=1.0, hsv=False)
    _, target, meta = t(np.zeros((32, 32, 3), np.uint8), inst)
    heat = target["heatmaps"]
    # after the flip the image-left point (old "right" at (26, 14) -> (6, 14)) is the new "left" (index 1)
    pts, _ = decode_heatmaps(heat[None], 4.0)
    assert np.allclose(pts[0, 1], [6, 14]) and np.allclose(pts[0, 2], [26, 10]) and np.allclose(pts[0, 0], [14, 2])
    # visibilities follow the swap: index 1 now carries the old right point's v=1 (weight 1 with use_occluded)
    assert target["weights"].tolist() == [1, 1, 1, 1, 0]
    assert meta["matrix"][0, 0] < 0


def test_occluded_points_follow_use_occluded():
    inst = {"bbox": [0, 0, 32, 32], "keypoints": np.array(
        [[16, 2, 2], [6, 12, 1], [28, 14, 2], [16, 30, 0], [16, 16, 2]], np.float32)}
    for use, expect in ((True, [1, 1, 1, 0, 1]), (False, [1, 0, 1, 0, 1])):
        t = KptTransform(KptConfig((32, 32), 1.0, 1.0, use), KITE, (8, 8))
        assert t(np.zeros((32, 32, 3), np.uint8), inst)[1]["weights"].tolist() == expect


def test_targets_and_decode_round_trip():
    pts = np.array([[10.0, 6.0], [3.0, 29.0], [40.0, 4.0]])  # the last one is outside a 32x32 input
    heat, w = heatmap_targets(pts, np.ones(3), (8, 8), 4.0, 1.0)
    assert w.tolist() == [1, 1, 0] and heat[2].max() == 0
    dec, conf = decode_heatmaps(heat[None, :2], 4.0)
    assert np.abs(dec[0] - pts[:2]).max() <= 1.0 and conf[0].min() > 0.9


# ---------------------------------------------------------------------------- metrics


def test_pck_hand_computed():
    gt = np.array([[0, 0, 2], [10, 0, 2], [0, 10, 1], [5, 5, 0]], np.float64)
    pred = np.array([[1, 0], [10, 3], [0, 10], [50, 50]], np.float64)
    e = keypoint_errors(pred, gt)
    assert e[:3].tolist() == [1.0, 3.0, 0.0] and np.isnan(e[3])
    # normaliser 20 (box 20x10): thr 0.1 -> 2 px: points 0 and 2 pass, 1 fails -> 2/3
    pck, per, counted = pck_summary(e[None], np.array([20.0]), 0.1)
    assert pck == pytest.approx(2 / 3) and per == [1.0, 0.0, 1.0, None] and counted == [1, 1, 1, 0]
    e2 = keypoint_errors(pred, gt, use_occluded=False)
    assert pck_summary(e2[None], np.array([20.0]), 0.1)[0] == pytest.approx(0.5)


def test_report_hand_computed_with_miss():
    sk = Skeleton(["a", "b"], sigmas=[0.1, 0.1])
    inst = [
        {"image_id": 1, "ann_id": 1, "bbox": [0, 0, 10, 10], "gt": np.array([[1, 1, 2], [5, 5, 2]]),
         "pred": np.array([[1.5, 1, 0.9], [9, 5, 0.8]])},  # errors 0.5 (ok) and 4 (> 1)
        {"image_id": 2, "ann_id": 2, "bbox": [0, 0, 20, 10], "gt": np.array([[2, 2, 1], [0, 0, 0]]),
         "pred": None},  # no detection: its one counted point is a miss
    ]
    r = keypoint_report(inst, sk, 0.1, box_source="detections")
    assert r["metrics"]["PCK"] == pytest.approx(1 / 3)
    assert r["metrics"]["PCK_visible"] == pytest.approx(1 / 2)
    assert r["metrics"]["mean_error_px"] == pytest.approx(2.25)
    assert r["per_keypoint"][0]["PCK"] == 0.5 and r["per_keypoint"][1]["PCK"] == 0.0
    assert r["box_source"] == "detections" and r["samples"][1]["misses"] == 1
    assert r["oks"]["keypoints"] == ["a", "b"] and "OKS_AP" in r["metrics"]
    # without sigmas no OKS
    assert "OKS_AP" not in keypoint_report(inst, Skeleton(["a", "b"]), 0.1)["metrics"]


def test_oks_known_values_and_ap():
    gt = np.array([[0, 0, 2], [10, 0, 2]], np.float64)
    assert oks(gt[:, :2], gt, 100, [0.1, 0.1]) == pytest.approx(1.0)
    # d^2 = 1, var = (0.2)^2, area 100: exp(-1 / 0.04 / 100 / 2) = exp(-0.125)
    v = oks(np.array([[1.0, 0], [10, 0]]), gt, 100, [0.1, 0.1])
    assert v == pytest.approx((np.exp(-0.125) + 1) / 2, rel=1e-6)
    perfect = [{"image_id": i, "gt": gt, "bbox": [0, 0, 10, 10], "pred": np.c_[gt[:, :2], [1, 1]], "score": 1.0}
               for i in range(3)]
    assert oks_ap(perfect, [0.1, 0.1])["OKS_AP"] == pytest.approx(1.0)


def test_scan_counts_instances():
    data = {"categories": [KITE.to_category(1)], "images": [{"id": 1, "file_name": "a.png"}], "annotations": [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5], "keypoints": [1, 1, 2] * 5},
        {"id": 2, "image_id": 1, "category_id": 1, "bbox": [], "keypoints": [1, 1, 2] * 5},
        {"id": 3, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5], "keypoints": [0, 0, 0] * 5},
        {"id": 4, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5], "keypoints": [1, 1, 2] * 4},
        {"id": 5, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5], "keypoints": [1, 1, 1] * 5},
    ]}
    st, items = scan_keypoints(data, KITE)
    assert (st.usable, st.no_box, st.no_keypoints, st.wrong_length) == (2, 1, 1, 1)
    st2, _ = scan_keypoints(data, KITE, use_occluded=False)
    assert st2.usable == 1 and st2.no_keypoints == 2


def test_scan_skips_annotations_of_unknown_images(tmp_path):
    """An annotation whose image_id is not in the file is left out and counted, not a crash when loading."""
    import cv2

    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((40, 40, 3), np.uint8))
    data = {"categories": [KITE.to_category(1)], "images": [{"id": 1, "file_name": "a.png"}], "annotations": [
        {"id": 1, "image_id": 99, "category_id": 1, "bbox": [0, 0, 5, 5], "keypoints": [1, 1, 2] * 5},
        {"id": 2, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5], "keypoints": [1, 1, 2] * 5}]}
    (tmp_path / "x.json").write_text(json.dumps(data))
    ds = KeypointDataset(tmp_path / "x.json")
    assert len(ds) == 1 and ds.skipped["no_image"] == 1 and ds.scan.examples["no_image"] == ["99"]
    assert ds.load(0)[1]["ann_id"] == 2


def test_cli_boxes_leave_out_degenerate_and_crowd(tmp_path, capsys):
    from cvlib.cli.main import _load_boxes

    f = tmp_path / "b.json"
    f.write_text(json.dumps({"a.png": [[0, 0, 10, 10], [0, 0, 0, 10], [0, 0, float("nan"), 4]]}))
    assert _load_boxes(str(f)) == {"a.png": [[0.0, 0.0, 10.0, 10.0]]}
    assert "2 box(es)" in capsys.readouterr().err
    f.write_text(json.dumps({"images": [{"id": 1, "file_name": "d/a.png"}], "annotations": [
        {"image_id": 1, "bbox": [0, 0, 5, 5]}, {"image_id": 1, "bbox": [0, 0, 9, 9], "iscrowd": 1},
        {"image_id": 7, "bbox": [0, 0, 5, 5]}]}))
    assert _load_boxes(str(f)) == {"a.png": [[0.0, 0.0, 5.0, 5.0]]}


def _gt_file(tmp_path, anns):
    f = tmp_path / "gt.json"
    f.write_text(json.dumps({"images": [{"id": 1}], "categories": [KITE.to_category(1), {"id": 2, "name": "car"}],
                             "annotations": anns}))
    return f


def test_match_detections(tmp_path):
    f = _gt_file(tmp_path, [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
                            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [50, 50, 10, 10]}])
    got = match_detections(f, [{"image_id": 1, "bbox": [1, 1, 10, 10], "score": 0.9},
                               {"image_id": 1, "bbox": [0, 0, 10, 10], "score": 0.5}])
    assert got == {1: [1.0, 1.0, 10.0, 10.0], 2: None}


def test_match_detections_ignores_other_categories_and_crowd(tmp_path):
    """Another category's box or a crowd region listed first must not use up the keypoint instance's detection,
    and a detection of another category is not a keypoint box."""
    f = _gt_file(tmp_path, [{"id": 5, "image_id": 1, "category_id": 2, "bbox": [0, 0, 20, 20]},
                            {"id": 6, "image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "iscrowd": 1},
                            {"id": 7, "image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20]}])
    dets = [{"image_id": 1, "category_id": 2, "bbox": [0, 0, 20, 20], "score": 0.99},
            {"image_id": 1, "category_id": 1, "bbox": [1, 0, 20, 20], "score": 0.8}]
    assert match_detections(f, dets) == {7: [1.0, 0.0, 20.0, 20.0]}
    # a detector with its own class numbering (no result uses id 1): every detection is a candidate
    assert match_detections(f, [dict(d, category_id=0) for d in dets]) == {7: [0.0, 0.0, 20.0, 20.0]}


# ---------------------------------------------------------------------------- model / training

KPT_SMOKE = Path(__file__).resolve().parents[1] / "configs" / "recipes" / "resnet18_kpt_synthetic_smoke.yaml"


def kpt_sets(data: Path) -> list[str]:
    return [f"data.train.ann_file={data / 'train.json'}", f"data.val.ann_file={data / 'val.json'}"]



def test_head_shapes_and_criterion():
    from cvlib.api import detector_from_recipe
    from cvlib.core.config import load_recipe

    recipe = load_recipe(KPT_SMOKE)
    recipe["num_keypoints"] = 5
    det = detector_from_recipe(recipe)
    heat = det.model(torch.zeros(2, 3, 64, 48))
    assert heat.shape == (2, 5, 16, 12)
    tgt = [{"heatmaps": torch.zeros(5, 16, 12), "weights": torch.tensor([1.0, 1, 0, 0, 0])}] * 2
    loss = det.criterion(heat, tgt)["loss"]
    loss.backward()
    zero = det.criterion(heat.detach(), [{"heatmaps": torch.zeros(5, 16, 12), "weights": torch.zeros(5)}] * 2)
    assert float(zero["loss"]) == 0.0


def test_training_learns_and_saves_skeleton(kpt_trained):
    work, metrics = kpt_trained
    assert metrics["PCK"] > 0.5, metrics
    ckpt = torch.load(work / "best.pt", map_location="cpu", weights_only=True)
    assert ckpt["task"] == "keypoint" and ckpt["skeleton"]["keypoints"] == KITE.keypoints
    assert ckpt["keypoint_config"]["input_size"] == [64, 64]
    rep = json.loads((work / "keypoints.json").read_text())
    assert rep["box_source"] == "gt" and rep["per_keypoint"][1]["name"] == "left" and rep["samples"]
    assert rep["pck_rule"]["norm"].startswith("max(w, h)")


def test_predictor_multi_instance_maps_to_image(kpt_trained, synthetic_kpt):
    """Each box's keypoints land inside (or near) that box in original pixels, in input order."""
    import cv2

    from cvlib.engine.predictor import KeypointPredictor

    work, _ = kpt_trained
    pred = KeypointPredictor(KPT_SMOKE, str(work / "best.pt"), device="cpu")
    data = json.loads((synthetic_kpt / "val.json").read_text())
    by_img: dict = {}
    for a in data["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    image_id, anns = max(by_img.items(), key=lambda kv: len(kv[1]))
    assert len(anns) >= 2
    im = next(i for i in data["images"] if i["id"] == image_id)
    img = cv2.imread(str(synthetic_kpt / im["file_name"]))
    out = pred.predict(img, [a["bbox"] for a in anns] + [[-30, -30, 20, 20]])
    assert len(out) == len(anns) + 1
    for a, k in zip(anns, out):
        x, y, w, h = a["bbox"]
        centre = k[4]
        assert x - w * 0.3 <= centre[0] <= x + w * 1.3 and y - h * 0.3 <= centre[1] <= y + h * 1.3
        assert ((k[:, 2] >= 0) & (k[:, 2] <= 1)).all()


def test_predictor_refuses_other_skeleton(kpt_trained):
    from cvlib.engine.predictor import KeypointPredictor

    with pytest.raises(SkeletonError, match="lacks"):
        KeypointPredictor(KPT_SMOKE, str(kpt_trained[0] / "best.pt"), device="cpu",
                          expected_skeleton=Skeleton(["top", "left"]))


def test_recipe_checks_report_skeleton_and_instances(synthetic_kpt, tmp_path):
    from cvlib.core.config import load_recipe
    from cvlib.tasks import check_recipe

    recipe = load_recipe(KPT_SMOKE, kpt_sets(synthetic_kpt))
    errs, warns = check_recipe(recipe, "train", scan_limit=None)
    assert not errs, errs
    recipe["skeleton"] = Skeleton(["a", "b"]).to_dict()
    errs, _ = check_recipe(recipe, "train", scan_limit=None)
    assert any("keypoints of the recipe" in e for e in errs)
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"task": "keypoint", "categories": [KITE.to_category()], "images": [],
                                 "annotations": []}))
    recipe = load_recipe(KPT_SMOKE, [f"data.train.ann_file={empty}", f"data.val.ann_file={empty}"])
    errs, _ = check_recipe(recipe, "train", scan_limit=None)
    assert any("no usable instance" in e for e in errs)


def test_cli_eval_predict(kpt_trained, synthetic_kpt, tmp_path):
    from cvlib.cli.main import main

    w = str(kpt_trained[0] / "best.pt")
    sets = [f"data.val.ann_file={synthetic_kpt / 'val.json'}"]
    assert main(["eval", str(KPT_SMOKE), "--weights", w, "--device", "cpu", "--save", str(tmp_path / "r.json"),
                 "--set", *sets]) == 0
    rep = json.loads((tmp_path / "keypoints.json").read_text())
    assert rep["box_source"] == "gt"
    # detection boxes: give the GT boxes as detections except one -> one miss
    data = json.loads((synthetic_kpt / "val.json").read_text())
    dets = [{"image_id": a["image_id"], "bbox": a["bbox"], "score": 1.0} for a in data["annotations"][1:]]
    (tmp_path / "dets.json").write_text(json.dumps(dets))
    assert main(["eval", str(KPT_SMOKE), "--weights", w, "--device", "cpu", "--save", str(tmp_path / "d" / "r.json"),
                 "--det-boxes", str(tmp_path / "dets.json"), "--set", *sets]) == 0
    rep2 = json.loads((tmp_path / "d" / "keypoints.json").read_text())
    assert rep2["box_source"] == "detections" and rep2["detections"]["matched"] == len(dets)
    assert sum(s["misses"] for s in rep2["samples"]) == 1
    img = synthetic_kpt / data["images"][0]["file_name"]
    assert main(["predict", str(KPT_SMOKE), str(img), "--weights", w, "--boxes", str(synthetic_kpt / "val.json"),
                 "--output", str(tmp_path / "o.png"), "--save", str(tmp_path / "p.json"), "--device", "cpu"]) == 0
    out = json.loads((tmp_path / "p.json").read_text())
    n = sum(1 for a in data["annotations"] if a["image_id"] == data["images"][0]["id"])
    assert len(out["results"][0]["instances"]) == n and (tmp_path / "o.png").is_file()
    assert main(["predict", str(KPT_SMOKE), str(img), "--weights", w, "--device", "cpu"]) == 2


def test_decode_heatmaps_shifts_towards_the_higher_neighbour():
    """The vectorised decoder against the rule written out per keypoint (borders get no shift)."""
    rng = np.random.default_rng(0)
    heat = rng.random((6, 5, 7, 9)).astype(np.float32)
    heat[0, 0, 0, 0] = heat[0, 1, 6, 8] = heat[0, 2, 0, 4] = heat[0, 3, 3, 0] = 2.0  # corners and edges
    pts, conf = decode_heatmaps(heat, 4.0)
    assert pts.dtype == np.float64 and conf.max() <= 1.0
    for b in range(6):
        for j in range(5):
            hm = heat[b, j]
            y, x = np.unravel_index(hm.argmax(), hm.shape)
            u, v = float(x), float(y)
            if 0 < x < 8:
                u += 0.25 * np.sign(hm[y, x + 1] - hm[y, x - 1])
            if 0 < y < 6:
                v += 0.25 * np.sign(hm[y + 1, x] - hm[y - 1, x])
            assert pts[b, j].tolist() == [(u + 0.5) * 4, (v + 0.5) * 4]

"""Scenes: reading cameras, the check, splits and snapshots, 3-D files, the metrics and what is scored with them."""

from __future__ import annotations

import copy
import json
import struct
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from cvlib.cli.main import main
from cvlib.external import ExternalError
from cvlib.external.run import check as check_external
from cvlib.external.run import evaluate, make_record
from cvlib.external.spec import parse_spec, template
from cvlib.scene import SceneError, colmap
from cvlib.scene import estimate as E
from cvlib.scene import image_metrics as M
from cvlib.scene import scene as S
from cvlib.scene.cameras import GL, Camera
from cvlib.scene.check import check, overlay
from cvlib.scene.practice import practice
from cvlib.scene.shape_metrics import Protocol, compare
from cvlib.scene.shapes import Shape, load_shape, write_ply
from cvlib.scene.synthetic import _texture, make, mesh
from cvlib.scene.viewer import pack


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("made")
    s = make(folder, 24, k=(-0.08, 0.02, 0.001, -0.001))
    for v in s.views:  # what COLMAP would have seen
        uv, z = s.camera(v).project(v.to_camera(s.points))
        ok = (z > 0) & (uv >= 0).all(1) & (uv[:, 0] < 200) & (uv[:, 1] < 150)
        v.xy, v.point = uv[ok], np.flatnonzero(ok)
    return s


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def apart(a, b, points) -> float:
    """The largest distance in pixels between the places of the points in two scenes."""
    assert [Path(v.name).name for v in a.views] == [Path(v.name).name for v in b.views]
    return max(np.nanmax(np.abs(a.camera(v).project(v.to_camera(points))[0]
                                - b.camera(w).project(w.to_camera(points))[0]))
               for v, w in zip(a.views, b.views))


# ---------------------------------------------------------------------------- cameras
def test_two_formats_give_the_same_cameras(made, home, tmp_path):
    a, b = tmp_path / "colmap", tmp_path / "json"
    S.export(made, a)
    S.export(made, b, "transforms")
    x, y = S.import_scene(a, "x"), S.import_scene(b, "y")
    assert apart(x, y, made.points) < 0.01 and apart(x, made, made.points) < 0.01
    assert len(x.points) == len(y.points) == len(made.points)
    assert [v.split for v in x.views] == ["test" if i % 8 == 0 else "train" for i in range(24)]
    assert (b / "transforms.json").is_file() and x.views[0].xy is not None


def test_binary_files_of_colmap(made, home, tmp_path):
    """Written here by the format's description, not by the reader's own code."""
    out = tmp_path / "bin"
    S.export(made, out)
    folder, c = out / "sparse" / "0", made.cameras[0]
    (folder / "cameras.bin").write_bytes(struct.pack("<QiiQQ", 1, 1, 4, c.width, c.height)
                                         + struct.pack("<8d", c.fx, c.fy, c.cx, c.cy, *c.k[:4]))
    data = struct.pack("<Q", len(made.views))
    from cvlib.scene.cameras import rot_to_quat

    for i, v in enumerate(made.views, 1):
        data += struct.pack("<i4d3di", i, *rot_to_quat(v.R), *v.t, 1) + v.name.encode() + b"\0" + struct.pack("<Q", 0)
    (folder / "images.bin").write_bytes(data)
    (folder / "points3D.bin").write_bytes(struct.pack("<Q", 1) + struct.pack("<Q3d3BdQ", 7, 1, 2, 3, 9, 8, 7, 0.5, 0))
    for f in folder.glob("*.txt"):
        f.unlink()
    s = S.read_source(out)
    assert apart(s, made, made.points) < 1e-6 and s.points.tolist() == [[1, 2, 3]] and s.colors.tolist() == [[9, 8, 7]]
    (folder / "images.bin").write_bytes(data[:-30])
    with pytest.raises(SceneError, match="images.bin"):
        S.read_source(out)


def test_what_is_wrong_with_a_source_is_named(made, home, tmp_path):
    out = tmp_path / "a"
    S.export(made, out)
    text = (out / "sparse/0/cameras.txt").read_text()
    (out / "sparse/0/cameras.txt").write_text(text.replace("OPENCV", "FOV"))
    with pytest.raises(SceneError, match=r"FOV") as e:
        S.read_source(out)
    assert "cameras.txt" in str(e.value)
    (out / "sparse/0/cameras.txt").write_text(text)
    (out / "images" / made.views[3].name).unlink()
    with pytest.raises(SceneError, match=made.views[3].name):
        S.read_source(out)
    with pytest.raises(SceneError, match="neither"):
        S.read_source(tmp_path)
    js = tmp_path / "b"
    S.export(made, js, "transforms")
    d = json.loads((js / "transforms.json").read_text())
    (js / "transforms.json").write_text(json.dumps({**d, "camera_model": "EQUIRECTANGULAR"}))
    with pytest.raises(SceneError, match="EQUIRECTANGULAR"):
        S.read_source(js)


def test_smaller_photos_get_a_scaled_camera(made, home, tmp_path):
    out = tmp_path / "half"
    S.export(made, out)
    for f in (out / "images").iterdir():
        cv2.imwrite(str(f), cv2.resize(cv2.imread(str(f)), (100, 75), interpolation=cv2.INTER_AREA))
    s = S.read_source(out)
    assert s.cameras[0].width == 100 and abs(s.cameras[0].fx - made.cameras[0].fx / 2) < 1e-9
    assert "scaled" in s.notes[0]
    cv2.imwrite(str(out / "images" / made.views[0].name), np.zeros((100, 75, 3), np.uint8))
    with pytest.raises(SceneError, match="turned"):
        S.read_source(out)


def test_distortion_goes_there_and_back():
    xy = np.random.default_rng(0).uniform(-0.5, 0.5, (500, 2))
    for c in (Camera(200, 150, 210, 205, 101, 74, (-0.2, 0.05, 0.002, -0.001)),
              Camera(200, 150, 110, 110, 100, 75, (0.05, -0.01, 0.002, 0.001), True)):
        uv, _ = c.project(np.column_stack([xy, np.ones(500)]))
        assert np.abs(c.unproject(uv) - xy).max() < 1e-6


# ---------------------------------------------------------------------------- the check
def test_the_check_finds_wrong_cameras(made):
    s = copy.deepcopy(made)
    assert check(s)["verdict"] == "ok"
    s.points = s.points[:0]
    for v in s.views:
        v.xy = v.point = None
    assert check(s)["verdict"] == "ok"
    turned = copy.deepcopy(s)
    for v in turned.views:
        v.R, v.t = GL @ v.R, GL @ v.t
    r = check(turned)
    assert r["verdict"] == "bad" and any("ax" in a for a in r["advice"])
    half = copy.deepcopy(s)
    c = half.cameras[0]
    half.cameras = [replace(c, fx=c.fx / 2, fy=c.fy / 2, cx=c.cx / 2, cy=c.cy / 2)]
    assert check(half)["verdict"] == "bad"
    assert overlay(made, made.views[0]).shape == (150, 200, 3)


# ---------------------------------------------------------------------------- splits and snapshots
def test_a_snapshot_keeps_the_split(home):
    s = practice()
    a = S.snapshot(S.load("practice"))
    again = S.snapshot(S.load("practice"))
    assert a.hash == again.hash and a.file == again.file
    S.set_split(s, test=[s.views[1].name], unused=[s.views[2].name])
    s.save(s.file.parent)
    b = S.snapshot(S.load("practice"))
    assert b.hash != a.hash and [len(b.split(k)) for k in S.SPLITS] == [22, 1, 1]
    assert [v.name for v in S.load(a.file).split("test")] == [v.name for v in a.views[::8]]
    assert not {v.name for v in a.split("test")} & {v.name for v in a.split("train")}
    assert not S.changed_photos(a)
    cv2.imwrite(a.views[0].file, np.zeros((150, 200, 3), np.uint8))
    assert S.changed_photos(a) == [a.views[0].name]
    for every in (1, -2):
        with pytest.raises(SceneError):
            S.set_split(s, every)
    with pytest.raises(SceneError, match="nobody"):
        S.set_split(s, test=["nobody"])
    S.delete("practice")
    assert S.list_scenes() == []


def test_export_without_distortion(made, tmp_path):
    out = S.export(made, tmp_path / "flat", undistort=True)
    m = colmap.read(out / "sparse/0")
    assert not m.cameras[0].distorted and (out / "test.txt").exists()
    with pytest.raises(SceneError, match="not empty"):
        S.export(made, out)


def test_frames_of_a_video(tmp_path):
    w = cv2.VideoWriter(str(tmp_path / "v.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    rng = np.random.default_rng(0)
    for i in range(30):  # every third frame is sharp
        img = rng.integers(0, 255, (48, 64, 3), np.uint8)
        w.write(img if i % 3 == 1 else cv2.GaussianBlur(img, (0, 0), 3))
    w.release()
    files = S.extract_frames(tmp_path / "v.avi", tmp_path / "f", 10)
    assert len(files) == 10 and min(cv2.imread(str(f)).std() for f in files) > 40


# ---------------------------------------------------------------------------- COLMAP
def test_progress_from_the_log_of_colmap():
    assert E._progress("features", "Processed file [6/24]", 24) == 0.25
    assert E._progress("matching", "Matching block [2/2, 1/2]", 24) == 0.75
    assert E._progress("cameras", "Registering image #5 (12)", 24) == 0.5
    assert E._progress("cameras", "Registering image #5 (num_reg_frames=12)", 24) == 0.5
    assert E._progress("features", "Elapsed time", 24) is None


def test_without_colmap_it_says_how_to_get_it(home, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(E, "program", lambda: None)
    assert main(["scene", "colmap"]) == 0 and "pycolmap" in capsys.readouterr().out
    assert main(["scene", "estimate", str(tmp_path)]) == 2 and "install" in capsys.readouterr().err
    assert main(["scene", "practice"]) == 0 and main(["scene", "check", "practice"]) == 0


def test_an_estimate_becomes_a_scene(made, home, tmp_path, monkeypatch):
    """COLMAP is replaced by a program that finds the right answer."""
    import sys

    photos = Path(made.views[0].file).parent
    S.export(made, tmp_path / "answer")
    copy_it = ("import shutil, sys; print('Registering image #1 (12)'); "
               "shutil.copytree(sys.argv[1], sys.argv[2] + '/0')")
    monkeypatch.setattr(E, "program", lambda: ("colmap", "colmap"))
    monkeypatch.setattr(E, "_commands", lambda kind, exe, db, images, sparse, *a: [
        ("cameras", [sys.executable, "-c", copy_it, str(tmp_path / "answer/sparse/0"), str(sparse)])])
    seen = []
    spec = E.parse({"source": str(photos), "name": "found", "every": 6})
    s = E.run(spec, tmp_path / "out", progress=E.writer(tmp_path / "out", lambda share, text: seen.append(share)))
    assert s.name == "found" and len(s.views) == 24 and len(s.split("test")) == 4 and seen[-1] == 1.0
    assert '"progress": 1.0' in (tmp_path / "out/metrics.jsonl").read_text()
    assert E.run(spec, tmp_path / "out").name == "found-2"  # nothing is lost when the name was taken meanwhile
    monkeypatch.setattr(E, "_commands", lambda *a: [("cameras", [sys.executable, "-c", "print('no luck'); exit(3)"])])
    with pytest.raises(SceneError, match="no luck"):
        E.run(spec, tmp_path / "out2")


# ---------------------------------------------------------------------------- 3-D files
def test_files_that_were_written_can_be_read(tmp_path):
    m = mesh()
    m.colors = np.random.default_rng(0).integers(0, 255, (len(m.vertices), 3)).astype(np.uint8)
    write_ply(tmp_path / "a.ply", m)
    a = load_shape(tmp_path / "a.ply")
    assert a.kind == "mesh" and np.allclose(a.vertices, m.vertices) and np.array_equal(a.faces, m.faces)
    assert np.array_equal(a.colors, m.colors)
    (tmp_path / "q.obj").write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1/1 2/2 3/3 4/4\nf -4 -3 -2\n")
    q = load_shape(tmp_path / "q.obj")
    assert q.faces.tolist() == [[0, 1, 2], [0, 2, 3], [0, 1, 2]]
    xyz, idx = np.eye(3, dtype="<f4").tobytes(), np.array([0, 1, 2], "<u2").tobytes() + b"\0\0"
    doc = json.dumps({"asset": {"version": "2.0"}, "scenes": [{"nodes": [0]}], "scene": 0,
                      "nodes": [{"mesh": 0, "translation": [0, 0, 5]}],
                      "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
                      "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                                    {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}],
                      "bufferViews": [{"buffer": 0, "byteLength": 36},
                                      {"buffer": 0, "byteOffset": 36, "byteLength": 6}],
                      "buffers": [{"byteLength": 44}]}).encode()
    doc += b" " * (-len(doc) % 4)
    glb = struct.pack("<II", len(doc), 0x4E4F534A) + doc + struct.pack("<II", 44, 0x004E4942) + xyz + idx
    (tmp_path / "t.glb").write_bytes(b"glTF" + struct.pack("<II", 2, 12 + len(glb)) + glb)
    assert load_shape(tmp_path / "t.glb").vertices[:, 2].tolist() == [5, 5, 6]
    for cut in (0, 10, 40, 80, 120):
        (tmp_path / "bad.glb").write_bytes((tmp_path / "t.glb").read_bytes()[:cut])
        (tmp_path / "bad.ply").write_bytes((tmp_path / "a.ply").read_bytes()[:cut])
        for f in ("bad.glb", "bad.ply"):
            with pytest.raises(SceneError, match=f):
                load_shape(tmp_path / f)


def splat_file(path: Path, n: int = 50) -> None:
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1",
             "rot_2", "rot_3"]
    a = np.zeros((n, len(names)), "<f4")
    a[:, 0], a[:, 7:10], a[:, 10] = np.arange(n), np.log([1.0, 2.0, 3.0]), 2.0
    path.write_bytes(("ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n"
                      + "".join(f"property float {k}\n" for k in names) + "end_header\n").encode() + a.tobytes())


def unpack(data: bytes):
    assert data[:4] == b"CVS1"
    n = int.from_bytes(data[4:8], "little")
    head = json.loads(data[8:8 + n])
    return head, {k: np.frombuffer(data, "<" + t, size, 8 + n + at) for k, (t, at, size) in head["arrays"].items()}


def test_what_the_viewer_gets(tmp_path):
    splat_file(tmp_path / "s.ply")
    s = load_shape(tmp_path / "s.ply")
    assert s.kind == "splats"
    head, a = unpack(pack(s))
    assert head["kind"] == "splats" and head["count"] == 50 and a["color"].reshape(-1, 4)[0].tolist() == [128, 128,
                                                                                                          128, 128]
    assert np.allclose(a["covariance"].reshape(-1, 6)[0], [1, 0, 0, 4, 0, 9], atol=1e-5)  # turned by nothing
    head, a = unpack(pack(s, 10))
    assert (head["count"], head["total"], head["shown"]) == (10, 50, "part") and len(a["position"]) == 30
    head, a = unpack(pack(mesh()))
    assert head["shown"] == "all" and len(a["index"]) == 3 * len(mesh().faces)
    head, a = unpack(pack(mesh(), 20))
    assert head["shown"] == "surface points" and head["count"] == 20 and head["total"] == len(mesh().faces)


# ---------------------------------------------------------------------------- metrics
def test_picture_metrics_equal_public_ones():
    """References: scikit-image 0.26 (data_range=255, Gaussian weights) and the package lpips 0.1.4, both networks with
    the same made-up weights."""
    a = (_texture(1)[:96, :128] * 255).astype(np.uint8)
    b = np.roll(a, 2, 1)
    b[20:50, 30:70] = 255 - b[20:50, 30:70]
    x, y = (torch.from_numpy(t.copy()).permute(2, 0, 1)[None].double() / 255 for t in (a, b))
    assert float(M.psnr(x, y)) == pytest.approx(16.229838141395447, abs=1e-6)
    assert float(M.ssim(x, y)) == pytest.approx(0.6908380293517373, abs=1e-4)
    assert float(M.psnr(x, x)) == M.BEST_PSNR and float(M.ssim(x, x)) == pytest.approx(1)
    for net, wanted in (("alex", 0.18354175051654648), ("vgg", 0.03796500726576838)):
        rng, m = np.random.default_rng(0), M.LPIPS(net, weights=False)
        for p in m.slices.parameters():
            p.data = torch.from_numpy(rng.normal(0, 1 / np.sqrt(np.prod(p.shape[1:])), p.shape))
        for lin in m.lins:
            lin.weight.data = torch.from_numpy(rng.random(lin.weight.shape))
        assert float(m.double()(x, y)) == pytest.approx(wanted, abs=1e-5)
        assert float(m(x, x)) == 0


def ball(r: float, n: int = 160) -> Shape:
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n + 1), np.linspace(0, np.pi, n // 2 + 1))
    p = r * np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)], -1).reshape(-1, 3)
    i = (np.arange(n // 2)[:, None] * (n + 1) + np.arange(n)).ravel()
    return Shape(p, np.concatenate([np.stack([i, i + n + 1, i + 1], 1), np.stack([i + 1, i + n + 1, i + n + 2], 1)]))


def test_shape_metrics_of_known_shapes():
    flat = Shape(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.0]]), np.array([[0, 1, 2], [0, 2, 3]]))
    up = Shape(flat.vertices + [0, 0, 0.05], flat.faces)
    near = compare(up, flat, Protocol(threshold=0.06))
    assert near["chamfer"] == pytest.approx(0.05, abs=5e-4) and near["f_score"] == 1
    assert compare(up, flat, Protocol(threshold=0.04))["f_score"] == 0
    r = compare(ball(1.1), ball(1.0), Protocol(points=50_000))
    assert r["chamfer"] == pytest.approx(0.1, abs=2e-3) and r["normals"] > 0.99
    same = compare(mesh(), mesh())
    assert same["f_score"] > 0.99 and same["chamfer"] == pytest.approx(same["floor"], rel=0.1)
    a = 0.2
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    moved = Shape(mesh().vertices @ turn.T * 1.4 + [0.4, -0.2, 0.1], mesh().faces)
    assert compare(moved, mesh(), Protocol(points=20_000))["f_score"] < 0.5
    r = compare(moved, mesh(), Protocol(points=20_000, align="similarity"))
    assert r["f_score"] > 0.99 and np.cbrt(np.linalg.det(np.array(r["transform"])[:3, :3])) == pytest.approx(1 / 1.4,
                                                                                                             abs=5e-3)
    text = Protocol(threshold=0.05, unit="m", align="rigid").text()
    assert text == "threshold 0.05 m, 100000 points, rigid alignment"


# ---------------------------------------------------------------------------- results from outside
@pytest.fixture()
def renders(home, tmp_path):
    s, out = practice(), tmp_path / "renders"
    out.mkdir()
    for v in s.split("test"):
        cv2.imwrite(str(out / v.name), cv2.GaussianBlur(cv2.imread(v.file), (0, 0), 1))
    return s, out


def views_spec(out: Path, scene: str = "practice", **more):
    return parse_spec({"task": "novel_view", "name": "m", "predictions": str(out), "data": {"scene": scene},
                       "views": {"lpips": "none"}, **more}, Path.cwd())


def test_new_views_from_outside(renders, tmp_path):
    s, out = renders
    spec = views_spec(out)
    assert check_external(spec)["images"] == 3
    res = evaluate(spec, None, "cpu", tmp_path / "wd")
    assert 20 < res.metrics["PSNR"] < 40 and res.measured == "SSIM valid, LPIPS none"
    r = make_record(spec, res)
    assert r["external"]["from"] == "predictions" and r["dataset"] == "practice/v1" and r["measured"]
    assert "snapshots" in r["data"]["scene"] and (tmp_path / "wd/samples/000.jpg").is_file()
    same = views_spec(Path(s.views[0].file).parent)
    assert evaluate(same, None, "cpu", None).metrics["PSNR"] == M.BEST_PSNR
    first = s.split("test")[0].name
    (out / first).rename(out / "other.png")
    with pytest.raises(ExternalError, match=first):
        check_external(spec)
    for i, f in enumerate(sorted(out.iterdir())):
        f.rename(out / f"{i:05d}.png")
    with pytest.raises(ExternalError, match="views.order"):
        evaluate(spec, None, "cpu", None)
    assert check_external(views_spec(out, views={"order": True}))["images"] == 3
    cv2.imwrite(str(out / "00000.png"), np.zeros((10, 10, 3), np.uint8))
    with pytest.raises(ExternalError, match="10x10"):
        check_external(views_spec(out, views={"order": True}))


def test_surfaces_from_outside(tmp_path):
    ref, pred = tmp_path / "ref", tmp_path / "pred"
    for n in ("a", "b"):
        write_ply(ref / f"{n}.ply", mesh())
        write_ply(pred / f"{n}.ply", mesh())

    def spec(**more):
        return parse_spec({"task": "shape", "name": "m", "predictions": str(pred), "data": {"shape": str(ref)},
                           "shape": {"points": 5000, "threshold": 0.2, "unit": "m", **more}}, Path.cwd())

    res = evaluate(spec(), None, None, tmp_path / "wd")
    assert res.images == 2 and res.metrics["F-score"] > 0.99 and "0.2 m, 5000 points" in res.measured
    (pred / "b.ply").unlink()
    with pytest.raises(ExternalError, match="no result for 1 of 2 shapes: b"):
        check_external(spec())
    with pytest.raises(ExternalError):
        parse_spec({"task": "shape", "name": "m", "predictions": "x", "data": {"root": "y"}}, Path.cwd())
    with pytest.raises(ExternalError):
        template("shape", True)
    assert "scene:" in template("novel_view") and "align" in template("shape")


# ---------------------------------------------------------------------------- own models
def test_the_nerf_example_trains(home, tmp_path):
    from cvlib.custom.sources import add_source

    s = practice()
    example = Path(__file__).parents[1] / "examples/scenes"
    add_source(example / "nerf.py")
    out = tmp_path / "run"
    assert main(["train", str(example / "nerf.yaml"), "--work-dir", str(out), "--set", "train.steps=6",
                 "train.eval_steps=3", "args.rays=64", "args.samples=8"]) == 0
    r = json.loads((out / "report.json").read_text())
    snap = S.snapshots("practice")[0]
    assert r["num_samples"] == 3 and r["data_code"] == f"scene {snap['hash']} test" and r["metrics"]["PSNR"] > 5
    assert r["metric_info"]["PSNR"]["code"] == "cvlib" and len(r["samples"]) == 3
    from cvlib.experiment import Run
    from cvlib.scene.experiment import SceneExperiment

    e = SceneExperiment()
    e.run = Run()
    e.dataset("train", {"scene": "practice"})
    rays = e.rays(2000)
    from cvlib.scene.synthetic import trace

    color, _ = trace(rays.origins.double().numpy(), rays.directions.double().numpy())
    assert np.abs(color - rays.colors.numpy()).mean() < 0.02
    test = np.array([v.center for v in s.split("test")])
    assert np.abs(rays.origins.numpy()[:, None] - test[None]).sum(-1).min() > 1e-3  # no ray of a test photo

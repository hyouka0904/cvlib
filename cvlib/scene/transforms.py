"""``transforms.json`` of NeRF, Blender and nerfstudio: poses from camera to world, with OpenGL's camera axes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from cvlib.scene import SceneError
from cvlib.scene.cameras import GL, Camera, View, nearest_rotation

NAMES = ("transforms.json", "transforms_train.json", "transforms_val.json", "transforms_test.json")
ENDS = (".png", ".jpg", ".jpeg", ".webp", ".JPG", ".PNG")
_KINDS = {**dict.fromkeys((None, "PINHOLE", "SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV"), False),
          "OPENCV_FISHEYE": True}


def find(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() == ".json" else []
    whole = path / NAMES[0]
    return [whole] if whole.is_file() else [path / n for n in NAMES[1:] if (path / n).is_file()]


def _number(d: dict[str, Any], key: str, where: str) -> float | None:
    v = d.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        raise SceneError(f"{where}: {key} is not a number")
    return float(v)


def _camera(d: dict[str, Any], where: str, size: Any) -> Camera:
    """``size()``: width and height of the photo, asked for only when the file does not say it."""
    kind = d.get("camera_model")
    if kind not in _KINDS:
        raise SceneError(f"{where}: the camera model {kind} is not supported; undistort the photos first")
    w, h = _number(d, "w", where), _number(d, "h", where)
    if not w or not h:
        w, h = size()
    fx, fy = _number(d, "fl_x", where), _number(d, "fl_y", where)
    ax, ay = _number(d, "camera_angle_x", where), _number(d, "camera_angle_y", where)
    if fx is None and ax:
        fx = w / 2 / math.tan(ax / 2)
    if fy is None and ay and _number(d, "fl_x", where) is None:
        fy = h / 2 / math.tan(ay / 2)
    fx, fy = fx if fx is not None else fy, fy if fy is not None else fx
    if fx is None or fy is None:
        raise SceneError(f"{where}: no focal length (fl_x or camera_angle_x)")
    cx, cy = _number(d, "cx", where), _number(d, "cy", where)
    k = {n: _number(d, n, where) or 0.0 for n in ("k1", "k2", "k3", "k4", "p1", "p2")}
    fisheye = _KINDS[kind] or bool(d.get("is_fisheye"))
    if fisheye:
        dist = (k["k1"], k["k2"], k["k3"], k["k4"])
        if k["p1"] or k["p2"]:
            raise SceneError(f"{where}: a fisheye camera with p1, p2 is not supported")
    else:
        if k["k4"]:
            raise SceneError(f"{where}: k4 of a camera without fisheye lens is not supported")
        dist = (k["k1"], k["k2"], k["p1"], k["p2"], k["k3"], 0.0, 0.0, 0.0)
    try:
        return Camera(int(w), int(h), fx, fy, w / 2 if cx is None else cx, h / 2 if cy is None else cy,
                      dist if any(dist) or fisheye else (), fisheye)
    except SceneError as e:
        raise SceneError(f"{where}: {e}") from None


def picture(base: Path, name: str) -> Path | None:
    """The file of ``file_path``, which NeRF's own data writes without its ending."""
    p = base / name
    try:
        if p.is_file():
            return p
        return next((q for e in ENDS if (q := p.with_name(p.name + e)).is_file()), None)
    except (OSError, ValueError):
        return None


def read(path: Path, size_of: Any) -> tuple[list[Camera], list[View], Path | None]:
    """Cameras, views, and the file with points that belongs to them. ``size_of(file)``: size of a photo."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SceneError(f"{path} cannot be read: {e}") from None
    frames = data.get("frames") if isinstance(data, dict) else None
    if not isinstance(frames, list) or not frames:
        raise SceneError(f"{path} has no frames")
    base, cameras, known = path.parent, [], {}
    views: list[View] = []
    given = {}
    for split in ("train", "val", "test"):
        for n in data.get(f"{split}_filenames") or []:
            given[str(n)] = "train" if split == "train" else "test" if split == "test" else "unused"
    if given and "test" not in given.values():  # nerfstudio measures on val when there is no test
        given = {k: "test" if v == "unused" else v for k, v in given.items()}
    for n, f in enumerate(frames):
        where = f"{path}: frame {n + 1}"
        if not isinstance(f, dict) or not isinstance(f.get("file_path"), str) or not f["file_path"]:
            raise SceneError(f"{where} has no file_path")
        name = f["file_path"].replace("\\", "/")
        where = f"{path}: {name}"
        file = picture(base, name)
        if file is None:
            raise SceneError(f"{where}: the photo {base / name} does not exist")
        try:
            m = np.array(f.get("transform_matrix"), float)
        except (TypeError, ValueError):
            m = np.zeros(0)
        if m.shape not in ((4, 4), (3, 4)) or not np.isfinite(m).all():
            raise SceneError(f"{where}: transform_matrix must hold 4 x 4 numbers")
        cam = _camera({**data, **f}, where, lambda file=file: size_of(file))
        if cam not in known:
            known[cam] = len(cameras)
            cameras.append(cam)
        r = nearest_rotation(m[:3, :3] @ GL, where).T
        views.append(View(file.relative_to(base).as_posix() if file.is_relative_to(base) else name, str(file),
                          known[cam],
                          r, -r @ m[:3, 3], given.get(f["file_path"], "unused" if given else "")))
    ply = data.get("ply_file_path")
    points = base / ply if isinstance(ply, str) and ply else None
    return cameras, views, points


def write(path: Path, cameras: list[Camera], views: list[View], files: dict[str, str],
          points: str | None = None) -> None:
    """``files``: what to write as ``file_path`` of each view."""
    frames = []
    for v in views:
        c = cameras[v.camera]
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = v.R.T @ GL, v.center
        k = [*c.k, *([0.0] * 8)][:8]
        if not c.fisheye and any(k[5:]):
            raise SceneError("transforms.json has no place for the distortion of this camera (k4, k5, k6); export "
                             "COLMAP files, or undistort the photos")
        d: dict[str, Any] = {"file_path": files[v.name], "transform_matrix": m.tolist(), "fl_x": c.fx, "fl_y": c.fy,
                             "cx": c.cx, "cy": c.cy, "w": c.width, "h": c.height}
        if c.fisheye:
            d |= {"camera_model": "OPENCV_FISHEYE", **{f"k{i + 1}": k[i] for i in range(4)}}
        elif any(k):
            d |= {"camera_model": "OPENCV", "k1": k[0], "k2": k[1], "p1": k[2], "p2": k[3], "k3": k[4]}
        frames.append(d)
    shared = {key: frames[0][key] for key in frames[0] if key not in ("file_path", "transform_matrix")
              and all(f.get(key) == frames[0][key] for f in frames)} if frames else {}
    out: dict[str, Any] = {**shared, "frames": [{k: x for k, x in f.items() if k not in shared} for f in frames]}
    if "fl_x" in shared:  # for programs that know NeRF's original files only
        out["camera_angle_x"] = 2 * math.atan(shared.get("w", cameras[0].width) / 2 / shared["fl_x"])
    if points:
        out["ply_file_path"] = points
    for s in ("train", "test"):
        out[f"{s}_filenames"] = [files[v.name] for v in views if v.split == s]
    if out["test_filenames"]:
        out["val_filenames"] = out["test_filenames"]
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")

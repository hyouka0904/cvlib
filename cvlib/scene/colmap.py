"""COLMAP's sparse models, text and binary: https://colmap.github.io/format.html"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cvlib.scene import SceneError
from cvlib.scene.cameras import Camera, View, nearest_rotation, quat_to_rot, rot_to_quat

MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5), 4: ("OPENCV", 8),
          5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5), 8: ("SIMPLE_RADIAL_FISHEYE", 4),
          9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12)}
SIZES = {name: n for name, n in MODELS.values()}


@dataclass
class Model:
    """``views[i].file`` is still the name in COLMAP's list."""

    cameras: list[Camera] = field(default_factory=list)
    views: list[View] = field(default_factory=list)
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.uint8))


def camera_of(model: str, w: int, h: int, p: list[float], where: str) -> Camera:
    if model not in SIZES:
        raise SceneError(f"{where}: unknown camera model {model}")
    if len(p) != SIZES[model]:
        raise SceneError(f"{where}: {model} has {SIZES[model]} parameters, not {len(p)}")
    try:
        if model == "SIMPLE_PINHOLE":
            return Camera(w, h, p[0], p[0], p[1], p[2])
        if model == "PINHOLE":
            return Camera(w, h, *p)
        if model in ("SIMPLE_RADIAL", "RADIAL"):
            return Camera(w, h, p[0], p[0], p[1], p[2], (p[3], p[4] if model == "RADIAL" else 0.0))
        if model in ("SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
            return Camera(w, h, p[0], p[0], p[1], p[2], (p[3], p[4] if model == "RADIAL_FISHEYE" else 0.0, 0.0, 0.0),
                          True)
        if model in ("OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
            return Camera(w, h, *p[:4], tuple(p[4:]), model == "OPENCV_FISHEYE")
    except SceneError as e:
        raise SceneError(f"{where}: {e}") from None
    raise SceneError(f"{where}: the camera model {model} is not supported; undistort the photos first "
                     "(colmap image_undistorter) and import its result")


def model_of(c: Camera) -> tuple[str, list[float]]:
    k = [*c.k, *([0.0] * 8)][:8]
    base = [c.fx, c.fy, c.cx, c.cy]
    if c.fisheye:
        return "OPENCV_FISHEYE", base + k[:4]
    if not any(k):
        return "PINHOLE", base
    return ("FULL_OPENCV", base + k) if any(k[4:]) else ("OPENCV", base + k[:4])


# ---------------------------------------------------------------------------- finding
def _has(folder: Path) -> str | None:
    for end in (".bin", ".txt"):
        if all((folder / f"{n}{end}").is_file() for n in ("cameras", "images")):
            return end
    return None


def find(path: Path) -> list[Path]:
    """Folders with a sparse model in ``path``, the usual places first."""
    out = []
    for place in (path, path / "sparse", path / "colmap" / "sparse", path / "undistorted" / "sparse"):
        if _has(place):
            out.append(place)
        elif place.is_dir():
            out += sorted((d for d in place.iterdir() if d.is_dir() and d.name.isdigit() and _has(d)),
                          key=lambda d: int(d.name))
        if out:
            break
    return out


# ---------------------------------------------------------------------------- reading
class _Bytes:
    def __init__(self, path: Path) -> None:
        self.path, self.data, self.at = path, path.read_bytes(), 0

    def take(self, fmt: str) -> tuple:
        n = struct.calcsize("<" + fmt)
        if self.at + n > len(self.data):
            raise SceneError(f"{self.path}: the file ends too early")
        out = struct.unpack_from("<" + fmt, self.data, self.at)
        self.at += n
        return out

    def array(self, dtype: np.dtype, n: int) -> np.ndarray:
        if n * dtype.itemsize > len(self.data) - self.at:
            raise SceneError(f"{self.path}: the file ends too early")
        out = np.frombuffer(self.data, dtype, n, self.at)
        self.at += n * dtype.itemsize
        return out

    def text(self) -> str:
        end = self.data.find(b"\0", self.at)
        if end < 0:
            raise SceneError(f"{self.path}: the file ends too early")
        out = self.data[self.at:end].decode("utf-8", "replace")
        self.at = end + 1
        return out


_XY = np.dtype([("xy", "<f8", 2), ("id", "<i8")])
_Rows = Iterator[tuple]


def _cameras_bin(path: Path) -> _Rows:
    f = _Bytes(path)
    for _ in range(f.take("Q")[0]):
        i, m, w, h = f.take("IiQQ")
        if m not in MODELS:
            raise SceneError(f"{path}: unknown camera model number {m}")
        name, n = MODELS[m]
        yield i, name, w, h, list(f.take(f"{n}d"))


def _images_bin(path: Path) -> _Rows:
    f = _Bytes(path)
    for _ in range(f.take("Q")[0]):
        v = f.take("I7dI")
        name = f.text()
        rows = f.array(_XY, f.take("Q")[0])
        yield v[0], np.array(v[1:5]), np.array(v[5:8]), v[8], name, rows["xy"], rows["id"]


def _points_bin(path: Path) -> _Rows:
    f = _Bytes(path)
    for _ in range(f.take("Q")[0]):
        i, x, y, z, r, g, b, _, n = f.take("Q3d3BdQ")
        f.at += 8 * n
        if i >= 2 ** 63:
            raise SceneError(f"{path}: a point has the number {i}")
        yield i, (x, y, z), (r, g, b)


def _lines(path: Path) -> Iterator[tuple[int, str]]:
    with path.open(encoding="utf-8", errors="replace") as f:
        yield from enumerate(f, 1)


def _content(path: Path) -> Iterator[tuple[int, list[str]]]:
    for n, line in _lines(path):
        if line.strip() and not line.startswith("#"):
            yield n, line.split()


def _bad(path: Path, n: int) -> SceneError:
    return SceneError(f"{path}: line {n} cannot be read")


def _cameras_txt(path: Path) -> _Rows:
    for n, v in _content(path):
        try:
            yield int(v[0]), v[1], int(v[2]), int(v[3]), [float(x) for x in v[4:]]
        except (ValueError, IndexError):
            raise _bad(path, n) from None


def _images_txt(path: Path) -> _Rows:
    lines = _lines(path)
    for n, line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        v = line.rstrip("\r\n").split(" ", 9) if "\t" not in line else line.rstrip("\r\n").split(None, 9)
        try:
            pose = np.array([float(x) for x in v[1:8]])
            i, cam, name = int(v[0]), int(v[8]), v[9].strip()
            n, line = next(lines, (n, ""))  # the second line of an image, which may be empty
            rows = np.array(line.split(), float).reshape(-1, 3)
        except (ValueError, IndexError):
            raise _bad(path, n) from None
        yield i, pose[:4], pose[4:], cam, name, rows[:, :2], rows[:, 2].astype(np.int64)


def _points_txt(path: Path) -> _Rows:
    for n, v in _content(path):
        try:
            x, y, z, r, g, b = *map(float, v[1:4]), *(min(max(int(c), 0), 255) for c in v[4:7])
            i = int(v[0])
            if abs(i) >= 2 ** 63:
                raise ValueError
            yield i, (x, y, z), (r, g, b)
        except (ValueError, IndexError):
            raise _bad(path, n) from None


def read(folder: Path) -> Model:
    end = _has(folder)
    if end is None:
        raise SceneError(f"{folder} has no cameras.bin and images.bin (or .txt)")
    cams, images, points = ((_cameras_bin, _images_bin, _points_bin) if end == ".bin"
                            else (_cameras_txt, _images_txt, _points_txt))
    out = Model()
    file, index = folder / f"cameras{end}", {}
    for i, model, w, h, p in cams(file):
        index[i] = len(out.cameras)
        out.cameras.append(camera_of(model, int(w), int(h), p, f"{file}: camera {i}"))
    number: dict[int, int] = {}
    file = folder / f"points3D{end}"
    if file.is_file():
        xyz, rgb = [], []
        for i, p, c in points(file):
            number[i] = len(xyz)
            xyz.append(p)
            rgb.append(c)
        out.points = np.array(xyz, float).reshape(-1, 3)
        out.colors = np.array(rgb, np.uint8).reshape(-1, 3)
    file = folder / f"images{end}"
    ids = np.array(sorted(number), np.int64)
    place = np.array([number[i] for i in ids.tolist()], np.int64)
    for i, q, t, cam, name, xy, pid in images(file):
        what = f"{file}: {name or f'image {i}'}"
        if cam not in index:
            raise SceneError(f"{what}: there is no camera {cam}")
        if not np.isfinite(q).all() or not np.linalg.norm(q) or not np.isfinite(t).all():
            raise SceneError(f"{what}: the pose has values that are no numbers")
        view = View(name, name, index[cam], nearest_rotation(quat_to_rot(q), what), t.astype(float))
        if len(ids) and len(pid):
            at = np.searchsorted(ids, pid).clip(max=len(ids) - 1)
            keep = ids[at] == pid
            view.xy, view.point = xy[keep].astype(float), place[at[keep]]
        out.views.append(view)
    if not out.views:
        raise SceneError(f"{file} lists no images")
    return out


# ---------------------------------------------------------------------------- writing
def write(folder: Path, cameras: list[Camera], views: list[View], points: np.ndarray, colors: np.ndarray) -> None:
    """Text files; programs that want binary ones convert them (``colmap model_converter``)."""
    folder.mkdir(parents=True, exist_ok=True)

    def num(v: object) -> str:
        return repr(float(v))  # type: ignore[arg-type]

    rows = []
    for i, c in enumerate(cameras, 1):
        name, p = model_of(c)
        rows.append(f"{i} {name} {c.width} {c.height} {' '.join(map(num, p))}\n")
    (folder / "cameras.txt").write_text("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n" + "".join(rows),
                                        encoding="utf-8",
                                        newline="\n")
    tracks: list[list[str]] = [[] for _ in range(len(points))]
    rows = []
    for i, v in enumerate(views, 1):
        pose = " ".join(map(num, [*rot_to_quat(v.R), *v.t]))
        rows.append(f"{i} {pose} {v.camera + 1} {v.name}\n")
        seen = [] if v.xy is None or v.point is None else list(zip(v.xy.tolist(), v.point.tolist()))
        rows.append(" ".join(f"{num(x)} {num(y)} {p + 1}" for (x, y), p in seen) + "\n")
        for k, (_, p) in enumerate(seen):
            tracks[p].append(f"{i} {k}")
    (folder / "images.txt").write_text("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                                       "# POINTS2D[] as (X, Y, POINT3D_ID)\n" + "".join(rows), encoding="utf-8",
                                       newline="\n")
    rows = [f"{i} {' '.join(map(num, p))} {c[0]} {c[1]} {c[2]} 0 {' '.join(tr)}".rstrip() + "\n"
            for i, (p, c, tr) in enumerate(zip(points.tolist(), colors.tolist(), tracks), 1)]
    (folder / "points3D.txt").write_text("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
                                         + "".join(rows), encoding="utf-8", newline="\n")

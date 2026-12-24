"""A scene: photos, where each was taken, and which of them are for training and which for the test.

Scenes live in ``$CVLIB_HOME/scenes/<name>``: ``scene.json`` and ``points.npz``. The photos stay where they are unless
they are copied at the import. A *snapshot* (``snapshots/<name>/scene.json``) never changes; it knows the hash of
every photo, so that a score always belongs to the same data. Recipes and evaluations name either file.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cvlib.home import cvlib_home
from cvlib.imageio import imread, imwrite
from cvlib.scene import SceneError, colmap, transforms
from cvlib.scene.cameras import Camera, View

FILE, POINTS = "scene.json", "points.npz"
SPLITS = ("train", "test", "unused")
EVERY = 8  # every eighth photo is for the test, as in Mip-NeRF 360 and 3-D Gaussian Splatting
RAW = cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION  # cameras are for the pixels as stored, EXIF or not


def scenes_dir() -> Path:
    return cvlib_home() / "scenes"


def image_size(path: str | Path) -> tuple[int, int]:
    """Width and height without decoding the picture where that is possible."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            return im.size
    except Exception:  # noqa: BLE001  (Pillow raises many kinds; OpenCV reads some formats it does not)
        img = imread(path, RAW)
    if img is None:
        raise SceneError(f"{path} is no picture that can be read" if Path(path).exists() else f"{path} does not exist")
    return img.shape[1], img.shape[0]


def read_photo(path: str | Path, background: float | None = 1.0) -> np.ndarray:
    """RGB bytes. Transparent pixels show ``background`` (0 to 1; white like NeRF's Blender data); ``None``: RGBA."""
    img = imread(path, RAW)
    if img is None:
        raise SceneError(f"{path} is no picture that can be read" if Path(path).exists() else f"{path} does not exist")
    if img.dtype == np.uint16:
        img = (img // 257).astype(np.uint8)
    elif img.dtype != np.uint8:
        raise SceneError(f"{path}: pictures of the type {img.dtype} are not supported")
    if img.ndim == 2 or img.shape[2] == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        if background is None:
            return img
        a = img[..., 3:].astype(np.float32) / 255
        return np.clip(img[..., :3] * a + 255 * background * (1 - a) + 0.5, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img if background is not None else np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])


@dataclass
class Scene:
    name: str
    cameras: list[Camera]
    views: list[View]
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.uint8))
    source: str = ""
    notes: list[str] = field(default_factory=list)
    unit: str = ""  # what a length of 1 is, if known
    hash: str = ""  # of a snapshot
    file: Path | None = None

    # ---------------------------------------------------------------- for training code
    def split(self, which: str) -> list[View]:
        if which not in SPLITS:
            raise SceneError(f"a split is one of {', '.join(SPLITS)}")
        return [v for v in self.views if v.split == which]

    def camera(self, v: View) -> Camera:
        return self.cameras[v.camera]

    def image(self, v: View, background: float | None = 1.0) -> np.ndarray:
        """The photo as RGB bytes ``[H, W, 3]``."""
        img = read_photo(v.file, background)
        c = self.camera(v)
        if img.shape[:2] != (c.height, c.width):
            raise SceneError(f"{v.file} is {img.shape[1]}x{img.shape[0]}, but its camera is for {c.width}x{c.height}: "
                             "the photo was changed after the import")
        return img

    def rays(self, v: View, pixels: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Origins and unit directions ``[N, 3]`` through the centres of ``pixels`` ``[N, 2]`` (column, row), or of
        all of them, row by row. Lens distortion is taken into account."""
        c = self.camera(v)
        if pixels is None:
            x, y = np.meshgrid(np.arange(c.width), np.arange(c.height))
            pixels = np.stack([x.ravel(), y.ravel()], 1)
        xy = c.unproject(np.asarray(pixels, float) + 0.5)
        d = np.concatenate([xy, np.ones((len(xy), 1))], 1) @ v.R
        return np.broadcast_to(v.center, d.shape).copy(), d / np.linalg.norm(d, axis=1, keepdims=True)

    def extent(self) -> tuple[np.ndarray, float]:
        """Centre and radius of what is worth looking at: the cameras and the middle 90 % of the points."""
        c = np.array([v.center for v in self.views]).reshape(-1, 3)
        lo, hi = c.min(0), c.max(0)
        if len(self.points) > 20:
            a, b = np.percentile(self.points, [5, 95], axis=0)
            lo, hi = np.minimum(lo, a), np.maximum(hi, b)
        return (lo + hi) / 2, float(max(np.linalg.norm(hi - lo) / 2, 1e-6))

    # ---------------------------------------------------------------- files
    def describe(self) -> dict[str, Any]:
        def rel(f: str) -> str:
            base = self.file.parent if self.file else None
            p = Path(f)
            return p.relative_to(base).as_posix() if base and p.is_relative_to(base) else p.as_posix()

        return {"format": 1, "name": self.name, "source": self.source, "unit": self.unit, "notes": self.notes,
                "cameras": [{"width": c.width, "height": c.height, "fx": c.fx, "fy": c.fy, "cx": c.cx, "cy": c.cy,
                             "k": list(c.k), "fisheye": c.fisheye} for c in self.cameras],
                "views": [{"name": v.name, "file": rel(v.file), "camera": v.camera, "R": v.R.tolist(),
                           "t": v.t.tolist(),
                           "split": v.split, **({"sha256": v.sha256} if v.sha256 else {})} for v in self.views],
                **({"hash": self.hash} if self.hash else {})}

    def save(self, folder: Path) -> Path:
        from cvlib.engine.report import write_json_atomic

        folder.mkdir(parents=True, exist_ok=True)
        self.file = folder / FILE
        seen = [(i, v) for i, v in enumerate(self.views) if v.xy is not None and v.point is not None and len(v.xy)]
        tmp = folder / "points.tmp.npz"
        np.savez(tmp, xyz=self.points, rgb=self.colors,
                 view=np.concatenate([np.full(len(v.xy), i, np.int32) for i, v in seen]) if seen
                 else np.zeros(0, np.int32),
                 xy=np.concatenate([v.xy for _, v in seen]).astype(np.float32) if seen
                 else np.zeros((0, 2), np.float32),
                 point=np.concatenate([v.point for _, v in seen]) if seen else np.zeros(0, np.int64))
        tmp.replace(folder / POINTS)
        write_json_atomic(self.file, self.describe())
        return self.file

    def summary(self) -> dict[str, Any]:
        sizes = sorted({(c.width, c.height) for c in self.cameras})
        return {"name": self.name, "views": len(self.views), "cameras": len(self.cameras), "points": len(self.points),
                **{s: sum(v.split == s for v in self.views) for s in SPLITS}, "sizes": [list(s) for s in sizes[:5]],
                "source": self.source, "notes": self.notes, "unit": self.unit, "hash": self.hash or None,
                "file": str(self.file) if self.file else None}


def load(path: str | Path) -> Scene:
    """A scene by its name, its folder, or a ``scene.json`` (of a snapshot)."""
    p = Path(path)
    if not p.exists() and re.fullmatch(r"[\w.-]+", str(path)) and (scenes_dir() / str(path) / FILE).is_file():
        p = scenes_dir() / str(path)
    file = p / FILE if p.is_dir() else p
    try:
        d = json.loads(file.read_text(encoding="utf-8"))
        cams = [Camera(int(c["width"]), int(c["height"]), c["fx"], c["fy"], c["cx"], c["cy"], tuple(c["k"]),
                       c["fisheye"])
                for c in d["cameras"]]
        views = []
        for v in d["views"]:
            f = Path(v["file"])
            views.append(View(v["name"], str(f if f.is_absolute() else file.parent / f), int(v["camera"]),
                              np.array(v["R"], float).reshape(3, 3), np.array(v["t"], float).reshape(3), v["split"],
                              sha256=v.get("sha256")))
            if not 0 <= views[-1].camera < len(cams) or v["split"] not in SPLITS:
                raise ValueError(f"{v['name']} has no camera or split")
        scene = Scene(str(d["name"]), cams, views, source=d.get("source", ""), notes=list(d.get("notes") or []),
                      unit=d.get("unit", ""), hash=d.get("hash", ""), file=file)
        points = file.parent / POINTS
        if points.is_file():
            with np.load(points) as z:  # no pickles: numpy refuses them by itself
                scene.points, scene.colors = z["xyz"], z["rgb"]
                order = z["view"]
                cuts = np.searchsorted(order, np.arange(len(views) + 1))
                xy, pid = z["xy"], z["point"]
            for v, a, b in zip(views, cuts[:-1], cuts[1:]):
                if b > a:
                    v.xy, v.point = xy[a:b].astype(float), pid[a:b]
    except FileNotFoundError:
        raise SceneError(f"there is no scene {path}") from None
    except SceneError:
        raise
    except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
        raise SceneError(f"{file} is no scene of cvlib: {e}") from None
    if not views:
        raise SceneError(f"{file} has no views")
    return scene


# ---------------------------------------------------------------------------- importing
def _fit(c: Camera, size: tuple[int, int], what: str) -> Camera | None:
    """The camera for a photo of another size; ``None``: it is made for this one."""
    if (c.width, c.height) == size:
        return None
    a, b = size[0] / c.width, size[1] / c.height
    turned = c.width != c.height and abs(size[0] * c.width - size[1] * c.height) < 0.01 * size[0] * c.width
    if turned or abs(size[0] - c.width * b) > 1.5 and abs(size[1] - c.height * a) > 1.5:
        raise SceneError(f"{what} is {size[0]}x{size[1]}, but its camera is for {c.width}x{c.height}"
                         + (": the photo was turned" if turned else ": the photo was cropped or belongs to another "
                                                                    "camera"))
    return c.resized(*size)


def read_source(source: str | Path, images: str | Path | None = None) -> Scene:
    """COLMAP's result or ``transforms.json``, with the photos. ``images``: their folder, where COLMAP's names begin."""
    src = Path(source).expanduser()
    if not src.exists():
        raise SceneError(f"{src} does not exist")
    src = src.resolve()
    notes: list[str] = []
    sizes: dict[str, tuple[int, int]] = {}

    def size_of(f: Path) -> tuple[int, int]:
        return sizes.setdefault(str(f), image_size(f))

    files = transforms.find(src)
    models = [] if files else colmap.find(src)
    if files:
        cameras: list[Camera] = []
        views: list[View] = []
        points, ply = colmap.Model(), None
        for f in files:
            cams, part, p = transforms.read(f, size_of)
            stem = f.stem.partition("_")[2]
            for v in part:
                v.camera += len(cameras)
                if stem:  # one file for each split, as in NeRF's data: val counts only where there is no test
                    v.split = stem if stem != "val" else "unused" if files[-1].stem.endswith("test") else "test"
            cameras, views, ply = cameras + cams, views + part, ply or p
        if ply is not None and ply.is_file():
            from cvlib.scene.shapes import load_shape

            s = load_shape(ply)
            points.points = s.vertices
            points.colors = s.colors if s.colors is not None else np.full((len(s.vertices), 3), 128, np.uint8)
        elif ply is not None:
            notes.append(f"the points {ply} are missing")
        kind = "transforms"
    elif models:
        read = [colmap.read(m) for m in models]
        best = max(range(len(read)), key=lambda i: len(read[i].views))
        if len(models) > 1:
            left = sum(len(m.views) for m in read) - len(read[best].views)
            notes.append(f"COLMAP found {len(models)} separate models; this is {models[best].name} with "
                         f"{len(read[best].views)} photos, {left} are in the others")
        points = read[best]
        cameras, views, kind = points.cameras, points.views, "colmap"
        _photos(views, models[best], src, Path(images).expanduser().resolve() if images else None)
    else:
        raise SceneError(f"{src} has neither cameras of COLMAP (cameras and images, .bin or .txt, also in sparse/0) "
                         "nor a transforms.json")
    twice = {v.name for v in views}
    if len(twice) < len(views):
        seen: set[str] = set()
        same = next(v.name for v in views if v.name in seen or seen.add(v.name))  # type: ignore[func-returns-value]
        raise SceneError(f"{src}: the photo {same} is listed twice")
    fitted: dict[tuple[int, tuple[int, int]], int] = {}
    for v in views:
        size = size_of(Path(v.file))
        c = _fit(cameras[v.camera], size, v.file)
        if c is None:
            continue
        key = (v.camera, size)
        if key not in fitted:
            old = cameras[v.camera]
            notes.append(f"the photos are {size[0]}x{size[1]} but the camera was made for {old.width}x{old.height}: "
                         "it was scaled to fit")
            fitted[key] = len(cameras)
            cameras.append(c)
        if v.xy is not None:
            v.xy = v.xy * [size[0] / cameras[v.camera].width, size[1] / cameras[v.camera].height]
        v.camera = fitted[key]
    used = sorted({v.camera for v in views})
    for v in views:
        v.camera = used.index(v.camera)
    views.sort(key=lambda v: _natural(v.name))
    return Scene(src.stem, [cameras[i] for i in used], views, points.points, points.colors, f"{kind}: {src}",
                 list(dict.fromkeys(notes)))


def _natural(name: str) -> list[Any]:
    return [(0, int(x), "") if x.isdigit() else (1, 0, x) for x in re.split(r"(\d+)", name) if x]


def _photos(views: list[View], model: Path, src: Path, images: Path | None) -> None:
    """Find the files of COLMAP's names."""
    places = [images] if images else [src / "images", src, model / "images", model.parent / "images",
                                      model.parent.parent / "images", model.parent.parent, src.parent / "images"]
    base = next((p for p in places if (p / views[0].file).is_file()), None)
    if base is None:
        raise SceneError(f"the photo {views[0].name} is not in "
                         f"{images or 'the usual places (' + str(places[0]) + ')'}; "
                         "name the folder of the photos")
    missing = [v.name for v in views if not (base / v.file).is_file()]
    if missing:
        more = f" and {len(missing) - 3} more" if len(missing) > 3 else ""
        raise SceneError(f"{len(missing)} photos are missing in {base}: {', '.join(missing[:3])}{more}")
    for v in views:
        v.file = str(base / v.file)


def set_split(scene: Scene, every: int | None = None, test: Iterable[str] | None = None,
              unused: Iterable[str] | None = None) -> None:
    """``every``: the first of each ``every`` photos is for the test (0: none). Else ``test``, by names; the rest is
    for the training."""
    names = {v.name for v in scene.views}
    wanted, off = set(test or ()), set(unused or ())
    if strange := sorted((wanted | off) - names):
        raise SceneError(f"the scene has no photo {strange[0]}")
    if both := sorted(wanted & off):
        raise SceneError(f"{both[0]} cannot be both for the test and unused")
    if every is not None and (every < 0 or every == 1):
        raise SceneError("every must be 0 (no test photos) or at least 2")
    if every is not None and test is None:
        rest = [v.name for v in scene.views if v.name not in off]
        wanted = set(rest[::every]) if every else set()
    if not names - wanted - off:
        raise SceneError("no photo is left for the training")
    for v in scene.views:
        v.split = "test" if v.name in wanted else "unused" if v.name in off else "train"


def free_name(name: str) -> str:
    base = re.sub(r"[^\w.-]+", "-", name).strip("-.")[:60] or "scene"
    n, out = 1, base
    while (scenes_dir() / out).exists():
        n += 1
        out = f"{base}-{n}"
    return out


def check_name(name: str) -> None:
    if not re.fullmatch(r"\w[\w.-]{0,79}", name) or name.endswith("."):
        raise SceneError("a name has letters, digits, - _ and . only")
    if (scenes_dir() / name).exists():
        raise SceneError(f"there is already a scene {name}")


def new_folder(name: str) -> Path:
    check_name(name)
    folder = scenes_dir() / name
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        raise SceneError(f"there is already a scene {name}") from None
    return folder


def import_scene(source: str | Path, name: str | None = None, images: str | Path | None = None,
                 every: int | None = None,
                 copy: bool = False, unit: str = "") -> Scene:
    """Read, split and keep a scene. Without ``every`` a split of the source stands; else every eighth photo is a
    test."""
    scene = read_source(source, images)
    if name:
        check_name(name)
    scene.name, scene.unit = name or free_name(scene.name), unit
    if every is not None or not any(v.split == "test" for v in scene.views):
        off = [v.name for v in scene.views if v.split == "unused"]
        for v in scene.views:
            v.split = v.split or "train"
        set_split(scene, EVERY if every is None else every, unused=off if len(off) < len(scene.views) else None)
    folder = new_folder(scene.name)
    try:
        if copy:
            for v in scene.views:
                out = folder / "images" / _safe(v)
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(v.file, out)
                v.file = str(out)
        scene.save(folder)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return scene


def _safe(v: View) -> str:
    """The name of a view as a path below a folder, with the ending of its file."""
    parts = [p for p in v.name.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    parts = [re.sub(r'[<>:"|?*\x00-\x1f]', "_", p) for p in parts] or ["photo"]
    out = "/".join(parts)
    end = Path(v.file).suffix
    return out if out.lower().endswith(end.lower()) else out + end


def list_scenes() -> list[dict[str, Any]]:
    out = []
    for f in sorted(scenes_dir().glob(f"*/{FILE}")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            views = d["views"]
            out.append({"name": f.parent.name, "views": len(views),
                        **{s: sum(v["split"] == s for v in views) for s in SPLITS},
                        "source": d.get("source", ""), "created": f.stat().st_mtime,
                        "snapshots": snapshots(f.parent.name),
                        "error": None})
        except (OSError, ValueError, KeyError, TypeError) as e:
            out.append({"name": f.parent.name, "views": 0, "error": f"{f} is no scene of cvlib: {e}", "snapshots": []})
    return out


# ---------------------------------------------------------------------------- snapshots
def snapshots(name: str) -> list[dict[str, Any]]:
    out = []
    for f in sorted((scenes_dir() / name / "snapshots").glob(f"*/{FILE}"), key=lambda f: _natural(f.parent.name)):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            out.append({"name": f.parent.name, "file": str(f), "hash": d["hash"], "created": f.stat().st_mtime,
                        **{s: sum(v["split"] == s for v in d["views"]) for s in SPLITS}})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def _hash(scene: Scene) -> str:
    d = scene.describe()
    return hashlib.sha256(json.dumps([d["cameras"], [{k: v[k] for k in ("name", "camera", "R", "t", "split", "sha256")}
                                                     for v in d["views"]]], sort_keys=True).encode()).hexdigest()


def snapshot(scene: Scene, name: str | None = None, progress: Callable[[float], None] | None = None) -> Scene:
    """Freeze the cameras, the split and the photos (by their hash). The same content gives the same snapshot again."""
    from cvlib.weights.download import sha256sum

    folder = scenes_dir() / scene.name / "snapshots"
    if scene.hash:
        raise SceneError("this is a snapshot already")
    if name is not None and not re.fullmatch(r"\w[\w.-]{0,79}", name):
        raise SceneError("a name has letters, digits, - _ and . only")
    if not scene.split("test"):
        raise SceneError("the scene has no test photos: choose some first")
    for n, v in enumerate(scene.views):
        if not Path(v.file).is_file():
            raise SceneError(f"the photo {v.file} is missing")
        v.sha256 = sha256sum(Path(v.file))
        if progress:
            progress((n + 1) / len(scene.views))
    scene.hash = _hash(scene)
    known = snapshots(scene.name)
    for s in known:
        if s["hash"] == scene.hash and (name is None or s["name"] == name):
            return load(s["file"])
    name = name or next(f"v{n}" for n in range(1, 10**6) if not (folder / f"v{n}").exists())
    if (folder / name).exists():
        raise SceneError(f"there is already a snapshot {name}")
    scene.save(folder / name)
    return load(folder / name)


def changed_photos(scene: Scene) -> list[str]:
    """Names of a snapshot's photos that are gone or no longer the same."""
    from cvlib.weights.download import sha256sum

    return [v.name for v in scene.views if v.sha256
            and (not Path(v.file).is_file() or sha256sum(Path(v.file)) != v.sha256)]


# ---------------------------------------------------------------------------- for other programs
def export(scene: Scene, out: Path, kind: str = "colmap", undistort: bool = False,
           progress: Callable[[float], None] | None = None) -> Path:
    """A folder with ``images/`` and COLMAP's ``sparse/0`` or a ``transforms.json``, as other programs expect it.
    ``undistort``: photos and cameras without the distortion of the lens."""
    if kind not in ("colmap", "transforms"):
        raise SceneError("kind is colmap or transforms")
    if out.exists() and any(out.iterdir() if out.is_dir() else [out]):
        raise SceneError(f"{out} is not empty")
    views = [v for v in scene.views if v.split != "unused"]
    cameras = list(scene.cameras)
    names: dict[str, str] = {}
    taken: set[str] = set()
    for v in views:
        name = _safe(v)
        while name.lower() in taken:
            name = f"{Path(name).with_suffix('').as_posix()}_{Path(name).suffix}"
        taken.add(name.lower())
        names[v.name] = name
    if kind == "transforms" and not undistort and any(any(scene.camera(v).k[5:]) for v in views):
        raise SceneError("transforms.json has no place for the distortion of this camera: export COLMAP files or "
                         "undistort")
    if undistort:
        cameras = [c.pinhole() for c in cameras]
    maps: dict[int, Any] = {}
    for n, v in enumerate(views):
        file = out / "images" / names[v.name]
        file.parent.mkdir(parents=True, exist_ok=True)
        c = scene.camera(v)
        if undistort and c.distorted:
            img = imread(v.file, RAW)
            if img is None or img.shape[:2] != (c.height, c.width):
                raise SceneError(f"{v.file} is missing or has another size than its camera")
            if v.camera not in maps:
                maps[v.camera] = undistort_map(c)
            if not imwrite(file, cv2.remap(img, *maps[v.camera], cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise SceneError(f"cannot write {file}")
        else:
            try:
                shutil.copyfile(v.file, file)
            except OSError as e:
                raise SceneError(f"cannot copy {v.file}: {e.strerror or e}") from None
        if progress:
            progress((n + 1) / len(views))
    moved = []
    for v in views:
        xy = v.xy
        if undistort and xy is not None and scene.camera(v).distorted:
            c = scene.camera(v)
            xy = c.unproject(xy) * [c.fx, c.fy] + [c.cx, c.cy]
        moved.append(View(v.name if kind == "transforms" else names[v.name], v.file, v.camera, v.R, v.t, v.split, xy,
                          v.point))
    if kind == "colmap":
        colmap.write(out / "sparse" / "0", cameras, moved, scene.points, scene.colors)
        for s in ("train", "test"):
            (out / f"{s}.txt").write_text("".join(f"{names[v.name]}\n" for v in views if v.split == s),
                                          encoding="utf-8")
    else:
        points = None
        if len(scene.points):
            from cvlib.scene.shapes import Shape, write_ply

            points = "points.ply"
            write_ply(out / points, Shape(scene.points, colors=scene.colors))
        transforms.write(out / "transforms.json", cameras, moved, {k: f"images/{f}" for k, f in names.items()}, points)
    return out


def undistort_map(c: Camera) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.meshgrid((np.arange(c.width) + 0.5 - c.cx) / c.fx, (np.arange(c.height) + 0.5 - c.cy) / c.fy)
    uv, _ = c.project(np.stack([x.ravel(), y.ravel(), np.ones(x.size)], 1))
    uv = np.nan_to_num(uv - 0.5, nan=-1e4).astype(np.float32).reshape(c.height, c.width, 2)
    return uv[..., 0], uv[..., 1]


# ---------------------------------------------------------------------------- videos
def extract_frames(video: str | Path, out: Path, count: int = 150, progress: Callable[[float], None] | None = None
                   ) -> list[Path]:
    """``count`` photos spread evenly over a video, each the sharpest of its stretch."""
    if count < 3:
        raise SceneError("a scene needs at least 3 photos")
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise SceneError(f"{video} is no video that can be read")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            while cap.grab():
                total += 1
            cap.release()
            cap = cv2.VideoCapture(str(video))
        count = min(count, total)
        if count < 3:
            raise SceneError(f"{video} has only {total} frames")
        out.mkdir(parents=True, exist_ok=True)
        files: list[Path] = []
        best: tuple[float, Any] = (-1.0, None)
        n = 0
        while True:
            ok, img = cap.read()
            at = min(n * count // total, count - 1)
            if best[1] is not None and (not ok or at != len(files)):
                f = out / f"frame_{len(files) + 1:05d}.jpg"
                if not imwrite(f, best[1], [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise SceneError(f"cannot write {f}")
                files.append(f)
                best = (-1.0, None)
                if progress:
                    progress(min(1.0, n / total))
            if not ok:
                break
            small = cv2.cvtColor(cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())
            if sharp > best[0]:
                best = (sharp, img)
            n += 1
    finally:
        cap.release()
    return files


def delete(name: str) -> None:
    """Remove a scene with its snapshots; photos outside its folder stay."""
    folder = scenes_dir() / name
    if not re.fullmatch(r"[\w][\w.-]*", name) or not (folder / FILE).is_file():
        raise SceneError(f"there is no scene {name}")
    trash = folder.with_name(f".{name}.{time.time_ns()}")
    folder.rename(trash)
    shutil.rmtree(trash, ignore_errors=True)

"""Cameras for photos or a video that have none, with COLMAP: the program, or the Python package ``pycolmap``.

cvlib brings neither along. Both are run in a process of their own, so that a cancelled job ends them.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cvlib.annotate.video import VIDEO_SUFFIXES
from cvlib.home import cvlib_home
from cvlib.scene import SceneError
from cvlib.scene import scene as S

IMAGES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
EXHAUSTIVE = 150  # up to this many photos every pair is compared
HOW = ("COLMAP is not on this computer. The easiest way: install the package pycolmap (Settings, Packages; or 'cvlib "
       "self add pycolmap'; or pip install pycolmap). Or install COLMAP itself (Ubuntu: apt install colmap; others: "
       "https://colmap.github.io/install.html) and, if it is not in the PATH, name the program in CVLIB_COLMAP")


class Spec(BaseModel):
    """``source``: a folder of photos or a video. ``one_camera``: all photos come from the same camera with the same
    zoom; default: when they have the same size."""

    model_config = ConfigDict(extra="forbid")
    source: str
    name: str = ""
    frames: int = Field(150, ge=3, le=5000)
    matching: Literal["auto", "exhaustive", "sequential"] = "auto"
    camera: Literal["OPENCV", "SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV_FISHEYE"] = "OPENCV"
    one_camera: bool | None = None
    every: int = Field(S.EVERY, ge=0)
    unit: str = Field("", max_length=20)


def load_spec(path: str | Path) -> Spec:
    try:
        return parse(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise SceneError(f"cannot read {path}: {e}") from None


def parse(data: Any) -> Spec:
    try:
        return Spec.model_validate(data)
    except ValidationError as e:
        first = e.errors()[0]
        raise SceneError(f"{'.'.join(map(str, first['loc'])) or 'the description'}: {first['msg']}") from None


def photos_in(folder: Path) -> list[str]:
    out = [f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.suffix.lower() in IMAGES and f.is_file()
           and not any(p.startswith(".") for p in f.relative_to(folder).parts)]
    return sorted(out, key=S._natural)


def program() -> tuple[str, str] | None:
    """``("colmap", path)`` or ``("pycolmap", "")``; ``None``: neither is here."""
    named = os.environ.get("CVLIB_COLMAP")
    if found := shutil.which(named or "colmap"):
        return "colmap", found
    return ("pycolmap", "") if importlib.util.find_spec("pycolmap") else None


def status() -> dict[str, Any]:
    p = program()
    return {"available": p is not None, "with": p[0] if p else None, "path": p[1] if p else None,
            "how": None if p else HOW}


def check(spec: Spec) -> int:
    """Number of photos (0: a video); :class:`SceneError` for what would fail after a long wait."""
    if program() is None:
        raise SceneError(HOW)
    src = Path(spec.source)
    if spec.every == 1:
        raise SceneError("every must be 0 (no test photos) or at least 2")
    if spec.name:
        S.check_name(spec.name)
    if src.is_file():
        if src.suffix.lower() not in VIDEO_SUFFIXES:
            raise SceneError(f"{src.name} is neither a video nor a folder of photos")
        return 0
    if not src.is_dir():
        raise SceneError(f"{src} does not exist")
    n = len(photos_in(src))
    if n < 3:
        raise SceneError(f"{src} holds {n} photos; at least 3 are needed, and 20 or more work well")
    return n


def queue(sch: Any, spec: Spec, gpus: int | None = None, priority: int | None = None) -> Any:
    check(spec)
    spec.source = str(Path(spec.source).expanduser().resolve())
    spec.name = spec.name or S.free_name(Path(spec.source).stem)
    folder = cvlib_home() / "scene-jobs"
    folder.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        path = folder / (f"{spec.name}.yaml" if n == 1 else f"{spec.name}-{n}.yaml")
        try:
            with path.open("x", encoding="utf-8") as f:
                yaml.safe_dump(spec.model_dump(exclude_defaults=True), f, sort_keys=False, allow_unicode=True)
            break
        except FileExistsError:
            n += 1
    try:
        return sch.add(path, kind="cameras", name=f"{spec.name}-cameras", gpus=gpus, priority=priority)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def writer(out: Path, also: Callable[[float, str], None] | None = None) -> Callable[[float, str], None]:
    """Progress for the scheduler and the pages; a changed percent is news."""
    out.mkdir(parents=True, exist_ok=True)
    before = [-1]

    def say(share: float, text: str) -> None:
        if text or round(share * 100) != before[0]:
            before[0] = round(share * 100)
            with (out / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.time(), "step": round(share * 1000), "phase": "cameras",
                                    "progress": round(share, 4), **({"text": text} if text else {})}) + "\n")
        if also:
            also(share, text)
    return say


# ---------------------------------------------------------------------------- running
_PY = """
import sys, pycolmap as p
step, a = sys.argv[1], sys.argv[2:]
def put(o, **k):
    for n, v in k.items():
        setattr(o, n, v)
    return o
dev = p.Device.auto if p.has_cuda and a[-1] == "gpu" else p.Device.cpu
if step == "extract":
    p.extract_features(a[0], a[1], camera_mode=p.CameraMode.SINGLE if a[3] == "one" else p.CameraMode.AUTO,
                       reader_options=put(p.ImageReaderOptions(), camera_model=a[2]), device=dev)
elif step == "exhaustive":
    p.match_exhaustive(a[0], device=dev)
elif step == "sequential":
    p.match_sequential(a[0], device=dev)
else:
    p.incremental_mapping(a[0], a[1], a[2], options=put(p.IncrementalPipelineOptions(), min_model_size=3))
"""


def _commands(kind: str, exe: str, db: Path, images: Path, sparse: Path, spec: Spec, one: bool, matching: str, gpu: bool
              ) -> list[tuple[str, list[str]]]:
    if kind == "pycolmap":
        run = [sys.executable, "-c", _PY]
        dev = "gpu" if gpu else "cpu"
        return [("features", [*run, "extract", str(db), str(images), spec.camera, "one" if one else "auto", dev]),
                ("matching", [*run, matching, str(db), dev]),
                ("cameras", [*run, "map", str(db), str(images), str(sparse), dev])]

    def gpu_flag(command: str) -> list[str]:  # its name changed with COLMAP 3.12
        text = subprocess.run([exe, command, "--help"], capture_output=True, text=True, errors="replace")
        found = re.search(r"--(\w+\.use_gpu)", text.stdout + text.stderr)
        return [f"--{found[1]}", str(int(gpu))] if found else []

    match = f"{matching}_matcher"
    return [("features", [exe, "feature_extractor", "--database_path", str(db), "--image_path", str(images),
                          "--ImageReader.camera_model", spec.camera, "--ImageReader.single_camera", str(int(one)),
                          *gpu_flag("feature_extractor")]),
            ("matching", [exe, match, "--database_path", str(db), *gpu_flag(match)]),
            ("cameras", [exe, "mapper", "--database_path", str(db), "--image_path", str(images), "--output_path",
                         str(sparse),
                         "--Mapper.min_model_size", "3"])]


_STEPS = {"features": (0.05, 0.3), "matching": (0.3, 0.6), "cameras": (0.6, 0.95)}


def _progress(step: str, line: str, photos: int) -> float | None:
    """The share of a step that a line of COLMAP's log tells."""
    if step == "cameras":
        m = re.search(r"Registering image.*(?:\((\d+)\)|num_reg_frames=(\d+))", line)
        return min(1.0, int(m[1] or m[2]) / photos) if m else None
    m = re.search(r"\[(\d+)/(\d+)(?:, (\d+)/(\d+))?\]", line)
    if not m:
        return None
    a, b = int(m[1]), int(m[2])
    if m[3]:  # blocks of blocks
        a, b = (a - 1) * int(m[4]) + int(m[3]), b * int(m[4])
    return min(1.0, a / max(b, 1))


def run(spec: Spec, out: Path, gpu: bool = False, progress: Callable[[float, str], None] | None = None) -> S.Scene:
    """Estimate, then keep the result as a scene. ``out``: COLMAP's files."""
    n = check(spec.model_copy(update={"name": ""}))
    say = progress or (lambda share, text: None)
    out.mkdir(parents=True, exist_ok=True)
    src, home = Path(spec.source).expanduser().resolve(), S.scenes_dir()
    if n:
        images = src
        sizes = {S.image_size(images / f) for f in photos_in(images)}
    else:
        images = out / "images"
        shutil.rmtree(images, ignore_errors=True)
        n = len(S.extract_frames(src, images, spec.frames, lambda s: say(0.05 * s, "taking photos from the video")))
        sizes = {(0, 0)}
    one = len(sizes) == 1 if spec.one_camera is None else spec.one_camera
    if one and len(sizes) > 1:
        raise SceneError("the photos have different sizes, so they cannot share one camera")
    matching = spec.matching if spec.matching != "auto" else ("sequential" if src.is_file() and n > EXHAUSTIVE
                                                              or n > 4 * EXHAUSTIVE else "exhaustive")
    kind, exe = program()  # type: ignore[misc]
    db, sparse = out / "database.db", out / "sparse"
    for f in out.glob("database.db*"):
        f.unlink()
    shutil.rmtree(sparse, ignore_errors=True)
    sparse.mkdir()
    print(f"{n} photos, {'one camera' if one else 'cameras by photo'}, {matching} matching, with {exe or kind}",
          flush=True)
    for step, cmd in _commands(kind, exe, db, images, sparse, spec, one, matching, gpu):
        a, b = _STEPS[step]
        say(a, {"features": "looking for details", "matching": "comparing the photos",
                "cameras": "placing the cameras"}[step])
        last: list[str] = []
        env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "GLOG_logtostderr": "1"}
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                              env=env) as p:
            for line in p.stdout:  # type: ignore[union-attr]
                print(line, end="", flush=True)
                last = [*last[-4:], line.strip()]
                if (s := _progress(step, line, n)) is not None:
                    say(a + (b - a) * s, "")
        if p.returncode and not (step == "cameras" and S.colmap.find(out)):
            told = "; ".join(x for x in last if x)[-600:]
            raise SceneError(f"COLMAP stopped while it was {step} (code {p.returncode}): {told}")
    if not S.colmap.find(out):
        raise SceneError("COLMAP could not place the photos. It needs photos that overlap by more than half, taken "
                         "from different places (not only turned), of a thing with visible detail, without blur")
    say(0.96, "keeping the scene")
    home.mkdir(parents=True, exist_ok=True)
    name = S.free_name(spec.name or src.stem)  # another scene may have taken the name meanwhile
    scene = S.import_scene(out, name, images, spec.every, copy=src.is_file(), unit=spec.unit)
    if len(scene.views) < n:
        scene.notes.append(f"COLMAP placed {len(scene.views)} of {n} photos")
        scene.save(home / scene.name)
    if src.is_file():  # the scene has its own copy
        shutil.rmtree(images, ignore_errors=True)
    say(1.0, f"scene {scene.name}: {len(scene.views)} of {n} photos, {len(scene.points)} points")
    return scene

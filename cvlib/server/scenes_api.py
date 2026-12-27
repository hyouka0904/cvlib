"""Scenes and 3-D files over HTTP (:mod:`cvlib.scene`)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

RAW_LIMIT = 100 * 2**20  # a larger GLB is not sent as it is


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SceneIn(_Body):
    source: str = Field(description="absolute path of COLMAP's result or of a transforms.json")
    name: str = ""
    images: str = ""
    every: int | None = Field(None, ge=0)
    copy_photos: bool = False
    unit: str = Field("", max_length=20)


class PracticeIn(_Body):
    name: str = "practice"


class EstimateIn(_Body):
    """What :class:`cvlib.scene.estimate.Spec` holds."""

    spec: dict[str, Any]
    gpus: int | None = Field(None, ge=0, le=1)
    priority: int | None = None


class SplitIn(_Body):
    every: int | None = Field(None, ge=0)
    test: list[str] | None = None
    unused: list[str] = Field(default_factory=list)


class SnapshotIn(_Body):
    name: str | None = None


class ExportIn(_Body):
    out: str = Field(description="absolute path of a new folder")
    format: Literal["colmap", "transforms"] = "colmap"
    undistort: bool = False
    snapshot: str | None = None


def scenes_router(sch: Any, job_out: Callable[[Any], dict[str, Any]],
                  job_path: Callable[[int, str], Path]) -> APIRouter:
    api = APIRouter()

    def _try(fn: Callable[[], Any]) -> Any:
        from cvlib.scene import SceneError

        try:
            return fn()
        except SceneError as e:
            raise HTTPException(422, str(e)) from None
        except OSError as e:
            raise HTTPException(422, f"{e.strerror or e}: {e.filename or ''}".strip(": ")) from None

    def _scene(name: str, snap: str | None = None) -> Any:
        from cvlib.scene import SceneError
        from cvlib.scene import scene as S

        known = {s["name"]: s for s in S.list_scenes()}
        if name not in known:
            raise HTTPException(404, f"there is no scene {name}")
        if snap is None:
            file = S.scenes_dir() / name
        else:
            file = next((Path(s["file"]) for s in known[name]["snapshots"] if s["name"] == snap), None)
            if file is None:
                raise HTTPException(404, f"{name} has no snapshot {snap}")
        try:
            return S.load(file)
        except SceneError as e:
            raise HTTPException(422, str(e)) from None

    def _view(scene: Any, name: str) -> Any:
        v = next((v for v in scene.views if v.name == name), None)
        if v is None:
            raise HTTPException(404, f"the scene has no photo {name}")
        return v

    def _out(scene: Any) -> dict[str, Any]:
        from cvlib.scene.scene import scenes_dir, snapshots

        name = scene.file.parent.name if not scene.hash else scene.file.parents[2].name
        center, radius = scene.extent()
        mesh = scenes_dir() / name / "mesh.ply"
        return {**scene.summary(), "name": name, "center": center.tolist(), "radius": radius,
                "views": [{"name": v.name, "split": v.split, "camera": v.camera, "R": v.R.tolist(), "t": v.t.tolist(),
                           "center": v.center.tolist()} for v in scene.views],
                "cameras": [{"width": c.width, "height": c.height, "fx": c.fx, "fy": c.fy, "cx": c.cx, "cy": c.cy,
                             "distorted": c.distorted, "fisheye": c.fisheye} for c in scene.cameras],
                "snapshots": snapshots(name), "mesh": str(mesh) if mesh.is_file() else None}

    # ------------------------------------------------------------------ scenes
    @api.get("/scenes")
    def scenes() -> list[dict[str, Any]]:
        from cvlib.scene.scene import list_scenes

        return list_scenes()

    @api.post("/scenes", status_code=201)
    def add_scene(body: SceneIn) -> dict[str, Any]:
        """Keep a scene whose cameras are known."""
        from cvlib.scene.scene import import_scene

        return _try(lambda: _out(import_scene(_absolute(body.source), body.name or None,
                                              _absolute(body.images) if body.images else None, body.every,
                                              body.copy_photos, body.unit)))

    @api.post("/scenes/practice", status_code=201)
    def add_practice(body: PracticeIn) -> dict[str, Any]:
        """A small made-up scene with exact cameras."""
        from cvlib.scene.practice import practice

        return _try(lambda: _out(practice(body.name)))

    @api.get("/colmap")
    def colmap() -> dict[str, Any]:
        """Whether COLMAP is here (``available``, ``with``, ``path``), and ``how`` to get it."""
        from cvlib.scene.estimate import status

        return status()

    @api.post("/scenes/estimate", status_code=201)
    def estimate(body: EstimateIn) -> dict[str, Any]:
        """Queue the search for the cameras of photos or a video."""
        from cvlib.scene import estimate as E

        def add() -> Any:
            spec = E.parse(body.spec)
            _absolute(spec.source)
            return E.queue(sch, spec, body.gpus, body.priority)

        return job_out(_try(add))

    @api.get("/scenes/{name}")
    def scene(name: str, snapshot: str | None = None) -> dict[str, Any]:
        return _out(_scene(name, snapshot))

    @api.delete("/scenes/{name}")
    def delete_scene(name: str) -> dict[str, Any]:
        """Remove a scene and its snapshots; photos outside cvlib's folder stay."""
        from cvlib.scene.scene import delete

        _scene(name)
        _try(lambda: delete(name))
        return {"deleted": name}

    @api.get("/scenes/{name}/points")
    def points(name: str, snapshot: str | None = None, limit: int = 0) -> Response:
        """The point cloud in the viewer's format (docs/en/features/scenes.md)."""
        from cvlib.scene.shapes import Shape
        from cvlib.scene.viewer import pack

        s = _scene(name, snapshot)
        return _binary(pack(Shape(s.points, colors=s.colors), limit))

    @api.get("/scenes/{name}/photo")
    def photo(name: str, view: str, snapshot: str | None = None, points: bool = False, size: int = 0) -> Response:
        """A photo as JPEG, with the scene's points on it if wanted; ``size``: the longer side at most."""
        import cv2

        from cvlib.scene.check import overlay

        s = _scene(name, snapshot)
        v = _view(s, view)
        img = _try(lambda: overlay(s, v) if points else s.image(v))
        f = size / max(img.shape[:2]) if size > 0 else 1.0
        if f < 1:
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise HTTPException(422, f"cannot show {view}")
        return Response(data.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    @api.get("/scenes/{name}/check")
    def check_scene(name: str, snapshot: str | None = None) -> dict[str, Any]:
        """Whether the cameras fit the photos; takes some seconds."""
        from cvlib.scene.check import check

        s = _scene(name, snapshot)
        return _try(lambda: check(s))

    @api.put("/scenes/{name}/split")
    def split(name: str, body: SplitIn) -> dict[str, Any]:
        """Choose the photos for the test: every N-th, or by name."""
        from cvlib.scene.scene import set_split

        if (body.every is None) == (body.test is None):
            raise HTTPException(422, "say either every or test")
        s = _scene(name)

        def change() -> dict[str, Any]:
            set_split(s, body.every, body.test, body.unused)
            s.save(s.file.parent)
            return _out(s)

        return _try(change)

    @api.post("/scenes/{name}/snapshots", status_code=201)
    def add_snapshot(name: str, body: SnapshotIn) -> dict[str, Any]:
        """Freeze cameras, photos and split; the same content gives the same snapshot again."""
        from cvlib.scene.scene import snapshot

        s = _scene(name)
        return _try(lambda: _out(snapshot(s, body.name or None)))

    @api.post("/scenes/{name}/export")
    def export_scene(name: str, body: ExportIn) -> dict[str, Any]:
        """Write photos and cameras for another program."""
        from cvlib.scene.scene import export

        s = _scene(name, body.snapshot)
        return {"path": str(_try(lambda: export(s, _absolute(body.out), body.format, body.undistort)))}

    # ------------------------------------------------------------------ 3-D files
    def _file(path: str | None, job: int | None, file: str | None) -> Path:
        from cvlib.scene.shapes import ENDS

        if (path is None) == (job is None or file is None):
            raise HTTPException(422, "name a path, or a job and its file")
        p = _try(lambda: _absolute(path)) if path is not None else job_path(job, file)  # type: ignore[arg-type]
        if p.suffix.lower() not in ENDS:
            raise HTTPException(422, f"{p.name}: 3-D files are {', '.join(ENDS)}")
        if not p.is_file():
            raise HTTPException(404, f"{p} does not exist")
        return p

    @api.get("/shape")
    def shape(path: str | None = None, job: int | None = None, file: str | None = None, limit: int = 0) -> Response:
        """A PLY, OBJ, GLB or glTF file (a path on this computer, or a file of a job) in the viewer's format; more
        than ``limit`` points or faces are thinned out."""
        from cvlib.scene.shapes import load_shape
        from cvlib.scene.viewer import pack

        p = _file(path, job, file)
        return _binary(_try(lambda: pack(load_shape(p), limit, p.name)))

    @api.get("/shape/raw")
    def raw_shape(path: str | None = None, job: int | None = None, file: str | None = None) -> FileResponse:
        """A GLB as it is, with its pictures; at most 100 MB."""
        p = _file(path, job, file)
        if p.suffix.lower() != ".glb" or p.stat().st_size > RAW_LIMIT:
            raise HTTPException(422, f"{p.name} is no GLB of at most {RAW_LIMIT // 2**20} MB")
        return FileResponse(p, media_type="model/gltf-binary", headers={"Cache-Control": "no-cache"})

    return api


def _binary(data: bytes) -> Response:
    return Response(data, media_type="application/octet-stream", headers={"Cache-Control": "no-cache"})


def _absolute(path: str) -> Path:
    from cvlib.scene import SceneError

    p = Path(path).expanduser()
    if "\0" in path or not p.is_absolute():
        raise SceneError("give an absolute path")
    return p

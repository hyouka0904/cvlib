"""Scores of new views and of surfaces, as reports like every other task's. Used for results from outside cvlib and for
own experiments (:mod:`cvlib.scene.experiment`), so that both are measured the same way."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from cvlib.engine import scores
from cvlib.kits.base import Metric, Sample, write_samples
from cvlib.scene import SceneError
from cvlib.scene.cameras import View
from cvlib.scene.scene import Scene, load, read_photo, snapshot
from cvlib.scene.shape_metrics import Protocol, compare
from cvlib.scene.shapes import ENDS, Shape, load_shape

VIEW_METRICS = {"PSNR": Metric("higher", False), "SSIM": Metric("higher", False), "LPIPS": Metric("lower", False)}
SHAPE_METRICS = {"F-score": Metric("higher", True), "chamfer": Metric("lower", False),
                 "normals": Metric("higher", False),
                 "accuracy": Metric("lower", False), "completeness": Metric("lower", False),
                 "chamfer_sq": Metric("lower", False), "precision": Metric("higher", True),
                 "recall": Metric("higher", True)}
IMAGES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


# ---------------------------------------------------------------------------- new views
def views_protocol(ssim: str, lpips: str) -> str:
    """How pictures were measured; scores with another text do not compare."""
    return f"SSIM {ssim}, LPIPS {lpips}" + ("" if lpips == "none" else " 0.1")


@dataclass
class Shown:
    """A view kept for the report, worst first. ``pictures``: the photo and the result."""

    name: str
    score: float
    note: str
    pictures: tuple[np.ndarray, np.ndarray]


@dataclass
class Measured:
    names: list[str]
    rows: list[dict[str, float]]
    metrics: dict[str, float]
    shown: list[Shown]
    warnings: list[str]
    protocol: str

    def table(self) -> dict[str, Any]:
        return {"title": "Views", "columns": ["view", *self.metrics],
                "rows": [[n, *(round(r[k], 4) for k in self.metrics)] for n, r in zip(self.names, self.rows)]}


def measure_views(scene: Scene, views: list[View], picture: Callable[[View], np.ndarray], ssim: str = "valid",
                  lpips: str = "vgg", device: torch.device | str = "cpu", keep: int = 24,
                  progress: Callable[[int], None] | None = None) -> Measured:
    """``picture(view)``: what the model shows, RGB bytes of the photo's size."""
    from cvlib.scene import image_metrics as M

    if ssim not in ("valid", "padded") or lpips not in ("none", *M.LPIPS_NETS):
        raise SceneError("ssim is valid or padded; lpips is none, alex or vgg")
    if not views:
        raise SceneError("the scene has no test photos")
    warnings: list[str] = []
    net = None
    if lpips != "none":
        try:
            net = M.kept(lpips, str(device))
        except (OSError, RuntimeError, ValueError) as e:
            warnings.append(f"no LPIPS: its weights could not be loaded ({e})")
    rows: list[dict[str, float]] = []
    shown: list[Shown] = []
    for n, v in enumerate(views):
        real, made = scene.image(v), picture(v)
        if made.shape != real.shape or made.dtype != np.uint8:
            raise SceneError(f"{v.name}: the picture is {made.shape[1]}x{made.shape[0]}, but the photo is "
                             f"{real.shape[1]}x{real.shape[0]}")
        a, b = (M.to_tensor(x).to(device) for x in (made, real))
        with torch.no_grad():
            row = {"PSNR": float(M.psnr(a, b)), "SSIM": float(M.ssim(a, b, ssim == "padded"))}
            if net is not None:
                row["LPIPS"] = float(net(a, b))
        rows.append(row)
        note = " ".join(f"{k} {x:.4g}" for k, x in row.items() if k != "PSNR")
        shown = sorted([*shown, Shown(v.name, row["PSNR"], note, (real, made))], key=lambda s: s.score)[:keep]
        if progress:
            progress(n + 1)
    return Measured([v.name for v in views], rows, {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}, shown,
                    warnings, views_protocol(ssim, "none" if net is None else lpips))


def score_views(scene: Scene, views: list[View], picture: Callable[[View], np.ndarray], out: Path | None = None,
                **how: Any) -> dict[str, Any]:
    """The report of rendered ``views``; ``how``: see :func:`measure_views`."""
    m = measure_views(scene, views, picture, **how)
    samples = [Sample(s.name, s.score, -s.score, lambda p=s.pictures: _side(*p), s.note) for s in m.shown]
    return {"task": "novel_view", "best_metric": "PSNR", "metrics": m.metrics,
            "metric_info": {k: vars(VIEW_METRICS[k]) for k in m.metrics}, "tables": [m.table()],
            "samples": write_samples(samples, out), "num_samples": len(views), "warnings": m.warnings,
            "protocol": m.protocol,
            scores.KEY: scores.make("PSNR", "higher", m.names, [r["PSNR"] for r in m.rows], "PSNR", m.metrics["PSNR"])}


def _side(real: np.ndarray, made: np.ndarray) -> np.ndarray:
    """Photo, result and how far they differ, side by side (BGR)."""
    d = np.abs(real.astype(np.int16) - made).max(2)
    heat = cv2.applyColorMap(np.clip(d * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return np.hstack([real[..., ::-1], made[..., ::-1], heat])


def find_pictures(folder: Path, views: list[View], order: bool = False) -> tuple[dict[str, Path], int]:
    """The rendered picture of every view, by name (without the ending) or, with ``order``, one after the other; and
    how many files belong to none."""
    if not folder.is_dir():
        raise SceneError(f"{folder} is no folder with pictures")
    files = sorted(f for f in folder.rglob("*") if f.suffix.lower() in IMAGES and f.is_file())
    if not files:
        raise SceneError(f"{folder} has no pictures")
    if order:
        if len(files) != len(views):
            raise SceneError(f"{folder} has {len(files)} pictures for {len(views)} test views")
        return {v.name: f for v, f in zip(views, files)}, 0
    by_path = {f.relative_to(folder).with_suffix("").as_posix(): f for f in files}
    by_stem: dict[str, list[Path]] = {}
    for f in files:
        by_stem.setdefault(f.stem, []).append(f)
    out, missing = {}, []
    for v in views:
        key = Path(v.name).with_suffix("").as_posix() if Path(v.name).suffix.lower() in IMAGES else v.name
        same = by_stem.get(key.rsplit("/", 1)[-1], [])
        f = by_path.get(key) or (same[0] if len(same) == 1 else None)
        if f is None:
            missing.append(v.name)
        else:
            out[v.name] = f
    if missing:
        hint = ""
        if not out and len(files) == len(views):
            hint = ". Are they numbered in the order of the test photos? Then say so (views.order: true)"
        more = f" and {len(missing) - 3} more" if len(missing) > 3 else ""
        raise SceneError(f"no picture for {len(missing)} of {len(views)} test views: "
                         f"{', '.join(missing[:3])}{more}{hint}")
    if len(set(out.values())) < len(out):
        raise SceneError("one picture would stand for two views; name the pictures like the photos, folders included")
    return out, len(files) - len(out)


# ---------------------------------------------------------------------------- surfaces
def find_shapes(pred: Path, ref: Path) -> list[tuple[str, Path, Path]]:
    """``(name, result, reference)``: two files, or two folders with files of the same names."""
    if not ref.exists():
        raise SceneError(f"{ref} does not exist")
    if not pred.exists():
        raise SceneError(f"{pred} does not exist")
    if ref.is_file():
        if not pred.is_file():
            raise SceneError(f"{pred} is a folder, but the reference is one file")
        return [(ref.stem, pred, ref)]
    if not pred.is_dir():
        raise SceneError(f"{pred} is a file, but the reference is a folder")

    def names(folder: Path) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for f in sorted(folder.rglob("*")):
            if f.suffix.lower() in ENDS and f.is_file():
                key = f.relative_to(folder).with_suffix("").as_posix()
                if key in out:
                    raise SceneError(f"{folder} has two files for {key}")
                out[key] = f
        return out

    a, b = names(pred), names(ref)
    if not b:
        raise SceneError(f"{ref} has no 3-D files ({', '.join(ENDS)})")
    if missing := [k for k in b if k not in a]:
        more = f" and {len(missing) - 3} more" if len(missing) > 3 else ""
        raise SceneError(f"no result for {len(missing)} of {len(b)} shapes: {', '.join(missing[:3])}{more}")
    return [(k, a[k], f) for k, f in b.items()]


def score_shapes(items: Iterable[tuple[str, Path, Path]], protocol: Protocol, out: Path | None = None,
                 progress: Callable[[int], None] | None = None) -> dict[str, Any]:
    rows, samples, warnings = [], [], []
    for n, (name, p, r) in enumerate(items):
        pred, ref = load_shape(p), load_shape(r)
        for what, s in ((p.name, pred), (r.name, ref)):
            if s.kind != "mesh":
                warnings.append(f"{what} has no surface: its points are compared as they are")
        res = compare(pred, ref, protocol)
        if res["floor"] > res["threshold"] / 2:
            warnings.append(f"{name}: the threshold is close to the distance between the sampled points; take more "
                            f"points")
        row = {"F-score": res["f_score"], **{k: res[k] for k in ("chamfer", "accuracy", "completeness", "chamfer_sq",
                                                                 "precision", "recall")}}
        if res["normals"] is not None:
            row["normals"] = res["normals"]
        rows.append((name, row, res))
        samples.append(Sample(name, res["f_score"], -res["f_score"], lambda a=pred, b=ref, m=res: _drawn(a, b, m),
                              f"chamfer {res['chamfer']:.4g}"))
        if progress:
            progress(n + 1)
    keys = [k for k in rows[0][1] if all(k in r for _, r, _ in rows)]
    metrics = {k: float(np.mean([r[k] for _, r, _ in rows])) for k in keys}
    extra = ["threshold", "size", "floor"]
    return {"task": "shape", "best_metric": "F-score", "metrics": metrics,
            "metric_info": {k: vars(SHAPE_METRICS[k]) for k in metrics},
            "tables": [{"title": "Shapes", "columns": ["shape", *keys, *extra],
                        "rows": [[n, *(round(r[k], 6) for k in keys), *(round(m[k], 6) for k in extra)]
                                 for n, r, m in rows]}],
            "samples": write_samples(samples, out), "num_samples": len(rows), "warnings": list(dict.fromkeys(warnings)),
            "protocol": protocol.text(), "settings": asdict(protocol),
            "transforms": {n: m["transform"] for n, _, m in rows} if protocol.align != "none" else {},
            scores.KEY: scores.make("F-score", "higher", [n for n, _, _ in rows], [r["F-score"] for _, r, _ in rows],
                                    "F-score", metrics["F-score"])}


def _drawn(pred: Shape, ref: Shape, res: dict[str, Any], size: int = 320) -> np.ndarray:
    """Reference and result from one corner, as points shaded by their direction."""
    from cvlib.scene.shapes import sample
    from cvlib.scene.synthetic import look_at

    m = np.array(res["transform"])
    q, qn, _ = sample(ref, 40_000)
    p, pn, _ = sample(pred, 40_000)
    p = p @ m[:3, :3].T + m[:3, 3]
    mid = (q.min(0) + q.max(0)) / 2
    r, t = look_at(mid + np.array([1.0, -1.3, 0.9]) * res["size"], mid)
    out = []
    for x, n in ((q, qn), (p, None if pn is None else pn @ m[:3, :3].T)):
        c = x @ r.T + t
        uv = (c[:, :2] / np.maximum(c[:, 2:], 1e-9) * 1.7 + 0.5) * size
        ok = (c[:, 2] > 0) & (uv >= 1).all(1) & (uv < size - 1).all(1)
        shade = np.full(len(x), 0.6) if n is None else 0.25 + 0.7 * np.abs(n @ np.array([0.4, -0.5, 0.77]))
        shade = shade / (1 if n is None else np.maximum(np.linalg.norm(n, axis=1), 1e-9) ** 1)
        img = np.full((size, size), 255, np.uint8)
        far = np.argsort(-c[:, 2])
        far = far[ok[far]]
        i, j = uv[far, 1].astype(int), uv[far, 0].astype(int)
        v = np.clip(shade[far] * 230, 0, 230).astype(np.uint8)
        for di in (0, 1):
            for dj in (0, 1):
                img[i + di, j + dj] = v
        out.append(img)
    return cv2.cvtColor(np.hstack(out), cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------- for cvlib.external
def frozen(path: str) -> Scene:
    """The snapshot that a scene of today stands for: scores belong to data that does not change any more."""
    s = load(path)
    return s if s.hash else snapshot(s)


def check_views(spec: Any) -> dict[str, Any]:
    scene = load(spec.data.scene)
    views = scene.split("test")
    if not views:
        raise SceneError(f"{scene.name} has no test photos: choose some first")
    found, extra = find_pictures(spec.file, views, spec.views.order)
    from cvlib.scene.scene import image_size

    for v in views:
        c, size = scene.camera(v), image_size(found[v.name])
        if size != (c.width, c.height):
            raise SceneError(f"{found[v.name].name} is {size[0]}x{size[1]}, but the photo {v.name} is "
                             f"{c.width}x{c.height}. "
                             "Render at the size of the photos, or import the scene with photos of this size")
    return {"images": len(views), "extra": extra}


def evaluate_views(spec: Any, out: Path | None, device: str | None) -> tuple[dict[str, Any], Scene]:
    from cvlib.scene.scene import changed_photos

    scene = frozen(spec.data.scene)
    views = scene.split("test")
    if gone := set(changed_photos(replace(scene, views=views))):
        raise SceneError(f"{len(gone)} test photos changed since the snapshot was made: {', '.join(sorted(gone)[:3])}")
    found, extra = find_pictures(spec.file, views, spec.views.order)
    where = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rep = score_views(scene, views, lambda v: read_photo(found[v.name]), out, ssim=spec.views.ssim,
                      lpips=spec.views.lpips, device=where)
    if extra:
        rep["warnings"].append(f"{extra} pictures belong to no test view and were not used")
    return rep, scene


def shape_protocol(spec: Any) -> Protocol:
    return Protocol(**spec.shape.model_dump())

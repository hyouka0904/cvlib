"""The pictures that a training sends into the model, with their labels, before it starts.

:func:`preview` builds the trainer of the recipe as :mod:`cvlib.engine.trial` does and takes its first batches from the
loader that the training itself uses, after every change the trainer makes to a batch. So the pictures show the recipe's
augmentation, its input size and its labels as they are, not a copy of that code. Only the random numbers differ from
run to run when the training reads its data with several workers.
"""

from __future__ import annotations

import base64
import copy
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from cvlib.custom.binding import shapes
from cvlib.custom.errors import Problem
from cvlib.data.names import recipe_class_names
from cvlib.data.segmentation import IGNORE_VALUE
from cvlib.data.segmentation import overlay as paint
from cvlib.engine.trial import _first, _Silent, apart, trainer_class
from cvlib.viz import _color, _label, draw_keypoints

MAX_COUNT = 64
SIDE = 320  # a tile of the sheet
Array = np.ndarray


@dataclass
class Tile:
    image: Array | None  # BGR
    text: str


@dataclass
class Preview:
    tiles: list[Tile] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # worth a look before training
    batch: str = ""  # the shapes that the model gets

    def to_dict(self) -> dict[str, Any]:
        def png(a: Array | None) -> str | None:
            return None if a is None else base64.b64encode(cv2.imencode(".png", a)[1].tobytes()).decode("ascii")

        return {"batch": self.batch, "notes": self.notes,
                "tiles": [{"image": png(t.image), "text": t.text} for t in self.tiles]}

    def sheet(self, columns: int = 4) -> Array | None:
        """All pictures in one, each with its text below."""
        tiles = [t for t in self.tiles if t.image is not None]
        if not tiles:
            return None
        columns = min(columns, len(tiles))
        w = max(min(SIDE, t.image.shape[1]) if t.image.shape[1] >= t.image.shape[0] else SIDE for t in tiles)
        w = max(w, 200)
        cells = []
        for t in tiles:
            h0, w0 = t.image.shape[:2]
            f = min(w / w0, w / h0)
            size = (max(1, round(w0 * f)), max(1, round(h0 * f)))
            im = cv2.resize(t.image, size, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_NEAREST)
            cell = np.full((im.shape[0] + 24, w, 3), 24, np.uint8)
            cell[:im.shape[0], (w - im.shape[1]) // 2:][:, :im.shape[1]] = im
            text = t.text.encode("ascii", "replace").decode()[:w // 7]
            cv2.putText(cell, text, (4, im.shape[0] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1,
                        cv2.LINE_AA)
            cells.append(cell)
        rows = []
        for k in range(0, len(cells), columns):
            some = cells[k:k + columns]
            row = np.full((max(c.shape[0] for c in some) + 8, columns * (w + 8), 3), 24, np.uint8)
            for i, c in enumerate(some):
                row[:c.shape[0], i * (w + 8):i * (w + 8) + w] = c
            rows.append(row)
        return np.concatenate(rows)


def preview_apart(recipe: str | Path, overrides: list[str], count: int = 8, timeout: float = 300.0,
                  started: Any = None, output: str | Path | None = None) -> dict[str, Any]:
    """:func:`preview` in a process of its own, for the interfaces; ``ValueError`` says what is wrong. ``output``: a
    file for all pictures in one."""
    try:
        out = apart(["preview", str(recipe), "--count", str(count), *(["--output", str(output)] if output else []),
                     *(["--set", *overrides] if overrides else [])], timeout, started)
    except TimeoutError:
        raise ValueError(f"the first batches took longer than {timeout:.0f} s") from None
    except ChildProcessError as e:
        raise ValueError(f"the process that made the preview ended unexpectedly ({e})") from None
    if p := out.get("problem"):
        raise ValueError(str(Problem(p["message"], p["file"], p["line"])))
    return out


def preview(recipe: dict[str, Any], count: int = 8) -> Preview:
    if not 1 <= count <= MAX_COUNT:
        raise ValueError(f"a preview shows 1 to {MAX_COUNT} samples")
    state, out = torch.get_rng_state(), Preview()
    try:
        with tempfile.TemporaryDirectory(prefix="cvlib-preview-", ignore_cleanup_errors=True) as tmp:
            trainer = quiet_trainer(recipe, Path(tmp) / "run")
            (_own if recipe.get("experiment") else _built_in)(trainer, trainer._train_loader(), count, out)
    finally:
        torch.set_rng_state(state)
    return out


def quiet_trainer(recipe: dict[str, Any], folder: Path) -> Any:
    """The trainer of a recipe for its data alone: nothing is downloaded, logged or kept."""
    recipe = copy.deepcopy(recipe)
    if recipe.pop("distill", None):  # may be all that has a weight
        recipe["losses"] = [{**e, "weight": 1.0} if isinstance(e, dict) and "weight" in e else e
                            for e in recipe.get("losses") or []] or None
    for k in ("pretrained", "lora"):  # the data does not depend on them
        recipe.pop(k, None)
    recipe.setdefault("data", {})["num_workers"] = 0
    recipe["train"] = {**(recipe.get("train") or {}), "tensorboard": False, "ema": False}
    trainer = trainer_class(recipe)(recipe, folder, device="cpu", logger=_Silent())
    trainer._print = lambda msg: None
    return trainer


# ---------------------------------------------------------------------------- the built-in tasks
def _built_in(trainer: Any, loader: Any, count: int, out: Preview) -> None:
    look = Look(trainer)
    empty = 0
    for images, targets, metas in loader:
        images, targets = trainer._prepare(images, targets)
        out.batch = out.batch or f"{shapes(images)}, targets {shapes(targets[0]) if targets else '-'}"
        for x, t, m in zip(images, targets, metas):
            bad = [k for k, v in (("input", x), *t.items()) if v.is_floating_point() and not torch.isfinite(v).all()]
            if bad:
                out.notes.append(f"sample {len(out.tiles) + 1}: {', '.join(bad)} holds values that are not finite")
            image, text = look(x, {k: v.detach().cpu() for k, v in t.items()}, m)
            empty += text == NOTHING
            out.tiles.append(Tile(image, text))
            if len(out.tiles) == count:
                break
        if len(out.tiles) == count:
            break
    if not out.tiles:
        _first([])
    if empty * 2 > len(out.tiles):
        out.notes.append(f"{empty} of {len(out.tiles)} samples have no object: check the labels, and whether the "
                         "crops are too small")


NOTHING = "no object"


class Look:
    """Draws a sample of any built-in task from what its target holds."""

    def __init__(self, trainer: Any) -> None:
        kit = getattr(trainer, "kit", None)
        self.names = list(recipe_class_names(trainer.recipe) or [])
        self.classes = [dict(c) for c in (getattr(kit, "classes", None) or getattr(trainer.train_set, "classes", None)
                                          or []) if isinstance(c, dict)]
        if self.classes and not trainer.recipe.get("class_names"):
            self.names = [str(c.get("name")) for c in self.classes]
        skeleton = getattr(kit, "skeleton", None) or getattr(trainer.train_set, "skeleton", None)
        self.edges = [list(e) for e in getattr(skeleton, "edges", None) or []]
        self.skeleton, self.norm = skeleton, getattr(kit, "norm", None)

    def name(self, i: int) -> str:
        return self.names[i] if 0 <= i < len(self.names) else str(i)

    def __call__(self, x: torch.Tensor, t: dict[str, torch.Tensor], meta: dict[str, Any]) -> tuple[Array | None, str]:
        a = x.detach().float().cpu().numpy()
        if "pose" in t:
            return self.pose(t["pose"].numpy()), "3D pose"
        if a.ndim == 3 and a.shape[0] not in (1, 3):
            return None, shapes(x)
        if a.ndim == 3 and "start_frame" in meta:  # [x y score, time, joints]
            return self.window(a), self.labels(t)
        if a.ndim == 4:  # [C, T, H, W]: a clip, or a pair
            return self.clip(a.transpose(1, 0, 2, 3), t)
        return self.picture(_bgr(a), t, meta)

    def labels(self, t: dict[str, torch.Tensor]) -> str:
        v = t.get("labels")
        if v is None:
            return ""
        if v.dtype == torch.bool:
            return ", ".join(self.name(i) for i in v.nonzero().flatten().tolist()) or NOTHING
        return ", ".join(self.name(i) for i in v.flatten().tolist()[:6])

    # ------------------------------------------------------------------ pictures
    def picture(self, im: Array, t: dict[str, torch.Tensor], meta: dict[str, Any]) -> tuple[Array, str]:
        if "boxes" in t:
            return self.boxes(im, t)
        if "heatmaps" in t:
            return self.points(im, t)
        if "text" in t:
            return im, str(meta.get("text", ""))
        if "anomaly" in t:
            m = t["mask"].numpy() > 0
            return _tint(im, m, (60, 60, 230)), "anomalous" if bool(t["anomaly"].any()) else "good"
        parts: list[Array] = []
        texts = []
        mask = t.get("mask", t.get("semantic"))
        if mask is not None and not mask.is_floating_point() and mask.shape == im.shape[:2]:
            parts.append(self.mask(im, mask.numpy()))
            here = [i for i in mask.unique().tolist() if 0 <= i < max(len(self.names), 1)]
            texts.append(", ".join(self.name(i) for i in here[:6]) or NOTHING)
        if "center" in t:
            for y, x in _peaks(t["center"].numpy()):
                cv2.circle(parts[0] if parts else im, (x, y), 3, (255, 255, 255), -1, cv2.LINE_AA)
        if "depth" in t:
            from cvlib.kits.dense import colorize

            d = t["depth"].numpy()
            ok = np.isfinite(d) & (d > 0)
            parts.append(colorize(d, ok))
            texts.append(f"depth {d[ok].min():.3g} to {d[ok].max():.3g}" if ok.any() else "no depth")
        if parts:
            return np.concatenate([im, *parts], 1) if "depth" in t else parts[0], "; ".join(texts)
        return im, self.labels(t) or shapes(t)

    def mask(self, im: Array, m: Array) -> Array:
        classes = self.classes or [{"id": i, "name": n} for i, n in enumerate(self.names)]
        out = im.copy()
        for i in np.unique(m):
            if 0 <= i < len(classes):  # the target holds positions in the class map
                color = classes[i].get("color")
                one = np.where(m == i, 1, IGNORE_VALUE).astype(np.uint8)
                if color:
                    out = np.where((m == i)[..., None], paint(im, one, [{"id": 1, "name": "", "color": color}]), out)
                else:
                    out = np.where((m == i)[..., None], _tint(im, m == i, _color(int(i))), out)
        return out

    def boxes(self, im: Array, t: dict[str, torch.Tensor]) -> tuple[Array, str]:
        b, labels = t["boxes"].numpy(), t["labels"].tolist()
        out = im.copy()
        width = max(1, round(min(im.shape[:2]) / 300))
        if "masks" in t and len(labels):
            for m, c in zip(t["masks"].numpy(), labels):
                m = cv2.resize(m.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) \
                    if m.shape != im.shape[:2] else m
                out = _tint(out, m > 0, _color(int(c)))
        if b.shape[-1] == 5:
            from cvlib.ops.rotated import corners

            shown = corners(b)
        else:
            shown = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], 1)
        for p, c in zip(shown, labels):
            if np.isfinite(p).all():
                p = p.clip(-4 * max(im.shape), 4 * max(im.shape))
                cv2.polylines(out, [np.round(p).astype(np.int32)], True, _color(int(c)), 2 * width)
                _label(out, self.name(int(c)), int(p[:, 0].min()), int(p[:, 1].min()) - 2, _color(int(c)), 0.4)
        counted: dict[str, int] = {}
        for c in labels:
            counted[self.name(int(c))] = counted.get(self.name(int(c)), 0) + 1
        return out, ", ".join(f"{k} x{n}" if n > 1 else k for k, n in counted.items()) or NOTHING

    def points(self, im: Array, t: dict[str, torch.Tensor]) -> tuple[Array, str]:
        heat, weights = t["heatmaps"].numpy(), t["weights"].flatten().numpy()
        k, h, w = heat.shape
        kps = []
        for j in range(k):
            y, x = np.unravel_index(int(heat[j].argmax()), (h, w))
            kps.append([(x + 0.5) * im.shape[1] / w, (y + 0.5) * im.shape[0] / h,
                        1.0 if weights[j] > 0 and heat[j].max() > 0 else 0.0])
        n = sum(p[2] > 0 for p in kps)
        return draw_keypoints(im, [{"keypoints": kps}], self.edges, 0.5), f"{n} of {k} points" if n else NOTHING

    # ------------------------------------------------------------------ several pictures, or none
    def clip(self, frames: Array, t: dict[str, torch.Tensor]) -> tuple[Array, str]:
        if "flow" in t:
            from cvlib.kits.flow import flow_color

            f, ok = t["flow"].numpy().transpose(1, 2, 0), t["valid"].numpy()
            shown = flow_color(np.where(ok[..., None], f, 0))
            shown[~ok] = 0
            most = float(np.linalg.norm(f[ok], axis=1).max()) if ok.any() else 0.0
            return np.concatenate([_bgr(frames[0]), _bgr(frames[1]), shown], 1), f"moves up to {most:.1f} px"
        at = np.unique(np.linspace(0, len(frames) - 1, min(len(frames), 4)).round().astype(int))
        tiles = []
        for i in at:
            im = _bgr(frames[i])
            if "index" in t:  # the object of every pixel, 0 for none
                m = t["index"][i].numpy()
                for v in np.unique(m):
                    im = _tint(im, m == v, _color(int(v))) if v > 0 and v != IGNORE_VALUE else im
            tiles.append(im)
        n = int((t["index"].unique() > 0).sum()) if "index" in t else 0
        return np.concatenate(tiles, 1), self.labels(t) or (f"{n} objects" if n else NOTHING)

    def window(self, a: Array) -> Array | None:
        from cvlib.kits.interaction import draw_pair

        k = getattr(self.skeleton, "num_keypoints", a.shape[2])
        a = a if a.shape[2] == 2 * k else np.concatenate([a, np.zeros_like(a)], 2)
        return draw_pair(a, self.edges) if (a[2] > 0).any() else None

    def pose(self, p: Array) -> Array | None:
        from cvlib.kits.pose3d import draw_pose

        p = self.norm.pose(p[..., p.shape[-1] // 2].T)
        return draw_pose(p, self.skeleton, 220)


def _bgr(a: Array) -> Array:
    """``[C, H, W]`` as the trainers have it: BGR, 0 to 255, before the model normalises it."""
    a = np.nan_to_num(a).clip(0, 255).round().astype(np.uint8).transpose(1, 2, 0)
    return np.ascontiguousarray(np.repeat(a, 3, 2) if a.shape[2] == 1 else a)


def _tint(im: Array, where: Array, color: tuple[int, int, int]) -> Array:
    out = im.copy()
    out[where] = (out[where] * 0.5 + np.asarray(color, np.float32) * 0.5).round().astype(np.uint8)
    return out


def _peaks(heat: Array) -> list[tuple[int, int]]:
    top = (heat >= cv2.dilate(heat, np.ones((7, 7), np.uint8))) & (heat > 0.99)
    return [(int(y), int(x)) for y, x in zip(*np.nonzero(top))]


# ---------------------------------------------------------------------------- an own experiment
def _own(trainer: Any, loader: Any, count: int, out: Preview) -> None:
    from cvlib.kits.own import batch_size

    for batch in loader:
        if batch is None:
            out.notes.append("the experiment has no training data: its training step makes everything itself")
            return
        out.batch = out.batch or shapes(batch)
        n = batch_size(batch)
        out.tiles += own_tiles(batch, min(n, count - len(out.tiles)))
        if any(v.is_floating_point() and not torch.isfinite(v).all() for v in every_tensor(batch)):
            out.notes.append("a batch holds values that are not finite")
        if len(out.tiles) >= count:
            break
    if not out.tiles:
        _first([])
    if all(t.image is None for t in out.tiles):
        out.notes.append("nothing in a batch looks like a picture ([C, H, W] with 1 or 3 channels): its numbers are "
                         "shown instead")
    out.notes = list(dict.fromkeys(out.notes))


def own_tiles(batch: Any, count: int) -> list[Tile]:
    """The first samples of a batch of any form."""
    from cvlib.kits.own import batch_size

    n, flat, out = batch_size(batch), every_tensor(batch), []
    for i in range(min(n, count)):
        shown = [_show(v[i]) for v in flat if v.dim() and len(v) == n]
        out.append(Tile(_beside([s for s in shown if isinstance(s, np.ndarray)]),
                        " | ".join(s for s in shown if isinstance(s, str))))
    return out


def every_tensor(v: Any) -> list[torch.Tensor]:
    if isinstance(v, torch.Tensor):
        return [v.detach().cpu()]
    if isinstance(v, dict):
        v = list(v.values())
    return [t for x in v for t in every_tensor(x)] if isinstance(v, (list, tuple)) else []


def _show(v: torch.Tensor) -> Array | str:
    from cvlib.analysis.features import _picture

    p = _picture(v.float() if v.dtype == torch.uint8 else v)
    if p is not None:
        a = p.float().numpy()
        lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
        if v.dtype == torch.uint8:
            lo, hi = 0.0, 255.0
        elif lo >= 0 and hi <= 1:
            lo, hi = 0.0, 1.0
        return _bgr((a[::-1] - lo) / max(hi - lo, 1e-6) * 255)  # RGB in whatever range the user's code works in
    if v.numel() == 1:
        x = v.item()
        return f"{x:.4g}" if isinstance(x, float) else str(x)
    if v.numel() <= 6:
        return "[" + ", ".join(f"{x:.3g}" if isinstance(x, float) else str(x) for x in v.flatten().tolist()) + "]"
    f = v.float()
    f = f[torch.isfinite(f)]
    span = f"{float(f.min()):.3g} to {float(f.max()):.3g}" if f.numel() else "nothing finite"
    return f"{shapes(v)}: {span}"


def _beside(pictures: list[Array]) -> Array | None:
    if not pictures:
        return None
    h = max(p.shape[0] for p in pictures)
    same = [p if p.shape[0] == h else cv2.resize(p, (max(1, math.ceil(p.shape[1] * h / p.shape[0])), h),
                                                 interpolation=cv2.INTER_NEAREST) for p in pictures]
    return np.concatenate(same, 1)

"""What is in the data: pictures that are there twice, in the training and the validation set too, pictures unlike all
others, the ones most like a given one, and which unlabelled pictures are worth labelling next.

``explore.json``: ``{"features", "splits": [{"name", "count", "pool"}], "items": [{"key", "split", "text", "path",
"item"}], "sheets", "neighbours": [[position]], "nearness": [[similarity]], "groups": [{"items", "splits", "nearness",
"texts_differ"}], "leaked": {split: {split: count}}, "outliers": [{"item", "score"}], "blank": [position],
"suggested": [{"item", "distance"}], "notes"}``. Positions refer to ``items``.

*Duplicates* are found from the pixels alone (:func:`fingerprint`), whatever the features are: the same picture saved
again, resized, brighter or slightly changed, and neighbouring frames of a video. *Neighbours, outliers and suggestions*
use the features: those of a trained model, of DINOv2 (Oquab et al., 2023), or coarse colours and shapes.

*Suggestions* are the k-center greedy choice of Sener and Savarese (Active Learning for Convolutional Neural Networks: A
Core-Set Approach, ICLR 2018): again and again the unlabelled picture that is farthest from everything labelled or
chosen so far. It covers the data and knows nothing about what a model gets wrong; it also likes odd pictures.

Nothing is deleted or changed: the result is a list.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import os
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from cvlib.analysis import AnalysisError
from cvlib.analysis.features import THUMB, _Collect, pooled, sheets
from cvlib.engine.report import write_json_atomic
from cvlib.imageio import imread

FILE = "explore.json"
MAX_ITEMS = 20000
SMALL = 32  # side of the pictures that are compared
SAME = 0.98  # correlation from which two pictures count as one
NEAR = 8  # neighbours kept for each picture
FLAT = 1.5  # grey levels: below this spread a picture shows nothing
ODD = 3.5  # robust standard deviations
PIXELS, DINO = "pixels", "dinov2"
DINO_WEIGHTS, DINO_RECIPE = "dinov2_vits14", "recipes/dinov2_vits14_cls.yaml"
NOT_ONE_PICTURE = ("own", "action", "interaction", "pose3d", "flow", "video", "vos")
NEEDS_PICTURES = "{name} does not take single pictures; use a model that does, or dinov2"
LABELLED, UNLABELLED = "labelled", "unlabelled"
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
Array = np.ndarray


class ModelIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipe: str
    weights: str
    set: list[str] = Field(default_factory=list)
    name: str = ""


class ExploreSpec(BaseModel):
    """The pictures come from the ``train`` and ``val`` data of a ``recipe``, from ``folders`` or from a ``dataset`` of
    the annotation pages. ``pool``: a folder of pictures without labels to choose from."""

    model_config = ConfigDict(extra="forbid")
    analysis: Literal["explore"]
    recipe: str | None = None
    set: list[str] = Field(default_factory=list)
    folders: list[str] = Field(default_factory=list)
    dataset: int | None = None
    db: str | None = None  # the database the data set is in; default: that of this user
    pool: str | None = None
    features: Literal["pixels", "dinov2"] = PIXELS
    model: ModelIn | None = None  # instead of ``features``
    node: str | None = None
    like: str | None = None  # a picture: which ones are most like it
    suggest: int = Field(20, ge=0, le=1000)
    outliers: int = Field(20, ge=0, le=1000)
    same: float = Field(SAME, ge=0.5, le=1)
    limit: int | None = Field(None, ge=2)
    workers: int | None = Field(None, ge=0)
    name: str = ""

    def title(self) -> str:
        what = Path(self.recipe).stem if self.recipe else f"dataset {self.dataset}" if self.dataset is not None else \
            Path(self.folders[0]).name if self.folders else "pictures"
        return self.name or f"{what}-explore"


@dataclass
class Item:
    key: str
    split: str
    small: Array  # [SMALL, SMALL, 3] of a picture; the numbers of anything else, floats with the channels first
    text: str = ""
    path: str | None = None
    item: int | None = None  # of the annotation pages
    thumb: Array | None = None
    feature: torch.Tensor | None = None


@dataclass
class Found:
    items: list[Item] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------- checks
def check(spec: ExploreSpec) -> list[str]:
    """Warnings; :class:`AnalysisError` for what would fail after a long wait."""
    from cvlib.tasks import check_recipe_file

    given = [bool(spec.recipe), bool(spec.folders), spec.dataset is not None]
    if sum(given) != 1:
        raise AnalysisError("name what to look at: a recipe, folders of pictures or a data set, and only one of them")
    warnings: list[str] = []
    if spec.recipe:
        if not Path(spec.recipe).is_file():
            raise AnalysisError(f"there is no recipe {spec.recipe}")
        errors, warnings = check_recipe_file(spec.recipe, spec.set, "train", None)
        if errors:
            raise AnalysisError("; ".join(errors))
    elif spec.set:
        raise AnalysisError("set changes a recipe, and none is named")
    for f in [*spec.folders, *([spec.pool] if spec.pool else [])]:
        if not Path(f).is_dir():
            raise AnalysisError(f"there is no folder {f}")
    names = [Path(f).resolve() for f in [*spec.folders, *([spec.pool] if spec.pool else [])]]
    for a in names:
        for b in names:
            if a is not b and (a == b or a in b.parents):
                raise AnalysisError(f"{b} is in {a}: its pictures would be found twice")
    if spec.dataset is not None:
        from cvlib.annotate import AnnotationStore

        try:
            AnnotationStore(spec.db).get_dataset(spec.dataset)
        except KeyError:
            raise AnalysisError(f"there is no data set {spec.dataset}") from None
    if spec.like and not Path(spec.like).is_file():
        raise AnalysisError(f"there is no picture {spec.like}")
    if spec.model:
        from cvlib.analysis.jobs import check_model

        found, task = check_model(spec.model)
        warnings += found
        if task in NOT_ONE_PICTURE:
            raise AnalysisError(NEEDS_PICTURES.format(name=spec.model.name or Path(spec.model.recipe).stem))
    elif spec.node:
        raise AnalysisError("node is a part of a model, and none is named")
    return warnings


# ---------------------------------------------------------------------------- where the pictures come from
def shrink(a: Array) -> Array:
    if a.ndim == 2:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    return cv2.resize(a, (SMALL, SMALL), interpolation=cv2.INTER_AREA)


def thumb_of(a: Array) -> Array:
    f = THUMB / max(a.shape[:2])
    size = (max(1, round(a.shape[1] * f)), max(1, round(a.shape[0] * f)))
    return cv2.resize(a, size, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)


def spread(n: int, limit: int) -> list[int]:
    return list(range(n)) if n <= limit else [i * n // limit for i in range(limit)]


class _Files(torch.utils.data.Dataset):
    """Pictures of a folder or of a data set of the annotation pages."""

    def __init__(self, rows: list[tuple[str, str, str, int | None]], reader: Callable[[Array], Any] | None) -> None:
        self.rows, self.reader = rows, reader

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Item | str:
        key, split, path, item = self.rows[i]
        a = imread(path)
        if a is None:
            return f"cannot read {path}"
        return Item(key, split, shrink(a), "", path, item, thumb_of(a), self.reader(a) if self.reader else None)


class _Samples(torch.utils.data.Dataset):
    """The samples of a task as its evaluation sees them, without augmentation."""

    def __init__(self, data: Any, collate: Callable[[list[Any]], Any], at: list[int], split: str, look: Any,
                 keys: list[str] | None, reader: Callable[[Array], Any] | None) -> None:
        self.data, self.collate, self.at, self.split = data, collate, at, split
        self.look, self.keys, self.reader = look, keys, reader

    def __len__(self) -> int:
        return len(self.at)

    def __getitem__(self, i: int) -> Item | str:
        try:
            images, targets, metas = self.collate([self.data[self.at[i]]])
        except (ValueError, OSError) as e:  # a broken file is a finding, and no reason to give up on the others
            return str(e)
        x, t, meta = images[0], targets[0] if targets else {}, metas[0]
        path = meta.get("file") or self.file(self.at[i])
        key = self.keys[self.at[i]] if self.keys else str(meta.get("file") or self.at[i])
        picture, text = self.picture(x, t, meta)
        path = str(path) if path and Path(str(path)).is_file() else None
        if picture is None:
            v = x.float().numpy()
            if v.size < 2:
                return f"{key}: nothing in the sample looks like a picture"
            return Item(key, self.split, v, text, path)
        return Item(key, self.split, shrink(picture), text, path, None, thumb_of(picture),
                    self.reader(picture) if self.reader else None)

    def file(self, i: int) -> Path | None:
        if hasattr(self.data, "img_dir") and hasattr(self.data, "images"):
            return Path(self.data.img_dir) / self.data.images[i]["file_name"]
        return None

    def picture(self, x: torch.Tensor, t: dict[str, Any], meta: dict[str, Any]) -> tuple[Array | None, str]:
        if x.numel() < 2 and meta.get("frames"):  # a video that the evaluation reads by itself
            return imread(str(meta["frames"][0])), ""
        x = x[len(x) // 2] if x.dim() == 5 else x  # several clips of a video: the middle one
        only = {k: v for k, v in t.items() if isinstance(v, torch.Tensor)}
        text = ""
        with contextlib.suppress(KeyError, ValueError, IndexError, TypeError, RuntimeError):
            text = self.look(x, only, meta)[1]
            text = "" if text.startswith(("{", "[")) else text  # only the form of the target
        from cvlib.engine.preview import _bgr

        a = x.float().numpy()
        if a.ndim == 3 and a.shape[0] in (1, 3) and min(a.shape[1:]) > 3 and "start_frame" not in meta:
            return _bgr(a), text
        if a.ndim == 4 and a.shape[0] in (1, 3):  # a clip or a pair: some of its frames side by side
            at = np.unique(np.linspace(0, a.shape[1] - 1, min(a.shape[1], 4)).round().astype(int))
            return np.concatenate([_bgr(a[:, i]) for i in at], 1), text
        return None, text


def _loaded(data: Any, workers: int) -> Iterator[Any]:
    yield from torch.utils.data.DataLoader(data, batch_size=None, num_workers=workers)


def from_files(rows: list[tuple[str, str, str, int | None]], reader: Any, limit: int, workers: int,
               say: Callable[[int, int], None]) -> Found:
    out = Found()
    at = spread(len(rows), limit)
    if len(at) < len(rows):
        out.notes.append(f"looked at {len(at)} of {len(rows)} pictures, spread evenly")
    bad = []
    for i, one in enumerate(_loaded(_Files([rows[i] for i in at], reader), workers), 1):
        bad.append(one) if isinstance(one, str) else out.items.append(one)
        say(i, len(at))
    if bad:
        out.notes.append(f"{len(bad)} files could not be read: {', '.join(b[12:] for b in bad[:5])}"
                         + (" …" if len(bad) > 5 else ""))
    return out


def pictures_in(folder: str, split: str) -> list[tuple[str, str, str, int | None]]:
    root = Path(folder)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in SUFFIXES and p.is_file())
    if not files:
        raise AnalysisError(f"there are no pictures in {root}")
    return [(p.relative_to(root).as_posix(), split, str(p), None) for p in files]


def dataset_rows(dataset_id: int, db: str | None = None) -> tuple[list[tuple[str, str, str, int | None]], list[str]]:
    from cvlib.annotate import AnnotationStore

    store, rows, videos, after = AnnotationStore(db), [], 0, None
    while True:
        page = store.list_items(dataset_id, after=after, limit=1000)
        for it in page["items"]:
            if it["kind"] != "image":
                videos += 1
                continue
            split = LABELLED if it["status"] in ("done", "reviewed") else UNLABELLED
            rows.append((it["name"], split, it["path"], it["id"]))
        after = page["next"]
        if after is None:
            break
    notes = [f"{videos} videos were left out: only pictures are looked at"] if videos else []
    if not rows:
        raise AnalysisError(f"data set {dataset_id} has no pictures")
    return rows, notes


def _trainer(recipe: dict[str, Any], folder: Path) -> Any:
    from cvlib.engine.preview import quiet_trainer

    return quiet_trainer(recipe, folder)


def _shorten(items: list[Item]) -> None:
    """Names that are whole paths lose the folder that all have in common."""
    if len(items) > 1 and all(Path(it.key).is_absolute() for it in items):
        with contextlib.suppress(ValueError):  # on several drives
            root = Path(os.path.commonpath([str(Path(it.key).parent) for it in items]))
            for it in items:
                it.key = Path(it.key).relative_to(root).as_posix()


def _collate(trainer: Any) -> Any:
    from cvlib.data.loader import collate

    kit = getattr(trainer, "kit", None)
    return kit.collate if kit else getattr(trainer, "COLLATE", None) or collate


def _reads(recipe: dict[str, Any], split: str, folder: Path) -> Any:
    """A trainer whose validation data is ``split``: it reads samples without augmentation. ``None``: it refuses the
    training data."""
    if split == "val":
        return _trainer(recipe, folder / "val")
    train = copy.deepcopy(recipe["data"]["train"])
    if isinstance(train, dict) and _task(recipe) in ("anomaly", "flow"):
        train.setdefault("split", "train")  # what the training reads when nothing is said
    for n, other in enumerate((recipe["data"]["train"], recipe["data"].get("val"))):
        if not other:
            continue
        r = copy.deepcopy(recipe)
        r["data"].update({"train": copy.deepcopy(other), "val": copy.deepcopy(train)})
        with contextlib.suppress(ValueError, OSError, KeyError):  # some refuse the same data on both sides
            return _trainer(r, folder / f"train{n}")
    return None


def _task(recipe: dict[str, Any]) -> str:
    from cvlib.tasks import recipe_task

    return recipe_task(recipe).name


def from_recipe(recipe: dict[str, Any], reader: Any, limit: int, workers: int | None,
                say: Callable[[int, int], None]) -> Found:
    """The training and the validation data as the evaluation of the task reads them."""
    from cvlib.analysis.pictures import dataset_keys
    from cvlib.engine.preview import Look

    out = Found()
    data = recipe.get("data") or {}
    workers = int(data.get("num_workers", 0) or 0) if workers is None else workers
    parts: list[tuple[str, Any, Any, Any]] = []
    with tempfile.TemporaryDirectory(prefix="cvlib-explore-", ignore_cleanup_errors=True) as tmp:
        if recipe.get("experiment"):
            tr = _trainer(recipe, Path(tmp) / "a")
            return _own(tr, out, limit, say)
        for split in ("train", "val"):
            if not data.get(split):
                continue
            tr = _reads(recipe, split, Path(tmp))
            if tr is not None:
                parts.append((split, tr.val_set, _collate(tr), Look(tr)))
            else:  # the evaluation cannot read training data
                tr = _trainer(recipe, Path(tmp) / "augmented")
                parts.append((split, tr.train_set, _collate(tr), Look(tr)))
                out.notes.append("the training data is looked at with its augmentation: duplicates in it may be missed")
        total = sum(len(d) for _, d, _, _ in parts)
        share = {split: max(1, min(len(d), round(limit * len(d) / total) if total > limit else len(d)))
                 for split, d, _, _ in parts}
        done, every = 0, sum(share.values())
        if every < total:
            out.notes.append(f"looked at {every} of {total} samples, spread evenly")
        bad = []
        for split, d, collate, look in parts:
            samples = _Samples(d, collate, spread(len(d), share[split]), split, look, dataset_keys(d), reader)
            for one in _loaded(samples, workers):
                bad.append(one) if isinstance(one, str) else out.items.append(one)
                done += 1
                say(done, every)
        if bad:
            out.notes.append(f"{len(bad)} samples were left out; {bad[0]}")
        _shorten(out.items)
    return out


def _own(trainer: Any, out: Found, limit: int, say: Callable[[int, int], None]) -> Found:
    """An experiment gives its samples as it likes: every batch is taken apart."""
    from cvlib.engine.preview import every_tensor, own_tiles
    from cvlib.kits.own import batch_size

    sets = [("train", trainer.train_set), ("val", trainer.kit.data(trainer.exp, "val"))]
    sets = [(s, d) for s, d in sets if d is not None]
    if not sets:
        raise AnalysisError("the experiment has no data set: its training step makes everything itself")
    for split, d in sets:
        took, most = 0, max(2, limit // len(sets))
        for batch in trainer.kit.loader(trainer.exp, d, trainer.device_batch, False, 0, 0):
            n, flat = batch_size(batch), every_tensor(batch)
            tiles = own_tiles(batch, n)
            for i in range(min(n, most - took)):
                im, text = tiles[i].image, tiles[i].text
                text = text if all(w.lstrip("-").isdigit() for w in text.split(" | ")) else ""
                key = f"{split} {took}"
                if im is not None:
                    out.items.append(Item(key, split, shrink(im), text, None, None, thumb_of(im)))
                else:
                    v = [t[i].float().flatten() for t in flat if t.dim() and len(t) == n and t[i].numel() > 1]
                    if v:
                        out.items.append(Item(key, split, torch.cat(v).numpy(), text))
                took += 1
            say(took, most)
            if took >= most:
                out.notes.append(f"{split}: looked at the first {took} samples")
                break
    if not out.items:
        raise AnalysisError("the samples of the experiment are single numbers: there is nothing to compare")
    out.notes.append("the experiment's own data set is used as it is; if it augments the training data, duplicates may "
                     "be missed")
    return out


# ---------------------------------------------------------------------------- what describes a picture
def fingerprint(small: Array) -> tuple[Array, float]:
    """``(values with mean 0 and length 1, spread)``: the product of two of them is a correlation, which brightness and
    contrast do not change. Every channel has the mean 0: a common colour does not make two pictures alike."""
    v = np.nan_to_num(small.astype(np.float32))
    v = v - v.mean((0, 1) if picture(small) else tuple(range(1, v.ndim)) if v.ndim > 1 else None, keepdims=True)
    v = v.ravel()
    length = float(np.linalg.norm(v))
    return v / max(length, 1e-6), length / max(v.size, 1) ** 0.5


def picture(small: Array) -> bool:
    return small.dtype == np.uint8


def coarse(small: Array) -> Array:
    """What is where, roughly, with its colours: 8 x 8 fields. The constant at the end keeps the brightness when the
    vector gets the length 1."""
    if not picture(small):
        return fingerprint(small)[0]
    fields = cv2.resize(small, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255 - 0.5
    return np.append(fields, np.float32(4))


class ModelFeatures:
    """The features that a part of an image model gives for a picture."""

    def __init__(self, recipe: dict[str, Any], weights: str, name: str, node: str | None, device: str | None,
                 partly: bool = False) -> None:
        from cvlib.engine.predictor import _load, check_whole_load, input_size, pick_device
        from cvlib.tasks import recipe_task

        task = recipe_task(recipe)
        if task.name in NOT_ONE_PICTURE:
            raise AnalysisError(NEEDS_PICTURES.format(name=name))
        self.name, self.device, self.size = name, pick_device(device), input_size(recipe, 224)
        det, report = _load(recipe, weights, self.device)
        if not partly:
            check_whole_load(report, name, "model")
        self.det, self.kept = det, []
        probe = _Collect(node, [], False, False, 1)
        module = probe._modules(det.model)
        self.node = str(probe.node)
        graph = getattr(det.model, "graph", None)
        channels = {r.spec.id: r.out_shapes[0].channels for r in graph.order} if hasattr(graph, "order") else {}
        module[self.node].register_forward_hook(
            lambda m, i, o: self.kept.append(pooled(o, channels.get(self.node))))
        x = next(det.parameters())
        self.dtype = x.dtype

    def read(self, a: Array) -> torch.Tensor:
        """The picture at the model's size, its sides kept in proportion by a crop of the middle."""
        h, w = self.size
        f = max(h / a.shape[0], w / a.shape[1])
        a = cv2.resize(a, (max(w, round(a.shape[1] * f)), max(h, round(a.shape[0] * f))),
                       interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
        y, x = (a.shape[0] - h) // 2, (a.shape[1] - w) // 2
        return torch.from_numpy(a[y:y + h, x:x + w].transpose(2, 0, 1).copy())

    @torch.no_grad()
    def __call__(self, batch: list[torch.Tensor]) -> torch.Tensor:
        self.kept = []
        self.det.model(self.det.normalize(torch.stack(batch).to(self.device).float()))
        if not self.kept or self.kept[0] is None or len(self.kept[0]) != len(batch):
            raise AnalysisError(f"{self.node} of {self.name} gives no features for each picture; name another part")
        return self.kept[0]


class _Reader:
    """Makes the model's input of a picture; without the model, so that other processes can have it."""

    def __init__(self, size: tuple[int, int]) -> None:
        self.size = size

    def __call__(self, a: Array) -> torch.Tensor:
        return ModelFeatures.read(self, a)  # type: ignore[arg-type]


def model_features(spec: ExploreSpec, device: str | None) -> ModelFeatures | None:
    from cvlib.core.config import load_recipe

    if spec.model:
        m = spec.model
        return ModelFeatures(load_recipe(m.recipe, m.set, m.weights), m.weights, m.name or Path(m.recipe).stem,
                             spec.node, device)
    if spec.features == PIXELS:
        return None
    from cvlib.home import share_dir

    return ModelFeatures(load_recipe(share_dir() / "configs" / DINO_RECIPE), DINO_WEIGHTS, DINO, None, device, True)


# ---------------------------------------------------------------------------- what is alike
def pairs_above(x: torch.Tensor, least: float, chunk: int = 1024) -> Iterator[tuple[int, int, float]]:
    for a in range(0, len(x), chunk):
        s = x[a:a + chunk] @ x[a:].T
        i, j = (s >= least).nonzero(as_tuple=True)
        for p, q in zip(i.tolist(), j.tolist()):
            if q > p:
                yield a + p, a + q, float(s[p, q])


def groups_of(items: list[Item], least: float) -> tuple[list[list[int]], dict[int, float], list[int]]:
    """``(groups, nearness of a member to the first of its group, blank pictures)``. A group holds every picture that is
    the same as its first one."""
    prints = [fingerprint(it.small) for it in items]
    blank = [i for i, (_, s) in enumerate(prints) if s < (FLAT if picture(items[i].small) else 1e-6)]
    skip = set(blank)
    near: dict[int, list[tuple[int, float]]] = {}
    sizes: dict[int, list[int]] = {}
    for i, (v, _) in enumerate(prints):
        if i not in skip:
            sizes.setdefault(v.size, []).append(i)
    for at in sizes.values():
        x = torch.from_numpy(np.stack([prints[i][0] for i in at]))
        # numbers that are no picture, such as poses, are the same only when hardly anything differs
        for p, q, s in pairs_above(x, least if picture(items[at[0]].small) else 1 - (1 - least) / 20):
            near.setdefault(at[p], []).append((at[q], s))
            near.setdefault(at[q], []).append((at[p], s))
    left, groups, close = set(near), [], {}
    while left:  # the picture with the most copies first: a chain of slow changes does not become one group
        first = max(left, key=lambda i: (sum(j in left for j, _ in near[i]), -i))
        members = {j: s for j, s in near[first] if j in left}
        if not members:
            break
        groups.append([first, *sorted(members)])
        close.update(members)
        left -= {first, *members}
    return sorted((sorted(g) for g in groups), key=lambda g: (-len(g), g[0])), close, blank


def neighbours(x: torch.Tensor, k: int, chunk: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``k`` most similar others of every row of unit length: ``(positions, similarities)``."""
    k = min(k, len(x) - 1)
    at, value = [], []
    for a in range(0, len(x), chunk):
        s = x[a:a + chunk] @ x.T
        s[torch.arange(len(s)), torch.arange(a, a + len(s))] = -torch.inf
        v, i = s.topk(k, 1)
        at.append(i)
        value.append(v)
    return torch.cat(at), torch.cat(value)


def odd_ones(x: torch.Tensor, twin: dict[int, int], count: int) -> list[dict[str, Any]]:
    """The pictures that are far from even their nearest others, copies of a picture not counted as others."""
    one = [i for i in range(len(x)) if twin.get(i, i) == i]
    if len(one) < 8 or not count:
        return []
    s = neighbours(x[one], 5)[1]
    d = (2 - 2 * s).clamp(min=0).sqrt().mean(1)
    middle = d.median()
    unit = (d - middle).abs().median() * 1.4826
    score = (d - middle) / unit.clamp(min=1e-3 + 0.02 * float(middle))
    order = score.argsort(descending=True).tolist()
    return [{"item": one[i], "score": round(float(score[i]), 2)} for i in order[:count] if score[i] > ODD]


def worth_labelling(x: torch.Tensor, pool: list[int], known: list[int], count: int) -> list[dict[str, Any]]:
    """k-center greedy: the farthest from everything known, again and again."""
    if not pool or not count:
        return []
    p, out = x[pool], []
    if known:
        d = torch.cat([1 - (p[a:a + 1024] @ x[known].T).amax(1) for a in range(0, len(p), 1024)])
    else:  # nothing is labelled yet: begin with the most ordinary one
        first = int((p @ torch.nn.functional.normalize(p.mean(0), dim=0)).argmax())
        out.append({"item": pool[first], "distance": None})
        d = 1 - p @ p[first]
        d[first] = -torch.inf
    while len(out) < min(count, len(pool)):
        i = int(d.argmax())
        if d[i] <= 1e-4:  # only copies are left
            break
        out.append({"item": pool[i], "distance": round((2 * max(float(d[i]), 0.0)) ** 0.5, 4)})
        d = torch.minimum(d, 1 - p @ p[i])
        d[i] = -torch.inf
    return out


# ---------------------------------------------------------------------------- the whole
def run(spec: ExploreSpec, out: Path, device: str | None = None,
        progress: Callable[[float, str], None] | None = None) -> dict[str, Any]:
    from cvlib.core.config import load_recipe

    say = progress or (lambda f, t: None)
    limit, last = min(spec.limit or MAX_ITEMS, MAX_ITEMS), [0.0]

    def reading(done: int, total: int) -> None:
        share = 0.8 * done / max(total, 1)
        if share - last[0] >= 0.05 or done == total:
            last[0] = share
            say(share, f"read {done} of {total}")

    model = model_features(spec, device)
    reader = _Reader(model.size) if model else None
    workers = spec.workers if spec.workers is not None else 2
    if spec.recipe:
        found = from_recipe(load_recipe(spec.recipe, spec.set), reader, limit, spec.workers, reading)
    else:
        rows, notes = dataset_rows(spec.dataset, spec.db) if spec.dataset is not None else ([], [])
        names = [Path(f).resolve().name or f for f in spec.folders]
        names = [n if names.count(n) == 1 else str(Path(f)) for n, f in zip(names, spec.folders)]
        for f, n in zip(spec.folders, names):
            rows += pictures_in(f, n)
        found = from_files(rows, reader, limit, workers, reading)
        found.notes = notes + found.notes
    if spec.pool:
        last[0] = 0.0
        more = from_files(pictures_in(spec.pool, UNLABELLED), reader, limit, workers, reading)
        found.items += more.items
        found.notes += more.notes
    asked = None
    if spec.like:
        a = imread(spec.like)
        if a is None:
            raise AnalysisError(f"cannot read {spec.like}")
        asked = Item(Path(spec.like).name, "", shrink(a), "", spec.like, None, None, reader(a) if reader else None)
    items = found.items
    if len(items) < 2:
        raise AnalysisError("there are fewer than two pictures: nothing to compare")
    shapes = {it.small.shape for it in items}
    if len(shapes) > 1:
        raise AnalysisError(f"the samples have different forms ({', '.join(map(str, sorted(shapes, key=str)[:3]))}) "
                            "and cannot be compared")

    say(0.8, "comparing")
    groups, close, blank = groups_of(items, spec.same)
    x = _features([*items, *([asked] if asked else [])], model, say)
    query, x = (x[-1], x[:-1]) if asked else (None, x)
    twin = {i: g[0] for g in groups for i in g}
    k = min(NEAR, len(items) - 1)
    at, near = neighbours(x, k)
    # of the copies of a picture one is enough, and none when it is labelled already
    skip = set(blank) | {i for g in groups for i in g if items[i].split == UNLABELLED and (
        any(items[j].split != UNLABELLED for j in g) or i != g[0])}
    in_pool = [i for i, it in enumerate(items) if it.split == UNLABELLED and i not in skip]
    known = [i for i, it in enumerate(items) if it.split != UNLABELLED]
    data: dict[str, Any] = {
        "features": {"name": model.name if model else PIXELS, "node": model.node if model else None,
                     "dims": int(x.shape[1])},
        "same": spec.same, "splits": _splits(items), "sheets": None,
        "items": [{"key": it.key, "split": it.split, "text": it.text, "path": it.path, "item": it.item}
                  for it in items],
        "neighbours": at.tolist(), "nearness": [[round(float(v), 4) for v in r] for r in near],
        "groups": [{"items": g, "splits": sorted({items[i].split for i in g}, key=_order(items)),
                    "nearness": round(min((close[i] for i in g if i in close), default=1.0), 4),
                    "texts_differ": len({items[i].text for i in g if items[i].text}) > 1} for g in groups],
        "leaked": _leaked(items, groups), "blank": blank,
        "outliers": odd_ones(x, twin, spec.outliers), "suggested": worth_labelling(x, in_pool, known, spec.suggest),
        "like": None, "notes": found.notes}
    if query is not None:
        s = x @ query
        order = s.argsort(descending=True).tolist()[:24]
        data["like"] = {"path": spec.like, "items": [{"item": i, "nearness": round(float(s[i]), 4)} for i in order]}
    if len(items) < 8:
        data["notes"].append("fewer than 8 pictures: outliers are not looked for")
    out.mkdir(parents=True, exist_ok=True)
    data["sheets"] = sheets([it.thumb for it in items], out)
    _tables(data, out)
    write_json_atomic(out / FILE, data)
    say(1.0, "done")
    return data


def _features(items: list[Item], model: ModelFeatures | None, say: Callable[[float, str], None]) -> torch.Tensor:
    if model is None:
        x = torch.from_numpy(np.stack([coarse(it.small) for it in items]))
    else:
        if any(it.feature is None for it in items):
            raise AnalysisError("these samples are no pictures: use the features pixels")
        parts = []
        for a in range(0, len(items), 32):
            some = items[a:a + 32]
            parts.append(model([it.feature for it in some if it.feature is not None]))
            for it in some:
                it.feature = None
            say(0.8 + 0.15 * min(a + 32, len(items)) / len(items), f"features of {min(a + 32, len(items))}")
        x = torch.cat(parts)
    if not bool(torch.isfinite(x).all()):
        raise AnalysisError("the features are not finite")
    return torch.nn.functional.normalize(x.float(), dim=1)


def _splits(items: list[Item]) -> list[dict[str, Any]]:
    out: dict[str, int] = {}
    for it in items:
        out[it.split] = out.get(it.split, 0) + 1
    return [{"name": k, "count": n, "pool": k == UNLABELLED} for k, n in out.items()]


def _order(items: list[Item]) -> Callable[[str], int]:
    names = list(dict.fromkeys(it.split for it in items))
    return names.index


def _leaked(items: list[Item], groups: list[list[int]]) -> dict[str, dict[str, int]]:
    """``{a: {b: n}}``: ``n`` pictures of ``a`` are in ``b`` too."""
    out: dict[str, dict[str, int]] = {}
    for g in groups:
        here = {items[i].split for i in g}
        for i in g:
            for other in here - {items[i].split}:
                row = out.setdefault(items[i].split, {})
                row[other] = row.get(other, 0) + 1
    return out


def _tables(data: dict[str, Any], out: Path) -> None:
    items = data["items"]
    with (out / "duplicates.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "split", "key", "label", "path"])
        for n, g in enumerate(data["groups"], 1):
            w.writerows([n, items[i]["split"], items[i]["key"], items[i]["text"], items[i]["path"] or ""]
                        for i in g["items"])
    (out / "suggested.txt").write_text("".join(f"{items[s['item']]['path'] or items[s['item']]['key']}\n"
                                               for s in data["suggested"]), encoding="utf-8")


def lines(data: dict[str, Any], show: int = 10) -> list[str]:
    """The result in words."""
    items = data["items"]

    def name(i: int) -> str:
        return f"{items[i]['split']}: {items[i]['key']}"

    f = data["features"]
    out = [", ".join(f"{s['count']} {s['name']}" for s in data["splits"]) + f"; features: {f['name']}"
           + (f" ({f['node']}, {f['dims']} numbers)" if f["node"] else "")]
    copies = sum(len(g["items"]) - 1 for g in data["groups"])
    out.append(f"{copies} pictures are copies of others, in {len(data['groups'])} groups" if copies else
               "no picture is there twice")
    for a, row in data["leaked"].items():
        out += [f"  {n} of {a} are in {b} too" for b, n in row.items()]
    for g in data["groups"][:show]:
        out.append(f"  {g['nearness']:.3f}  " + " = ".join(name(i) for i in g["items"][:4])
                   + (f" and {len(g['items']) - 4} more" if len(g["items"]) > 4 else "")
                   + ("  (labels differ)" if g["texts_differ"] else ""))
    if data["blank"]:
        out.append(f"{len(data['blank'])} pictures show nothing: " + ", ".join(name(i) for i in data["blank"][:show]))
    if data["outliers"]:
        out.append("unlike the others: " + ", ".join(name(o["item"]) for o in data["outliers"][:show]))
    if data["suggested"]:
        out.append("worth labelling next: " + ", ".join(items[s["item"]]["key"] for s in data["suggested"][:show]))
    if data["like"]:
        out.append(f"most like {data['like']['path']}:")
        out += [f"  {r['nearness']:.3f}  {name(r['item'])}" for r in data["like"]["items"][:show]]
    return [*out, *(f"note: {n}" for n in data["notes"])]

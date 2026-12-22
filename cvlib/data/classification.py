"""Single-label image classification data: dataset files, transforms and the class map.

**Dataset file** (what annotation snapshots write; COCO layout with image-level labels)::

    {"task": "classify",
     "images": [{"id": 1, "file_name": "a.jpg", "width": 64, "height": 64}, ...],
     "categories": [{"id": 3, "name": "cat"}, {"id": 7, "name": "dog"}],
     "annotations": [{"id": 1, "image_id": 1, "category_id": 7}, ...]}

Each image needs exactly one category. Images without one, or with several different ones, are left out
and counted in :attr:`ClassificationDataset.skipped`. A folder of class sub-folders (``root/<class>/*.jpg``,
ImageNet style) works too: classes are the sorted folder names with ids 1, 2, ...

**Class map.** Model output index ``i`` is the ``i``-th category in ascending id order. The map
``[{"id", "name"}, ...]`` (index = list position) is written into the run's ``recipe.yaml`` (``classes``),
into every checkpoint and into evaluation results; :func:`check_class_map` refuses data or checkpoints
whose map differs, with the first difference spelled out.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from cvlib.data.transforms import augment_hsv, resize_image
from cvlib.imageio import imread

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


class ClassMapError(ValueError):
    """Class order or names differ between a checkpoint, a recipe and a dataset."""


def class_map(categories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``[{"id", "name"}]`` in model output order (ascending category id)."""
    cats = sorted(categories, key=lambda c: int(c["id"]))
    ids = [int(c["id"]) for c in cats]
    if len(set(ids)) != len(ids):
        raise ClassMapError(f"category ids repeat: {ids}")
    return [{"id": int(c["id"]), "name": str(c["name"])} for c in cats]


def describe(classes: list[dict[str, Any]]) -> str:
    return ", ".join(f"{i}: {c['name']} (id {c['id']})" for i, c in enumerate(classes))


def check_class_map(expected: list[dict[str, Any]] | None, actual: list[dict[str, Any]] | None,
                    expected_what: str = "the checkpoint", actual_what: str = "the dataset") -> None:
    """Raise :class:`ClassMapError` unless both maps give every output index the same id and name."""
    if not expected or not actual:
        return
    if len(expected) != len(actual):
        raise ClassMapError(f"{expected_what} has {len(expected)} classes [{describe(expected)}] but {actual_what} has "
                            f"{len(actual)} [{describe(actual)}]; train a new model for these classes or use matching "
                            "data")
    for i, (e, a) in enumerate(zip(expected, actual)):
        if int(e["id"]) != int(a["id"]) or str(e["name"]) != str(a["name"]):
            same_name = next((j for j, c in enumerate(actual) if c["name"] == e["name"]), None)
            hint = (f"; '{e['name']}' is index {same_name} there: the class order differs"
                    if same_name is not None and same_name != i else "")
            raise ClassMapError(f"output index {i} is '{e['name']}' (id {e['id']}) in {expected_what} but "
                                f"'{a['name']}' (id {a['id']}) in {actual_what}{hint}")


def checkpoint_classes(path: str | Path) -> list[dict[str, Any]] | None:
    """The class map stored in a cvlib checkpoint (``None`` for other files or older checkpoints)."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001  (not a torch file: the weights loader reports it)
        return None
    classes = ckpt.get("classes") if isinstance(ckpt, dict) else None
    return [dict(c) for c in classes] if classes else None


# ---------------------------------------------------------------------------- dataset


class ClassificationDataset:
    """Items are ``(image BGR uint8 HWC, label index, meta)``; with a ``transform`` its output instead."""

    def __init__(self, ann_file: str | Path | None = None, img_dir: str | Path | None = None,
                 transform: Any = None, root: str | Path | None = None) -> None:
        self.transform = transform
        self.skipped = {"unlabeled": 0, "multiple": 0}
        self.ann_file = Path(ann_file) if ann_file else None
        if root is not None:
            self._from_folder(Path(root))
        elif ann_file is not None:
            self._from_file(Path(ann_file), Path(img_dir) if img_dir is not None else Path(ann_file).parent)
        else:
            raise ValueError("a classification dataset needs ann_file (with img_dir) or root (class folders)")
        if not self.classes:
            raise ValueError(f"{ann_file or root}: no categories")

    def _from_file(self, ann_file: Path, img_dir: Path) -> None:
        data = json.loads(ann_file.read_text(encoding="utf-8"))
        task = data.get("task")
        if task not in (None, "classify"):
            raise ValueError(f"{ann_file} is a '{task}' dataset, not a classification one")
        self.classes = class_map(data.get("categories") or [])
        index = {c["id"]: i for i, c in enumerate(self.classes)}
        per_image: dict[int, set[int]] = {}
        for a in data.get("annotations", []):
            if "bbox" in a and task != "classify":
                raise ValueError(f"{ann_file} has box annotations: it is a detection file; a classification "
                                 "dataset has one image-level category per image")
            cid = int(a["category_id"])
            if cid not in index:
                raise ValueError(f"{ann_file}: annotation {a.get('id')} uses category {cid}, which is not in "
                                 "'categories'")
            per_image.setdefault(int(a["image_id"]), set()).add(cid)
        self.images, self.labels, self.paths = [], [], []
        for im in sorted(data.get("images", []), key=lambda x: x["id"]):
            cats = per_image.get(int(im["id"]), set())
            if not cats:
                self.skipped["unlabeled"] += 1
                continue
            if len(cats) > 1:
                self.skipped["multiple"] += 1
                continue
            self.images.append(im)
            self.labels.append(index[next(iter(cats))])
            self.paths.append(img_dir / im["file_name"])

    def _from_folder(self, root: Path) -> None:
        # hidden folders (.ipynb_checkpoints, .git, __MACOSX-like tool output) are not classes
        names = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith((".", "__")))
        self.classes = [{"id": i + 1, "name": n} for i, n in enumerate(names)]
        self.images, self.labels, self.paths = [], [], []
        for i, n in enumerate(names):
            for f in sorted((root / n).rglob("*")):
                if f.suffix.lower() in IMAGE_SUFFIXES and not any(p.startswith(".") for p in f.relative_to(root).parts):
                    self.images.append({"id": len(self.images) + 1, "file_name": f.relative_to(root).as_posix()})
                    self.labels.append(i)
                    self.paths.append(f)

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def class_names(self) -> list[str]:
        return [c["name"] for c in self.classes]

    def counts(self) -> list[int]:
        out = [0] * self.num_classes
        for lab in self.labels:
            out[lab] += 1
        return out

    def __len__(self) -> int:
        return len(self.images)

    def load(self, idx: int) -> tuple[np.ndarray, int, dict[str, Any]]:
        path = self.paths[idx]
        image = imread(str(path))
        if image is None:
            raise FileNotFoundError(f"cannot read image {path}")
        return image, self.labels[idx], {"image_id": self.images[idx]["id"], "file": str(path),
                                         "orig_size": image.shape[:2]}

    def __getitem__(self, idx: int):
        item = self.load(idx)
        return self.transform(*item) if self.transform else item


def build_dataset(cfg: dict[str, Any], transform: Any = None) -> ClassificationDataset:
    """From a recipe's ``data.train`` / ``data.val`` entry: ``{ann_file, img_dir}`` or ``{root}``."""
    if cfg.get("root"):
        return ClassificationDataset(root=cfg["root"], transform=transform)
    return ClassificationDataset(cfg["ann_file"], cfg.get("img_dir"), transform)


# ---------------------------------------------------------------------------- transforms


def cls_resize(recipe: dict[str, Any]) -> str:
    """A classifier's evaluation / inference resize: ``input.resize``, by default ``center_crop``."""
    return (recipe.get("input") or {}).get("resize", "center_crop")


def _chw(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32)


class ClsTrainTransform:
    """Random resized crop, horizontal flip and HSV jitter. Output ``(CHW float32 BGR 0-255, label, meta)``."""

    def __init__(self, size: int | tuple[int, int], scale: tuple[float, float] = (0.35, 1.0),
                 ratio: tuple[float, float] = (3 / 4, 4 / 3), hflip: float = 0.5, vflip: float = 0.0,
                 hsv: bool = True, hsv_gains: tuple[float, float, float] = (5, 30, 30)) -> None:
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.scale, self.ratio = tuple(scale), tuple(ratio)
        self.hflip, self.vflip, self.hsv, self.hsv_gains = hflip, vflip, hsv, tuple(hsv_gains)

    @staticmethod
    def from_cfg(size: int | tuple[int, int], cfg: dict[str, Any] | None) -> ClsTrainTransform:
        cfg = dict(cfg or {})
        cfg.pop("pipeline", None)
        known = ("scale", "ratio", "hflip", "vflip", "hsv", "hsv_gains")
        unknown = sorted(set(cfg) - set(known))
        if unknown:  # e.g. detection keys such as mosaic_prob left in a classification recipe
            raise ValueError(f"augment keys {unknown} do not apply to classification; it takes {', '.join(known)}")
        for k in ("scale", "ratio", "hsv_gains"):
            if k in cfg:
                cfg[k] = tuple(cfg[k])
        return ClsTrainTransform(size, **cfg)

    def crop_box(self, h: int, w: int) -> tuple[int, int, int, int]:
        area = h * w
        for _ in range(10):
            target = area * random.uniform(*self.scale)
            log_r = (np.log(self.ratio[0]), np.log(self.ratio[1]))
            ar = float(np.exp(random.uniform(*log_r)))
            cw, ch = int(round((target * ar) ** 0.5)), int(round((target / ar) ** 0.5))
            if 0 < cw <= w and 0 < ch <= h:
                return random.randint(0, h - ch), random.randint(0, w - cw), ch, cw
        side = min(h, w)  # fallback: centre square
        return (h - side) // 2, (w - side) // 2, side, side

    def __call__(self, image: np.ndarray, label: int, meta: dict[str, Any]):
        y, x, ch, cw = self.crop_box(*image.shape[:2])
        img = cv2.resize(image[y:y + ch, x:x + cw], (self.size[1], self.size[0]), interpolation=cv2.INTER_LINEAR)
        if random.random() < self.hflip:
            img = img[:, ::-1]
        if random.random() < self.vflip:
            img = img[::-1]
        img = np.ascontiguousarray(img)
        if self.hsv:
            augment_hsv(img, *self.hsv_gains)
        return _chw(img), int(label), meta


class ClsValTransform:
    """Evaluation resize (``center_crop``, ``stretch`` or ``letterbox``). Output like :class:`ClsTrainTransform`."""

    def __init__(self, size: int | tuple[int, int], resize: str = "center_crop") -> None:
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        if resize == "keep_ratio":
            raise ValueError("classification needs a fixed input size: use center_crop, stretch or letterbox")
        self.resize = resize

    def __call__(self, image: np.ndarray, label: int, meta: dict[str, Any]):
        img, _ = resize_image(image, self.size, self.resize)
        return _chw(img), int(label), meta


def prepare(image: np.ndarray, size: int | tuple[int, int], resize: str = "center_crop") -> torch.Tensor:
    """One BGR uint8 image → ``[1, 3, H, W]`` float tensor for a classifier."""
    size = (size, size) if isinstance(size, int) else tuple(size)
    img, _ = resize_image(image, size, resize)
    return torch.from_numpy(_chw(img))[None]


def collate(batch: list[tuple[np.ndarray, int, dict[str, Any]]]):
    images = torch.from_numpy(np.stack([b[0] for b in batch]))
    targets = [{"labels": torch.tensor([b[1]], dtype=torch.int64)} for b in batch]
    return images, targets, [b[2] for b in batch]


def build_loader(dataset: Any, batch_size: int, shuffle: bool, num_workers: int = 2, distributed: bool = False,
                 drop_last: bool = False, seed: int = 0):
    from torch.utils.data import DataLoader, DistributedSampler

    from cvlib.data.loader import _seed_worker

    sampler = DistributedSampler(dataset, shuffle=shuffle, seed=seed) if distributed else None
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle and sampler is None, sampler=sampler,
                      num_workers=num_workers, collate_fn=collate, drop_last=drop_last,
                      pin_memory=torch.cuda.is_available(), worker_init_fn=_seed_worker, generator=g,
                      persistent_workers=num_workers > 0)

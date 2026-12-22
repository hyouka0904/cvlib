"""Semantic segmentation data: label masks, the class map, joint image / mask transforms.

**Label masks.** One single-channel PNG per image, the same size as the image. A pixel's value is the raw
class id of its category (``1`` … ``254``) or :data:`IGNORE_VALUE` (``0``): not labelled, excluded from
training and evaluation. ``255`` is reserved (never a class id), because inside the model
:data:`IGNORE_INDEX` (``255``) marks ignored pixels. "Background" is an ordinary class the annotator paints:
an unlabelled pixel is not background.

**Fixed mapping** (written into dataset files, snapshots, checkpoints, ``recipe.yaml`` and reports)::

    raw class id (mask value)   1..254          0 = not labelled (ignore)
    model output index          0..C-1          position in the class map (ascending id)
    inside the model / loss     IGNORE_INDEX=255 for ignored, padded or invalid pixels
    palette                     each class's "color" (#rrggbb); ignored pixels are transparent / black

**Dataset file** (what snapshots write)::

    {"task": "semantic_seg", "ignore_value": 0,
     "categories": [{"id": 1, "name": "background", "color": "#000000"}, ...],
     "images": [{"id": 1, "file_name": "a.jpg", "width": 320, "height": 200, "mask_file": "masks/1.png"}]}

``mask_file`` is relative to ``mask_dir`` (default: the dataset file's folder). A folder works too (what
the mask export writes): ``root/images/*``, ``root/masks/<same stem>.png`` and ``root/classes.json``.

A mask value that is neither ``0`` nor a class id of the file (for example a class removed later) is
*invalid*: it is ignored in training and counted by :func:`scan_masks`.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from cvlib.data.classification import IMAGE_SUFFIXES, ClassMapError, check_class_map  # noqa: F401
from cvlib.data.transforms import PAD_VALUE, augment_hsv
from cvlib.imageio import imread, imwrite

IGNORE_VALUE = 0  # raw mask value of an unlabelled pixel
IGNORE_INDEX = 255  # model-side index of ignored pixels
MAX_CLASS_ID = 254  # largest raw id a uint8 PNG can carry next to the reserved 255
TASK = "semantic_seg"


def default_color(i: int) -> str:
    """A distinct palette colour for the ``i``-th class (VOC-style bit interleaving)."""
    r = g = b = 0
    c = i
    for j in range(8):
        r |= ((c >> 0) & 1) << (7 - j)
        g |= ((c >> 1) & 1) << (7 - j)
        b |= ((c >> 2) & 1) << (7 - j)
        c >>= 3
    return f"#{r:02x}{g:02x}{b:02x}"


def seg_class_map(categories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``[{"id", "name", "color"}]`` in model output order (ascending id); ids must be 1..254."""
    cats = sorted(categories, key=lambda c: int(c["id"]))
    ids = [int(c["id"]) for c in cats]
    if len(set(ids)) != len(ids):
        raise ClassMapError(f"category ids repeat: {ids}")
    bad = [i for i in ids if not 1 <= i <= MAX_CLASS_ID]
    if bad:
        raise ClassMapError(f"semantic segmentation class ids must be 1..{MAX_CLASS_ID} (0 is 'not labelled', 255 is "
                            f"reserved), got {bad}")
    return [{"id": int(c["id"]), "name": str(c["name"]), "color": str(c.get("color") or default_color(i + 1))}
            for i, c in enumerate(cats)]


def id_lut(classes: list[dict[str, Any]]) -> np.ndarray:
    """``uint8 [256]``: raw mask value → model index (:data:`IGNORE_INDEX` for 0 and unknown values)."""
    lut = np.full(256, IGNORE_INDEX, np.uint8)
    for i, c in enumerate(classes):
        lut[int(c["id"])] = i
    return lut


def index_to_id(classes: list[dict[str, Any]]) -> np.ndarray:
    """``uint8 [256]``: model index → raw class id (:data:`IGNORE_VALUE` for :data:`IGNORE_INDEX`)."""
    lut = np.zeros(256, np.uint8)
    for i, c in enumerate(classes):
        lut[i] = int(c["id"])
    return lut


def palette(classes: list[dict[str, Any]]) -> np.ndarray:
    """``uint8 [256, 3]`` BGR colour per raw id (black for 0 and unknown ids)."""
    pal = np.zeros((256, 3), np.uint8)
    for c in classes:
        pal[int(c["id"])] = _bgr(c.get("color"), int(c["id"]))
    return pal


_GREY = (128, 128, 128)


def _bgr(color: Any, class_id: int) -> tuple[int, int, int]:
    """``#rrggbb`` or ``#rgb`` as BGR; anything else (a colour name, a typo) gets a stable grey-ish fallback rather
    than failing a whole export or report."""
    h = str(color or "").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    try:
        if len(h) != 6:
            raise ValueError
        r, g, b = (int(h[k:k + 2], 16) for k in (0, 2, 4))
    except ValueError:
        if not color:
            return (0, 0, 0)
        v = (class_id * 67) % 128 + 64
        return (v, _GREY[1], 255 - v)
    return (b, g, r)


def colorize(mask_ids: np.ndarray, classes: list[dict[str, Any]]) -> np.ndarray:
    """Raw-id mask ``[H, W]`` → BGR preview ``[H, W, 3]`` (unlabelled pixels black)."""
    return palette(classes)[mask_ids]


def overlay(image: np.ndarray, mask_ids: np.ndarray, classes: list[dict[str, Any]], alpha: float = 0.5) -> np.ndarray:
    """Blend the class colours over ``image`` (BGR); unlabelled pixels keep the image."""
    out = image.copy()
    sel = mask_ids != IGNORE_VALUE
    if sel.any():
        col = palette(classes)[mask_ids[sel]].astype(np.float32)
        out[sel] = (out[sel].astype(np.float32) * (1 - alpha) + col * alpha).round().astype(np.uint8)
    return out


def decode_mask(src: str | Path | bytes, name: str | None = None) -> np.ndarray:
    """Class ids of a mask file (a path, or the file's bytes) as ``uint8 [H, W]``.

    Reads 8-bit grey, palette (``P``, as VOC ships: the palette indices are the class ids), grey with alpha (the
    grey channel) and 16-bit grey whose values fit in a byte. Refuses colour (RGB/RGBA: a colour preview, not
    class ids) and 16-bit values above 255.
    """
    import io

    from PIL import Image, UnidentifiedImageError

    label = name or ("mask" if isinstance(src, bytes) else str(src))
    try:
        with Image.open(io.BytesIO(src) if isinstance(src, bytes) else str(src)) as im:
            mode = im.mode
            if mode in ("RGB", "RGBA", "CMYK", "YCbCr", "LAB", "HSV", "RGBX", "RGBa", "PA"):
                bands = len(im.getbands())
                raise ValueError(f"{label}: a label mask has one channel (class ids), this one has {bands} (a colour "
                                 "preview?); export the class-id mask")
            if mode == "LA":
                im = im.getchannel("L")
            elif mode == "1":
                im = im.convert("L").point(lambda v: 1 if v else 0)
            m = np.asarray(im)
    except FileNotFoundError:
        raise FileNotFoundError(f"cannot read mask {label}") from None
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError(f"{label}: not an image ({e})") from None
    if m.ndim != 2:
        raise ValueError(f"{label}: a label mask has one channel (class ids), this one has {m.shape[-1]}")
    if m.dtype != np.uint8:
        if m.dtype.kind not in "iu" or int(m.min(initial=0)) < 0 or int(m.max(initial=0)) > 255:
            raise ValueError(f"{label}: value {int(m.max(initial=0))} does not fit; class ids are 1..{MAX_CLASS_ID}")
        m = m.astype(np.uint8)
    return np.ascontiguousarray(m)


def read_mask(path: str | Path, size: tuple[int, int] | None = None) -> np.ndarray:
    """A label PNG as ``uint8 [H, W]`` (see :func:`decode_mask`). Refuses a size other than ``size`` (``(H, W)``)."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"cannot read mask {path}")
    m = decode_mask(Path(path))
    if size is not None and tuple(m.shape[:2]) != tuple(size):
        raise ValueError(f"{path}: the mask is {m.shape[1]}x{m.shape[0]} but the image is {size[1]}x{size[0]}; a "
                         "mask must have the image's size")
    return m


def write_mask(path: str | Path, mask_ids: np.ndarray) -> None:
    """Save a raw-id mask as an 8-bit single-channel PNG (lossless)."""
    if mask_ids.dtype != np.uint8 or mask_ids.ndim != 2:
        raise ValueError("a label mask is a 2-D uint8 array")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not imwrite(str(path), mask_ids):
        raise OSError(f"cannot write {path}")


@dataclass
class MaskScan:
    """Labelling state of a set of masks."""

    images: int = 0
    valid: int = 0  # at least one labelled pixel
    all_ignore: int = 0  # every pixel unlabelled
    missing: int = 0  # mask file missing or unreadable
    invalid_pixels: int = 0  # values that are neither 0 nor a class id
    invalid_values: list[int] = field(default_factory=list)
    labelled_pixels: int = 0
    pixels: int = 0
    class_pixels: list[int] = field(default_factory=list)
    examples: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def scan_masks(items: list[tuple[str, Path | None, tuple[int, int] | None]],
               classes: list[dict[str, Any]], examples: int = 5) -> MaskScan:
    """Count valid, all-ignore, missing and invalid masks. ``items``: ``(name, mask path, (H, W))``."""
    lut = id_lut(classes)
    st = MaskScan(class_pixels=[0] * len(classes))
    bad: set[int] = set()

    def note(kind: str, name: str) -> None:
        lst = st.examples.setdefault(kind, [])
        if len(lst) < examples:
            lst.append(name)

    for name, path, size in items:
        st.images += 1
        if path is None or not Path(path).is_file():
            st.missing += 1
            note("missing", name)
            continue
        try:
            m = read_mask(path, size)
        except (ValueError, FileNotFoundError):
            st.missing += 1
            note("missing", name)
            continue
        hist = np.bincount(m.ravel(), minlength=256)
        st.pixels += int(m.size)
        known = lut != IGNORE_INDEX
        unknown = hist.copy()
        unknown[known] = 0
        unknown[IGNORE_VALUE] = 0
        unknown[255] = 0  # VOC "void" (object borders): ignored like 0, as import reads it, so not invalid
        if unknown.any():
            st.invalid_pixels += int(unknown.sum())
            bad.update(int(v) for v in np.nonzero(unknown)[0])
            note("invalid", name)
        lab = int(hist[known].sum())
        st.labelled_pixels += lab
        for i, c in enumerate(classes):
            st.class_pixels[i] += int(hist[int(c["id"])])
        if lab:
            st.valid += 1
        else:
            st.all_ignore += 1
            note("all_ignore", name)
    st.invalid_values = sorted(bad)
    return st


def checkpoint_classes(path: str | Path) -> list[dict[str, Any]] | None:
    from cvlib.data.classification import checkpoint_classes as _cc

    return _cc(path)


# ---------------------------------------------------------------------------- dataset


class SegmentationDataset:
    """Items are ``(image BGR uint8 HWC, index mask uint8 HW, meta)``; with a ``transform``, its output.

    The index mask holds model output indices and :data:`IGNORE_INDEX`. Images whose mask has no labelled
    pixel are kept out of training (``skipped["all_ignore"]``); a missing mask is an error."""

    def __init__(self, ann_file: str | Path | None = None, img_dir: str | Path | None = None,
                 mask_dir: str | Path | None = None, transform: Any = None, root: str | Path | None = None,
                 keep_all_ignore: bool = False) -> None:
        self.transform = transform
        self.skipped = {"all_ignore": 0}
        self.items: list[dict[str, Any]] = []  # {"id", "file_name", "image", "mask", "width", "height"}
        if root is not None:
            self._from_folder(Path(root))
        elif ann_file is not None:
            ann = Path(ann_file)
            self._from_file(ann, Path(img_dir) if img_dir else ann.parent, Path(mask_dir) if mask_dir else ann.parent)
        else:
            raise ValueError("a segmentation dataset needs ann_file (with img_dir / mask_dir) or root")
        if not self.classes:
            raise ValueError(f"{ann_file or root}: no categories")
        self.lut = id_lut(self.classes)
        self.scan = scan_masks([(it["file_name"], it["mask"], (it["height"], it["width"]) if it["height"] else None)
                                for it in self.items], self.classes)
        if self.scan.missing:
            examples = ", ".join(self.scan.examples.get("missing", []))
            raise ValueError(f"{self.scan.missing} masks are missing or unreadable (e.g. {examples}); every image "
                             "needs a mask of its size")
        if not keep_all_ignore:
            labelled = self._labelled()
            self.skipped["all_ignore"] = len(self.items) - len(labelled)
            self.items = labelled

    def _labelled(self) -> list[dict[str, Any]]:
        out = []
        known = self.lut != IGNORE_INDEX
        for it in self.items:
            m = read_mask(it["mask"])
            if known[m].any():
                out.append(it)
        return out

    def _from_file(self, ann_file: Path, img_dir: Path, mask_dir: Path) -> None:
        data = json.loads(ann_file.read_text(encoding="utf-8"))
        if data.get("task") != TASK:
            raise ValueError(f"{ann_file} is a '{data.get('task') or 'detection'}' dataset, not a semantic "
                             "segmentation one (task: semantic_seg with mask files)")
        if int(data.get("ignore_value", IGNORE_VALUE)) != IGNORE_VALUE:
            raise ValueError(f"{ann_file}: ignore_value {data['ignore_value']} is not supported (cvlib masks use 0)")
        self.classes = seg_class_map(data.get("categories") or [])
        for im in sorted(data.get("images", []), key=lambda x: x["id"]):
            if not im.get("mask_file"):
                raise ValueError(f"{ann_file}: image {im.get('file_name')} has no mask_file")
            self.items.append({"id": int(im["id"]), "file_name": im["file_name"], "image": img_dir / im["file_name"],
                               "mask": mask_dir / im["mask_file"], "width": int(im.get("width") or 0),
                               "height": int(im.get("height") or 0)})

    def _from_folder(self, root: Path) -> None:
        cfile = root / "classes.json"
        if not cfile.is_file():
            raise ValueError(f"{root}: classes.json is missing (the class map of the masks)")
        info = json.loads(cfile.read_text(encoding="utf-8"))
        if int(info.get("ignore_value", IGNORE_VALUE)) != IGNORE_VALUE:
            raise ValueError(f"{cfile}: ignore_value {info['ignore_value']} is not supported (cvlib masks use 0)")
        self.classes = seg_class_map(info.get("classes") or [])
        masks = {p.stem: p for p in sorted((root / "masks").glob("*.png"))}
        for k, img in enumerate(sorted(p for p in (root / "images").iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)):
            if img.stem not in masks:
                raise ValueError(f"{root}: image {img.name} has no mask masks/{img.stem}.png")
            self.items.append({"id": k + 1, "file_name": img.name, "image": img, "mask": masks[img.stem],
                               "width": 0, "height": 0})

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    def counts(self) -> list[int]:
        """Labelled pixels per class (model output order)."""
        return list(self.scan.class_pixels)

    def __len__(self) -> int:
        return len(self.items)

    def load(self, idx: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        it = self.items[idx]
        image = imread(str(it["image"]))
        if image is None:
            raise FileNotFoundError(f"cannot read image {it['image']}")
        raw = read_mask(it["mask"], image.shape[:2])
        return image, self.lut[raw], {"image_id": it["id"], "file": str(it["image"]), "mask_file": str(it["mask"]),
                                      "orig_size": image.shape[:2]}

    def __getitem__(self, idx: int):
        item = self.load(idx)
        return self.transform(*item) if self.transform else item


def build_dataset(cfg: dict[str, Any], transform: Any = None, keep_all_ignore: bool = False) -> SegmentationDataset:
    """From a recipe's ``data.train`` / ``data.val``: ``{ann_file, img_dir, mask_dir}`` or ``{root}``."""
    if cfg.get("root"):
        return SegmentationDataset(root=cfg["root"], transform=transform, keep_all_ignore=keep_all_ignore)
    return SegmentationDataset(cfg["ann_file"], cfg.get("img_dir"), cfg.get("mask_dir"), transform,
                               keep_all_ignore=keep_all_ignore)


# ---------------------------------------------------------------------------- transforms


def seg_resize(recipe: dict[str, Any]) -> str:
    """A segmenter's evaluation / inference resize: ``input.resize``, ``letterbox`` by default."""
    return (recipe.get("input") or {}).get("resize", "letterbox")


def resize_pair(image: np.ndarray, mask: np.ndarray | None, size: tuple[int, int],
                mode: str = "letterbox") -> tuple[np.ndarray, np.ndarray | None, tuple[float, float]]:
    """Resize image (bilinear) and index mask (nearest) together to ``size`` (H, W). ``letterbox`` pads the
    image with the pad colour and the mask with :data:`IGNORE_INDEX`. Returns ``(rx, ry)``."""
    h, w = image.shape[:2]
    if mode == "letterbox":
        r = min(size[0] / h, size[1] / w)
        nw, nh = max(1, int(w * r)), max(1, int(h * r))
        img = np.full((size[0], size[1], 3), PAD_VALUE, np.uint8)
        img[:nh, :nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        m = None
        if mask is not None:
            m = np.full(size, IGNORE_INDEX, np.uint8)
            m[:nh, :nw] = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        return img, m, (r, r)
    if mode == "stretch":
        img = cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
        m = cv2.resize(mask, (size[1], size[0]), interpolation=cv2.INTER_NEAREST) if mask is not None else None
        return img, m, (size[1] / w, size[0] / h)
    raise ValueError(f"semantic segmentation supports input.resize letterbox or stretch, not '{mode}'")


def unresize_probs(probs: torch.Tensor, orig_size: tuple[int, int], ratio: tuple[float, float],
                   mode: str = "letterbox") -> torch.Tensor:
    """Class probabilities ``[C, h, w]`` in network coordinates → ``[C, H, W]`` on the original image
    (``orig_size`` = (H, W)): drop the letterbox padding, then resize bilinearly."""
    import torch.nn.functional as F

    H, W = int(orig_size[0]), int(orig_size[1])
    if mode == "letterbox":
        nh, nw = max(1, int(H * ratio[1])), max(1, int(W * ratio[0]))
        probs = probs[:, :nh, :nw]
    if tuple(probs.shape[-2:]) != (H, W):
        probs = F.interpolate(probs[None].float(), size=(H, W), mode="bilinear", align_corners=False)[0]
    return probs


def _chw(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32)


class SegTrainTransform:
    """Random rescale (long side = ``size`` × s, s in ``scale``), random crop / pad to ``size``, horizontal
    flip and HSV jitter. The image and the mask get the same geometry: bilinear for the image, nearest for
    the mask, padding with the pad colour / :data:`IGNORE_INDEX`. Output ``(CHW float32 BGR, mask HW uint8,
    meta)``."""

    def __init__(self, size: int | tuple[int, int], scale: tuple[float, float] = (0.5, 1.5), hflip: float = 0.5,
                 hsv: bool = True, hsv_gains: tuple[float, float, float] = (5, 30, 30)) -> None:
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.scale, self.hflip, self.hsv, self.hsv_gains = tuple(scale), hflip, hsv, tuple(hsv_gains)

    @staticmethod
    def from_cfg(size: int | tuple[int, int], cfg: dict[str, Any] | None) -> SegTrainTransform:
        cfg = dict(cfg or {})
        cfg.pop("pipeline", None)
        known = ("scale", "hflip", "hsv", "hsv_gains")
        unknown = sorted(set(cfg) - set(known))
        if unknown:
            raise ValueError(f"augment keys {unknown} do not apply to semantic segmentation; it takes "
                             f"{', '.join(known)}")
        for k in ("scale", "hsv_gains"):
            if k in cfg:
                cfg[k] = tuple(cfg[k])
        return SegTrainTransform(size, **cfg)

    def __call__(self, image: np.ndarray, mask: np.ndarray, meta: dict[str, Any]):
        th, tw = self.size
        h, w = image.shape[:2]
        r = max(th, tw) / max(h, w) * random.uniform(*self.scale)
        nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
        img = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        m = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        ph, pw = max(th, nh), max(tw, nw)
        if (ph, pw) != (nh, nw):
            ci = np.full((ph, pw, 3), PAD_VALUE, np.uint8)
            cm = np.full((ph, pw), IGNORE_INDEX, np.uint8)
            ci[:nh, :nw], cm[:nh, :nw] = img, m
            img, m = ci, cm
        y, x = random.randint(0, ph - th), random.randint(0, pw - tw)
        img, m = img[y:y + th, x:x + tw], m[y:y + th, x:x + tw]
        if random.random() < self.hflip:
            img, m = img[:, ::-1], m[:, ::-1]
        img, m = np.ascontiguousarray(img), np.ascontiguousarray(m)
        if self.hsv:
            augment_hsv(img, *self.hsv_gains)
        return _chw(img), m, meta


class SegValTransform:
    """Resize image and mask together (``letterbox`` or ``stretch``); ``meta["ratio"]`` maps original to network
    pixels and ``meta["mask_orig"]`` keeps the original-size index mask for evaluation at full resolution."""

    def __init__(self, size: int | tuple[int, int], resize: str = "letterbox", keep_orig: bool = True) -> None:
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        if resize not in ("letterbox", "stretch"):
            raise ValueError(f"semantic segmentation supports input.resize letterbox or stretch, not '{resize}'")
        self.resize, self.keep_orig = resize, keep_orig

    def __call__(self, image: np.ndarray, mask: np.ndarray, meta: dict[str, Any]):
        img, m, ratio = resize_pair(image, mask, self.size, self.resize)
        meta = dict(meta, ratio=ratio, resize=self.resize)
        if self.keep_orig:
            meta["mask_orig"] = mask
        return _chw(img), m, meta


def prepare(image: np.ndarray, size: int | tuple[int, int], resize: str = "letterbox"
            ) -> tuple[torch.Tensor, tuple[float, float]]:
    """One BGR uint8 image → ``([1, 3, H, W]`` float tensor, ratio)."""
    size = (size, size) if isinstance(size, int) else tuple(size)
    img, _, ratio = resize_pair(image, None, size, resize)
    return torch.from_numpy(_chw(img))[None], ratio


def collate(batch: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]]):
    images = torch.from_numpy(np.stack([b[0] for b in batch]))
    targets = [{"mask": torch.from_numpy(b[1].astype(np.int64))} for b in batch]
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

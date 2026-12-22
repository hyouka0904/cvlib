"""2D keypoint estimation (top-down): skeletons, crop geometry, heatmap targets, the dataset and the metrics.

**Coordinates.** Every keypoint and box is in *continuous pixel coordinates* of the original image: ``(0, 0)`` is
the top-left corner of the top-left pixel, so the centre of pixel ``(i, j)`` is ``(i + 0.5, j + 0.5)`` and a box
``[x, y, w, h]`` covers ``x <= X < x + w``. Boxes, keypoints, the crop transform and the heatmap decoder all use
this convention, so the round trip image → crop → heatmap → image is exact (no half-pixel drift).

**Crops.** An instance's box is enlarged by ``padding`` (default 1.25) around its centre and widened or heightened
to the network input's aspect ratio (never squashed), then mapped to the input by one affine transform
:func:`crop_matrix` (optionally rotated, scaled, shifted and flipped for training). Parts of the crop outside the
image are filled with the mean colour; boxes partly or wholly outside the image work the same way. Predictions
are mapped back with the inverse transform (:func:`invert_affine`).

**Visibility** (COCO): ``0`` not labelled (no coordinates; ignored by the loss and every metric), ``1`` labelled
but occluded (coordinates given), ``2`` labelled and visible. ``keypoints.use_occluded`` (default ``true``)
trains and evaluates occluded points like visible ones; with ``false`` they are ignored everywhere (loss, PCK and
OKS). The report also gives PCK over visible points only. A model's confidence is kept apart from visibility.

**Heatmaps.** Heatmap cell ``(u, v)`` covers input pixels ``[u * s, (u + 1) * s)``, ``s`` being the heatmap stride,
so its centre is at ``(u + 0.5) * s``. Targets are Gaussians of ``sigma`` cells around each labelled point;
decoding takes the peak, moves it a quarter cell towards the higher neighbour and reads the peak value as the
confidence (clipped to [0, 1]).

**Skeleton.** :class:`Skeleton` holds the keypoint names in their fixed order, the drawn edges, the left / right
pairs swapped by a horizontal flip and, optionally, the per-keypoint OKS sigmas. Datasets store it as a COCO
category (``keypoints``, 1-based ``skeleton``) with cvlib's ``flip_pairs`` (1-based, like ``skeleton``) and
``sigmas``.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from cvlib.data import loader
from cvlib.data.transforms import augment_hsv
from cvlib.imageio import imread

COORDINATES = "continuous pixel coordinates: (0, 0) is the top-left corner of the image, pixel centres at +0.5"
VISIBILITY = {0: "not labelled", 1: "labelled, occluded", 2: "labelled, visible"}

# COCO person keypoints and their OKS sigmas (COCO keypoint evaluation)
COCO_KEYPOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
                  "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
                  "right_knee", "left_ankle", "right_ankle"]
COCO_SIGMAS = [0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087,
               0.087, 0.089, 0.089]
COCO_EDGES = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7], [6, 8], [7, 9],
              [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]]


class SkeletonError(ValueError):
    """A skeleton is malformed, or two skeletons (checkpoint, recipe, dataset, project) differ."""


@dataclass
class Skeleton:
    """Keypoint names in their fixed order; ``edges`` and ``flip_pairs`` hold 0-based indices."""

    keypoints: list[str]
    edges: list[list[int]] = field(default_factory=list)
    flip_pairs: list[list[int]] = field(default_factory=list)
    sigmas: list[float] | None = None
    name: str = ""

    def __post_init__(self) -> None:
        self.keypoints = [str(k).strip() for k in self.keypoints]
        self.edges = [[int(a), int(b)] for a, b in self.edges]
        self.flip_pairs = [[int(a), int(b)] for a, b in self.flip_pairs]
        self.sigmas = [float(s) for s in self.sigmas] if self.sigmas else None
        self.validate()

    @property
    def num_keypoints(self) -> int:
        return len(self.keypoints)

    def validate(self) -> None:
        k = len(self.keypoints)
        if k == 0:
            raise SkeletonError("a skeleton needs at least one keypoint")
        if any(not n for n in self.keypoints):
            raise SkeletonError("every keypoint needs a name")
        dup = sorted({n for n in self.keypoints if self.keypoints.count(n) > 1})
        if dup:
            raise SkeletonError(f"keypoint names repeat: {', '.join(dup)}")
        for what, pairs in (("edge", self.edges), ("flip pair", self.flip_pairs)):
            for a, b in pairs:
                if not (0 <= a < k and 0 <= b < k):
                    raise SkeletonError(f"{what} [{a}, {b}] refers to a keypoint outside 0..{k - 1}")
                if a == b:
                    raise SkeletonError(f"{what} [{a}, {b}] joins a keypoint to itself")
        used = [i for p in self.flip_pairs for i in p]
        if len(set(used)) != len(used):
            raise SkeletonError("a keypoint is in two flip pairs; each left point has one right partner")
        if self.sigmas is not None:
            if len(self.sigmas) != k:
                raise SkeletonError(f"sigmas has {len(self.sigmas)} values but the skeleton has {k} keypoints")
            if any(s <= 0 for s in self.sigmas):
                raise SkeletonError("OKS sigmas must be positive")

    def flip_index(self) -> list[int]:
        """Keypoint order after a horizontal flip: ``new[i] = old[flip_index()[i]]``."""
        idx = list(range(self.num_keypoints))
        for a, b in self.flip_pairs:
            idx[a], idx[b] = b, a
        return idx

    # ------------------------------------------------------------------ serialisation
    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "keypoints": list(self.keypoints), "edges": [list(e) for e in self.edges],
                "flip_pairs": [list(p) for p in self.flip_pairs], "sigmas": list(self.sigmas) if self.sigmas else None}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Skeleton:
        return Skeleton(list(d["keypoints"]), d.get("edges") or [], d.get("flip_pairs") or [], d.get("sigmas"),
                        str(d.get("name") or ""))

    def to_category(self, cat_id: int = 1, name: str | None = None) -> dict[str, Any]:
        """A COCO category (1-based ``skeleton`` and ``flip_pairs``, as COCO numbers keypoints)."""
        return {"id": int(cat_id), "name": name or self.name or "object", "keypoints": list(self.keypoints),
                "skeleton": [[a + 1, b + 1] for a, b in self.edges],
                "flip_pairs": [[a + 1, b + 1] for a, b in self.flip_pairs], "sigmas": self.sigmas}

    @staticmethod
    def from_category(cat: dict[str, Any]) -> Skeleton:
        if not cat.get("keypoints"):
            raise SkeletonError(f"category {cat.get('name')!r} has no keypoint names (a COCO keypoints category "
                                "lists them in 'keypoints')")
        k = len(cat["keypoints"])

        def zero_based(pairs: Any, what: str) -> list[list[int]]:
            out = []
            for p in pairs or []:
                a, b = int(p[0]), int(p[1])
                if not (1 <= a <= k and 1 <= b <= k):
                    raise SkeletonError(f"{what} [{a}, {b}] of category {cat.get('name')!r} is outside 1..{k} "
                                        "(COCO numbers keypoints from 1)")
                out.append([a - 1, b - 1])
            return out

        # COCO's own files have neither key: pairs follow from the names, sigmas are COCO's published ones
        names = [str(n).strip() for n in cat["keypoints"]]
        flips = zero_based(cat["flip_pairs"], "flip pair") if "flip_pairs" in cat else flip_pairs_by_name(names)
        sigmas = cat["sigmas"] if "sigmas" in cat else COCO_SIGMAS if names == COCO_KEYPOINTS else None
        return Skeleton(names, zero_based(cat.get("skeleton"), "skeleton edge"), flips, sigmas,
                        str(cat.get("name") or ""))

    @staticmethod
    def from_any(d: dict[str, Any]) -> Skeleton:
        """From a cvlib skeleton dict (``edges``) or a COCO category (``skeleton``)."""
        return Skeleton.from_dict(d) if "edges" in d or "skeleton" not in d else Skeleton.from_category(d)


def flip_pairs_by_name(names: list[str]) -> list[list[int]]:
    """``left_x`` / ``right_x`` (also ``l_`` / ``r_`` and ``*_left`` / ``*_right``) name pairs as flip pairs."""
    idx = {n: i for i, n in enumerate(names)}
    pairs = []
    for n, i in idx.items():
        for a, b in (("left_", "right_"), ("l_", "r_")):
            if n.startswith(a) and b + n[len(a):] in idx:
                pairs.append([i, idx[b + n[len(a):]]])
        for a, b in (("_left", "_right"),):
            if n.endswith(a) and n[: -len(a)] + b in idx:
                pairs.append([i, idx[n[: -len(a)] + b]])
    return pairs


TEMPLATES: dict[str, dict[str, Any]] = {
    "coco_person": Skeleton(COCO_KEYPOINTS, COCO_EDGES, flip_pairs_by_name(COCO_KEYPOINTS), COCO_SIGMAS,
                            "person").to_dict(),
    # a small, left / right asymmetric figure that is quick to label and to learn (the synthetic set uses it)
    "kite5": Skeleton(["top", "left", "right", "bottom", "centre"],
                      [[0, 1], [0, 2], [1, 3], [2, 3], [0, 4], [4, 3]], [[1, 2]], None, "kite").to_dict(),
}


def compare_skeletons(expected: Skeleton | dict[str, Any] | None, actual: Skeleton | dict[str, Any] | None,
                      expected_what: str = "the checkpoint", actual_what: str = "the dataset"
                      ) -> tuple[list[str], list[str]]:
    """``(errors, warnings)``: keypoint names / order and flip pairs must match (they define what each model
    output means); different drawn edges only warn; different sigmas warn (OKS would change)."""
    if expected is None or actual is None:
        return [], []
    e = expected if isinstance(expected, Skeleton) else Skeleton.from_any(expected)
    a = actual if isinstance(actual, Skeleton) else Skeleton.from_any(actual)
    errors: list[str] = []
    warnings: list[str] = []
    if e.keypoints != a.keypoints:
        missing = [n for n in e.keypoints if n not in a.keypoints]
        extra = [n for n in a.keypoints if n not in e.keypoints]
        parts = []
        if missing:
            parts.append(f"{actual_what} lacks {', '.join(missing)}")
        if extra:
            parts.append(f"{actual_what} has {', '.join(extra)} that {expected_what} does not")
        if not missing and not extra:
            moved = [f"{n} is #{e.keypoints.index(n)} vs #{a.keypoints.index(n)}"
                     for n in e.keypoints if e.keypoints.index(n) != a.keypoints.index(n)]
            parts.append("same names in another order (" + "; ".join(moved[:6]) + ")")
        errors.append(f"the keypoints of {expected_what} ({len(e.keypoints)}: {', '.join(e.keypoints)}) and "
                      f"{actual_what} ({len(a.keypoints)}) differ: " + "; ".join(parts))
        return errors, warnings
    norm = lambda ps: sorted(tuple(sorted(p)) for p in ps)  # noqa: E731
    if norm(e.flip_pairs) != norm(a.flip_pairs):
        name = lambda ps: ", ".join(f"{e.keypoints[x]}↔{e.keypoints[y]}" for x, y in norm(ps)) or "none"  # noqa: E731
        errors.append(f"the left / right flip pairs differ: {expected_what} {name(e.flip_pairs)}, {actual_what} "
                      f"{name(a.flip_pairs)}")
    if norm(e.edges) != norm(a.edges):
        warnings.append(f"the drawn skeleton edges differ between {expected_what} and {actual_what} (drawing only)")
    if (e.sigmas is None) != (a.sigmas is None) or (e.sigmas and a.sigmas and
                                                    not np.allclose(e.sigmas, a.sigmas)):
        warnings.append(f"the OKS sigmas differ between {expected_what} and {actual_what}; OKS AP follows "
                        f"{actual_what}")
    return errors, warnings


def check_skeleton(expected: Any, actual: Any, expected_what: str = "the checkpoint",
                   actual_what: str = "the dataset") -> list[str]:
    """Raise :class:`SkeletonError` on incompatible skeletons; return the warnings."""
    errors, warnings = compare_skeletons(expected, actual, expected_what, actual_what)
    if errors:
        raise SkeletonError("; ".join(errors))
    return warnings


def checkpoint_skeleton(path: str | Path) -> Skeleton | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001
        return None
    sk = ckpt.get("skeleton") if isinstance(ckpt, dict) else None
    return Skeleton.from_dict(sk) if sk else None


def model_skeleton(recipe: dict[str, Any], weights: str | Path | None) -> Skeleton | None:
    """The skeleton a keypoint model predicts: its checkpoint's, else the recipe's (official weights)."""
    sk = checkpoint_skeleton(weights) if weights else None
    return sk or (Skeleton.from_dict(recipe["skeleton"]) if recipe.get("skeleton") else None)


# ---------------------------------------------------------------------------- geometry


def crop_region(box: tuple[float, float, float, float] | np.ndarray, aspect: float, padding: float = 1.25
                ) -> tuple[float, float, float, float]:
    """``(cx, cy, w, h)``: ``box`` ``[x, y, w, h]`` enlarged by ``padding`` and widened or heightened to the input
    ``aspect`` (width / height), keeping its centre."""
    x, y, w, h = (float(v) for v in box)
    cx, cy = x + w / 2, y + h / 2
    w, h = max(w, 1e-3) * padding, max(h, 1e-3) * padding
    if w / h > aspect:
        h = w / aspect
    else:
        w = h * aspect
    return cx, cy, w, h


def crop_matrix(region: tuple[float, float, float, float], out_size: tuple[int, int], rot: float = 0.0,
                flip: bool = False) -> np.ndarray:
    """``2x3`` affine map from image to input coordinates (both continuous): the region ``(cx, cy, w, h)``
    fills the input ``out_size`` ``(W, H)``; ``rot`` degrees counter-clockwise about the centre; ``flip`` mirrors
    the input horizontally (``x -> W - x``)."""
    cx, cy, w, _ = region
    ow, oh = out_size
    s = ow / w
    a = math.radians(rot)
    c, sn = math.cos(a) * s, math.sin(a) * s
    # p_in = R*s (p - c) + centre_in ; image y points down, so a CCW rotation on screen uses (c, s; -s, c)
    m = np.array([[c, sn, 0.0], [-sn, c, 0.0]], np.float64)
    m[:, 2] = np.array([ow / 2, oh / 2]) - m[:, :2] @ np.array([cx, cy])
    if flip:
        m = np.array([[-1.0, 0.0, ow], [0.0, 1.0, 0.0]]) @ np.vstack([m, [0, 0, 1]])
    return m


def invert_affine(m: np.ndarray) -> np.ndarray:
    full = np.vstack([np.asarray(m, np.float64), [0.0, 0.0, 1.0]])
    return np.linalg.inv(full)[:2]


def transform_points(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a ``2x3`` affine map to ``[..., 2]`` points."""
    pts = np.asarray(pts, np.float64)
    return pts @ np.asarray(m, np.float64)[:, :2].T + np.asarray(m, np.float64)[:, 2]


def warp_crop(image: np.ndarray, m: np.ndarray, out_size: tuple[int, int],
              fill: tuple[float, float, float] = (124.0, 116.0, 104.0)) -> np.ndarray:
    """Cut the input crop out of ``image`` with the continuous map ``m`` (cv2 samples at pixel centres, so the
    map is shifted by half a pixel on both sides)."""
    m = np.asarray(m, np.float64)
    m_cv = m.copy()
    m_cv[:, 2] = m[:, :2] @ np.array([0.5, 0.5]) + m[:, 2] - 0.5
    return cv2.warpAffine(image, m_cv, (int(out_size[0]), int(out_size[1])), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def heatmap_targets(points: np.ndarray, weights: np.ndarray, heat_size: tuple[int, int], stride: float,
                    sigma: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """``([K, Hh, Wh] Gaussians, [K] weights)`` for input-space ``points`` ``[K, 2]``. A point whose centre
    falls outside the heatmap gets weight 0."""
    wh, hh = heat_size
    k = len(points)
    target = np.zeros((k, hh, wh), np.float32)
    w = np.asarray(weights, np.float32).copy()
    xs = np.arange(wh, dtype=np.float32)[None, :]
    ys = np.arange(hh, dtype=np.float32)[:, None]
    for i in range(k):
        if w[i] <= 0:
            continue
        u, v = points[i, 0] / stride - 0.5, points[i, 1] / stride - 0.5
        if not (-0.5 <= u < wh - 0.5 and -0.5 <= v < hh - 0.5):
            w[i] = 0.0
            continue
        target[i] = np.exp(-((xs - u) ** 2 + (ys - v) ** 2) / (2 * sigma ** 2))
    return target, w


def decode_heatmaps(heat: torch.Tensor | np.ndarray, stride: float) -> tuple[np.ndarray, np.ndarray]:
    """``([N, K, 2] input-space points, [N, K] confidence)`` from ``[N, K, Hh, Wh]`` heatmaps."""
    h = heat.detach().float().cpu().numpy() if isinstance(heat, torch.Tensor) else np.asarray(heat, np.float32)
    n, k, hh, wh = h.shape
    flat = h.reshape(n, k, -1)
    idx = flat.argmax(-1)
    conf = flat.max(-1)
    x, y = idx % wh, idx // wh

    def shift(step: int, inside: np.ndarray) -> np.ndarray:
        """A quarter cell towards the higher neighbour (``step`` cells away), none at the border."""
        at = lambda i: np.take_along_axis(flat, np.clip(i, 0, hh * wh - 1)[..., None], -1)[..., 0]  # noqa: E731
        return np.where(inside, 0.25 * np.sign(at(idx + step) - at(idx - step)), 0.0)

    u = x + shift(1, (x > 0) & (x < wh - 1))
    v = y + shift(wh, (y > 0) & (y < hh - 1))
    pts = np.stack([(u + 0.5) * stride, (v + 0.5) * stride], -1).astype(np.float64)
    return pts, np.clip(conf, 0.0, 1.0)


# ---------------------------------------------------------------------------- dataset


@dataclass
class KeypointScan:
    """What a keypoint file holds and which instances a run can use."""

    images: int = 0
    instances: int = 0  # non-crowd annotations of the keypoint category
    usable: int = 0
    no_box: int = 0
    no_keypoints: int = 0
    wrong_length: int = 0
    crowd: int = 0
    no_image: int = 0  # the annotation's image_id is not among the file's images
    per_keypoint: list[int] = field(default_factory=list)  # labelled (v > 0) per keypoint
    visible: int = 0
    occluded: int = 0
    examples: dict[str, list[Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def keypoint_category(data: dict[str, Any]) -> dict[str, Any]:
    """The keypoint category of a COCO file (exactly one category lists ``keypoints``)."""
    cats = [c for c in data.get("categories") or [] if c.get("keypoints")]
    if not cats:
        raise SkeletonError("the file has no keypoint category (a COCO keypoints file lists the keypoint names in "
                            "its category's 'keypoints')")
    if len(cats) > 1:
        raise SkeletonError(f"the file has {len(cats)} keypoint categories ({', '.join(str(c['name']) for c in cats)});"
                            " cvlib trains one skeleton per model")
    return cats[0]


def parse_keypoints(values: Any, k: int) -> np.ndarray | None:
    """COCO flat ``[x1, y1, v1, ...]`` → ``[K, 3]`` (``None`` if the length is wrong). Coordinates of points with
    ``v = 0`` are zeroed; ``v`` is clipped to 0..2."""
    vals = list(values or [])
    if len(vals) != 3 * k:
        return None
    a = np.asarray(vals, np.float32).reshape(k, 3)
    a[:, 2] = np.clip(np.round(a[:, 2]), 0, 2)
    a[a[:, 2] == 0, :2] = 0
    return a


def scan_keypoints(data: dict[str, Any], skeleton: Skeleton, use_occluded: bool = True,
                   examples: int = 5) -> tuple[KeypointScan, list[dict[str, Any]]]:
    """Count the instances of a COCO keypoints file and return the usable ones."""
    k = skeleton.num_keypoints
    cat_id = int(keypoint_category(data)["id"])
    st = KeypointScan(images=len(data.get("images") or []), per_keypoint=[0] * k)
    files = {im["id"]: im for im in data.get("images") or []}

    def note(kind: str, value: Any) -> None:
        lst = st.examples.setdefault(kind, [])
        if len(lst) < examples:
            lst.append(value)

    out = []
    for a in data.get("annotations") or []:
        if int(a.get("category_id", cat_id)) != cat_id:
            continue
        im = files.get(a.get("image_id"))
        name = (im or {}).get("file_name", str(a.get("image_id")))
        if a.get("iscrowd", 0):
            st.crowd += 1
            continue
        st.instances += 1
        if im is None:
            st.no_image += 1
            note("no_image", name)
            continue
        kps = parse_keypoints(a.get("keypoints"), k)
        box = a.get("bbox") or []
        if kps is None:
            st.wrong_length += 1
            note("wrong_length", name)
            continue
        if len(box) != 4 or float(box[2]) <= 0 or float(box[3]) <= 0:
            st.no_box += 1
            note("no_box", name)
            continue
        used = kps[:, 2] >= (1 if use_occluded else 2)
        if not used.any():
            st.no_keypoints += 1
            note("no_keypoints", name)
            continue
        st.usable += 1
        for i in np.flatnonzero(kps[:, 2] > 0):
            st.per_keypoint[i] += 1
        st.visible += int((kps[:, 2] == 2).sum())
        st.occluded += int((kps[:, 2] == 1).sum())
        out.append({"ann_id": a.get("id"), "image_id": a.get("image_id"), "image": im, "bbox": [float(v) for v in box],
                    "keypoints": kps})
    return st, out


class KeypointDataset:
    """One item per usable instance: ``(image BGR uint8, instance)``; with a ``transform`` its output.

    ``boxes`` (optional) replaces the box each instance is cropped at: ``{ann_id: [x, y, w, h] | None}``
    (detections matched to the ground truth; ``None`` = no detection, the evaluator counts its points as
    misses)."""

    def __init__(self, ann_file: str | Path, img_dir: str | Path | None = None, transform: Any = None,
                 use_occluded: bool = True, boxes: dict[Any, Any] | None = None) -> None:
        self.ann_file = Path(ann_file)
        data = json.loads(self.ann_file.read_text(encoding="utf-8"))
        if data.get("task") not in (None, "keypoint"):
            raise ValueError(f"{self.ann_file.name} is a '{data['task']}' dataset; a keypoint model needs a keypoint "
                             "snapshot (boxes with keypoints)")
        cat = keypoint_category(data)
        self.skeleton = Skeleton.from_category(cat)
        self.category = {"id": int(cat["id"]), "name": str(cat["name"])}
        self.classes = [self.category]
        self.img_dir = Path(img_dir) if img_dir else self.ann_file.parent
        self.scan, self.items = scan_keypoints(data, self.skeleton, use_occluded)
        self.transform = transform
        self.boxes = boxes
        self.skipped = {"no_box": self.scan.no_box, "no_keypoints": self.scan.no_keypoints,
                        "wrong_length": self.scan.wrong_length, "crowd": self.scan.crowd,
                        "no_image": self.scan.no_image}
        self._cache: tuple[str, np.ndarray] | None = None

    def counts(self) -> list[int]:
        return list(self.scan.per_keypoint)

    def __len__(self) -> int:
        return len(self.items)

    def image_path(self, im: dict[str, Any]) -> Path:
        p = Path(im["file_name"])
        return p if p.is_absolute() else self.img_dir / p

    def load(self, idx: int) -> tuple[np.ndarray, dict[str, Any]]:
        it = self.items[idx]
        path = str(self.image_path(it["image"]))
        if self._cache is None or self._cache[0] != path:
            img = imread(path)
            if img is None:
                raise FileNotFoundError(f"cannot read image {path}")
            self._cache = (path, img)
        inst = dict(it)
        inst["file"] = path
        inst["crop_box"] = it["bbox"]
        if self.boxes is not None:
            det = self.boxes.get(it["ann_id"])
            inst["box_missing"] = det is None
            if det is not None:
                inst["crop_box"] = [float(v) for v in det]
        return self._cache[1], inst

    def __getitem__(self, idx: int):
        image, inst = self.load(idx)
        return self.transform(image, inst) if self.transform else (image, inst)


# ---------------------------------------------------------------------------- transforms


def _chw(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32)


@dataclass
class KptConfig:
    """Crop and target settings shared by training, evaluation and inference (saved in recipe and checkpoint)."""

    input_size: tuple[int, int] = (192, 256)  # (W, H)
    padding: float = 1.25
    sigma: float = 2.0
    use_occluded: bool = True
    shift: float = 0.0  # postprocess.shift: the heatmap convention of weights trained elsewhere

    @staticmethod
    def from_recipe(recipe: dict[str, Any]) -> KptConfig:
        d = recipe.get("data") or {}
        k = recipe.get("keypoints") or {}
        size = d.get("input_size") or d.get("img_size") or [192, 256]
        size = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
        return KptConfig(size, float(k.get("padding", 1.25)), float(k.get("sigma", 2.0)),
                         bool(k.get("use_occluded", True)),
                         float((recipe.get("postprocess") or {}).get("shift", 0.0)))

    @property
    def aspect(self) -> float:
        return self.input_size[0] / self.input_size[1]

    def to_dict(self) -> dict[str, Any]:
        return {"input_size": list(self.input_size), "padding": self.padding, "sigma": self.sigma,
                "use_occluded": self.use_occluded, "shift": self.shift, "coordinates": COORDINATES}


class KptTransform:
    """Crop an instance to the input and build its heatmap targets.

    Training (``train=True``) jitters the crop: ``scale`` (range of the crop size), ``rot`` (degrees, with
    probability ``rot_prob``), ``shift`` (fraction of the crop), ``hflip`` (probability; left / right keypoints
    swapped with the skeleton's flip pairs) and ``hsv``. Output ``(CHW float32 BGR 0-255, target, meta)`` with
    ``target = {"heatmaps": [K, Hh, Wh], "weights": [K]}`` and ``meta["matrix"]`` the image → input map."""

    KNOWN = ("scale", "rot", "rot_prob", "shift", "hflip", "hsv")

    def __init__(self, cfg: KptConfig, skeleton: Skeleton, heat_size: tuple[int, int], train: bool = False,
                 scale: tuple[float, float] = (0.75, 1.25), rot: float = 30.0, rot_prob: float = 0.5,
                 shift: float = 0.1, hflip: float = 0.5, hsv: bool = True,
                 fill: tuple[float, float, float] = (124, 116, 104)) -> None:
        self.cfg, self.skeleton, self.heat_size, self.train = cfg, skeleton, tuple(heat_size), train
        self.scale, self.rot, self.rot_prob, self.shift = tuple(scale), float(rot), float(rot_prob), float(shift)
        self.hflip, self.hsv, self.fill = float(hflip), bool(hsv), tuple(fill)
        self.stride = cfg.input_size[0] / heat_size[0]
        self.flip_index = skeleton.flip_index()

    @staticmethod
    def from_cfg(cfg: KptConfig, skeleton: Skeleton, heat_size: tuple[int, int], augment: dict[str, Any] | None,
                 fill: tuple[float, float, float] = (124, 116, 104)) -> KptTransform:
        a = dict(augment or {})
        a.pop("pipeline", None)
        unknown = sorted(set(a) - set(KptTransform.KNOWN))
        if unknown:
            raise ValueError(f"augment keys {unknown} do not apply to keypoint estimation; it takes "
                             f"{', '.join(KptTransform.KNOWN)}")
        if "scale" in a:
            a["scale"] = tuple(a["scale"])
        return KptTransform(cfg, skeleton, heat_size, train=True, fill=fill, **a)

    def __call__(self, image: np.ndarray, inst: dict[str, Any]):
        cfg = self.cfg
        region = crop_region(inst.get("crop_box", inst["bbox"]), cfg.aspect, cfg.padding)
        rot, flip = 0.0, False
        if self.train:
            cx, cy, w, h = region
            f = random.uniform(*self.scale)
            cx += random.uniform(-self.shift, self.shift) * w
            cy += random.uniform(-self.shift, self.shift) * h
            region = (cx, cy, w * f, h * f)
            if random.random() < self.rot_prob:
                rot = random.uniform(-self.rot, self.rot)
            flip = random.random() < self.hflip
        m = crop_matrix(region, cfg.input_size, rot, flip)
        img = warp_crop(image, m, cfg.input_size, self.fill)
        if self.train and self.hsv:
            augment_hsv(img)
        kps = np.asarray(inst["keypoints"], np.float32)
        pts = transform_points(m, kps[:, :2])
        vis = kps[:, 2].copy()
        if flip:
            pts, vis = pts[self.flip_index], vis[self.flip_index]
        weights = (vis >= (1 if cfg.use_occluded else 2)).astype(np.float32)
        # the postprocess adds the shift to the peaks, so the targets leave it out
        heat, weights = heatmap_targets(pts - cfg.shift, weights, self.heat_size, self.stride, cfg.sigma)
        meta = {"matrix": m, "image_id": inst.get("image_id"), "ann_id": inst.get("ann_id"), "file": inst.get("file"),
                "bbox": inst["bbox"], "crop_box": inst.get("crop_box", inst["bbox"]), "keypoints": kps,
                "box_missing": bool(inst.get("box_missing", False)),
                "orig_size": (int((inst.get("image") or {}).get("height", image.shape[0])),
                              int((inst.get("image") or {}).get("width", image.shape[1])))}
        return _chw(img), {"heatmaps": heat, "weights": weights}, meta


def collate(batch: list[tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]]):
    images = torch.from_numpy(np.stack([b[0] for b in batch]))
    targets = [{"heatmaps": torch.from_numpy(b[1]["heatmaps"]), "weights": torch.from_numpy(b[1]["weights"])}
               for b in batch]
    return images, targets, [b[2] for b in batch]


build_loader = partial(loader.build_loader, collate_fn=collate)


def build_dataset(cfg: dict[str, Any], transform: Any = None, use_occluded: bool = True,
                  boxes: dict[Any, Any] | None = None) -> KeypointDataset:
    return KeypointDataset(cfg["ann_file"], cfg.get("img_dir"), transform, use_occluded, boxes)


# ---------------------------------------------------------------------------- metrics

PCK_THRESHOLDS = (0.05, 0.1, 0.2)


def box_norm(box: Any) -> float:
    """PCK normaliser of an instance: the longer side of its ground-truth box, ``max(w, h)``."""
    return max(float(box[2]), float(box[3]), 1e-6)


def keypoint_errors(pred: np.ndarray, gt: np.ndarray, use_occluded: bool = True) -> np.ndarray:
    """``[K]`` pixel distance per keypoint, NaN where the ground truth does not count (``v = 0``, or ``v = 1``
    with ``use_occluded=False``). ``pred`` ``[K, 2+]``, ``gt`` ``[K, 3]``."""
    d = np.linalg.norm(np.asarray(pred, np.float64)[:, :2] - np.asarray(gt, np.float64)[:, :2], axis=1)
    counted = gt[:, 2] >= (1 if use_occluded else 2)
    return np.where(counted, d, np.nan)


def pck_summary(errors: np.ndarray, norms: np.ndarray, thr: float) -> tuple[float, list[float | None], list[int]]:
    """``(PCK over all counted points, per-keypoint PCK, per-keypoint counted points)``. ``errors`` ``[N, K]`` pixel
    distances (NaN = not counted; ``inf`` = a missed instance), ``norms`` ``[N]``."""
    e = np.asarray(errors, np.float64)
    counted = ~np.isnan(e)
    ok = counted & (np.nan_to_num(e, nan=np.inf) <= thr * np.asarray(norms, np.float64)[:, None])
    per = [float(ok[:, j].sum() / counted[:, j].sum()) if counted[:, j].any() else None for j in range(e.shape[1])]
    total = int(counted.sum())
    return (float(ok.sum() / total) if total else 0.0), per, counted.sum(0).astype(int).tolist()


def oks(pred: np.ndarray, gt: np.ndarray, area: float, sigmas: list[float], use_occluded: bool = True) -> float | None:
    """COCO object keypoint similarity of one instance (``area`` = the ground-truth box area; ``None`` when no
    point counts)."""
    counted = gt[:, 2] >= (1 if use_occluded else 2)
    if not counted.any():
        return None
    var = (2 * np.asarray(sigmas, np.float64)) ** 2
    d2 = ((np.asarray(pred, np.float64)[:, :2] - gt[:, :2]) ** 2).sum(1)
    e = d2 / var / (max(area, 1e-6) + np.spacing(1)) / 2
    return float(np.exp(-e)[counted].mean())


def oks_ap(instances: list[dict[str, Any]], sigmas: list[float], use_occluded: bool = True) -> dict[str, float]:
    """COCO keypoint AP (OKS thresholds 0.50:0.05:0.95) with pycocotools. ``instances``: ``{"image_id", "gt"
    [K, 3], "bbox", "pred" [K, 3] (x, y, conf) or None, "score"}``; areas are the ground-truth box areas."""
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    k = len(sigmas)
    images, anns, results = {}, [], []
    for n, it in enumerate(instances):
        gt = np.asarray(it["gt"], np.float64).copy()
        if not use_occluded:
            gt[gt[:, 2] == 1] = 0
        images[it["image_id"]] = {"id": it["image_id"]}
        box = [float(v) for v in it["bbox"]]
        anns.append({"id": n + 1, "image_id": it["image_id"], "category_id": 1, "bbox": box, "area": box[2] * box[3],
                     "iscrowd": 0, "keypoints": gt.reshape(-1).tolist(), "num_keypoints": int((gt[:, 2] > 0).sum())})
        if it.get("pred") is not None:
            p = np.asarray(it["pred"], np.float64)
            kp = np.concatenate([p[:, :2], np.ones((k, 1))], 1)
            results.append({"image_id": it["image_id"], "category_id": 1, "keypoints": kp.reshape(-1).tolist(),
                            "score": float(it.get("score", 1.0))})
    if not results or not any(a["num_keypoints"] for a in anns):
        return {"OKS_AP": 0.0, "OKS_AP50": 0.0, "OKS_AP75": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {"images": list(images.values()), "annotations": anns,
                      "categories": [{"id": 1, "name": "object", "keypoints": [str(i) for i in range(k)]}]}
        gt.createIndex()
        dt = gt.loadRes(results)
        ev = COCOeval(gt, dt, "keypoints")
        ev.params.kpt_oks_sigmas = np.asarray(sigmas, np.float64)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    s = ev.stats
    return {"OKS_AP": float(max(s[0], 0.0)), "OKS_AP50": float(max(s[1], 0.0)), "OKS_AP75": float(max(s[2], 0.0))}

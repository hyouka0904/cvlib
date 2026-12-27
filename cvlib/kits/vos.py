"""Video object segmentation: masks given on the first frame are carried through the video.

**Model.** STCN (Cheng et al., NeurIPS 2021). Every ``every``-th frame is remembered with its masks; a new frame looks
up the most similar places of the remembered ones.

**Data.** The DAVIS layout: ``img_dir`` and ``mask_dir`` with one folder per video and files of the same name; a mask is
a PNG (palette or gray) whose values are object numbers, 0 is background and 255 unknown. ``list`` names a text file
with the videos to use (``ImageSets/2017/train.txt``).

**Metrics** of DAVIS: ``J``, region overlap (IoU), ``F``, agreement of the outlines, and their mean ``JF``, averaged
over the frames after the first and before the last, then over the objects.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cvlib.core.registry import CRITERIA
from cvlib.data.classification import IMAGE_SUFFIXES
from cvlib.data.segmentation import _bgr, default_color
from cvlib.data.transforms import augment_hsv
from cvlib.engine.precision import autocast
from cvlib.kits.base import BestSoFar, Kit, Metric, Prediction, Sample, chw, load_image, load_input, read_video
from cvlib.modules.stcn import STCN, soft_aggregate
from cvlib.ops.masks import encode_rle
from cvlib.viz import _label


@CRITERIA.register("PropagationLoss")
class PropagationLoss(nn.Module):
    """Cross entropy over the hardest pixels: all of them for ``full_steps`` steps, then a share that falls to ``top``
    until ``end_steps``."""

    def __init__(self, top: float = 0.15, full_steps: int = 20000, end_steps: int = 70000) -> None:
        super().__init__()
        self.top, self.start, self.end = float(top), int(full_steps), int(end_steps)
        self.register_buffer("step", torch.zeros((), dtype=torch.long))

    def forward(self, out: list[torch.Tensor], targets: list[dict[str, torch.Tensor]], **_: object
                ) -> dict[str, torch.Tensor]:
        t = min(max((int(self.step) - self.start) / max(self.end - self.start, 1), 0.0), 1.0)
        share = 1 - (1 - self.top) * t
        self.step += 1
        total = []
        for logits, target in zip(out, targets):
            for y, index in zip(logits, target["index"][1:].to(logits.device)):
                ce = F.cross_entropy(y[None].float(), index[None], reduction="none").flatten()
                total.append(ce.topk(max(1, int(share * len(ce)))).values.mean())
        loss = torch.stack(total).mean()
        return {"loss": loss, "loss_mask": loss.detach(), "hard_share": torch.tensor(share)}


# ---------------------------------------------------------------------------- data


def read_object_mask(path: str | Path) -> np.ndarray:
    """Object numbers [H, W]; the unknown value 255 becomes background. A picture in colours is read as one object:
    everything that is not black."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            m = np.array(im)
            mode = im.mode
    except OSError:
        raise ValueError(f"cannot read the mask {path}") from None
    if m.ndim == 3:
        m = m[..., :3].any(2)
    elif mode == "L" and set(np.unique(m).tolist()) <= {0, 255}:
        m = m > 0  # a black and white picture
    m = m.astype(np.uint8)
    return np.where(m == 255, 0, m).astype(np.uint8)


def find_sequences(cfg: dict[str, Any]) -> list[tuple[str, list[Path], dict[str, Path]]]:
    """``(name, frames, {stem: mask})`` per video."""
    for k in ("img_dir", "mask_dir"):
        if not cfg.get(k) or not Path(cfg[k]).is_dir():
            raise ValueError(f"no folder {cfg.get(k)}: data needs img_dir and mask_dir with one folder per video")
    img, ann = Path(cfg["img_dir"]), Path(cfg["mask_dir"])
    names = (Path(cfg["list"]).read_text(encoding="utf-8").split() if cfg.get("list")
             else sorted(p.name for p in img.iterdir() if p.is_dir()))
    out = []
    for n in names:
        if not (img / n).is_dir():
            raise ValueError(f"no folder {img / n}")
        frames = sorted(p for p in (img / n).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        masks = {p.stem: p for p in sorted((ann / n).glob("*.png"))} if (ann / n).is_dir() else {}
        if frames and frames[0].stem in masks:
            out.append((n, frames, masks))
    if names and not out:
        raise ValueError(f"no video of {img} has a mask for its first frame in {ann}")
    return out


class ClipDataset:
    """Three frames in order from a random place of a video, cropped alike, with up to two objects of the first."""

    def __init__(self, cfg: dict[str, Any], size: tuple[int, int], augment: dict[str, Any] | None) -> None:
        self.videos, self.size, cfg_a = find_sequences(cfg), size, augment or {}
        self.videos = [v for v in self.videos if sum(f.stem in v[2] for f in v[1]) >= 3]
        self.repeat = int(cfg.get("repeat", 1))
        self.skip = int(cfg_a.get("max_skip", 5))
        self.area = tuple(float(v) for v in cfg_a.get("area", (0.36, 1.0)))
        self.degrees, self.hflip, self.hsv = (float(cfg_a.get("degrees", 15)), float(cfg_a.get("hflip", 0.5)),
                                              bool(cfg_a.get("hsv", True)))

    def __len__(self) -> int:
        return len(self.videos) * self.repeat

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        name, frames, masks = self.videos[i % len(self.videos)]
        frames = [f for f in frames if f.stem in masks]
        for _ in range(10):
            a = random.randrange(len(frames) - 2)
            b = random.randint(a + 1, min(a + self.skip, len(frames) - 2))
            c = random.randint(b + 1, min(b + self.skip, len(frames) - 1))
            clip, ids = self.crop([load_image(frames[k]) for k in (a, b, c)],
                                  [read_object_mask(masks[frames[k].stem]) for k in (a, b, c)])
            objects = [v for v in np.unique(ids[0]).tolist() if v and (ids[0] == v).sum() > 16]
            if objects:
                break
        objects = random.sample(objects, min(len(objects), 2)) or [256]  # none: a mask of nothing
        m = np.stack([[one == v for one in ids] for v in objects])
        index = np.zeros(m.shape[1:], np.int64)
        for k, one in enumerate(m, 1):
            index[one] = k
        return (torch.stack([chw(f) for f in clip], 1),
                {"masks": torch.from_numpy(m.astype(np.float32)), "index": torch.from_numpy(index)}, {"file": name})

    def crop(self, clip: list[np.ndarray], ids: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """One random crop and flip for all frames; a small rotation for each."""
        h, w = clip[0].shape[:2]
        th, tw = self.size
        ratio = tw / th * 2 ** random.uniform(-0.4, 0.4)
        area = h * w * random.uniform(*self.area)
        ch, cw = min(h, math.sqrt(area / ratio)), min(w, math.sqrt(area * ratio))
        y, x, flip = random.uniform(0, h - ch), random.uniform(0, w - cw), random.random() < self.hflip
        out, labels = [], []
        for image, m in zip(clip, ids):
            a = math.radians(random.uniform(-self.degrees, self.degrees))
            # output pixel -> input pixel, turned around the middle of the crop
            sx, sy, cos, sin = cw / tw * (-1 if flip else 1), ch / th, math.cos(a), math.sin(a)
            r = np.array([[cos * sx, -sin * sy], [sin * sx, cos * sy]])
            mid = np.array([x + cw / 2, y + ch / 2]) - r @ np.array([tw / 2, th / 2])
            mat = np.concatenate([r, mid[:, None]], 1)
            image = cv2.warpAffine(image, mat, (tw, th), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REFLECT_101)
            labels.append(cv2.warpAffine(m, mat, (tw, th), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP))
            if self.hsv:
                augment_hsv(image)
            out.append(image)
        return out, labels


class SequenceDataset:
    """Whole videos: an item only names the files, which the evaluation reads one by one."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.videos = find_sequences(cfg)

    def __len__(self) -> int:
        return len(self.videos)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        name, frames, masks = self.videos[i]
        return torch.zeros(1), {}, {"file": name, "frames": frames, "masks": masks}


# ---------------------------------------------------------------------------- propagation


class Propagator:
    """Carries the masks of one video forward, frame by frame: :meth:`given` for a frame whose masks are known (the
    first one, and any later one somebody corrected), :meth:`step` for the others."""

    def __init__(self, model: nn.Module, device: torch.device, size: int = 480, every: int = 5, top_k: int = 20,
                 max_frames: int = 64, amp: torch.dtype | None = None) -> None:
        self.model, self.device, self.amp = model, device, amp
        self.net = next(m for m in model.modules() if isinstance(m, STCN))
        self.size, self.every, self.top_k, self.max_frames = int(size), int(every), int(top_k), int(max_frames)
        self.ids: list[int] = []
        self.keys: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []
        self.fixed: list[bool] = []  # which of them have true masks
        self.known: list[tuple[np.ndarray, np.ndarray]] = []  # image and masks of those frames
        self.n = 0

    def _frame(self, image: np.ndarray) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
        """Short side at most ``size``, padded evenly to multiples of 16, normalised."""
        h, w = image.shape[:2]
        f = min(1.0, self.size / min(h, w))
        nh, nw = round(h * f), round(w * f)
        x = chw(image)[None].to(self.device)
        if f < 1:
            x = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).clamp(0, 255)
        ph, pw = -nh % 16, -nw % 16
        pad = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
        return F.pad(self.model.normalize(x), pad), pad  # type: ignore[operator]

    def _remember(self, x: torch.Tensor, key: torch.Tensor, f16: torch.Tensor, prob: torch.Tensor,
                  fixed: bool = False) -> None:
        self.keys.append(key[0].flatten(1))
        self.values.append(self.net.encode_value(x, f16, prob).flatten(2))
        self.fixed.append(fixed)
        if self.max_frames and len(self.keys) > self.max_frames:  # frames with true masks stay longest
            i = next((i for i, f in enumerate(self.fixed) if not f), 1)
            del self.keys[i], self.values[i], self.fixed[i]

    def start(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """The first frame, which has to show an object."""
        if not mask.any():
            raise ValueError("the mask of the first frame is empty")
        return self.given(image, mask)

    @torch.no_grad()
    def given(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """A frame with true masks. An object that was not known before joins the others; an empty mask says that none
        of them is visible."""
        if mask.shape != image.shape[:2]:
            raise ValueError(f"the mask has the size {mask.shape[1]}x{mask.shape[0]}, the video "
                             f"{image.shape[1]}x{image.shape[0]}")
        self.known.append((image, mask))
        if len(self.known) > 16:
            del self.known[1]
        ids = sorted({*self.ids, *(v for v in np.unique(mask).tolist() if v)})
        if not ids:
            return mask
        if ids != self.ids:
            # what is remembered of a frame depends on all objects: start again from the frames with true masks
            self.ids, self.keys, self.values, self.fixed = ids, [], [], []
            for one in self.known[:-1]:
                self._add(*one)
        self._add(image, mask)
        self.n = 1
        return mask

    def _add(self, image: np.ndarray, mask: np.ndarray) -> None:
        x, pad = self._frame(image)
        size = (x.shape[2] - pad[2] - pad[3], x.shape[3] - pad[0] - pad[1])
        one = torch.from_numpy(np.stack([mask == v for v in self.ids]).astype(np.float32)).to(self.device)
        one = F.pad(F.interpolate(one[None], size=size, mode="nearest")[0], pad)
        with autocast(self.device, self.amp):
            key, _, f16, *_ = self.net.encode_key(x)
            self._remember(x, key, f16, one, fixed=True)

    @torch.no_grad()
    def step(self, image: np.ndarray) -> np.ndarray:
        """Object numbers [H, W] of the next frame."""
        x, (left, right, top, bottom) = self._frame(image)
        with autocast(self.device, self.amp):
            key, context, f16, f8, f4 = self.net.encode_key(x)
            read = self.net.read(torch.cat(self.keys, 1), key[0], torch.cat(self.values, 2), self.top_k)
            prob = soft_aggregate(self.net.decode(read, context, f8, f4)).softmax(0)
            if self.n % self.every == 0:
                self._remember(x, key, f16, prob[1:])
        self.n += 1
        h, w = prob.shape[-2:]
        prob = prob[None, :, top:h - bottom, left:w - right]
        full = F.interpolate(prob, size=image.shape[:2], mode="bilinear", align_corners=False)[0]
        return np.array([0, *self.ids], np.uint8)[full.argmax(0).cpu().numpy()]


# ---------------------------------------------------------------------------- metrics


def outline(m: np.ndarray) -> np.ndarray:
    """Pixels whose right, lower or lower right neighbour differs (the boundary map of DAVIS)."""
    p = np.pad(m, ((0, 1), (0, 1)), mode="edge")
    return (m != p[:-1, 1:]) | (m != p[1:, :-1]) | (m != p[1:, 1:])


def region_overlap(pred: np.ndarray, gt: np.ndarray) -> float:
    union = int((pred | gt).sum())
    return int((pred & gt).sum()) / union if union else 1.0


def outline_agreement(pred: np.ndarray, gt: np.ndarray, tolerance: float = 0.008) -> float:
    """F-measure of the outlines; points within ``tolerance`` of the diagonal of each other agree."""
    a, b = outline(pred), outline(gt)
    if not a.any() or not b.any():
        return float(not a.any() and not b.any())
    r = math.ceil(tolerance * math.hypot(*pred.shape))
    g = np.arange(-r, r + 1)
    disk = (g[:, None] ** 2 + g[None] ** 2 <= r * r).astype(np.uint8)
    near_a, near_b = (cv2.dilate(v.astype(np.uint8), disk) > 0 for v in (a, b))
    p, q = (a & near_b).sum() / a.sum(), (b & near_a).sum() / b.sum()
    return float(2 * p * q / (p + q)) if p + q else 0.0


# ---------------------------------------------------------------------------- kit


class VOSKit(Kit):
    task = "vos"
    no_export = "it compares every frame with a growing memory of earlier ones"
    best = "JF"
    sample_score = ("JF of the video", "higher")
    metric_info = {"JF": Metric(), "J": Metric(), "F": Metric()}
    inputs = "video_mask"
    own_metrics = False  # the evaluation follows whole videos through parts of the model
    default_size = 384
    has_classes = False

    @classmethod
    def check(cls, recipe, kind):  # noqa: ANN001
        size = (recipe.get("data") or {}).get("img_size", cls.default_size)
        bad = any(v % 16 for v in ([size] if isinstance(size, int) else size))
        return (["data.img_size (the training crop) has to be a multiple of 16"] if bad else []), []

    def dataset(self, cfg: dict[str, Any], train: bool) -> Any:
        return ClipDataset(cfg, self.size, self.recipe.get("augment")) if train else SequenceDataset(cfg)

    def example(self) -> torch.Tensor:
        return torch.rand(1, 3, 2, *self.size) * 255

    def propagator(self, model: nn.Module, device: torch.device, amp: torch.dtype | None = None) -> Propagator:
        return Propagator(model, device, amp=amp, **(self.recipe.get("propagation") or {}))

    def evaluate(self, model, loader, device, amp, out):  # noqa: ANN001
        rows, worst, videos = [], BestSoFar(), 0
        for _, _, metas in loader:
            for meta in metas:
                frames, masks = meta["frames"], meta["masks"]
                run = self.propagator(model, device, amp)
                run.start(load_input(frames[0]), read_object_mask(masks[frames[0].stem]))
                scores: dict[int, list[tuple[float, float]]] = {v: [] for v in run.ids}
                bad: tuple[float, Path, np.ndarray] | None = None
                known = [f for f in frames[1:-1] if f.stem in masks]
                middle: tuple[float, Path, np.ndarray, np.ndarray] | None = None  # the same frame for every model
                for f in frames[1:-1]:
                    pred = run.step(load_input(f))
                    if f.stem not in masks:
                        continue
                    gt = read_object_mask(masks[f.stem])
                    now = [(region_overlap(pred == v, gt == v), outline_agreement(pred == v, gt == v)) for v in run.ids]
                    for v, s in zip(run.ids, now):
                        scores[v].append(s)
                    mean = float(np.mean(now))
                    if f == known[len(known) // 2]:
                        middle = (mean, f, pred, gt)
                    if bad is None or mean < bad[0]:
                        bad = (mean, f, pred)
                if bad is None:
                    continue
                videos += 1
                for v, s in scores.items():
                    j, b = (float(np.mean([x[k] for x in s])) for k in (0, 1))
                    rows.append([meta["file"], v, (j + b) / 2, j, b])
                worst.add(Sample(f"{meta['file']}/{bad[1].name}", bad[0], 1 - bad[0],
                                 lambda f=bad[1], p=bad[2]: self.draw(load_image(f), p), f"JF {bad[0]:.3f}",
                                 float(np.mean([r[2] for r in rows[-len(scores):]])), str(meta["file"]),
                                 lambda m=middle: (load_image(m[1]), self.draw(load_image(m[1]), m[3]),
                                                   (self.draw(load_image(m[1]), m[2]), f"JF {m[0]:.3f}"))))
        if not rows:
            raise ValueError("no video has masks between its first and its last frame")
        metrics = {k: float(np.mean([r[i] for r in rows])) for i, k in ((2, "JF"), (3, "J"), (4, "F"))}
        return self.report(metrics, worst, videos, out, [
            {"title": "per_object", "columns": ["video", "object", "JF", "J", "F"],
             "rows": sorted(rows, key=lambda r: r[2])[:200]}])

    @staticmethod
    def draw(image: np.ndarray, ids: np.ndarray) -> np.ndarray:
        out = image.copy()
        for v in np.unique(ids).tolist():
            if not v:
                continue
            m, color = ids == v, _bgr(default_color(v), v)
            out[m] = (image[m] * 0.5 + np.float32(color) * 0.5).astype(np.uint8)
            found, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, found, -1, color, 2)
            ys, xs = np.nonzero(m)
            _label(out, str(v), int(xs.min()), int(ys.min()), color, 0.6)
        return out

    def predict_video(self, model, path, device, options) -> Iterator[tuple[int, float, Prediction]]:  # noqa: ANN001
        if not options.get("mask"):
            raise ValueError("this model needs the objects of the first frame: give their mask with --mask (a PNG of "
                             "the size of the video, a value per object, 0 elsewhere)")
        mask = read_object_mask(options["mask"])
        run = self.propagator(model, device)
        for i, t, frame in read_video(path):
            ids = run.start(frame, mask) if i == 0 else run.step(frame)
            objects = []
            for v in run.ids:
                m = ids == v
                if m.any():
                    x, y, w, h = cv2.boundingRect(m.astype(np.uint8))
                    objects.append({"id": v, "area": int(m.sum()), "box": [x, y, w, h],
                                    "segmentation": encode_rle(m)})
            yield i, t, Prediction({"objects": objects}, self.draw(frame, ids))

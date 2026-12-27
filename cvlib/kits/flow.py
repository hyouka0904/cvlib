"""Optical flow: where every pixel of an image moves to in the next one.

**Model.** RAFT (:mod:`cvlib.modules.raft`), trained with the sequence loss of the paper.

**Data.** ``root`` in the layout of a public benchmark, named by ``format``:

* ``chairs``: ``<name>_img1.*``, ``<name>_img2.*``, ``<name>_flow.flo`` (FlyingChairs; own data too),
* ``things``: ``frames_cleanpass/TRAIN/*/*/left/*.png`` with ``optical_flow/TRAIN/*/*/into_{future,past}/left/*.pfm``,
* ``sintel``: ``training/{clean,final}/<scene>/frame_*.png`` with ``training/flow/<scene>/*.flo`` (``render``: which),
* ``kitti``: ``training/image_2/*_10.png`` and ``*_11.png`` with ``training/flow_occ/*_10.png``.

``split_file`` (chairs): one number per line, 1 for training and 2 for validation, as published with FlyingChairs.

**Metrics.** ``EPE``: mean end-point error in pixels. ``Fl``: share of pixels that are off by more than 3 px and by more
than 5 % of the true motion.
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cvlib.core.registry import CRITERIA
from cvlib.data.transforms import augment_hsv
from cvlib.kits.base import BestSoFar, Kit, Metric, Prediction, Sample, load_image, load_input, read_video, side_by_side

FLO_MAGIC = 202021.25


@CRITERIA.register("SequenceFlowLoss")
class SequenceFlowLoss(nn.Module):
    """L1 distance of every estimate, weighted by ``gamma`` to the number of updates that follow; pixels that move more
    than ``max_flow`` are ignored."""

    def __init__(self, gamma: float = 0.8, max_flow: float = 400) -> None:
        super().__init__()
        self.gamma, self.max_flow = float(gamma), float(max_flow)

    def forward(self, preds: list[torch.Tensor], targets: list[dict[str, torch.Tensor]], **_: object
                ) -> dict[str, torch.Tensor]:
        flow = torch.stack([t["flow"] for t in targets]).to(preds[-1])
        valid = torch.stack([t["valid"] for t in targets]).to(flow.device).bool()
        valid = (valid & (flow.norm(dim=1) < self.max_flow))[:, None]
        loss = sum(self.gamma ** (len(preds) - 1 - i) * (valid * (p.float() - flow).abs()).mean()
                   for i, p in enumerate(preds))
        epe = ((preds[-1].float() - flow).norm(dim=1, keepdim=True) * valid).sum() / valid.sum().clamp(min=1)
        return {"loss": loss, "epe": epe.detach()}


def read_flow(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """``(flow [H, W, 2] in pixels, valid [H, W])`` of a ``.flo``, ``.pfm`` or KITTI ``.png`` file."""
    path = Path(path)
    if path.suffix == ".flo":
        raw = path.read_bytes()
        if len(raw) < 12 or np.frombuffer(raw, "<f4", 1)[0] != np.float32(FLO_MAGIC):
            raise ValueError(f"{path} is not a .flo file")
        w, h = (int(v) for v in np.frombuffer(raw, "<i4", 2, 4))
        if w < 1 or h < 1 or len(raw) < 12 + 8 * w * h:
            raise ValueError(f"{path} is cut off or damaged")
        flow = np.frombuffer(raw, "<f4", 2 * w * h, 12).reshape(h, w, 2).copy()
    elif path.suffix == ".pfm":
        with path.open("rb") as f:
            kind, dims, scale = f.readline().strip(), f.readline().split(), float(f.readline())
            if kind not in (b"PF", b"Pf"):
                raise ValueError(f"{path} is not a .pfm file")
            w, h = int(dims[0]), int(dims[1])
            data = np.frombuffer(f.read(), "<f4" if scale < 0 else ">f4").reshape(h, w, -1)
        flow = data[::-1, :, :2].astype(np.float32)
    else:
        png = load_image(path, cv2.IMREAD_UNCHANGED)
        if png.dtype != np.uint16 or png.ndim != 3:
            raise ValueError(f"{path} is not a KITTI flow map (16-bit, 3 channels)")
        return (png[..., 2:0:-1].astype(np.float32) - 32768) / 64, png[..., 0] > 0
    ok = np.isfinite(flow).all(2) & (np.abs(flow) < 1e4).all(2)
    return np.where(ok[..., None], flow, 0).astype(np.float32), ok


def write_flo(path: str | Path, flow: np.ndarray) -> None:
    h, w = flow.shape[:2]
    Path(path).write_bytes(np.float32(FLO_MAGIC).tobytes() + np.int32([w, h]).tobytes()
                           + flow.astype("<f4").tobytes())


def find_pairs(cfg: dict[str, Any]) -> list[tuple[Path, Path, Path]]:
    root, fmt = Path(cfg["root"]), cfg.get("format", "chairs")
    if not root.is_dir():
        raise ValueError(f"no folder {root}")
    rows: list[tuple[Path, Path, Path]] = []
    if fmt == "chairs":
        for flow in sorted(root.glob("*_flow.flo")):
            name = flow.name[:-len("_flow.flo")]
            images = [next(iter(sorted(root.glob(f"{name}_img{i}.*"))), None) for i in (1, 2)]
            if None in images:
                raise ValueError(f"{flow} has no {name}_img1 and {name}_img2 next to it")
            rows.append((images[0], images[1], flow))  # type: ignore[arg-type]
        if cfg.get("split_file"):
            split = Path(cfg["split_file"])
            split = split if split.is_absolute() else root / split
            ids = [int(v) for v in split.read_text().split()]
            if len(ids) != len(rows):
                raise ValueError(f"{split} has {len(ids)} entries for {len(rows)} pairs")
            want = {"train": 1, "val": 2}[cfg.get("split", "train")]
            rows = [r for r, v in zip(rows, ids) if v == want]
    elif fmt == "things":
        for direction, step in (("into_future", 1), ("into_past", -1)):
            for flow in sorted((root / "optical_flow/TRAIN").glob(f"*/*/{direction}/left/*.pfm")):
                number = re.search(r"(\d+)_L$", flow.stem)
                seq = flow.relative_to(root / "optical_flow/TRAIN").parts[:2]
                if number is None:
                    continue
                n = number.group(1)
                folder = root / cfg.get("render", "frames_cleanpass") / "TRAIN" / seq[0] / seq[1] / "left"
                a, b = folder / f"{n}.png", folder / f"{int(n) + step:0{len(n)}d}.png"
                if b.is_file():  # the last frame of a sequence has no partner
                    rows.append((a, b, flow))
    elif fmt == "sintel":
        for flow in sorted((root / "training/flow").glob("*/*.flo")):
            n = int(flow.stem.split("_")[1])
            folder = root / "training" / cfg.get("render", "clean") / flow.parent.name
            rows.append((folder / f"frame_{n:04d}.png", folder / f"frame_{n + 1:04d}.png", flow))
    elif fmt == "kitti":
        for flow in sorted((root / "training" / cfg.get("render", "flow_occ")).glob("*_10.png")):
            folder = root / "training/image_2"
            rows.append((folder / flow.name, folder / flow.name.replace("_10", "_11"), flow))
    else:
        raise ValueError(f"unknown flow format '{fmt}' (expected chairs, things, sintel or kitti)")
    if not rows:
        raise ValueError(f"{root} has no image pairs in the '{fmt}' layout")
    return rows


class FlowAugment:
    """RAFT's augmentation: colour jitter (sometimes different for the two images), patches of the second image erased,
    random scale and stretch, flips and a crop. Sparse flow (KITTI) is moved, never interpolated."""

    def __init__(self, size: tuple[int, int], cfg: dict[str, Any] | None = None) -> None:
        cfg = cfg or {}
        self.size = size
        self.scale = tuple(float(v) for v in cfg.get("scale", (-0.1, 1.0)))  # powers of two
        self.hflip, self.vflip = float(cfg.get("hflip", 0.5)), float(cfg.get("vflip", 0.1))
        self.erase, self.hsv = float(cfg.get("erase", 0.5)), bool(cfg.get("hsv", True))

    def __call__(self, a: np.ndarray, b: np.ndarray, flow: np.ndarray, valid: np.ndarray, sparse: bool
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h, w = a.shape[:2]
        th, tw = self.size
        if self.hsv:
            if random.random() < 0.2:
                a, b = a.copy(), b.copy()
                augment_hsv(a)
                augment_hsv(b)
            else:
                both = np.concatenate([a, b], 0)
                augment_hsv(both)
                a, b = both[:h], both[h:].copy()
        if random.random() < self.erase:
            b = b.copy()
            mean = b.reshape(-1, 3).mean(0)
            for _ in range(random.randint(1, 2)):
                y, x = random.randrange(h), random.randrange(w)
                b[y:y + random.randint(50, 100), x:x + random.randint(50, 100)] = mean
        f = 2 ** random.uniform(*self.scale)
        fx = fy = f
        if not sparse and random.random() < 0.8:
            fx, fy = f * 2 ** random.uniform(-0.2, 0.2), f * 2 ** random.uniform(-0.2, 0.2)
        nw, nh = max(round(w * fx), tw), max(round(h * fy), th)
        fx, fy = nw / w, nh / h
        a, b = (cv2.resize(v, (nw, nh), interpolation=cv2.INTER_LINEAR) for v in (a, b))
        if sparse:
            ys, xs = np.nonzero(valid)
            v = flow[ys, xs] * (fx, fy)
            xi, yi = np.round(xs * fx).astype(int), np.round(ys * fy).astype(int)
            ok = (xi < nw) & (yi < nh)
            flow, valid = np.zeros((nh, nw, 2), np.float32), np.zeros((nh, nw), bool)
            flow[yi[ok], xi[ok]], valid[yi[ok], xi[ok]] = v[ok], True
        else:
            flow = cv2.resize(flow, (nw, nh), interpolation=cv2.INTER_LINEAR) * np.float32((fx, fy))
            valid = cv2.resize(valid.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        if random.random() < self.hflip:
            a, b, valid, flow = a[:, ::-1], b[:, ::-1], valid[:, ::-1], flow[:, ::-1] * np.float32((-1, 1))
        if not sparse and random.random() < self.vflip:
            a, b, valid, flow = a[::-1], b[::-1], valid[::-1], flow[::-1] * np.float32((1, -1))
        y, x = random.randint(0, nh - th), random.randint(0, nw - tw)
        return tuple(np.ascontiguousarray(v[y:y + th, x:x + tw]) for v in (a, b, flow, valid))  # type: ignore


class FlowDataset:
    def __init__(self, cfg: dict[str, Any], augment: FlowAugment | None) -> None:
        self.rows, self.augment = find_pairs(cfg) * int(cfg.get("repeat", 1)), augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        fa, fb, ff = self.rows[i]
        a, b = load_input(fa), load_input(fb)
        flow, valid = read_flow(ff)
        if a.shape != b.shape or flow.shape[:2] != a.shape[:2]:
            raise ValueError(f"{fa}, {fb} and {ff} differ in size")
        if self.augment:
            a, b, flow, valid = self.augment(a, b, flow, valid, ff.suffix == ".png")
        return (pair_tensor(a, b), {"flow": torch.from_numpy(flow.transpose(2, 0, 1).copy()),
                                    "valid": torch.from_numpy(valid)}, {"file": str(fa), "second": str(fb)})


def pair_tensor(a: np.ndarray, b: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.stack([a, b]).transpose(3, 0, 1, 2).copy()).float()


def pad8(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """Clip [..., H, W] with repeated edges so that both sides are multiples of 8 and at least 128 (the coarsest level
    of the correlation then has 2 cells), and the ``(left, right, top, bottom)`` that was added."""
    h, w = x.shape[-2:]
    ph, pw = (max(-(-n // 8) * 8, 128) - n for n in (h, w))
    p = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
    shape = x.shape
    flat = F.pad(x.reshape(1, -1, h, w), p, mode="replicate")
    return flat.reshape(*shape[:-2], *flat.shape[-2:]), p


def flow_color(flow: np.ndarray, top: float | None = None) -> np.ndarray:
    """Direction as hue, length as saturation (white: no motion)."""
    mag = np.linalg.norm(flow, axis=2)
    top = top or max(float(np.percentile(mag, 99)), 1.0)
    hue = (np.arctan2(-flow[..., 1], -flow[..., 0]) / np.pi + 1) * 90
    hsv = np.stack([hue % 180, np.clip(mag / top, 0, 1) * 255, np.full_like(mag, 255)], 2).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def draw_arrows(image: np.ndarray, flow: np.ndarray) -> np.ndarray:
    out = image.copy()
    step = max(12, max(image.shape[:2]) // 24)
    for y in range(step // 2, image.shape[0], step):
        for x in range(step // 2, image.shape[1], step):
            u, v = flow[y, x]
            if u * u + v * v >= 1:
                cv2.arrowedLine(out, (x, y), (round(x + float(u)), round(y + float(v))), (60, 220, 60), 1, cv2.LINE_AA,
                                tipLength=0.3)
    return out


class FlowKit(Kit):
    task = "flow"
    onnx_outputs = ("flow",)
    onnx_input = "pairs"
    free_size = {3: "height", 4: "width"}
    size_step = 8
    best = "EPE"
    sample_score = ("EPE of the pair", "lower")
    metric_info = {"EPE": Metric("lower", False), "Fl": Metric("lower")}
    inputs = "pair"
    default_size = (368, 496)
    has_classes = False

    @classmethod
    def check(cls, recipe, kind):  # noqa: ANN001
        size = (recipe.get("data") or {}).get("img_size", cls.default_size)
        h, w = (size, size) if isinstance(size, int) else size
        return ([f"data.img_size {h}x{w}: RAFT trains on crops with sides that are multiples of 8, from 128"]
                if h % 8 or w % 8 or min(h, w) < 128 else []), []

    def dataset(self, cfg: dict[str, Any], train: bool) -> FlowDataset:
        return FlowDataset({"split": "train" if train else "val", **cfg},
                           FlowAugment(self.size, self.recipe.get("augment")) if train else None)

    def example(self) -> torch.Tensor:
        return torch.rand(1, 3, 2, *self.size) * 255

    def flow(self, model: nn.Module, x: torch.Tensor, device: torch.device, amp: torch.dtype | None = None
             ) -> np.ndarray:
        """Flow [H, W, 2] of one pair [3, 2, H, W] at its own size."""
        padded, (left, _, top, _) = pad8(x)
        y = self.run(model, padded[None], device, amp)[0]
        h, w = x.shape[-2:]
        return y[:, top:top + h, left:left + w].numpy().transpose(1, 2, 0)

    def evaluate(self, model, loader, device, amp, out):  # noqa: ANN001
        err_sum, wrong, count, worst, n = 0.0, 0, 0, BestSoFar(), 0
        for x, targets, metas in loader:
            for v, t, meta in zip(x, targets, metas):
                gt, ok = t["flow"].numpy().transpose(1, 2, 0), t["valid"].numpy()
                if not ok.any():
                    continue
                n += 1
                pred = self.flow(model, v, device, amp)
                err, mag = np.linalg.norm(pred - gt, axis=2)[ok], np.linalg.norm(gt, axis=2)[ok]
                err_sum += float(err.sum())
                wrong += int(((err > 3) & (err > 0.05 * mag)).sum())
                count += len(err)
                epe = float(err.mean())
                top = max(float(np.percentile(mag, 99)), 1.0)
                true = np.where(ok[..., None], gt, 0)
                worst.add(Sample(Path(meta["file"]).name, epe, epe,
                                 lambda f=meta["file"], p=pred, g=true, s=top: side_by_side(
                                     load_image(f), flow_color(p, s), flow_color(g, s)), f"EPE {epe:.2f} px",
                                 panels=lambda f=meta["file"], p=pred, g=true, s=top, e=epe: (
                                     load_image(f), flow_color(g, s), (flow_color(p, s), f"EPE {e:.2f} px"))))
        if not count:
            raise ValueError("no validation pair has a valid flow value")
        return self.report({"EPE": err_sum / count, "Fl": wrong / count}, worst, n, out)

    def onnx_meta(self, size: tuple[int, int]) -> dict[str, Any]:
        return {"input": {"frames": 2, "resize": "stretch"}}

    def predict(self, model, image, device):  # noqa: ANN001
        a, b = image
        if a.shape != b.shape:
            raise ValueError(f"the two images differ in size ({a.shape[1]}x{a.shape[0]} and {b.shape[1]}x{b.shape[0]})")
        flow = self.flow(model, pair_tensor(a, b), device).astype(np.float32)
        mag = np.linalg.norm(flow, axis=2)
        return Prediction({"mean_motion": round(float(mag.mean()), 3), "max_motion": round(float(mag.max()), 3),
                           "median_dx": round(float(np.median(flow[..., 0])), 3),
                           "median_dy": round(float(np.median(flow[..., 1])), 3)},
                          side_by_side(draw_arrows(a, flow), flow_color(flow)), [], {"flow": flow})

    def predict_video(self, model, path, device, options) -> Iterator[tuple[int, float, Prediction]]:  # noqa: ANN001
        """Motion from every frame to the next one."""
        before = None
        for i, t, frame in read_video(path):
            if before is not None:
                yield before[0], before[1], self.predict(model, [before[2], frame], device)
            before = (i, t, frame)

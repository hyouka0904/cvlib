"""Video classification, and action recognition from the pixels of tracked people.

**Model.** R(2+1)D (:mod:`cvlib.modules.video`) on clips of ``clip.frames`` frames, ``clip.stride`` frames apart (or
sampled at ``clip.fps``).

**Data**, one of:

* ``root``: a folder per class with video files,
* ``ann_file`` ``.txt``: ``<path> [label number]`` per line below ``root``; the class is the folder the video is in (the
  split lists of UCF101),
* ``ann_file`` ``.json`` of a labelled action snapshot (``task: action``): every labelled segment is a sample, cut out
  around the tracked person. The source videos must still be where they were,
* ``ann_file`` ``.json`` of a video classification snapshot (``task: video``): a class per whole video, or per labelled
  stretch of it (``"segment": [first, last]`` of an annotation).

**Metrics.** ``top1``, ``top5`` and mean class accuracy; the probabilities of ``clip.test_clips`` clips, spread evenly
over the video or segment, are averaged.
"""

from __future__ import annotations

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
from cvlib.data.classification import class_map
from cvlib.engine.precision import autocast
from cvlib.imageio import as_input
from cvlib.kits.base import VIDEO_SUFFIXES, BestSoFar, Kit, Metric, Prediction, Sample, read_json
from cvlib.kits.clips import caption, class_report, filmstrip, read_frames, score_table, video_info, windows

CLIPS_AT_ONCE = 8  # of a video, in evaluation and prediction


@CRITERIA.register("ClipCrossEntropy")
class ClipCrossEntropy(nn.Module):
    def __init__(self, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: list[dict[str, torch.Tensor]], **_: object
                ) -> dict[str, torch.Tensor]:
        y = torch.cat([t["labels"] for t in targets]).to(logits.device)
        loss = F.cross_entropy(logits.float(), y, label_smoothing=self.smoothing)
        return {"loss": loss, "acc": (logits.argmax(1) == y).float().mean()}


class ClipConfig:
    def __init__(self, cfg: dict[str, Any] | None) -> None:
        cfg = dict(cfg or {})
        self.frames, self.stride = int(cfg.pop("frames", 16)), int(cfg.pop("stride", 4))
        self.fps = float(cfg.pop("fps", 0) or 0)
        self.test_clips, self.margin = int(cfg.pop("test_clips", 10)), float(cfg.pop("margin", 1.25))
        if cfg:
            raise ValueError(f"recipe clip: unknown setting {', '.join(cfg)} (settings: frames, stride, fps, "
                             "test_clips, margin)")
        if min(self.frames, self.stride, self.test_clips) < 1 or self.fps < 0 or self.margin < 1:
            raise ValueError("recipe clip: frames, stride and test_clips are at least 1, margin at least 1.0")

    def step(self, fps: float) -> float:
        """Source frames between two frames of a clip."""
        return fps / self.fps if self.fps else float(self.stride)

    def span(self, fps: float) -> int:
        """Source frames from the first to the last frame of a clip."""
        return int((self.frames - 1) * self.step(fps)) + 1

    def positions(self, start: int, last: int, fps: float) -> list[int]:
        """Frame numbers of the clip that begins at ``start``; it stays before ``last`` by repeating that frame."""
        return [min(start + int(i * self.step(fps) + 1e-6), last) for i in range(self.frames)]

    def test_starts(self, first: int, last: int, fps: float) -> list[int]:
        free = max(last - first + 1 - self.span(fps), 0)
        n = min(self.test_clips, free + 1)
        return [first + round(free * i / max(n - 1, 1)) if n > 1 else first + free // 2 for i in range(n)]


def track_boxes(series: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """``(frames, boxes x0 y0 x1 y1)`` of the frames where a track has a box."""
    rows = [(f, b) for f, b in zip(series["frames"], series["box"]) if b is not None]
    b = np.array([b for _, b in rows], float).reshape(-1, 4)
    return np.array([f for f, _ in rows], int), np.concatenate([b[:, :2], b[:, :2] + b[:, 2:]], 1)


def person_crop(boxes: tuple[np.ndarray, np.ndarray], positions: list[int], margin: float, shape: tuple[int, ...]
                ) -> tuple[int, int, int, int] | None:
    """One square around the person during the whole clip, so that their movement stays visible; clipped to the image.
    ``None`` without a box near the clip."""
    frames, b = boxes
    if not len(frames):
        return None
    near = b[np.abs(frames[None] - np.asarray(positions)[:, None]).argmin(1)]
    x0, y0, x1, y1 = near[:, 0].min(), near[:, 1].min(), near[:, 2].max(), near[:, 3].max()
    side, cx, cy = max(x1 - x0, y1 - y0) * margin / 2, (x0 + x1) / 2, (y0 + y1) / 2
    h, w = shape[:2]
    x0, y0 = int(np.clip(cx - side, 0, w - 2)), int(np.clip(cy - side, 0, h - 2))
    return x0, y0, max(int(min(cx + side, w)), x0 + 2), max(int(min(cy + side, h)), y0 + 2)


class ClipTransform:
    """Same scale, crop and flip for all frames of a clip: training takes a random crop of a frame whose short side is
    ``scale`` times the crop, evaluation the middle of a frame resized to ``test_scale`` times the crop."""

    def __init__(self, size: tuple[int, int], cfg: dict[str, Any] | None, train: bool) -> None:
        cfg = cfg or {}
        self.size, self.train = size, train
        self.scale = tuple(float(v) for v in cfg.get("scale", (1.14, 1.5)))
        self.test_scale, self.hflip = float(cfg.get("test_scale", 1.14)), float(cfg.get("hflip", 0.5))

    def __call__(self, frames: list[np.ndarray], whole: bool = False) -> torch.Tensor:
        """``whole``: the frames are crops around a person, of which nothing may be cut off in evaluation."""
        h, w = frames[0].shape[:2]
        th, tw = self.size
        f = max(th / h, tw / w) * (random.uniform(*self.scale) if self.train else 1.0 if whole else self.test_scale)
        nh, nw = (th, tw) if whole and not self.train else (max(round(h * f), th), max(round(w * f), tw))
        y, x = ((random.randint(0, nh - th), random.randint(0, nw - tw)) if self.train
                else ((nh - th) // 2, (nw - tw) // 2))
        flip = self.train and random.random() < self.hflip
        out = np.empty((3, len(frames), th, tw), np.float32)
        for i, im in enumerate(frames):
            im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)[y:y + th, x:x + tw]
            out[:, i] = (im[:, ::-1] if flip else im).transpose(2, 0, 1)
        return torch.from_numpy(out)


class VideoDataset:
    """Items: a clip ``[3, T, H, W]`` for training, all test clips ``[N, 3, T, H, W]`` for evaluation."""

    def __init__(self, cfg: dict[str, Any], clip: ClipConfig, transform: ClipTransform,
                 classes: list[dict[str, Any]] | None) -> None:
        self.clip, self.transform = clip, transform
        self.rows: list[dict[str, Any]] = []
        self.skipped = 0
        self._info: dict[str, tuple[int, float]] = {}
        ann = cfg.get("ann_file")
        if ann and Path(ann).suffix == ".json":
            data = read_json(ann)
            if data.get("task") == "video":
                self._videos(data)
            else:
                self._segments(Path(ann), cfg.get("root"))
        elif ann:
            root = Path(cfg.get("root") or Path(ann).parent)
            lines = [line.split() for line in Path(ann).read_text(encoding="utf-8").splitlines() if line.strip()]
            self._folders([root / parts[0] for parts in lines], classes)
        elif cfg.get("root"):
            if not Path(cfg["root"]).is_dir():
                raise ValueError(f"no folder {cfg['root']}")
            files = [p for p in sorted(Path(cfg["root"]).glob("*/*")) if p.suffix.lower() in VIDEO_SUFFIXES]
            if not files:
                raise ValueError(f"no video in the class folders of {cfg['root']}")
            self._folders(files, classes)
        else:
            raise ValueError("a video dataset needs root or ann_file")

    def _folders(self, files: list[Path], classes: list[dict[str, Any]] | None) -> None:
        names = sorted({p.parent.name for p in files})
        known = [c["name"] for c in classes or []]
        # an evaluation set may lack a class of the model
        self.classes = classes if classes and set(names) <= set(known) else \
            [{"id": i + 1, "name": n} for i, n in enumerate(names)]
        index = {c["name"]: i for i, c in enumerate(self.classes)}
        self.rows = [{"path": str(p), "label": index[p.parent.name], "first": 0, "last": None, "boxes": None}
                     for p in files]

    def _videos(self, data: dict[str, Any]) -> None:
        self.classes = class_map(data["categories"])
        index = {c["id"]: i for i, c in enumerate(self.classes)}
        path = {v["id"]: v["file_name"] for v in data["images"]}
        for a in data["annotations"]:
            first, last = a.get("segment") or (0, None)
            self.rows.append({"path": path[a["image_id"]], "label": index[a["category_id"]], "first": int(first),
                              "last": last if last is None else int(last), "boxes": None})
        gone = sorted({r["path"] for r in self.rows if not Path(r["path"]).is_file()})
        if gone:
            raise ValueError(f"{len(gone)} videos of the snapshot are gone, for example {gone[0]}")

    def _segments(self, path: Path, root: str | None) -> None:
        data = read_json(path, "action")
        self.classes = class_map(data["categories"])
        index = {c["id"]: i for i, c in enumerate(self.classes)}
        sources = {s["id"]: s for s in data["sources"]}
        tracks: dict[Any, Any] = {}
        for g in data["segments"]:
            s = sources[g["source"]]
            if s["id"] not in tracks:
                tracks[s["id"]] = read_json(path.parent / s["poses"])["tracks"]
            video = Path(root or path.parent) / s["video"]  # an absolute path stays what it is
            if not video.is_file():
                raise ValueError(f"the source video {video} is gone: this model reads the pixels, not only the poses")
            frames, boxes = track_boxes(tracks[s["id"]][str(g["track_id"])])
            inside = (frames >= g["start_frame"]) & (frames <= g["end_frame"])
            if not inside.any():
                self.skipped += 1
                continue
            self.rows.append({"path": str(video), "label": index[g["category_id"]], "first": g["start_frame"],
                              "last": g["end_frame"], "boxes": (frames[inside], boxes[inside]),
                              "track": g["track_id"]})

    def __len__(self) -> int:
        return len(self.rows)

    def load(self, r: dict[str, Any], starts: list[int] | None = None) -> list[list[np.ndarray]]:
        if r["path"] not in self._info:
            self._info[r["path"]] = video_info(r["path"])
        n, fps = self._info[r["path"]]
        last = r["last"] if r["last"] is not None else max(n - 1, 0)
        if starts is None:
            starts = ([random.randint(r["first"], max(last - self.clip.span(fps) + 1, r["first"]))]
                      if self.transform.train else self.clip.test_starts(r["first"], last, fps))
        pos = [self.clip.positions(s, last, fps) for s in starts]
        need = sorted({p for ps in pos for p in ps})
        frames = dict(zip(need, read_frames(r["path"], need)))
        out = []
        for ps in pos:
            clip = [as_input(frames[p], f"{r['path']}#{p}") for p in ps]
            box = person_crop(r["boxes"], ps, self.clip.margin, clip[0].shape) if r["boxes"] is not None else None
            out.append([f[box[1]:box[3], box[0]:box[2]] for f in clip] if box else clip)
        return out

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        r = self.rows[i]
        clips = torch.stack([self.transform(c, r["boxes"] is not None) for c in self.load(r)])
        return (clips[0] if self.transform.train else clips, {"labels": torch.tensor([r["label"]])},
                {"file": r["path"], "index": i, "track": r.get("track"),
                 "segment": (r["first"], r["last"]) if r["last"] is not None else None})


class VideoKit(Kit):
    task = "video"
    onnx_outputs = ("probs",)
    onnx_input = "clips"
    best = "top1"
    sample_score = ("top1", "higher")
    metric_info = {"top1": Metric(), "top5": Metric(), "mean_class": Metric()}
    inputs = "video"
    default_size = 112

    def __init__(self, recipe: dict[str, Any]) -> None:
        super().__init__(recipe)
        self.clip = ClipConfig(recipe.get("clip"))
        if not self.classes and recipe.get("class_names"):  # published weights: the names are in the recipe
            self.classes = [{"id": i + 1, "name": str(n)} for i, n in enumerate(recipe["class_names"])]

    @classmethod
    def check(cls, recipe, kind):  # noqa: ANN001
        try:
            ClipConfig(recipe.get("clip"))
        except (ValueError, TypeError) as e:
            return [str(e)], []
        return [], []

    def dataset(self, cfg: dict[str, Any], train: bool) -> VideoDataset:
        return VideoDataset(cfg, self.clip, ClipTransform(self.size, self.recipe.get("augment"), train), self.classes)

    def collate(self, batch):  # noqa: ANN001
        if batch[0][0].dim() == 5:  # evaluation: a video at a time
            return [b[0] for b in batch], [b[1] for b in batch], [b[2] for b in batch]
        return super().collate(batch)

    def example(self) -> torch.Tensor:
        return torch.rand(1, 3, self.clip.frames, *self.size) * 255

    def probs(self, model: nn.Module, clips: torch.Tensor, device: torch.device, amp: torch.dtype | None = None
              ) -> np.ndarray:
        """Class probabilities of every clip ``[N, 3, T, H, W]``."""
        with autocast(device, amp):
            out = [model(part.to(device)).float().softmax(1).cpu() for part in clips.split(CLIPS_AT_ONCE)]
        return torch.cat(out).numpy()

    @classmethod
    def merge_runs(cls, inputs, outputs, nodes):  # noqa: ANN001
        """The clips of a video count together, as in :meth:`evaluate`: the logarithm of their mean probabilities,
        whose softmax is that mean again."""
        merged, kept, at = [], [], 0
        for clips in inputs:
            n = -(-len(clips) // CLIPS_AT_ONCE)
            probs = torch.cat([o.float().softmax(1) for o in outputs[at:at + n]])
            merged.append(probs.mean(0, keepdim=True).clamp_min(1e-12).log())
            kept.append({k: torch.cat([one[k] for one in nodes[at:at + n]]).float().mean(0, keepdim=True)
                         for k in nodes[at]})
            at += n
        return merged, kept

    def evaluate(self, model, loader, device, amp, out):  # noqa: ANN001
        data = loader.dataset.dataset if hasattr(loader.dataset, "indices") else loader.dataset
        probs, labels, worst, names = [], [], BestSoFar(), self.names()
        for x, targets, metas in loader:
            for clips, t, meta in zip(x, targets, metas):
                p, y = self.probs(model, clips, device, amp).mean(0), int(t["labels"][0])
                probs.append(p)
                labels.append(y)
                c = int(p.argmax())
                where = [f"track {meta['track']}"] if meta.get("track") is not None else []
                if meta.get("segment"):  # a video has several samples: the name says which
                    where.append("frames {}-{}".format(*meta["segment"]))
                name = Path(meta["file"]).name + (f" ({', '.join(where)})" if where else "")
                worst.add(Sample(name, float(p[y]), (c != y) + float(p[c] - p[y]),
                                 lambda i=meta["index"]: filmstrip(data.load(data.rows[i])[0]),
                                 f"{names[y]} -> {names[c]} {p[c]:.2f}", float(c == y),
                                 panels=lambda i=meta["index"], t=names[y], q=f"{names[c]} {p[c]:.2f}": (
                                     filmstrip(data.load(data.rows[i])[0]), t, q)))
        metrics, tables = class_report(np.stack(probs), np.asarray(labels), names)
        return self.report(metrics, worst, len(labels), out, tables, segments_without_boxes=data.skipped)

    def classify(self, model: nn.Module, path: str | Path, device: torch.device, first: int = 0,
                 last: int | None = None) -> np.ndarray:
        """Class probabilities of a video, or of its frames ``first`` to ``last``, judged as in :meth:`evaluate`."""
        n, fps = video_info(path)
        last = max(n - 1, 0) if last is None else last
        clips = [self.clip.positions(s, last, fps) for s in self.clip.test_starts(first, last, fps)]
        need = sorted({p for c in clips for p in c})
        frames = {p: as_input(f, f"{path}#{p}") for p, f in zip(need, read_frames(path, need))}
        t = ClipTransform(self.size, self.recipe.get("augment"), False)
        return self.probs(model, torch.stack([t([frames[p] for p in c]) for c in clips]), device).mean(0)

    def stretches(self, model: nn.Module, path: str | Path, device: torch.device, seconds: float,
                  conf: float = 0.0) -> list[tuple[int, int, np.ndarray]]:
        """What happens when in a long video: ``(first, last, probabilities)`` of the stretches with one class. Pieces
        of ``seconds`` are judged one by one; those under ``conf`` are dropped, neighbours of one class joined (the
        probabilities are their mean). A rest shorter than half a piece belongs to the last one."""
        n, fps = video_info(path)
        step = max(round(seconds * fps), 1)
        starts = list(range(0, max(n, 1), step))
        if len(starts) > 1 and n - starts[-1] < step / 2:
            starts.pop()
        out: list[tuple[int, int, list[np.ndarray]]] = []
        for first, after in zip(starts, [*starts[1:], max(n, 1)]):
            p = self.classify(model, path, device, first, after - 1)
            if p.max() < conf:
                continue
            if out and out[-1][1] == first - 1 and out[-1][2][-1].argmax() == p.argmax():
                out[-1] = (out[-1][0], after - 1, [*out[-1][2], p])
            else:
                out.append((first, after - 1, [p]))
        return [(a, b, np.mean(ps, 0)) for a, b, ps in out]

    def predict_clip(self, model: nn.Module, frames: list[np.ndarray], device: torch.device, whole: bool = False
                     ) -> np.ndarray:
        """Probabilities of one stretch of frames, sampled to the length of a clip."""
        t = ClipTransform(self.size, self.recipe.get("augment"), False)
        n, k = len(frames), self.clip.frames
        pick = [frames[min(round(i * n / k), n - 1)] for i in range(k)]
        return self.probs(model, t(pick, whole)[None], device)[0]

    def deploy(self, y: torch.Tensor) -> torch.Tensor:
        return y.softmax(1)

    def onnx_meta(self, size: tuple[int, int]) -> dict[str, Any]:
        cfg = self.recipe.get("augment") or {}
        return {"input": {"frames": self.clip.frames, "stride": self.clip.stride, "fps": self.clip.fps,
                          "resize": "short_side", "scale": ClipTransform(size, cfg, False).test_scale}}

    def predict(self, model, image, device):  # noqa: ANN001
        raise ValueError("this model reads a video, not an image")

    def predict_video(self, model, path, device, options) -> Iterator[tuple[int, float, Prediction]]:  # noqa: ANN001
        """Every frame carries the result of its clip; clips follow each other without overlap."""
        _, fps = video_info(path)
        names = self.names() or [str(i) for i in range(10_000)]
        self._sum: np.ndarray | None = None
        length = max(1, round(self.clip.frames * self.clip.step(fps)))
        for start, frames in windows(path, length):
            p = self.predict_clip(model, frames, device)
            self._sum = p * len(frames) + (0 if self._sum is None else self._sum)
            c = int(p.argmax())
            for k, frame in enumerate(frames):
                yield start + k, (start + k) / fps, Prediction(
                    {"clip": start // length, "class": names[c], "score": round(float(p[c]), 4)},
                    caption(frame, f"{names[c]} {p[c]:.2f}"))

    def summary(self) -> Prediction | None:
        if getattr(self, "_sum", None) is None:
            return None
        p = self._sum / self._sum.sum()
        names = self.names() or [str(i) for i in range(len(p))]
        c = int(p.argmax())
        return Prediction({"class": names[c], "score": round(float(p[c]), 4)}, None, [score_table(p, names)])

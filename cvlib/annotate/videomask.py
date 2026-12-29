"""Video object projects (task ``vos``): masks of objects in the frames of a video.

A frame has at most one mask, an 8-bit PNG whose values are object numbers (0: nothing). An object keeps its number
through the video. A frame is *confirmed* when a person drew or accepted its mask and *propagated* when a model carried
it over from other frames::

    <files_dir>/masks/v<item>/<frame>.png        confirmed
    <files_dir>/masks/v<item>/<frame>.auto.png   propagated

A confirmed mask always wins, so a propagation that is still running cannot overwrite what a person draws meanwhile.
The database has an annotation of the shape ``mask`` per object and frame (geometry ``[object number]``, or ``[0]`` for
a frame without objects); ``pending`` stands for propagated. ``n_ann`` counts confirmed frames, ``n_pending``
propagated ones. Snapshots use confirmed frames only, in the DAVIS layout of :mod:`cvlib.kits.vos`.
"""

from __future__ import annotations

import io
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import numpy as np

from cvlib.annotate.anomaly import place
from cvlib.annotate.db import DONE
from cvlib.annotate.label_task import Labels, LabelTask, Statuses, digests
from cvlib.annotate.semseg import _LOCK
from cvlib.annotate.snapshot import SplitPlan, divide, write_snapshot
from cvlib.annotate.video import READER
from cvlib.core.files import remove_dir, remove_file
from cvlib.data.segmentation import default_color, read_mask

if TYPE_CHECKING:
    from cvlib.annotate.store import AnnotationStore

MAX_OBJECTS = 254
MIN_FRAMES = 3  # confirmed frames a video needs for training and for the evaluation


def palette_png(mask: np.ndarray) -> bytes:
    """Object numbers as a PNG with a palette, as DAVIS stores them."""
    from PIL import Image

    im = Image.fromarray(mask)
    colors = [0, 0, 0]
    for i in range(1, 256):
        c = default_color(i)
        colors += [int(c[j:j + 2], 16) for j in (1, 3, 5)]
    im.putpalette(colors)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


class VideoMaskStore:
    """Mixin of :class:`cvlib.annotate.store.AnnotationStore`."""

    files_dir: Path

    def _video(self, item_id: int, frame: int | None = None) -> dict[str, Any]:
        it = self.get_item(item_id)  # type: ignore[attr-defined]
        project = self.get_dataset(it["dataset_id"])["project"]  # type: ignore[attr-defined]
        if project["task"] != "vos" or it["kind"] != "video":
            raise ValueError("object masks per frame belong to the videos of a video object project")
        if frame is not None and not 0 <= frame < max(it["frames"], 1):
            raise ValueError(f"the video has {it['frames']} frames, not a frame {frame}")
        return it

    def frame_mask_path(self, item_id: int, frame: int, confirmed: bool = True) -> Path:
        return self._masks_of(item_id) / f"v{item_id}" / f"{frame:06d}{'' if confirmed else '.auto'}.png"

    def drop_frame_masks(self, item_ids: list[int]) -> None:
        for i in item_ids:
            remove_dir(self.files_dir / "masks" / f"v{i}")

    def read_frame_mask(self, item_id: int, frame: int) -> tuple[np.ndarray | None, str]:
        """``(object numbers [H, W], "confirmed" | "propagated")``, or ``(None, "")``."""
        it = self._video(item_id, frame)
        for confirmed, state in ((True, "confirmed"), (False, "propagated")):
            try:
                return read_mask(self.frame_mask_path(item_id, frame, confirmed), (it["height"], it["width"])), state
            except FileNotFoundError:
                continue
        return None, ""

    def mask_frames(self, item_id: int) -> dict[str, Any]:
        """Every frame that has a mask, with its state and its objects, and the objects of the whole video."""
        self._video(item_id)
        frames: dict[int, dict[str, Any]] = {}
        for a in self.get_annotations(item_id):  # type: ignore[attr-defined]
            if a["shape_type"] == "mask":
                f = frames.setdefault(int(a["frame"]), {"frame": int(a["frame"]), "objects": [], "state":
                                                        "confirmed" if a["status"] == "accepted" else "propagated"})
                if a["geometry"][0]:
                    f["objects"].append(int(a["geometry"][0]))
        rows = [{**f, "objects": sorted(f["objects"])} for _, f in sorted(frames.items())]
        return {"frames": rows, "objects": sorted({v for f in rows for v in f["objects"]})}

    def save_frame_mask(self, item_id: int, frame: int, mask: np.ndarray | None, confirmed: bool = True) -> bool:
        """Store the mask of a frame, or with ``None`` remove it. A propagated mask is not stored over a confirmed
        one: the result is then False."""
        from cvlib.annotate.db import Annotation

        with _LOCK:
            it = self._video(item_id, frame)
            if mask is not None and (mask.dtype != np.uint8 or mask.shape != (it["height"], it["width"])
                                     or int(mask.max(initial=0)) > MAX_OBJECTS):
                raise ValueError(f"the mask of a frame is an 8-bit picture of the video's size, {it['width']}x"
                                 f"{it['height']}, with object numbers up to {MAX_OBJECTS}")
            path = self.frame_mask_path(item_id, frame, confirmed)
            if not confirmed and self.frame_mask_path(item_id, frame).is_file():
                return False
            path.parent.mkdir(parents=True, exist_ok=True)
            if mask is not None:
                self._write_atomic(path, mask)  # type: ignore[attr-defined]
            if confirmed:
                remove_file(self.frame_mask_path(item_id, frame, False))
                if mask is None:
                    remove_file(path)
            objects = [] if mask is None else [int(v) for v in np.unique(mask) if v] or [0]
            now = time.time()
            rows = [Annotation(item_id=item_id, frame=frame, shape_type="mask", geometry=[v], label_id=v, attributes={},
                               source="manual" if confirmed else "model", status="accepted" if confirmed else "pending",
                               updated_at=now) for v in objects]
            self._replace_rows(item_id, frame, frame, rows, only_pending=not confirmed)
            return True

    def _replace_rows(self, item_id: int, start: int, end: int, rows: list[Any], only_pending: bool = False) -> None:
        """Replace the rows of a range of frames and count the frames again. With ``only_pending``, a frame that was
        confirmed by another process in the meantime keeps its rows."""
        from sqlalchemy import delete, distinct, func, select

        from cvlib.annotate.db import Annotation, Item

        with self.Session.begin() as s:  # type: ignore[attr-defined]
            here = (Annotation.item_id == item_id, Annotation.shape_type == "mask")
            span = (*here, Annotation.frame >= start, Annotation.frame <= end)
            s.execute(delete(Annotation).where(*span, *([Annotation.status == "pending"] if only_pending else [])))
            if not (only_pending and s.scalar(select(func.count()).select_from(Annotation).where(*span))):
                s.add_all(rows)
            s.flush()
            item = s.get(Item, item_id)
            if item is None:
                raise KeyError(f"no item {item_id}")
            for name, state in (("n_ann", "accepted"), ("n_pending", "pending")):
                setattr(item, name, int(s.scalar(select(func.count(distinct(Annotation.frame)))
                                                 .where(*here, Annotation.status == state)) or 0))
            if item.status == "unlabeled" and (item.n_ann or item.n_pending):
                item.status = "in_progress"
            item.updated_at = time.time()

    def resolve_frames(self, item_id: int, accept: bool, start: int = 0, end: int | None = None) -> int:
        """Confirm (or throw away) the propagated masks of a range of frames; returns how many."""
        from cvlib.core.files import replace_file

        with _LOCK:
            it = self._video(item_id)
            last = max(it["frames"] - 1, 0) if end is None else end
            n = 0
            for f in self.mask_frames(item_id)["frames"]:
                if f["state"] != "propagated" or not start <= f["frame"] <= last:
                    continue
                auto = self.frame_mask_path(item_id, f["frame"], False)
                if not accept:
                    remove_file(auto)
                    self._replace_rows(item_id, f["frame"], f["frame"], [], only_pending=True)
                elif auto.is_file():
                    from cvlib.annotate.db import Annotation

                    replace_file(auto, self.frame_mask_path(item_id, f["frame"]))
                    rows = [Annotation(item_id=item_id, frame=f["frame"], shape_type="mask", geometry=[v], label_id=v,
                                       attributes={}, source="model", status="accepted") for v in f["objects"] or [0]]
                    self._replace_rows(item_id, f["frame"], f["frame"], rows)
                n += 1
            return n

    def resolve_videos_pending(self, dataset_id: int, accept: bool, item_ids: list[int] | None = None) -> int:
        ids = [it["id"] for it, _ in self.iter_annotations(dataset_id)  # type: ignore[attr-defined]
               if it["n_pending"] and (item_ids is None or it["id"] in item_ids)]
        return sum(self.resolve_frames(i, accept) for i in ids)

    # ------------------------------------------------------------------ readiness, snapshots
    # ------------------------------------------------------------------ DAVIS folders
class VideoObjects(LabelTask):
    file_kind = "video"
    whole = True
    numbered = True

    def starting(self, labels: Labels, tags: Labels) -> tuple[Labels, Labels]:
        return [], []

    def check_shape(self, shape: str) -> None:
        super().check_shape(shape)
        raise ValueError("a vos project labels pixels: save masks, not shapes")

    def content(self, store: AnnotationStore, item_id: int, frame: int | None) -> Any:
        return digests(store.frame_mask_path(item_id, frame or 0, sure) for sure in (True, False))

    def replace(self, store: AnnotationStore, view: AnnotationStore, target: int, source: int, shapes: Labels,
                status: str, pending: bool) -> None:
        frames = [f for f in view.mask_frames(source)["frames"] if pending or f["state"] == "confirmed"]
        masks = [(f["frame"], *view.read_frame_mask(source, f["frame"])) for f in frames]
        for f in store.mask_frames(target)["frames"]:
            store.save_frame_mask(target, f["frame"], None)
        for n, m, state in masks:
            store.save_frame_mask(target, n, m, state == "confirmed")
        store.set_status([target], status)

    def resolve(self, store: AnnotationStore, dataset_id: int, accept: bool, min_confidence: float = 0.0,
                label_ids: Sequence[int] | None = None, item_ids: list[int] | None = None) -> int:
        return store.resolve_videos_pending(dataset_id, accept, item_ids)

    def export(self, store: AnnotationStore, dataset_id: int, fmt: str, statuses: Statuses, include_pending: bool,
               frame_step: int) -> tuple[bytes, str]:
        from cvlib.annotate.formats import pack

        return pack(self._davis(store, dataset_id, statuses)), "davis.zip"

    def files(self, fmt: str) -> str:
        return "DAVIS files"

    @staticmethod
    def _confirmed(anns: list[dict[str, Any]]) -> list[int]:
        """The confirmed frames that count: from the first one that shows an object on."""
        frames: dict[int, bool] = {}
        for a in anns:
            if a["shape_type"] == "mask" and a["status"] == "accepted":
                frames[int(a["frame"])] = frames.get(int(a["frame"]), False) or bool(a["geometry"][0])
        first = min((f for f, seen in frames.items() if seen), default=None)
        return [] if first is None else sorted(f for f in frames if f >= first)

    def readiness(self, store: AnnotationStore, dataset_id: int) -> dict[str, Any]:
        n: Counter[str] = Counter()
        first: dict[str, int] = {}

        def note(key: str, item: int, count: int = 1) -> None:
            n[key] += count
            first.setdefault(key, item)

        for it, anns in store.iter_annotations(dataset_id):
            n["total"] += 1
            if it["n_pending"]:
                note("frames_pending", it["id"], it["n_pending"])
            frames = self._confirmed(anns)
            if len(frames) < MIN_FRAMES:
                note("too_few_frames", it["id"])
            elif it["status"] not in DONE:
                note("not_done", it["id"])
            else:
                n["used"] += 1
                n["frames"] += len(frames)
        return {"unit": "videos", "used": n["used"], "total": n["total"], "frames": n["frames"], "warnings": [],
                "rows": [{"key": k, "count": n[k], "example": first.get(k)}
                         for k in ("too_few_frames", "not_done", "frames_pending")], "classes": []}

    def snapshot(self, store: AnnotationStore, dataset_id: int, name: str | None, plan: SplitPlan,
                 **_: Any) -> dict[str, Any]:
        chosen = [(it, f) for it, anns in store.iter_annotations(dataset_id, DONE)
                  if len(f := self._confirmed(anns)) >= MIN_FRAMES]
        if not chosen:
            raise ValueError(f"no video is ready: a finished video with at least {MIN_FRAMES} confirmed frames "
                             "is needed")
        held = divide(store.Session, dataset_id, [it["id"] for it, _ in chosen], plan)

        def build(keep: Callable[[int], bool], out: Path, part: str) -> tuple[dict[str, Any], dict[str, Any]]:
            videos = []
            for it, frames in chosen:
                if not keep(it["id"]):
                    continue
                folder = f"{it['id']:05d}"
                for f in range(frames[0], frames[-1] + 1):
                    src = store.frame_path(it, f)
                    place(src, out / "images" / folder / f"{f:06d}.jpg")
                for f in frames:
                    place(store.frame_mask_path(it["id"], f), out / "masks" / folder / f"{f:06d}.png")
                videos.append({"id": it["id"], "folder": folder, "file_name": it["path"], "frames": frames})
            (out / f"{part}.txt").write_text("".join(v["folder"] + "\n" for v in videos), encoding="utf-8")
            return {"task": "vos", "videos": videos}, {"videos": len(videos),
                                                       "frames": sum(len(v["frames"]) for v in videos)}

        snap = write_snapshot(store.Session, store.files_dir, dataset_id, name, plan, held, build,
                              {"task": "vos"})
        val = Path(snap["path"]) / "val.txt"
        if not val.is_file():  # nothing was held out
            val.write_bytes((Path(snap["path"]) / "train.txt").read_bytes())
        return snap

    def overrides(self, folder: Path, classes: int) -> list[str]:
        out = []
        for split in ("train", "val"):
            out += [f"data.{split}.img_dir={(folder / 'images').as_posix()}",
                    f"data.{split}.mask_dir={(folder / 'masks').as_posix()}",
                    f"data.{split}.list={(folder / f'{split}.txt').as_posix()}"]
        return out

    def _davis(self, store: AnnotationStore, dataset_id: int, statuses: Statuses) -> dict[str, str | bytes]:
        """``Annotations/<video>/<frame>.png`` for confirmed frames and ``JPEGImages/<video>/<frame>.jpg`` for every
        frame between the first and the last of them."""
        files: dict[str, str | bytes] = {}
        seen: set[str] = set()
        for it, anns in store.iter_annotations(dataset_id, statuses):
            frames = self._confirmed(anns)
            if not frames:
                continue
            stem = PurePosixPath(it["name"].replace("\\", "/")).stem
            name, n = stem, 1
            while name in seen:
                n += 1
                name = f"{stem}-{n}"
            seen.add(name)
            for f in range(frames[0], frames[-1] + 1):
                files[f"JPEGImages/{name}/{f:05d}.jpg"] = store.frame_path(it, f).read_bytes()
            for f in frames:
                files[f"Annotations/{name}/{f:05d}.png"] = palette_png(
                    read_mask(store.frame_mask_path(it["id"], f), (it["height"], it["width"])))
        if not files:
            raise ValueError("no video has confirmed frames to export")
        return files

    def read(self, store: AnnotationStore, dataset_id: int, fmt: str, files: dict[str, bytes], mode: str,
             status: str | None, progress: Callable[[int], None] | None, polygons: bool) -> dict[str, Any]:
        """Masks ``<video>/<frame number>.png`` for the videos of the dataset; every one counts as confirmed. The masks
        are checked before anything is stored."""
        from cvlib.annotate.formats import Matcher
        from cvlib.kits.vos import read_object_mask

        match = Matcher(store, dataset_id)
        found: dict[int, tuple[dict[str, Any], list[tuple[int, np.ndarray]]]] = {}
        unmatched: list[str] = []
        for k in sorted(files):
            p = PurePosixPath(k)
            if p.suffix.lower() != ".png" or len(p.parts) < 2:
                continue
            it = match.stem(f"{p.parent}.x")
            if it is None or it["kind"] != "video" or not p.stem.isdigit():
                unmatched.append(k)
                continue
            m = read_object_mask(io.BytesIO(files[k]))
            if m.shape != (it["height"], it["width"]):
                raise ValueError(f"{k}: the mask is {m.shape[1]}x{m.shape[0]} but the video is "
                                 f"{it['width']}x{it['height']}")
            if int(p.stem) >= it["frames"]:
                raise ValueError(f"{k}: {it['name']} has {it['frames']} frames, counted from 0")
            found.setdefault(it["id"], (it, []))[1].append((int(p.stem), m))
        if not found and not unmatched:
            raise ValueError("no masks <video>/<frame>.png in the file")
        frames = 0
        for n, (it, masks) in enumerate(found.values(), 1):
            if mode == "replace":
                store.drop_frame_masks([it["id"]])
                store._replace_rows(it["id"], 0, 1 << 30, [])
            for f, m in masks:
                store.save_frame_mask(it["id"], f, m)
                frames += 1
            if status:
                store.set_status([it["id"]], status)
            if progress:
                progress(n)
        return {"items": len(found), "annotations": frames, "unmatched": unmatched[:100],
                "unmatched_count": len(unmatched)}


# ---------------------------------------------------------------------------- propagation


def _frames(path: str, start: int, step: int, count: int, chunk: int = 16) -> Iterator[tuple[int, np.ndarray]]:
    """Frames from ``start`` in either direction; backwards they are decoded forwards in groups."""
    if step > 0:
        for f in range(start, start + count):
            image = READER.read(path, f)
            if image is None:
                return
            yield f, image
        return
    for hi in range(start, start - count, -chunk):
        lo = max(hi - chunk + 1, start - count + 1)
        group = [(f, READER.read(path, f)) for f in range(lo, hi + 1)]
        for f, image in reversed(group):
            if image is not None:
                yield f, image


def propagate(store: Any, item_id: int, frame: int, new_run: Callable[[], Any], direction: str = "forward",
              progress: Callable[[int, int], None] | None = None) -> dict[str, int]:
    """Carry the objects of a confirmed frame through the rest of the video (``forward``, ``backward`` or ``both``).

    Confirmed frames are never changed: the model takes their masks as given and goes on from them. Propagated masks
    of an earlier run are replaced. ``new_run()`` returns a :class:`cvlib.kits.vos.Propagator`."""
    if direction not in ("forward", "backward", "both"):
        raise ValueError("direction must be forward, backward or both")
    it = store._video(item_id, frame)
    mask, state = store.read_frame_mask(item_id, frame)
    if mask is None or state != "confirmed":
        raise ValueError(f"frame {frame} has no confirmed mask to start from")
    if not mask.any():
        raise ValueError(f"frame {frame} shows no object")
    first = READER.read(it["path"], frame)
    if first is None:
        raise ValueError(f"cannot read frame {frame} of {it['name']}")
    known = [f["frame"] for f in store.mask_frames(item_id)["frames"] if f["state"] == "confirmed"]
    ways = {"forward": (1,), "backward": (-1,), "both": (1, -1)}[direction]
    spans = {1: max(it["frames"] - 1 - frame, 0), -1: frame}
    total, done = sum(spans[w] for w in ways), 0
    out = {"frames": 0, "kept": 0}
    for way in ways:
        run = new_run()
        # what a person confirmed on the other side of the frame helps too: the first one and the nearest ones
        behind = sorted((f for f in known if (f - frame) * way < 0), key=lambda f: abs(f - frame))
        for f in sorted({*behind[:4], *behind[-1:]}, key=lambda f: -abs(f - frame)):
            m, _ = store.read_frame_mask(item_id, f)
            image = READER.read(it["path"], f)
            if m is not None and m.any() and image is not None:
                run.given(image, m)
        run.given(first, mask)
        for f, image in _frames(it["path"], frame + way, way, spans[way]):
            m = store.read_frame_mask(item_id, f)[0] if store.frame_mask_path(item_id, f).is_file() else None
            if m is not None:
                run.given(image, m)
                out["kept"] += 1
            elif store.save_frame_mask(item_id, f, run.step(image), confirmed=False):
                out["frames"] += 1
            done += 1
            if progress:
                progress(done, total)
    return out

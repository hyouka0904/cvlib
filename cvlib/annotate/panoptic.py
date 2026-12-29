"""Panoptic projects (task ``panoptic``): every pixel belongs to at most one segment, and a segment has a class.

The labels of the project are the classes; ``isthing`` tells countable things (every object is a segment) from stuff
(one segment per image). An image has the two mask layers of :mod:`cvlib.annotate.semseg`, confirmed and pending, but
their pixels hold *segment numbers* 1..254. What class a segment has is an annotation of the shape ``mask`` whose
geometry is ``[number]``. Both layers share the numbers, so accepting a prediction copies its pixels.

Snapshots and exports have the COCO panoptic format (:mod:`cvlib.kits.panoptic`).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import numpy as np

from cvlib.annotate.db import DONE
from cvlib.annotate.label_task import Labels, LabelTask, Statuses, digests, train_classes, with_ids
from cvlib.annotate.semseg import _LOCK, LAYERS, layers_of
from cvlib.annotate.snapshot import SplitPlan, coco_part, divide, write_snapshot
from cvlib.core.files import remove_file
from cvlib.data.segmentation import read_mask

if TYPE_CHECKING:
    from cvlib.annotate.store import AnnotationStore
MAX_SEGMENTS = 254


def panoptic_labels(labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The classes with ``isthing`` set (default: a thing)."""
    return [{**lb, "isthing": bool(lb.get("isthing", True))} for lb in labels]


def merge_stuff(mask: np.ndarray, segments: dict[int, int], stuff: set[int]) -> tuple[np.ndarray, dict[int, int]]:
    """The mask with one segment per stuff class, and only the segments that have pixels."""
    lut = np.arange(256, dtype=np.uint8)
    first: dict[int, int] = {}
    for k in sorted(segments):
        if segments[k] in stuff:
            lut[k] = first.setdefault(segments[k], k)
    out = lut[mask]
    there = {int(v) for v in np.unique(out)}
    return out, {k: c for k, c in segments.items() if k in there}


class PanopticStore:
    """Mixin of :class:`cvlib.annotate.store.AnnotationStore`; uses the mask files of ``SegmentationStore``."""

    files_dir: Path

    def segments(self, item_id: int) -> dict[int, int]:
        """``{segment number: label id}`` of both layers."""
        return {int(a["geometry"][0]): int(a["label_id"]) for a in self.get_annotations(item_id)  # type: ignore
                if a["shape_type"] == "mask"}

    def save_segments(self, item_id: int, label: np.ndarray, pending: np.ndarray, segments: dict[int, int],
                      status: str | None = None, scores: dict[int, float] | None = None) -> dict[str, Any]:
        """Replace both layers and the table of an image. Pending pixels under confirmed ones are dropped."""
        from sqlalchemy import delete

        from cvlib.annotate.db import ITEM_STATUSES, Annotation, Item

        if status is not None and status not in ITEM_STATUSES:
            raise ValueError(f"status must be one of {', '.join(ITEM_STATUSES)}")
        with _LOCK:
            it = self.get_item(item_id)  # type: ignore[attr-defined]
            project = self.get_dataset(it["dataset_id"])["project"]  # type: ignore[attr-defined]
            if project["task"] != "panoptic":
                raise ValueError("segments belong to panoptic projects")
            for m in (label, pending):
                if m.dtype != np.uint8 or m.shape != (it["height"], it["width"]) or not m.size:
                    raise ValueError(f"a mask has to be 8-bit and of the image's size, {it['width']}x{it['height']}")
            pending = np.where(label == 0, pending, 0).astype(np.uint8)
            used, waiting = ({int(v) for v in np.unique(m)} - {0} for m in (label, pending))
            old = self.get_annotations(item_id)  # type: ignore[attr-defined]
            known = {int(lb["id"]) for lb in project["labels"]} | {int(a["label_id"]) for a in old}
            missing = sorted((used | waiting) - set(segments))
            if missing:
                raise ValueError(f"segments {missing} have pixels but no class")
            bad = sorted({c for k, c in segments.items() if k in used | waiting} - known)
            if bad:
                raise ValueError(f"labels {bad} are not defined in the project")
            before = {int(a["geometry"][0]): a for a in old if a["shape_type"] == "mask"}
            now = time.time()
            rows = []
            for k in sorted(used | waiting):
                prev = before.get(k) or {}
                rows.append(Annotation(
                    item_id=item_id, shape_type="mask", geometry=[k], label_id=segments[k], attributes={},
                    source=prev.get("source") or ("model" if k in waiting and k not in used else "manual"),
                    status="accepted" if k in used else "pending",
                    confidence=(scores or {}).get(k, prev.get("confidence")), updated_at=now))
            self.mask_path(item_id).parent.mkdir(parents=True, exist_ok=True)  # type: ignore[attr-defined]
            for layer, m, there in (("label", label, used), ("pending", pending, waiting)):
                path = self.mask_path(item_id, layer)  # type: ignore[attr-defined]
                if there or (layer == "label" and path.is_file()):
                    self._write_atomic(path, m)  # type: ignore[attr-defined]
                else:
                    remove_file(path)
            with self.Session.begin() as s:  # type: ignore[attr-defined]
                s.execute(delete(Annotation).where(Annotation.item_id == item_id, Annotation.shape_type == "mask"))
                s.add_all(rows)
                row = s.get(Item, item_id)
                row.n_ann, row.n_pending = len(used), len(waiting)
                open_ = [1 - r.confidence for r in rows if r.status == "pending" and r.confidence is not None]
                row.doubt = sum(open_) / len(open_) if open_ else None
                if status is not None:
                    row.status = status
                elif row.status == "unlabeled" and used:
                    row.status = "in_progress"
                row.updated_at = now
                s.flush()
                return row.to_dict()

    def panoptic_layers(self, item: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        empty = np.zeros((item["height"], item["width"]), np.uint8)
        label = self.read_item_mask(item["id"])  # type: ignore[attr-defined]
        pending = self.read_item_mask(item["id"], "pending")  # type: ignore[attr-defined]
        return empty if label is None else label, empty if pending is None else pending

    def resolve_segments_pending(self, dataset_id: int, accept: bool, item_ids: list[int] | None = None,
                                 min_confidence: float = 0.0) -> int:
        """Accept or reject the predicted segments of a dataset; returns the images that changed."""
        project = self.get_dataset(dataset_id)["project"]  # type: ignore[attr-defined]
        known = {int(lb["id"]) for lb in project["labels"]}
        stuff = {int(lb["id"]) for lb in project["labels"] if not lb.get("isthing", True)}
        n = 0
        for it, anns in list(self.iter_annotations(dataset_id, include_pending=True)):  # type: ignore[attr-defined]
            if (item_ids is not None and it["id"] not in item_ids) or not it["n_pending"]:
                continue
            with _LOCK:
                label, pending = self.panoptic_layers(it)
                segs = self.segments(it["id"])
                score = {int(a["geometry"][0]): a["confidence"] for a in anns if a["shape_type"] == "mask"}
                take = np.zeros(256, bool)
                for k in segs:
                    take[k] = score.get(k) is None or score[k] >= min_confidence
                hit = take[pending] & (pending > 0)
                if not hit.any():
                    continue
                if accept:
                    good = np.zeros(256, bool)  # a class that was deleted since: dropped
                    good[[k for k, c in segs.items() if c in known]] = True
                    label = np.where((label == 0) & hit & good[pending], pending, label).astype(np.uint8)
                    label, _ = merge_stuff(label, segs, stuff)
                self.save_segments(it["id"], label, np.where(hit, 0, pending).astype(np.uint8), segs)
            n += 1
        return n

    # ------------------------------------------------------------------ COCO panoptic files
    def segment_colors(self, item: dict[str, Any]) -> list[dict[str, Any]]:
        """A colour per segment for previews: that of its class, a little different for each object."""
        labels = {int(lb["id"]): lb for lb in
                  self.get_dataset(item["dataset_id"])["project"]["labels"]}  # type: ignore[attr-defined]
        out = []
        for k, c in self.segments(item["id"]).items():
            lb = labels.get(c, {})
            color = lb.get("color") or "#888888"
            if lb.get("isthing", True):
                f = 0.65 + 0.7 * ((k * 0.618) % 1)
                rgb = [min(255, int(int(color[i:i + 2], 16) * f)) for i in (1, 3, 5)]
                color = "#{:02x}{:02x}{:02x}".format(*rgb)
            out.append({"id": k, "name": str(k), "color": color})
        return out


class Panoptic(LabelTask):
    file_kind = "image"
    whole = True

    def labels(self, labels: Iterable[dict[str, Any]], floor: int = 0, skeleton: Any = None) -> Labels:
        return panoptic_labels(with_ids(labels, colours=True, floor=floor))

    def check_shape(self, shape: str) -> None:
        super().check_shape(shape)
        raise ValueError("a panoptic project labels pixels: save masks, not shapes")

    def content(self, store: AnnotationStore, item_id: int, frame: int | None) -> Any:
        # the same pixels can get another class
        return [*digests(store.mask_path(item_id, layer) for layer in LAYERS), sorted(store.segments(item_id).items())]

    def replace(self, store: AnnotationStore, view: AnnotationStore, target: int, source: int, shapes: Labels,
                status: str, pending: bool) -> None:
        store.save_segments(target, *layers_of(view, source, pending), view.segments(source), status)

    def resolve(self, store: AnnotationStore, dataset_id: int, accept: bool, min_confidence: float = 0.0,
                label_ids: Sequence[int] | None = None, item_ids: list[int] | None = None) -> int:
        return store.resolve_segments_pending(dataset_id, accept, item_ids, min_confidence)

    def export(self, store: AnnotationStore, dataset_id: int, fmt: str, statuses: Statuses, include_pending: bool,
               frame_step: int) -> tuple[bytes, str]:
        from cvlib.annotate.formats import pack

        return pack(self._files(store, dataset_id, statuses)), "panoptic.zip"

    def files(self, fmt: str) -> str:
        return "panoptic files"

    def read(self, store: AnnotationStore, dataset_id: int, fmt: str, files: dict[str, bytes], mode: str,
             status: str | None, progress: Callable[[int], None] | None, polygons: bool) -> dict[str, Any]:
        from cvlib.annotate.formats import with_pictures

        masks = {PurePosixPath(a["file_name"]).name for n, d in files.items() if n.lower().endswith(".json")
                 for a in json.loads(d).get("annotations", [])}
        _, added = with_pictures(store, dataset_id, files, skip=lambda n: PurePosixPath(n).name in masks)
        return {**self._read(store, dataset_id, files, status, progress), "added": added}

    def readiness(self, store: AnnotationStore, dataset_id: int) -> dict[str, Any]:
        labels = store.get_dataset(dataset_id)["project"]["labels"]
        known = {int(lb["id"]) for lb in labels}
        n: Counter[str] = Counter()
        per: Counter[int] = Counter()
        first: dict[str, int] = {}

        def note(key: str, item: int) -> None:
            n[key] += 1
            first.setdefault(key, item)

        for it, anns in store.iter_annotations(dataset_id):
            n["total"] += 1
            mine = [a for a in anns if a["shape_type"] == "mask" and a["label_id"] in known]
            if it["n_pending"]:
                note("pending", it["id"])
            if it["status"] in DONE:
                if mine:
                    n["used"] += 1
                    per.update(int(a["label_id"]) for a in mine)
                else:
                    note("empty", it["id"])
            elif mine:
                note("not_done", it["id"])
            else:
                note("unlabeled", it["id"])
        return {"unit": "images", "used": n["used"], "total": n["total"], "warnings": [],
                "rows": [{"key": k, "count": n[k], "example": first.get(k)}
                         for k in ("not_done", "empty", "unlabeled", "pending")],
                "classes": [{"name": lb["name"], "count": per[int(lb["id"])], "color": lb.get("color")}
                            for lb in labels]}

    def _coco(self, store: AnnotationStore, dataset_id: int, statuses: Statuses, absolute: bool,
              write: Callable[[str, np.ndarray], None]) -> dict[str, Any]:
        """The confirmed segments in the COCO panoptic format; ``write(file name, RGB picture)`` stores the masks."""
        project = store.get_dataset(dataset_id)["project"]
        labels = project["labels"]
        stuff = {int(lb["id"]) for lb in labels if not lb.get("isthing", True)}
        known = {int(lb["id"]) for lb in labels}
        images, annotations = [], []
        for it, anns in store.iter_annotations(dataset_id, statuses):
            segs = {int(a["geometry"][0]): int(a["label_id"]) for a in anns
                    if a["shape_type"] == "mask" and a["label_id"] in known}
            if it["kind"] == "video" or not segs or not store.mask_path(it["id"]).is_file():
                continue
            m = read_mask(store.mask_path(it["id"]), (it["height"], it["width"]))
            m = np.where(np.isin(m, list(segs)), m, 0).astype(np.uint8)
            m, segs = merge_stuff(m, segs, stuff)
            if not segs:
                continue
            name = (f"{it['id']}.png" if absolute
                    else PurePosixPath(it["name"].replace("\\", "/")).with_suffix(".png").as_posix())
            write(name, np.dstack([m, np.zeros_like(m), np.zeros_like(m)]))
            info = []
            for k, c in sorted(segs.items()):
                ys, xs = np.nonzero(m == k)
                x, y = int(xs.min()), int(ys.min())
                info.append({"id": k, "category_id": c, "area": len(ys), "iscrowd": 0,
                             "bbox": [x, y, int(xs.max()) - x + 1, int(ys.max()) - y + 1]})
            images.append({"id": it["id"], "file_name": it["path"] if absolute else it["name"], "width": it["width"],
                           "height": it["height"], "status": it["status"]})
            annotations.append({"image_id": it["id"], "file_name": name, "segments_info": info})
        return {"task": "panoptic", "info": {"description": project["name"]},
                "categories": [{"id": int(lb["id"]), "name": lb["name"], "isthing": int(lb.get("isthing", True)),
                                "color": lb.get("color")} for lb in labels],
                "images": images, "annotations": annotations}

    def snapshot(self, store: AnnotationStore, dataset_id: int, name: str | None, plan: SplitPlan,
                 **_: Any) -> dict[str, Any]:
        from cvlib.imageio import imwrite

        r = self.readiness(store, dataset_id)
        if not r["used"]:
            missing = {row["key"]: row["count"] for row in r["rows"]}
            raise ValueError(f"no image is ready: {missing['not_done']} have segments but are not marked done, "
                             f"{missing['unlabeled'] + missing['empty']} have none")
        masks: dict[int, tuple[str, np.ndarray]] = {}
        full = self._coco(store, dataset_id, DONE, True, lambda n, m: masks.__setitem__(int(Path(n).stem), (n, m)))
        held = divide(store.Session, dataset_id, [im["id"] for im in full["images"]], plan)
        names = {c["id"]: c["name"] for c in full["categories"]}

        def build(keep: Callable[[int], bool], out: Path, _: str) -> tuple[dict[str, Any], dict[str, Any]]:
            part = coco_part(full, keep)
            (out / "panoptic").mkdir(exist_ok=True)
            for im in part["images"]:
                file, rgb = masks[im["id"]]
                if not imwrite(str(out / "panoptic" / file), rgb[..., ::-1]):
                    raise OSError(f"cannot write {file}")
            per = Counter(names[s["category_id"]] for a in part["annotations"] for s in a["segments_info"])
            return part, {"images": len(part["images"]), "segments": sum(per.values()), "per_class": dict(per)}

        return write_snapshot(store.Session, store.files_dir, dataset_id, name, plan, held, build,
                              {"task": "panoptic"})

    def overrides(self, folder: Path, classes: int) -> list[str]:
        out = [f"num_classes={train_classes(folder)}"]
        for split in ("train", "val"):
            out += [f"data.{split}.ann_file={(folder / f'{split}.json').as_posix()}", f"data.{split}.img_dir=/",
                    f"data.{split}.ann_dir={(folder / 'panoptic').as_posix()}"]
        return out

    def _files(self, store: AnnotationStore, dataset_id: int, statuses: Statuses) -> dict[str, str | bytes]:
        import cv2

        files: dict[str, str | bytes] = {}

        def write(name: str, rgb: np.ndarray) -> None:
            if f"panoptic/{name}" in files:
                raise ValueError(f"two images would share the mask name {name}; rename one")
            ok, png = cv2.imencode(".png", rgb[..., ::-1])
            if not ok:
                raise OSError(f"cannot encode the mask {name}")
            files[f"panoptic/{name}"] = png.tobytes()

        data = self._coco(store, dataset_id, statuses, False, write)
        files["panoptic.json"] = json.dumps(data, indent=1).encode()
        return files

    def _read(self, store: AnnotationStore, dataset_id: int, files: dict[str, bytes], status: str | None = "done",
              progress: Callable[[int], None] | None = None) -> dict[str, Any]:
        """Segments from COCO panoptic files: the JSON and its PNGs in one archive or folder. Crowd regions stay
        unlabelled. Everything is checked before anything is stored."""
        import cv2

        from cvlib.annotate.formats import Matcher

        docs = [json.loads(v) for k, v in files.items() if k.lower().endswith(".json")]
        docs = [d for d in docs if isinstance(d, dict)
                and any("segments_info" in a for a in d.get("annotations") or [])]
        if not docs:
            raise ValueError("no panoptic JSON (annotations with segments_info) in the file")
        by_name: dict[str, bytes] = {}
        for k, v in files.items():
            if k.lower().endswith(".png"):
                parts = PurePosixPath(k).parts
                for i in range(len(parts)):
                    by_name.setdefault("/".join(parts[i:]), v)
        project = store.get_dataset(dataset_id)["project"]
        labels = [dict(lb) for lb in project["labels"]]
        have = {lb["name"] for lb in labels}
        for d in docs:
            for c in d.get("categories") or []:
                if c["name"] not in have:
                    have.add(c["name"])
                    labels.append({"name": c["name"], "isthing": bool(c.get("isthing", 1))})
        match = Matcher(store, dataset_id)
        todo, unmatched = [], []
        for d in docs:
            cats = {c["id"]: c["name"] for c in d.get("categories") or []}
            images = {im["id"]: im for im in d.get("images") or []}
            for a in d["annotations"]:
                im = images.get(a["image_id"]) or {"file_name": a["file_name"]}
                it = match.file(im["file_name"]) or match.stem(im["file_name"])
                if it is None or it["kind"] == "video":
                    unmatched.append(im["file_name"])
                    continue
                png = by_name.get(a["file_name"].replace("\\", "/"))
                if png is None:
                    raise ValueError(f"the mask {a['file_name']} of {im['file_name']} is missing")
                bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape[:2] != (it["height"], it["width"]):
                    raise ValueError(f"the mask {a['file_name']} cannot be read or has another size than {it['name']}")
                code = bgr[..., 2].astype(np.int64) + 256 * bgr[..., 1].astype(np.int64) + 65536 * bgr[..., 0].astype(
                    np.int64)
                infos = [s for s in a["segments_info"] if not s.get("iscrowd")]
                if len(infos) > MAX_SEGMENTS:
                    raise ValueError(f"{im['file_name']} has {len(infos)} segments; an image can have {MAX_SEGMENTS}")
                m, segs = np.zeros(code.shape, np.uint8), {}
                for k, s in enumerate(infos, 1):
                    m[code == int(s["id"])] = k
                    segs[k] = cats[s["category_id"]]
                todo.append((it, m, segs))
        if len(labels) != len(project["labels"]):
            labels = store.update_project(project["id"], labels=labels)["labels"]
        ids = {lb["name"]: int(lb["id"]) for lb in labels}
        count = 0
        for n, (it, m, segs) in enumerate(todo, 1):
            store.save_segments(it["id"], m, np.zeros_like(m), {k: ids[c] for k, c in segs.items()}, status)
            count += len(segs)
            if progress:
                progress(n)
        return {"items": len(todo), "annotations": count, "unmatched": unmatched[:100],
                "unmatched_count": len(unmatched)}

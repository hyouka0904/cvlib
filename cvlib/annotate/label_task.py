"""What a labelling project of one task means, in one place: its classes, its shapes, what it exchanges and trains on.

:class:`LabelTask` is the project of boxes and polygons (task ``detect``, also used for instance segmentation and
tracking). The other tasks derive from it, each in the module that describes its labels, and
:data:`cvlib.annotate.store.LABEL_TASKS` lists them. :class:`~cvlib.annotate.store.AnnotationStore` keeps the labels and
asks the task of the project; it knows none by name.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cvlib.annotate.db import Annotation, Item, Project
from cvlib.annotate.shapes import join_parts, normal_box, polygon_area, polygon_to_box, turned_box
from cvlib.annotate.snapshot import SplitPlan, coco_part, divide, write_snapshot
from cvlib.projects import FORMATS

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from cvlib.annotate.formats import Reader
    from cvlib.annotate.store import AnnotationStore

Labels = list[dict[str, Any]]
Statuses = tuple[str, ...] | None
PALETTE = ("#4fd1c5", "#f6ad55", "#63b3ed", "#fc8181", "#b794f4", "#68d391", "#f687b3", "#faf089",
           "#76e4f7", "#fbb6ce", "#9ae6b4", "#d6bcfa")


def with_ids(entries: Iterable[dict[str, Any]], colours: bool, floor: int = 0) -> Labels:
    """Give label / tag entries stable integer ids (kept when present) and default colours. New ids
    start above ``floor``, the largest id the project ever used, so a new label never takes over the
    annotations of a deleted one."""
    out: Labels = []
    entries = [dict(e) for e in entries]
    next_id = max([int(e["id"]) for e in entries if e.get("id") is not None] + [floor]) + 1
    seen: set[int] = set()
    for e in entries:
        name = str(e.get("name", "")).strip()
        if not name:
            raise ValueError("every label needs a name")
        if e.get("id") is None or int(e["id"]) in seen:
            e["id"], next_id = next_id, next_id + 1
        e["id"], e["name"] = int(e["id"]), name
        seen.add(e["id"])
        if colours:
            e.setdefault("color", PALETTE[(e["id"] - 1) % len(PALETTE)])
            e.setdefault("attributes", [])
            for a in e["attributes"]:
                if a.get("type", "bool") not in ("bool", "select", "text"):
                    raise ValueError(f"attribute type must be bool, select or text, not {a.get('type')!r}")
        out.append(e)
    names = [e["name"] for e in out]
    if len(set(names)) != len(names):
        raise ValueError("label names must be unique")
    return out


def digests(files: Iterable[Path]) -> list[str]:
    """What is in each file; empty for one that is not there."""
    out = []
    for f in files:
        try:
            out.append(hashlib.sha1(f.read_bytes()).hexdigest())
        except FileNotFoundError:
            out.append("")
    return out


def train_classes(folder: Path) -> int:
    """How many classes were frozen with a snapshot."""
    return len(json.loads((folder / "train.json").read_text(encoding="utf-8"))["categories"])


class LabelTask:
    """A project of boxes and polygons. The methods that work on stored labels get the store."""

    file_kind = ""  # the only kind of file such a project labels: "image" or "video"
    no_files = ""  # why it takes no files at all
    folders_split = True  # folders train/, val/ and test/ of added files name the parts of a snapshot
    shapes: tuple[str, ...] = ()  # the only shapes it holds; empty: what check_shape lets through
    by_file = False  # the classes are tags of the whole file, not labels of shapes
    stretches = False  # a class can also hold for a stretch of a video
    numbered = False  # a shape carries the number of an object, not a label
    whole = False  # of two people's labels of a file, one side is taken as it is
    report = "readiness"  # the name of readiness() in AnnotationStore.stats

    def __init__(self, name: str) -> None:
        self.name = name

    # ------------------------------------------------------------------ classes
    def starting(self, labels: Labels, tags: Labels) -> tuple[Labels, Labels]:
        """The labels and tags a new project begins with, from what was given for it."""
        return labels, tags

    def labels(self, labels: Iterable[dict[str, Any]], floor: int = 0, skeleton: Any = None) -> Labels:
        """The labels as they are stored; ``floor`` as in :func:`with_ids`."""
        return with_ids(labels, colours=True, floor=floor)

    def tags(self, labels: Labels, tags: Iterable[dict[str, Any]], floor: int = 0) -> Labels:
        return with_ids(tags, colours=False, floor=floor)

    def edited(self, store: AnnotationStore, s: Session, project: Project, labels: Labels, floor: int) -> Labels:
        """:meth:`labels` for a project that may have labelled files already."""
        return self.labels(labels, floor)

    # ------------------------------------------------------------------ labels
    def check_shape(self, shape: str) -> None:
        if shape == "keypoints":
            raise ValueError("keypoint instances belong in a keypoint project")
        if self.shapes and shape not in self.shapes:
            raise ValueError(f"a project of the task {self.name} holds {', '.join(self.shapes)}, not {shape}")

    def complete(self, labels: Labels, it: Item, rows: Sequence[Annotation]) -> None:
        """Bring the attributes of new shapes into the form they are stored in, and refuse shapes that do not go
        together. ``labels`` are those of the project."""

    def content(self, store: AnnotationStore, item_id: int, frame: int | None) -> Any:
        """The labels of an item, or of a frame of it, for :meth:`AnnotationStore.version`."""
        return [[a[k] for k in ("frame", "shape_type", "geometry", "label_id", "attributes", "track_id", "status")]
                for a in store.get_annotations(item_id, frame)]

    def replace(self, store: AnnotationStore, view: AnnotationStore, target: int, source: int, shapes: Labels,
                status: str, pending: bool) -> None:
        """Replace the labels of the item ``target`` by the ``shapes``, or where they are pixels by the masks that
        ``source`` has in ``view``; ``pending``: also what waits for review."""
        store.save_annotations(target, shapes, status)

    def resolve(self, store: AnnotationStore, dataset_id: int, accept: bool, min_confidence: float = 0.0,
                label_ids: Sequence[int] | None = None, item_ids: list[int] | None = None) -> int:
        """Accept or drop the predictions that wait for review."""
        return store.resolve_pending(dataset_id, accept, min_confidence, label_ids, item_ids)

    # ------------------------------------------------------------------ training
    def count(self, store: AnnotationStore, s: Session, project_id: int, items: int) -> int:
        """How much there is to label in a project with this many items."""
        return items

    def readiness(self, store: AnnotationStore, dataset_id: int) -> dict[str, Any] | None:
        """Which labels a snapshot uses and what is missing; None: the general counts say it all. Under the name
        ``readiness`` it is ``{unit, used, total, rows: [{key, count, example item}], classes: [{name, count}]}``."""
        return None

    def snapshot(self, store: AnnotationStore, dataset_id: int, name: str | None, plan: SplitPlan,
                 frame_step: int = 5, **_: Any) -> dict[str, Any]:
        """Freeze the finished items, see :meth:`AnnotationStore.snapshot`."""
        full = store.coco(dataset_id, frame_step=frame_step)
        # frames of one video stay in the same split, or val would hold near-copies of training frames
        group = {im["id"]: im.get("item_id", im["id"]) for im in full["images"]}
        groups = list(dict.fromkeys(group.values()))
        if not groups:
            raise ValueError("no finished items: mark images as done before taking a snapshot")
        held = divide(store.Session, dataset_id, groups, plan).of(group)

        def build(keep: Callable[[int], bool], _: Path, part_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
            part = coco_part(full, keep)
            return part, {"images": len(part["images"]), "boxes": len(part["annotations"]),
                          "polygons": sum(1 for a in part["annotations"] if a.get("segmentation"))}

        return write_snapshot(store.Session, store.files_dir, dataset_id, name, plan, held, build)

    def overrides(self, folder: Path, classes: int) -> list[str]:
        """Recipe ``--set`` entries that train on the snapshot in ``folder``; ``classes``: how many the project has."""
        return [f"data.train.ann_file={(folder / 'train.json').as_posix()}", "data.train.img_dir=/",
                f"data.val.ann_file={(folder / 'val.json').as_posix()}", "data.val.img_dir=/", f"num_classes={classes}"]

    # ------------------------------------------------------------------ files
    def obb(self, geometry: list[float]) -> list[float]:
        """A rotated box as training files hold it."""
        return normal_box(geometry)

    def export(self, store: AnnotationStore, dataset_id: int, fmt: str, statuses: Statuses, include_pending: bool,
               frame_step: int) -> tuple[bytes, str]:
        """``(content, file name)`` in one of the formats :mod:`cvlib.projects` offers for the task."""
        from cvlib.annotate.formats import export_shapes

        return export_shapes(store, dataset_id, fmt, statuses, include_pending, frame_step)

    def files(self, fmt: str) -> str:
        """What to call the files of a format that turn out to be broken."""
        return f"{fmt} file"

    def read(self, store: AnnotationStore, dataset_id: int, fmt: str, files: dict[str, bytes], mode: str,
             status: str | None, progress: Callable[[int], None] | None, polygons: bool) -> dict[str, Any]:
        """Import files of one of the task's formats, see :func:`cvlib.annotate.formats.import_annotations`."""
        from cvlib.annotate.formats import import_shapes

        return import_shapes(store, self, dataset_id, fmt, files, mode, status, progress, polygons)

    def reader(self, fmt: str) -> Reader:
        """What turns the files of a format into shapes, for :meth:`read`."""
        from cvlib.annotate.formats import READERS

        if fmt not in READERS:
            raise ValueError(f"format must be one of {', '.join(FORMATS)}")
        return READERS[fmt]

    def coco_rows(self, store: AnnotationStore, dataset_id: int, name: str, coco: dict[str, Any], polygons: bool
                  ) -> Iterator[tuple[dict[str, Any], Labels]]:
        """``(image, its shapes)`` of the COCO file ``name``. Labels the project does not have yet are added."""
        from cvlib.annotate.formats import labels_by_name

        names = {c["id"]: c["name"] for c in coco.get("categories", [])}
        ids = labels_by_name(store, dataset_id, list(names.values()))
        anns_of: dict[Any, Labels] = {}
        for a in coco.get("annotations", []):
            anns_of.setdefault(a["image_id"], []).append(a)
        for im in coco.get("images", []):
            yield im, [{**self.coco_shape(a, polygons), "label_id": ids[names[a["category_id"]]],
                        "attributes": a.get("attributes") or {}, "source": a.get("source", "import"),
                        "confidence": a.get("score")} for a in anns_of.get(im["id"], [])
                       if not a.get("iscrowd") and a["bbox"][2] > 0 and a["bbox"][3] > 0]

    def coco_shape(self, a: dict[str, Any], polygons: bool) -> dict[str, Any]:
        """The shape of a COCO annotation; ``polygons``: its outline when it has one."""
        seg = a.get("segmentation")
        if polygons and isinstance(seg, list) and seg and all(len(p) >= 6 and len(p) % 2 == 0 for p in seg):
            outline = join_parts([np.array(p, float).reshape(-1, 2) for p in seg if polygon_area(p) > 0])
            if outline is not None:
                return {"shape_type": "polygon", "geometry": [float(v) for v in outline.reshape(-1)]}
        return {"shape_type": "bbox", "geometry": [float(v) for v in a["bbox"]]}

    def yolo_shape(self, values: list[float], polygon: bool, width: int, height: int) -> dict[str, Any]:
        """The shape of a line of a YOLO file, whose ``values`` are fractions of the picture: the middle and the size of
        a box and maybe a confidence, or the corners of a ``polygon``."""
        if polygon:
            return {"shape_type": "polygon", "geometry": [v * (height if i % 2 else width)
                                                          for i, v in enumerate(values)]}
        cx, cy, w, h = values[:4]
        return {"geometry": [(cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height],
                "confidence": values[4] if len(values) > 4 else None}

    def added(self, old: Labels, new: Labels) -> Labels:
        """Which imported shapes go next to the ones an item has."""
        return new


class Rotated(LabelTask):
    """Boxes with an angle (task ``rotated``), see :mod:`cvlib.annotate.shapes`."""

    file_kind = "image"
    shapes = ("rotated_box", "tag")

    def coco_shape(self, a: dict[str, Any], polygons: bool) -> dict[str, Any]:
        seg = a.get("segmentation")
        if a.get("obb"):
            return {"shape_type": "rotated_box", "geometry": [float(v) for v in a["obb"]]}
        pts = np.array([v for part in seg for v in part], float).reshape(-1, 2) if isinstance(seg, list) else []
        x, y, w, h = (float(v) for v in a["bbox"])
        return {"shape_type": "rotated_box", "geometry": polygon_to_box(pts) if len(pts) >= 3 else
                [x + w / 2, y + h / 2, w, h, 0.0]}

    def yolo_shape(self, values: list[float], polygon: bool, width: int, height: int) -> dict[str, Any]:
        if polygon:
            return {"shape_type": "rotated_box",
                    "geometry": turned_box(np.array(values).reshape(-1, 2) * (width, height))}
        cx, cy, w, h = values[:4]
        return {"shape_type": "rotated_box", "geometry": [cx * width, cy * height, w * width, h * height, 0.0]}

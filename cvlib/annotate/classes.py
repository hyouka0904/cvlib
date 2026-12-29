"""Classification projects: one class per picture (task ``classify``) or per video (task ``video``).

The classes are the tags of the project, and a label is an annotation of the shape ``tag``. A video has either one class
as a whole or labelled stretches, tags with the geometry ``[first frame, last frame]`` that do not overlap.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cvlib.annotate.db import DONE, Annotation, Item
from cvlib.annotate.label_task import Labels, LabelTask, Statuses, train_classes, with_ids
from cvlib.annotate.snapshot import SplitPlan, coco_part, divide, write_snapshot

if TYPE_CHECKING:
    from cvlib.annotate.store import AnnotationStore


def segment_of(a: dict[str, Any]) -> tuple[int, int] | None:
    """First and last frame (both belong to it) of a labelled stretch of a video, a tag with ``geometry [first, last]``;
    None for the class of a whole file."""
    g = a.get("geometry") or []
    return (int(g[0]), int(g[1])) if a.get("shape_type") == "tag" and len(g) == 2 else None


def without_clashes(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The tags of ``new`` that can be added to the tags ``old`` of a video: no segment over another one, and no
    class of the whole video next to segments."""
    spans = [s for a in old if (s := segment_of(a))]
    whole = any(a.get("shape_type") == "tag" and not segment_of(a) for a in old)

    def fits(a: dict[str, Any]) -> bool:
        s = segment_of(a)
        return not spans if s is None else not whole and all(s[0] > b or s[1] < a0 for a0, b in spans)

    return [a for a in new if fits(a)]


def check_segments(it: Item, rows: Sequence[Annotation]) -> None:
    """A video of a video classification project has one class, or segments that do not overlap."""
    spans = sorted((int(r.geometry[0]), int(r.geometry[1])) for r in rows if r.geometry)
    if spans and len(spans) != len(rows):
        raise ValueError("a video has either one class or labelled segments, not both")
    for first, last in spans:
        if first < 0 or last < first or (it.frames and last >= it.frames):
            raise ValueError(f"the segment {first}-{last} is outside the video ({it.frames} frames) or ends before "
                             "it starts")
    for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
        if b0 <= a1:
            raise ValueError(f"the segments {a0}-{a1} and {b0}-{b1} overlap")


class Classes(LabelTask):
    """One class per picture."""

    by_file = True
    whole = True
    report = "classification"

    def starting(self, labels: Labels, tags: Labels) -> tuple[Labels, Labels]:
        return [], tags or labels

    def tags(self, labels: Labels, tags: Iterable[dict[str, Any]], floor: int = 0) -> Labels:
        return with_ids(tags, colours=True, floor=floor)

    def check_shape(self, shape: str) -> None:
        if shape != "tag":
            kind = self.file_kind or "image"
            raise ValueError(f"a classification project labels whole {kind}s: only {kind} classes (tags), "
                             "no boxes or polygons")

    def overrides(self, folder: Path, classes: int) -> list[str]:
        # a recipe of a published dataset may name folders
        return ["data.train.root=null", "data.val.root=null", *super().overrides(folder, train_classes(folder))]

    def export(self, store: AnnotationStore, dataset_id: int, fmt: str, statuses: Statuses, include_pending: bool,
               frame_step: int) -> tuple[bytes, str]:
        from cvlib.annotate.folders import export_class_folders
        from cvlib.annotate.formats import pack

        if fmt == "folders":
            return pack(export_class_folders(store, dataset_id, statuses)), "classes.zip"
        return json.dumps(self._file(store, dataset_id, statuses, include_pending), indent=1).encode(), \
            "annotations.json"

    def read(self, store: AnnotationStore, dataset_id: int, fmt: str, files: dict[str, bytes], mode: str,
             status: str | None, progress: Callable[[int], None] | None, polygons: bool) -> dict[str, Any]:
        from cvlib.annotate.folders import import_class_folders

        if fmt == "folders":
            return import_class_folders(store, dataset_id, files, mode, status, progress)
        return super().read(store, dataset_id, fmt, files, mode, status, progress, polygons)

    def coco_rows(self, store: AnnotationStore, dataset_id: int, name: str, coco: dict[str, Any], polygons: bool
                  ) -> Iterator[tuple[dict[str, Any], Labels]]:
        from cvlib.annotate.formats import tags_by_name

        if any("bbox" in a for a in coco.get("annotations", [])):
            raise ValueError(f"{name} has boxes (a detection file); a classification project imports one "
                             "image-level class per image")
        names = {c["id"]: c["name"] for c in coco.get("categories", [])}
        ids = tags_by_name(store, dataset_id, list(names.values()))
        anns_of: dict[Any, Labels] = {}
        for a in coco.get("annotations", []):
            anns_of.setdefault(a["image_id"], []).append(a)
        for im in coco.get("images", []):
            yield im, [{"shape_type": "tag", "geometry": a.get("segment") or [],
                        "label_id": ids[names[a["category_id"]]],
                        "source": a.get("source", "import"), "confidence": a.get("score"),
                        "status": "pending" if a.get("status") == "pending" else "accepted"}
                       for a in anns_of.get(im["id"], [])]

    def readiness(self, store: AnnotationStore, dataset_id: int, examples: int = 20) -> dict[str, Any]:
        """Readiness of a classification dataset: which images a snapshot will use, and why the others are left out.

        * ``labeled``: finished (done / reviewed) still images with exactly one accepted class: used.
        * ``unlabeled``: no accepted class (pending predictions alone do not count). Tags of a class that was
          removed from the project are ignored everywhere (readiness, snapshot, pre-labelling).
        * ``pending``: of those, images with a model prediction waiting for review.
        * ``multiple``: finished images with more than one accepted class (single-label: left out).
        * ``not_done``: one accepted class but not marked done or reviewed yet: left out.
        * ``videos``: video items of an image classification project (it works on still images): left out. In a
          video classification project every item is a video, and what is said of images here holds for them. There
          a video may have labelled segments instead of one class: any number of classes, each segment counts.
          ``segments`` is their number in the used videos.

        ``per_class`` counts the used images per class; ``examples`` lists a few item ids per reason."""
        ds = store.get_dataset(dataset_id)
        classes, stills = ds["project"]["tags"], not self.stretches
        counts = {"total": 0, "labeled": 0, "unlabeled": 0, "pending": 0, "multiple": 0, "not_done": 0, "videos": 0,
                  "segments": 0}
        per_class: Counter[int] = Counter()
        ex: dict[str, list[int]] = {k: [] for k in ("unlabeled", "pending", "multiple", "not_done", "videos")}

        def note(kind: str, item_id: int) -> None:
            counts[kind] += 1
            if len(ex[kind]) < examples:
                ex[kind].append(item_id)

        known = {c["id"] for c in classes}  # tags of a class removed from the project no longer count
        for it, anns in store.iter_annotations(dataset_id, include_pending=True):
            counts["total"] += 1
            if it["kind"] == "video" and stills:
                note("videos", it["id"])
                continue
            tags = [a for a in anns
                    if a["shape_type"] == "tag" and a["status"] == "accepted" and a["label_id"] in known]
            accepted, cut = {a["label_id"] for a in tags}, any(segment_of(a) for a in tags)
            if not accepted:
                note("unlabeled", it["id"])
                if any(a["shape_type"] == "tag" and a["status"] == "pending" and a["label_id"] in known for a in anns):
                    note("pending", it["id"])
            elif it["status"] not in DONE:
                note("not_done", it["id"])
            elif cut:
                counts["labeled"] += 1
                counts["segments"] += len(tags)
                per_class.update(a["label_id"] for a in tags)
            elif len(accepted) > 1:
                note("multiple", it["id"])
            else:
                counts["labeled"] += 1
                per_class[next(iter(accepted))] += 1
        return {"counts": counts, "examples": ex,
                "per_class": [{"label_id": c["id"], "name": c["name"], "count": per_class.get(c["id"], 0)}
                              for c in classes],
                "empty_classes": [c["name"] for c in classes if not per_class.get(c["id"])]}

    def coco(self, store: AnnotationStore, dataset_id: int) -> dict[str, Any]:
        """The usable images of a classification dataset (see :meth:`readiness`) as a classification
        file: categories are the project's classes (tag ids), one annotation per image. In the file of a video
        classification dataset (``"task": "video"``) ``images`` lists the videos, and a labelled segment is an
        annotation with ``"segment": [first frame, last frame]``."""
        ds = store.get_dataset(dataset_id)
        classes = ds["project"]["tags"]
        known = {c["id"] for c in classes}
        images, annotations = [], []
        for it, anns in store.iter_annotations(dataset_id, DONE):
            tags = [a for a in anns if a["shape_type"] == "tag" and a["label_id"] in known]
            accepted, cut = {a["label_id"] for a in tags}, [a for a in tags if segment_of(a)]
            if (it["kind"] == "video") != self.stretches or not (cut or len(accepted) == 1):
                continue  # same rule as readiness
            images.append({"id": it["id"], "file_name": it["path"], "width": it["width"], "height": it["height"],
                           "status": it["status"]})
            for a in sorted(cut, key=lambda a: a["geometry"]) or tags[:1]:
                annotations.append({"id": len(annotations) + 1, "image_id": it["id"], "category_id": a["label_id"],
                                    **({"segment": list(segment_of(a))} if cut else {})})
        return {"task": self.name, "info": {"description": ds["project"]["name"]},
                "categories": [{"id": c["id"], "name": c["name"]} for c in classes],
                "images": images, "annotations": annotations}

    def snapshot(self, store: AnnotationStore, dataset_id: int, name: str | None, plan: SplitPlan,
                 **_: Any) -> dict[str, Any]:
        """Stratified split: each class gives ``val_fraction`` of its images (at least one when it has two)."""
        stats = self.readiness(store, dataset_id)
        full = self.coco(store, dataset_id)
        if not full["categories"]:
            raise ValueError("the project has no classes: add classes before taking a snapshot")
        if len(full["categories"]) < 2:
            raise ValueError("a classifier needs at least two classes")
        if not full["images"]:
            c = stats["counts"]
            raise ValueError(f"no {self.file_kind or 'image'} is ready: {c['unlabeled']} have no accepted "
                             f"class ({c['pending']} with pending predictions), {c['not_done']} are not marked done, "
                             f"{c['multiple']} have several classes")
        # videos with labelled segments, usually of several classes, give their share together; none is cut in two
        of = {a["image_id"]: 0 if "segment" in a else a["category_id"] for a in full["annotations"]}
        held = divide(store.Session, dataset_id, sorted(of), plan, of)
        names = {c["id"]: c["name"] for c in full["categories"]}

        def build(keep: Callable[[int], bool], _: Path, part_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
            part = coco_part(full, keep)
            per = Counter(a["category_id"] for a in part["annotations"])
            cut = {"segments": n} if (n := sum("segment" in a for a in part["annotations"])) else {}
            return part, {"images": len(part["images"]), **cut,
                          "per_class": {n: per.get(c, 0) for c, n in names.items()}}

        counts = {"task": full["task"], "skipped": {k: v for k, v in stats["counts"].items()
                                                  if k not in ("total", "labeled", "segments")}}
        return write_snapshot(store.Session, store.files_dir, dataset_id, name, plan, held, build, counts)

    def _file(self, store: AnnotationStore, dataset_id: int, statuses: Statuses, include_pending: bool
              ) -> dict[str, Any]:
        """A classification project's images and their classes in the layout of
        :mod:`cvlib.data.classification` (``"task": "classify"``, or ``"video"`` with
        videos in ``images``; one ``category_id`` per annotation, no boxes).
        A labelled stretch of a video has its ``segment`` ``[first frame, last frame]``.
        Pending predictions are included only with ``include_pending`` (with ``score`` and ``status``)."""
        project = store.get_dataset(dataset_id)["project"]
        known = {c["id"] for c in project["tags"]}
        images, annotations = [], []
        for it, anns in store.iter_annotations(dataset_id, statuses, include_pending):
            if (it["kind"] == "video") != self.stretches:
                continue
            images.append({"id": it["id"], "file_name": it["name"], "width": it["width"], "height": it["height"],
                           "status": it["status"]})
            for a in anns:
                if a["shape_type"] == "tag" and a["label_id"] in known:
                    rec = {"id": len(annotations) + 1, "image_id": it["id"], "category_id": a["label_id"],
                           "source": a["source"]}
                    if cut := segment_of(a):
                        rec["segment"] = list(cut)
                    if a["status"] != "accepted":
                        rec.update(status=a["status"], score=a.get("confidence"))
                    annotations.append(rec)
        return {"task": self.name, "info": {"description": project["name"]},
                "categories": [{"id": c["id"], "name": c["name"]} for c in project["tags"]],
                "images": images, "annotations": annotations}


class VideoClasses(Classes):
    """One class per video, or per stretch of it."""

    file_kind = "video"
    whole = False  # stretches are settled one by one
    stretches = True

    def complete(self, labels: Labels, it: Item, rows: Sequence[Annotation]) -> None:
        check_segments(it, rows)

    def added(self, old: Labels, new: Labels) -> Labels:
        return without_clashes(old, new)

    def export(self, store: AnnotationStore, dataset_id: int, fmt: str, statuses: Statuses, include_pending: bool,
               frame_step: int) -> tuple[bytes, str]:
        if fmt == "folders":
            raise ValueError("videos are not packed into an archive: export the list of their classes (format coco)")
        return super().export(store, dataset_id, fmt, statuses, include_pending, frame_step)

"""Semantic segmentation in the annotation store: per-image class masks, pending predictions, readiness,
snapshots and the mask export / import.

A semantic segmentation project (task ``semantic_seg``) uses its ``labels`` as the classes (ids 1..254, each
with a colour). Every still image has up to two masks under ``<files_dir>/masks/``, the size of the image:

* ``<item_id>.png``: the confirmed labels (raw class id per pixel, ``0`` = not labelled yet);
* ``<item_id>.pending.png``: model predictions waiting for review, only on pixels that are not labelled
  (``0`` = no prediction, for example below the pre-labelling confidence).

Saving labels clears the pending pixels they cover; accepting copies pending pixels into unlabelled ones;
rejecting deletes them. Item counters: ``n_ann`` is the number of classes present in the confirmed mask,
``n_pending`` is 1 while pending pixels remain.

Readiness (:meth:`ClassMasks.readiness`): a *valid* sample is a finished (done / reviewed) image
with at least one labelled pixel; *all_ignore* is finished but has none (left out of training); *partial*
is not finished but has labelled pixels (used only when a snapshot is taken with ``include_partial``: its
unlabelled pixels are ignored, pending pixels never count); *invalid* counts images holding values that are
not classes of the project (for example a deleted class): those pixels are written as 0 in snapshots.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import numpy as np

from cvlib.annotate.db import DONE
from cvlib.annotate.label_task import Labels, LabelTask, Statuses, digests, train_classes, with_ids
from cvlib.annotate.snapshot import SplitPlan, divide, write_snapshot
from cvlib.core.files import remove_file, replace_file
from cvlib.data.segmentation import IGNORE_VALUE, MAX_CLASS_ID, colorize, decode_mask, read_mask, write_mask

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from cvlib.annotate.db import Project
    from cvlib.annotate.store import AnnotationStore

LAYERS = ("label", "pending")
_LOCK = threading.RLock()  # a save reads both layers, writes both and counts them: one at a time


def _class_ids(project: dict[str, Any]) -> set[int]:
    return {int(lb["id"]) for lb in project.get("labels") or []}


def check_class_ids(labels: list[dict[str, Any]]) -> None:
    bad = [lb["id"] for lb in labels if not 1 <= int(lb["id"]) <= MAX_CLASS_ID]
    if bad:
        raise ValueError(f"semantic segmentation class ids must be 1..{MAX_CLASS_ID} (masks are 8-bit PNGs, 0 means "
                         f"'not labelled'), got {bad}")


class SegmentationStore:
    """Mixin of :class:`cvlib.annotate.store.AnnotationStore` (needs ``files_dir``, ``get_item``,
    ``get_dataset``, ``iter_annotations``, ``Session`` and the ORM helpers)."""

    files_dir: Path

    # ------------------------------------------------------------------ masks
    def mask_path(self, item_id: int, layer: str = "label") -> Path:
        if layer not in LAYERS:
            raise ValueError(f"mask layer must be label or pending, not {layer!r}")
        return self._masks_of(item_id) / (f"{item_id}.png" if layer == "label" else f"{item_id}.pending.png")

    def _mask_max_value(self, s: Any, project: Any) -> int:
        """The largest class id still in a mask file (label or pending) of ``project``, so a new class never takes
        the id, and with it the pixels, of a deleted one. ``s`` is an open session."""
        from sqlalchemy import select

        from cvlib.annotate.db import Dataset, Item

        top = 0
        ids = s.scalars(select(Item.id).join(Dataset, Dataset.id == Item.dataset_id)
                        .where(Dataset.project_id == project.id))
        for item_id in ids:
            now = [self.mask_path(item_id, layer) for layer in LAYERS]
            kept = self.files_dir / "masks" / "settled" / str(item_id)  # answers from before a decision (settle.py)
            for p in (*now, *(kept / f.name for f in now)):
                if p.is_file():
                    try:
                        m = decode_mask(p)
                    except ValueError:
                        continue
                    v = int(m.max(initial=0))
                    top = max(top, v if v != 255 else 0)
        return top

    def read_item_mask(self, item_id: int, layer: str = "label") -> np.ndarray | None:
        """The item's mask (``uint8 [H, W]``) or ``None`` when there is none yet."""
        it = self.get_item(item_id)  # type: ignore[attr-defined]
        p = self.mask_path(item_id, layer)
        try:
            return read_mask(p, (it["height"], it["width"]) if it["height"] else None)
        except FileNotFoundError:
            return None

    def _seg_project(self, item: dict[str, Any]) -> dict[str, Any]:
        project = self.get_dataset(item["dataset_id"])["project"]  # type: ignore[attr-defined]
        if project.get("task") != "semantic_seg":
            raise ValueError("class masks belong to semantic segmentation projects; this project is "
                             f"'{project.get('task')}'")
        if item["kind"] == "video":
            raise ValueError("semantic segmentation labels still images; videos are not supported yet")
        return project

    def _write_atomic(self, path: Path, mask: np.ndarray) -> None:
        """Write next to ``path`` and replace it, under a name of its own: two saves of one mask at the same time
        (two tabs, a save racing a pre-label job) must not write into the same temporary file."""
        import uuid

        tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex[:12]}.tmp.png")
        try:
            write_mask(tmp, mask)
            replace_file(tmp, path)
        finally:
            remove_file(tmp)

    def save_item_mask(self, item_id: int, mask: np.ndarray, layer: str = "label",
                       status: str | None = None, doubt: float | None = None) -> dict[str, Any]:
        """Store a mask layer of an image. Values must be 0 or class ids of the project (values already in
        the stored layer stay allowed, so an image that still holds a deleted class can be saved). Saving
        labels drops the pending pixels they cover. ``doubt`` (0 to 1) says how unsure the model is of a
        pending layer. Returns the updated item."""
        from cvlib.annotate.db import ITEM_STATUSES

        if status is not None and status not in ITEM_STATUSES:
            raise ValueError(f"status must be one of {', '.join(ITEM_STATUSES)}")
        it = self.get_item(item_id)  # type: ignore[attr-defined]
        project = self._seg_project(it)
        if not it["width"] or not it["height"]:
            raise ValueError(f"cannot read the image {it['name']}, so its size is unknown; fix or replace the file")
        mask = np.asarray(mask)
        if mask.dtype != np.uint8 or mask.ndim != 2:
            raise ValueError("a class mask is a 2-D array of 8-bit class ids")
        if tuple(mask.shape) != (it["height"], it["width"]):
            raise ValueError(f"the mask is {mask.shape[1]}x{mask.shape[0]} but the image is "
                             f"{it['width']}x{it['height']}")
        allowed = _class_ids(project) | {IGNORE_VALUE}
        with _LOCK:
            return self._store_mask(item_id, project, mask, layer, status, allowed, doubt)

    def _store_mask(self, item_id: int, project: dict[str, Any], mask: np.ndarray, layer: str, status: str | None,
                    allowed: set[int], doubt: float | None = None) -> dict[str, Any]:
        from cvlib.annotate.db import Item

        old = self.read_item_mask(item_id, layer)
        if old is not None:
            allowed |= {int(v) for v in np.unique(old)}
        bad = sorted({int(v) for v in np.unique(mask)} - allowed)
        if bad:
            raise ValueError(f"values {bad} are not classes of the project (classes: "
                             f"{sorted(_class_ids(project))}, 0 = not labelled)")
        self.mask_path(item_id).parent.mkdir(parents=True, exist_ok=True)
        label = mask if layer == "label" else self.read_item_mask(item_id, "label")
        pending = mask if layer == "pending" else self.read_item_mask(item_id, "pending")
        if layer == "label":
            self._write_atomic(self.mask_path(item_id), mask)
        if pending is not None:
            if label is not None:
                pending = np.where(label == IGNORE_VALUE, pending, IGNORE_VALUE).astype(np.uint8)
            if pending.any():
                self._write_atomic(self.mask_path(item_id, "pending"), pending)
            else:
                remove_file(self.mask_path(item_id, "pending"))
        with self.Session.begin() as s:  # type: ignore[attr-defined]
            row = s.get(Item, item_id)
            n_classes = 0 if label is None else int(np.count_nonzero(np.bincount(label.ravel(), minlength=256)[1:]))
            row.n_ann = n_classes
            row.n_pending = int(pending is not None and bool(pending.any()))
            if layer == "pending" or not row.n_pending:
                row.doubt = doubt if row.n_pending else None
            if status is not None:
                row.status = status
            elif row.status == "unlabeled" and n_classes:
                row.status = "in_progress"
            row.updated_at = time.time()
            s.flush()
            return row.to_dict()

    def resolve_mask_pending(self, dataset_id: int, accept: bool, item_ids: list[int] | None = None) -> int:
        """Accept (copy into unlabelled pixels) or reject the pending masks of a dataset; returns the images."""
        n = 0
        known = np.zeros(256, bool)  # pending pixels of a class deleted since pre-labelling are dropped
        known[sorted(_class_ids(self.get_dataset(dataset_id)["project"]))] = True  # type: ignore[attr-defined]
        for it, _ in list(self.iter_annotations(dataset_id)):  # type: ignore[attr-defined]
            if (item_ids is not None and it["id"] not in item_ids) or not it["n_pending"]:
                continue
            with _LOCK:
                pending = self.read_item_mask(it["id"], "pending")
                if pending is None:
                    continue
                if accept:
                    label = self.read_item_mask(it["id"]) if self.mask_path(it["id"]).is_file() else None
                    label = np.zeros_like(pending) if label is None else label
                    take = (label == IGNORE_VALUE) & known[pending]
                    merged = np.where(take, pending, label).astype(np.uint8)
                    remove_file(self.mask_path(it["id"], "pending"))  # all taken, or of deleted classes
                    self.save_item_mask(it["id"], merged)
                else:
                    remove_file(self.mask_path(it["id"], "pending"))
                    label = self.read_item_mask(it["id"])
                    self.save_item_mask(it["id"], label if label is not None else
                                        np.zeros((it["height"], it["width"]), np.uint8))
            n += 1
        return n

    def drop_masks(self, item_ids: list[int]) -> None:
        for i in item_ids:
            for layer in LAYERS:
                remove_file(self.mask_path(i, layer))

    # ------------------------------------------------------------------ readiness
    # ------------------------------------------------------------------ snapshot
    # ------------------------------------------------------------------ export / import


def layers_of(view: AnnotationStore, item_id: int, pending: bool) -> tuple[np.ndarray, np.ndarray]:
    """Both layers of an item, empty where there is none; ``pending``: also what waits for review."""
    label, waiting = view.panoptic_layers(view.get_item(item_id))
    return label, waiting if pending else np.zeros_like(label)


class ClassMasks(LabelTask):
    whole = True
    report = "segmentation"

    def labels(self, labels: Iterable[dict[str, Any]], floor: int = 0, skeleton: Any = None) -> Labels:
        out = with_ids(labels, colours=True, floor=floor)
        check_class_ids(out)
        return out

    def edited(self, store: AnnotationStore, s: Session, project: Project, labels: Labels, floor: int) -> Labels:
        if any(e.get("id") is None for e in labels):  # a deleted class's pixels stay in the masks
            floor = max(floor, store._mask_max_value(s, project))
        return self.labels(labels, floor)

    def check_shape(self, shape: str) -> None:
        raise ValueError("a semantic segmentation project labels pixels: save class masks, not shapes")

    def content(self, store: AnnotationStore, item_id: int, frame: int | None) -> Any:
        return digests(store.mask_path(item_id, layer) for layer in LAYERS)

    def replace(self, store: AnnotationStore, view: AnnotationStore, target: int, source: int, shapes: Labels,
                status: str, pending: bool) -> None:
        label, waiting = layers_of(view, source, pending)
        store.save_item_mask(target, label, "label", status)
        store.save_item_mask(target, waiting, "pending", status)

    def resolve(self, store: AnnotationStore, dataset_id: int, accept: bool, min_confidence: float = 0.0,
                label_ids: Sequence[int] | None = None, item_ids: list[int] | None = None) -> int:
        return store.resolve_mask_pending(dataset_id, accept, item_ids)

    def overrides(self, folder: Path, classes: int) -> list[str]:
        # a recipe of a published dataset may name folders
        return ["data.train.root=null", "data.val.root=null", *super().overrides(folder, train_classes(folder))]

    def export(self, store: AnnotationStore, dataset_id: int, fmt: str, statuses: Statuses, include_pending: bool,
               frame_step: int) -> tuple[bytes, str]:
        from cvlib.annotate.formats import pack

        if fmt != "masks":
            raise ValueError("a semantic segmentation project exports class masks (format masks)")
        return pack(self._masks(store, dataset_id, statuses)), "masks.zip"

    def files(self, fmt: str) -> str:
        return "COCO file" if fmt == "coco" else "mask export"

    def read(self, store: AnnotationStore, dataset_id: int, fmt: str, files: dict[str, bytes], mode: str,
             status: str | None, progress: Callable[[int], None] | None, polygons: bool) -> dict[str, Any]:
        from cvlib.annotate.formats import with_pictures

        if fmt != "coco":
            return self._read_masks(store, dataset_id, files, status, progress)
        _, added = with_pictures(store, dataset_id, files)
        return {**self._read_outlines(store, dataset_id, files, status, progress), "added": added}

    def readiness(self, store: AnnotationStore, dataset_id: int, examples: int = 20) -> dict[str, Any]:
        """Which images a snapshot uses, and why the others are left out (see the module docstring)."""
        ds = store.get_dataset(dataset_id)
        classes = ds["project"]["labels"]
        ids = np.array(sorted(_class_ids(ds["project"])), np.int64)
        known = np.zeros(256, bool)
        known[ids] = True
        counts = {"total": 0, "valid": 0, "all_ignore": 0, "partial": 0, "unlabeled": 0, "pending": 0,
                  "invalid": 0, "videos": 0, "not_done": 0}
        ex: dict[str, list[int]] = {k: [] for k in counts if k not in ("total", "valid")}
        pixels = np.zeros(256, np.int64)
        totals = {"labelled_pixels": 0, "pixels": 0, "invalid_pixels": 0}
        invalid_values: set[int] = set()

        def note(kind: str, item_id: int) -> None:
            counts[kind] += 1
            if len(ex[kind]) < examples:
                ex[kind].append(item_id)

        for it, _ in store.iter_annotations(dataset_id):
            counts["total"] += 1
            if it["kind"] == "video":
                note("videos", it["id"])
                continue
            if it["n_pending"]:
                note("pending", it["id"])
            p = store.mask_path(it["id"])
            hist = np.bincount(read_mask(p).ravel(), minlength=256) if p.is_file() else np.zeros(256, np.int64)
            labelled = int(hist[known].sum())
            bad = hist.copy()
            bad[known] = 0
            bad[IGNORE_VALUE] = 0
            if bad.any():
                note("invalid", it["id"])
                totals["invalid_pixels"] += int(bad.sum())
                invalid_values.update(int(v) for v in np.nonzero(bad)[0])
            done = it["status"] in DONE
            if done and labelled:
                counts["valid"] += 1
            elif done:
                note("all_ignore", it["id"])
            elif labelled:
                note("partial", it["id"])
            else:
                note("unlabeled", it["id"])
            if not done:
                counts["not_done"] += 1
            if done or labelled:
                pixels += np.where(known, hist, 0)
                totals["labelled_pixels"] += labelled
                totals["pixels"] += int(hist.sum()) if p.is_file() else it["width"] * it["height"]
        per_class = [{"label_id": c["id"], "name": c["name"], "color": c.get("color"), "pixels": int(pixels[c["id"]])}
                     for c in classes]
        return {"counts": counts, "examples": ex, "per_class": per_class, **totals,
                "invalid_values": sorted(invalid_values),
                "empty_classes": [c["name"] for c in per_class if not c["pixels"]]}

    def snapshot(self, store: AnnotationStore, dataset_id: int, name: str | None, plan: SplitPlan,
                 include_partial: bool = False, **_: Any) -> dict[str, Any]:
        ds = store.get_dataset(dataset_id)
        classes = ds["project"]["labels"]
        if len(classes) < 2:
            raise ValueError("a segmenter needs at least two classes (e.g. background and one object)")
        check_class_ids(classes)
        stats = self.readiness(store, dataset_id)
        known = np.zeros(256, bool)
        known[[int(c["id"]) for c in classes]] = True
        chosen = []
        for it, _ in store.iter_annotations(dataset_id):
            if it["kind"] == "video" or not store.mask_path(it["id"]).is_file():
                continue
            if it["status"] in DONE or (include_partial and it["n_ann"]):
                chosen.append(it)
        usable = []
        for it in chosen:
            m = read_mask(store.mask_path(it["id"]), (it["height"], it["width"]))
            if known[m].any():
                usable.append((it, m))
        if not usable:
            c = stats["counts"]
            raise ValueError(f"no image is ready: {c['all_ignore']} finished images have no labelled pixel, "
                             f"{c['partial']} are partly labelled but not done (take the snapshot with partial "
                             f"images to use them), {c['unlabeled']} are not labelled")
        held = divide(store.Session, dataset_id, [it["id"] for it, _ in usable], plan)
        cats = [{"id": int(c["id"]), "name": c["name"], "color": c.get("color")} for c in classes]

        def build(keep: Callable[[int], bool], out: Path, _: str) -> tuple[dict[str, Any], dict[str, Any]]:
            images, hist = [], np.zeros(256, np.int64)
            for it, m in usable:
                if not keep(it["id"]):
                    continue
                clean = np.where(known[m], m, IGNORE_VALUE).astype(np.uint8)  # values that are not classes -> 0
                write_mask(out / "masks" / f"{it['id']}.png", clean)
                hist += np.bincount(clean.ravel(), minlength=256)
                images.append({"id": it["id"], "file_name": it["path"], "width": it["width"], "height": it["height"],
                               "mask_file": f"masks/{it['id']}.png", "status": it["status"]})
            data = {"task": "semantic_seg", "ignore_value": IGNORE_VALUE,
                    "info": {"description": ds["project"]["name"]}, "categories": cats, "images": images}
            return data, {"images": len(images), "labelled_pixels": int(hist[known].sum()),
                          "per_class": {c["name"]: int(hist[c["id"]]) for c in cats}}

        counts = {"task": "semantic_seg", "include_partial": include_partial,
                  "skipped": {k: v for k, v in stats["counts"].items() if k not in ("total", "valid")}}
        return write_snapshot(store.Session, store.files_dir, dataset_id, name, plan, held, build,
                              counts)

    def _name(self, item: dict[str, Any]) -> str:
        """``masks/<item name without its extension>.png`` (sub-folders kept)."""
        return PurePosixPath(item["name"].replace("\\", "/")).with_suffix(".png").as_posix()

    def _masks(self, store: AnnotationStore, dataset_id: int, statuses: Statuses) -> dict[str, str | bytes]:
        """``{path: bytes}`` of a mask export: ``classes.json`` (class map, ignore value, encoding),
        ``masks/<name>.png`` (raw class ids, original resolution, 0 = not labelled) and ``color/<name>.png``
        (the palette preview, for people; not for training). Images without a mask are left out."""
        import cv2

        ds = store.get_dataset(dataset_id)
        classes = [{"id": int(c["id"]), "name": c["name"], "color": c.get("color")} for c in ds["project"]["labels"]]
        files: dict[str, str | bytes] = {}
        seen: dict[str, str] = {}
        index = []
        for it, _ in store.iter_annotations(dataset_id, statuses):
            if it["kind"] == "video" or not store.mask_path(it["id"]).is_file():
                continue
            rel = self._name(it)
            if rel in seen:
                raise ValueError(f"images {seen[rel]} and {it['name']} would share the mask name {rel}; rename one")
            seen[rel] = it["name"]
            m = read_mask(store.mask_path(it["id"]), (it["height"], it["width"]))
            ok, png = cv2.imencode(".png", m)
            ok2, prev = cv2.imencode(".png", colorize(m, classes))
            if not (ok and ok2):
                raise OSError(f"cannot encode the mask of {it['name']}")
            files[f"masks/{rel}"] = png.tobytes()
            files[f"color/{rel}"] = prev.tobytes()
            index.append({"image": it["name"], "mask": f"masks/{rel}", "width": it["width"], "height": it["height"],
                          "status": it["status"]})
        files["classes.json"] = json.dumps({
            "task": "semantic_seg", "classes": classes, "ignore_value": IGNORE_VALUE,
            "encoding": "masks/*.png: 8-bit single-channel PNG, the image's size; each pixel holds the class id "
                        "(1..254) of 'classes', 0 = not labelled (ignored). color/*.png are previews only.",
            "images": index}, indent=1).encode()
        return files

    def _read_outlines(self, store: AnnotationStore, dataset_id: int, files: dict[str, bytes],
                       status: str | None = "done", progress: Callable[[int], None] | None = None) -> dict[str, Any]:
        """Class masks from the outlines (polygons or RLE) of a COCO file: every object paints its class, small ones
        over large ones, and what no object covers is ``background``, a class added when the project has none."""
        from cvlib.annotate.formats import Matcher, labels_by_name
        from cvlib.ops.masks import outline_mask

        match = Matcher(store, dataset_id)
        unmatched: list[str] = []
        todo: list[tuple[dict[str, Any], list[tuple[Any, str]]]] = []
        used: set[str] = set()
        found = False
        for fname, data in files.items():
            if not fname.lower().endswith(".json"):
                continue
            coco = json.loads(data)
            if "images" not in coco or "annotations" not in coco:
                continue
            found = True
            names = {c["id"]: str(c["name"]) for c in coco["categories"]}
            of: dict[Any, list[dict[str, Any]]] = {}
            for a in coco["annotations"]:
                if not a.get("segmentation"):
                    raise ValueError(f"{fname}: annotation {a.get('id')} has no outline (segmentation), only a box; "
                                     "pixels cannot be labelled from boxes")
                of.setdefault(a["image_id"], []).append(a)
            for im in coco["images"]:
                it = match.file(im["file_name"])
                if it is None or it["kind"] == "video":
                    unmatched.append(im["file_name"])
                    continue
                if (im.get("width", it["width"]), im.get("height", it["height"])) != (it["width"], it["height"]):
                    raise ValueError(f"{fname}: {im['file_name']} is {im['width']}x{im['height']} in the file but the "
                                     f"picture is {it['width']}x{it['height']}")
                rows = [(a["segmentation"], names[a["category_id"]]) for a in
                        sorted(of.get(im["id"], []), key=lambda a: -float(a.get("area") or 0))]
                used.update(n for _, n in rows)
                todo.append((it, rows))
        if not found:
            raise ValueError("no COCO file with images and annotations")
        have = [lb["name"] for lb in store.get_dataset(dataset_id)["project"]["labels"]]
        rest = next((n for n in have if n.strip().lower() == "background"), "background")
        if todo:
            ids = labels_by_name(store, dataset_id, [rest, *sorted(used)])
        for n, (it, rows) in enumerate(todo):
            m = np.full((it["height"], it["width"]), ids[rest], np.uint8)
            for seg, name in rows:
                m[outline_mask(seg, it["height"], it["width"])] = ids[name]
            store.save_item_mask(it["id"], m, status=status)
            if progress:
                progress(n + 1)
        return {"items": len(todo), "annotations": len(todo), "unmatched": unmatched[:100],
                "unmatched_count": len(unmatched)}

    def _read_masks(self, store: AnnotationStore, dataset_id: int, files: dict[str, bytes], status: str | None = "done",
                    progress: Callable[[int], None] | None = None) -> dict[str, Any]:
        """Import class masks (``classes.json`` + ``masks/<image name>.png``, as :meth:`_masks` writes).
        Classes are matched by name (new names are added to the project); 255 (VOC "void") reads as not
        labelled. Each mask must have its image's size. Returns counts and unmatched file names."""
        from cvlib.annotate.formats import Matcher, labels_by_name

        cfile = next((k for k in files if PurePosixPath(k).name == "classes.json"), None)
        if cfile is None:
            raise ValueError("classes.json is missing: it says which class each mask value is")
        info = json.loads(files[cfile])
        if int(info.get("ignore_value", IGNORE_VALUE)) != IGNORE_VALUE:
            raise ValueError(f"ignore_value {info['ignore_value']} is not supported; cvlib masks use 0")
        file_classes = info.get("classes") or []
        for c in file_classes:
            if not 1 <= int(c["id"]) <= MAX_CLASS_ID:
                raise ValueError(f"class id {c['id']} of {c.get('name')} is outside 1..{MAX_CLASS_ID}")
        known = np.zeros(256, bool)
        known[[IGNORE_VALUE, 255]] = True
        for c in file_classes:
            known[int(c["id"])] = True
        root = PurePosixPath(cfile).parent / "masks"  # masks/ next to classes.json
        match = Matcher(store, dataset_id)
        unmatched: list[str] = []
        todo: list[tuple[dict[str, Any], np.ndarray]] = []
        masks = [k for k in files if k.lower().endswith(".png") and PurePosixPath(k).is_relative_to(root)]
        # check every mask before writing any, so a bad file leaves the dataset as it was
        for k in sorted(masks):
            it = match.stem(PurePosixPath(k).relative_to(root).as_posix())
            if it is None:
                unmatched.append(k)
                continue
            if it.get("kind") == "video":
                raise ValueError(f"{k}: {it['name']} is a video; class masks are for images")
            m = decode_mask(files[k], k)
            if tuple(m.shape) != (it["height"], it["width"]):
                raise ValueError(f"{k}: the mask is {m.shape[1]}x{m.shape[0]} but {it['name']} is "
                                 f"{it['width']}x{it['height']}")
            if not known[m].all():
                bad = sorted({int(v) for v in np.unique(m[~known[m]])})
                raise ValueError(f"{k}: values {bad} are not in classes.json")
            todo.append((it, m))
        ids = labels_by_name(store, dataset_id, [str(c["name"]) for c in file_classes])
        lut = np.zeros(256, np.uint8)  # 0 and 255 (VOC void) read as not labelled
        for c in file_classes:
            lut[int(c["id"])] = ids[str(c["name"])]
        done = 0
        for it, m in todo:
            store.save_item_mask(it["id"], lut[m], status=status)
            done += 1
            if progress:
                progress(done)
        return {"items": done, "annotations": done, "unmatched": unmatched[:100], "unmatched_count": len(unmatched)}

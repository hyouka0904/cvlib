"""Annotation store: the operations the GUI and the CLI share."""

from __future__ import annotations

import copy
import json
import math
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from sqlalchemy import and_, case, delete, func, not_, or_, select, update
from sqlalchemy.orm import Session, aliased, sessionmaker

from cvlib.annotate.action_people import ActionPeople
from cvlib.annotate.actions import ActionStore
from cvlib.annotate.anomaly import AnomalyStore, defect_tags
from cvlib.annotate.db import ITEM_STATUSES, SHAPE_TYPES, Annotation, Dataset, Item, PoseSource, Project, Snapshot
from cvlib.annotate.keypoints import (
    VIDEO_IMAGE_ID,
    KeypointStore,
    check_skeleton_edit,
    has_pending,
    normalise_instance,
    normalise_labels,
    project_skeleton,
)
from cvlib.annotate.panoptic import PanopticStore, panoptic_labels
from cvlib.annotate.people import NOBODY, PeopleStore
from cvlib.annotate.posevideo import PoseVideoStore
from cvlib.annotate.semseg import SegmentationStore, check_class_ids
from cvlib.annotate.settle import SettleStore
from cvlib.annotate.shapes import box_corners, normal_box
from cvlib.annotate.snapshot import PARTS, SplitPlan, coco_part, divide, group_key, part_of_path, write_snapshot
from cvlib.annotate.texts import TextStore, shape_text
from cvlib.annotate.versions import VersionStore
from cvlib.annotate.video import READER, VIDEO_SUFFIXES, annotated_frames, is_outside, shapes_at, tracks, video_info
from cvlib.annotate.videomask import VideoMaskStore
from cvlib.projects import CLASS_TASKS, PROJECT_TASKS
from cvlib.scheduler.db import open_db

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
PALETTE = ("#4fd1c5", "#f6ad55", "#63b3ed", "#fc8181", "#b794f4", "#68d391", "#f687b3", "#faf089",
           "#76e4f7", "#fbb6ce", "#9ae6b4", "#d6bcfa")
ORDERS = {"errors": Item.fp + Item.fn, "pending": Item.n_pending, "unsure": Item.doubt}  # largest first, 0 left out
DONE = ("done", "reviewed")
# annotation project kinds: "detect" (boxes and polygons, also used for instance segmentation and tracking),
# "classify" (one image-level class per image; the classes are the project's tags) and "semantic_seg" (a class
# mask per image; the classes are the project's labels, see cvlib.annotate.semseg), "keypoint" (boxed instances
# with keypoints of the one label's skeleton, see cvlib.annotate.keypoints), "action" (time segments of pose
# tracks; the classes are the project's labels, see cvlib.annotate.actions), "rotated" (boxes with an angle, see
# cvlib.annotate.shapes), "ocr" (boxes with a text, cvlib.annotate.texts), "anomaly" (normal and defective images,
# cvlib.annotate.anomaly), "panoptic" (a segment per pixel, cvlib.annotate.panoptic), "vos" (masks of objects in
# video frames, cvlib.annotate.videomask) and "video" (like classify, with one class per whole video
# or per labelled stretch of it)
# the only kind of file these projects label
FILE_KIND = {"rotated": "image", "ocr": "image", "anomaly": "image", "panoptic": "image", "vos": "video",
             "video": "video"}
# the shapes these projects hold (the others are checked one by one in save_annotations)
SHAPES = {"rotated": ("rotated_box", "tag"), "ocr": ("bbox", "rotated_box", "polygon"),
          "anomaly": ("bbox", "polygon", "tag")}
MEDIA_SUFFIXES = IMAGE_SUFFIXES + VIDEO_SUFFIXES


def image_size(path: str | Path) -> tuple[int, int]:
    """Width and height from the file header (no full decode); (0, 0) if unreadable."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            w, h = im.size
            # EXIF orientation 5-8 swaps the sides once the image is shown upright
            if im.getexif().get(0x0112, 1) in (5, 6, 7, 8):
                w, h = h, w
            return int(w), int(h)
    except Exception:  # noqa: BLE001  (a broken file must not stop an import)
        return 0, 0


def cache_key(path: str | Path) -> str:
    """A short key for files derived from ``path`` (thumbnails, extracted frames). It changes with the
    file, and SQLite hands a deleted item's id to the next new item, so the id alone is not enough."""
    import hashlib

    p = Path(path)
    try:
        st = p.stat()
        sig = f"{p}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        sig = str(p)
    return hashlib.sha1(sig.encode()).hexdigest()[:12]


def polygon_area(points: Sequence[float]) -> float:
    """Area of a polygon given as flat ``[x1, y1, x2, y2, ...]`` (shoelace formula)."""
    xs, ys = points[0::2], points[1::2]
    n = len(xs)
    return abs(sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i] for i in range(n))) / 2


def shape_box(a: dict[str, Any]) -> list[float] | None:
    """The upright ``[x, y, w, h]`` box around a shape (None for tags and masks)."""
    g = a["geometry"]
    if a.get("shape_type", "bbox") in ("bbox", "keypoints"):
        return list(g)
    if a.get("shape_type") == "polygon" and len(g) >= 6:
        xs, ys = g[0::2], g[1::2]
        return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
    if a.get("shape_type") == "rotated_box":
        p = box_corners(g)
        (x1, y1), (x2, y2) = p.min(0).tolist(), p.max(0).tolist()
        return [x1, y1, x2 - x1, y2 - y1]
    return None


def shape_area(a: dict[str, Any]) -> float:
    g = a["geometry"]
    return polygon_area(g) if a.get("shape_type") == "polygon" else float(g[2] * g[3])


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two ``[x, y, w, h]`` boxes."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _with_ids(entries: Iterable[dict[str, Any]], colours: bool, floor: int = 0) -> list[dict[str, Any]]:
    """Give label / tag entries stable integer ids (kept when present) and default colours. New ids
    start above ``floor``, the largest id the project ever used, so a new label never takes over the
    annotations of a deleted one."""
    out: list[dict[str, Any]] = []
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


def _check_segments(it: Item, rows: Sequence[Annotation]) -> None:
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


def _doubt(rows: Iterable[Annotation]) -> float | None:
    """Mean over the predictions waiting for review of what the model leaves open: ``1 - confidence``, and for a class
    with its rivals (``_top``) how close the second one comes. Findings of an error analysis do not count."""
    out: list[float] = []
    for r in rows:
        attrs = r.attributes or {}
        if has_pending(attrs):
            conf = attrs.get("kp_conf") or []
            out += [1 - c for c, state in zip(conf, attrs["kp_state"]) if state == "pending" and c is not None]
        elif r.status == "pending" and r.confidence is not None and not r.flag:
            top = attrs.get("_top") or []
            out.append(1 - (top[0][1] - top[1][1]) if len(top) > 1 else 1 - r.confidence)
    return min(1.0, max(0.0, sum(out) / len(out))) if out else None


def _count(it: Item, rows: Iterable[Annotation]) -> None:
    """Refresh an item's counters from its annotations: boxes (outside markers of tracks do not count),
    pending predictions, and the fp / fn flags of the last error analysis that are still there."""
    rows = list(rows)
    it.n_ann = sum(1 for r in rows if r.status == "accepted" and r.shape_type != "tag"
                   and not is_outside({"attributes": r.attributes}))
    it.n_pending = sum(1 for r in rows if r.status == "pending" or has_pending(r.attributes or {}))
    it.doubt = _doubt(rows)
    it.fp = sum(1 for r in rows if r.flag == "fp")
    it.fn = sum(1 for r in rows if r.flag == "fn")


def _task_labels(task: str, labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The labels as the project's task needs them."""
    if task == "semantic_seg":
        check_class_ids(labels)
    if task == "panoptic":
        return panoptic_labels(labels)
    return labels


class AnnotationStore(SegmentationStore, KeypointStore, PoseVideoStore, ActionStore, TextStore, AnomalyStore,
                      PanopticStore, VideoMaskStore, PeopleStore, ActionPeople, SettleStore,
                      VersionStore):
    def __init__(self, db: sessionmaker | str | Path | None = None, files_dir: str | Path | None = None) -> None:
        self.Session = db if isinstance(db, sessionmaker) else open_db(db)
        self._together: dict[int, list[int]] = {}
        self.files_dir = Path(files_dir) if files_dir is not None else self._own_files()

    def _own_files(self) -> Path:
        """Where masks, uploads and snapshots of this database lie: ``$CVLIB_HOME/annotate`` for the default one,
        ``<database>.files`` for another, because their items have the same numbers. A database that was used before it
        had a folder of its own stays with the shared one."""
        from cvlib.home import cvlib_home

        shared, url = cvlib_home() / "annotate", self.Session.kw["bind"].url
        if url.get_backend_name() != "sqlite" or not url.database or url.database == ":memory:":
            return shared
        db = Path(url.database).resolve()
        own = db.with_name(db.name + ".files")
        if db == (cvlib_home() / "cvlib.db").resolve():
            return shared
        if not own.is_dir():
            with self.Session() as s:
                if s.scalar(select(Item.id).limit(1)) is not None:
                    return shared
            own.mkdir(mode=0o700, exist_ok=True)
        return own

    # ------------------------------------------------------------------ projects
    def create_project(self, name: str, labels: Iterable[dict[str, Any] | str] = (),
                       tags: Iterable[dict[str, Any] | str] = (), task: str = "detect",
                       skeleton: Any = None) -> dict[str, Any]:
        """``skeleton`` (keypoint projects): a template name or a skeleton dict, unless the one label has it."""
        if task not in PROJECT_TASKS:
            raise ValueError(f"project task must be one of {', '.join(PROJECT_TASKS)}, not {task!r}")
        labels = [{"name": x} if isinstance(x, str) else x for x in labels]
        tags = [{"name": x} if isinstance(x, str) else x for x in tags]
        if task in CLASS_TASKS:  # the classes are tags of the file; labels given for one become them
            tags, labels = (tags or labels), []
        if task == "ocr":
            labels = labels or [{"name": "text"}]
        if task == "anomaly":
            labels = labels or [{"name": "defect"}]
        if task == "vos":  # objects have numbers, not classes
            labels, tags = [], []
        labels = _task_labels(task, _with_ids(labels, colours=True))
        tags = defect_tags(labels) if task == "anomaly" else _with_ids(tags, colours=task in CLASS_TASKS)
        if task == "keypoint":
            labels = _with_ids(normalise_labels(labels, skeleton), colours=True)
        with self.Session.begin() as s:
            p = Project(name=name.strip() or "project", task=task, labels=labels, tags=tags)
            s.add(p)
            s.flush()
            return p.to_dict()

    def update_project(self, project_id: int, name: str | None = None, labels: Iterable[dict[str, Any]] | None = None,
                       tags: Iterable[dict[str, Any]] | None = None) -> dict[str, Any]:
        with self.Session.begin() as s:
            p = self._project(s, project_id)
            if name is not None:
                p.name = name.strip() or p.name
            if labels is not None:
                labels = [dict(e) for e in labels]
                floor = self._max_id(s, p, tags=False)
                if p.task == "semantic_seg" and any(e.get("id") is None for e in labels):
                    floor = max(floor, self._mask_max_value(s, p))  # a deleted class's pixels stay in the masks
                if p.task == "keypoint":
                    labels = self._keypoint_labels(s, p, labels)
                p.labels = _task_labels(p.task, _with_ids(labels, colours=True, floor=floor))
                if p.task == "anomaly":
                    p.tags = defect_tags(p.labels)
            if tags is not None and p.task != "anomaly":
                p.tags = _with_ids(tags, colours=p.task in CLASS_TASKS, floor=self._max_id(s, p, tags=True))
            return p.to_dict()

    @staticmethod
    def _keypoint_labels(s: Session, p: Project, labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Validate a skeleton edit (see :mod:`cvlib.annotate.keypoints`); pad stored instances with the
        appended points."""
        new = normalise_labels(labels)
        if p.labels and p.labels[0].get("skeleton"):
            if new[0].get("id") is None:
                new[0]["id"] = p.labels[0]["id"]
            old_sk = project_skeleton({"labels": p.labels})
            new_sk = project_skeleton({"labels": new})
            rows = list(s.scalars(select(Annotation).join(Item, Item.id == Annotation.item_id)
                                  .join(Dataset, Dataset.id == Item.dataset_id)
                                  .where(Dataset.project_id == p.id, Annotation.shape_type == "keypoints")))
            if rows:
                errors = check_skeleton_edit(old_sk, new_sk)
                if errors:
                    raise ValueError("; ".join(errors))
                extra = new_sk.num_keypoints - old_sk.num_keypoints
                if extra > 0:
                    for r in rows:
                        a = dict(r.attributes or {})
                        k0 = old_sk.num_keypoints
                        a["keypoints"] = list(a.get("keypoints") or [0.0] * 3 * k0) + [0.0] * 3 * extra
                        a["kp_state"] = list(a.get("kp_state") or [""] * old_sk.num_keypoints) + [""] * extra
                        a["kp_conf"] = list(a.get("kp_conf") or [None] * old_sk.num_keypoints) + [None] * extra
                        r.attributes = a
        return new

    @staticmethod
    def _max_id(s: Session, p: Project, tags: bool) -> int:
        """The largest label (or tag) id the project has defined or its annotations still use."""
        cond = Annotation.shape_type == "tag" if tags else Annotation.shape_type != "tag"
        used = s.scalar(select(func.max(Annotation.label_id)).join(Item, Item.id == Annotation.item_id)
                        .join(Dataset, Dataset.id == Item.dataset_id).where(Dataset.project_id == p.id, cond))
        defined = [int(e["id"]) for e in (p.tags if tags else p.labels) or [] if e.get("id") is not None]
        if p.task == "action" and not tags:
            defined.append(ActionStore._max_action_label(s, p.id))
        return max([*defined, int(used or 0), *SettleStore.kept_labels(s, p.id, tags)])

    def get_project(self, project_id: int) -> dict[str, Any]:
        with self.Session() as s:
            return self._project(s, project_id).to_dict()

    def list_projects(self) -> list[dict[str, Any]]:
        with self.Session() as s:
            counts = dict(s.execute(select(Dataset.project_id, func.count(Item.id))
                                    .join(Item, Item.dataset_id == Dataset.id, isouter=True)
                                    .group_by(Dataset.project_id)).all())
            out = []
            for p in s.scalars(select(Project).order_by(Project.id.desc())):
                d = p.to_dict()
                d["items"] = int(counts.get(p.id, 0)) if p.task != "action" else self._count_sources(s, p.id)
                d["datasets"] = [x.to_dict() for x in s.scalars(select(Dataset).where(Dataset.project_id == p.id))]
                out.append(d)
            return out

    def delete_project(self, project_id: int) -> None:
        with self.Session.begin() as s:
            p = self._project(s, project_id)
            items = list(s.scalars(select(Item.id).join(Dataset, Dataset.id == Item.dataset_id)
                                   .where(Dataset.project_id == project_id)))
            s.delete(p)
        self._drop_files(items)  # their ids go to the next items, which must not find these masks

    # ------------------------------------------------------------------ datasets
    def create_dataset(self, project_id: int, name: str) -> dict[str, Any]:
        with self.Session.begin() as s:
            self._project(s, project_id)
            d = Dataset(project_id=project_id, name=name.strip() or "dataset")
            s.add(d)
            s.flush()
            return d.to_dict()

    def get_dataset(self, dataset_id: int) -> dict[str, Any]:
        with self.Session() as s:
            d = self._dataset(s, dataset_id)
            out = d.to_dict()
            out["project"] = self._project(s, d.project_id).to_dict()
            rows = s.execute(select(Item.status, func.count()).where(Item.dataset_id == dataset_id)
                             .group_by(Item.status)).all()
            out["status_counts"] = {k: 0 for k in ITEM_STATUSES} | {k: int(v) for k, v in rows}
            out["items"] = sum(out["status_counts"].values())
            out["pending"] = int(s.scalar(select(func.coalesce(func.sum(Item.n_pending), 0))
                                          .where(Item.dataset_id == dataset_id)) or 0)
            out["videos"] = int(s.scalar(select(func.count()).where(Item.dataset_id == dataset_id,
                                                                    Item.kind == "video")) or 0)
            out["pending_done"] = int(s.scalar(select(func.count()).where(  # not those of an error analysis (fp)
                Item.dataset_id == dataset_id, Item.status.in_(DONE), Item.n_pending > Item.fp)) or 0)
            out["errors"] = int(s.scalar(select(func.count()).where(Item.dataset_id == dataset_id,
                                                                    Item.fp + Item.fn > 0)) or 0)
            out["snapshots"] = [x.to_dict() for x in s.scalars(
                select(Snapshot).where(Snapshot.dataset_id == dataset_id).order_by(Snapshot.id.desc()))]
            return out

    def task_of(self, dataset_id: int) -> str:
        """The task of the dataset's project, without the counts of :meth:`get_dataset`."""
        with self.Session() as s:
            return self._project(s, self._dataset(s, dataset_id).project_id).task

    def delete_dataset(self, dataset_id: int) -> None:
        with self.Session.begin() as s:
            d = self._dataset(s, dataset_id)
            items = list(s.scalars(select(Item.id).where(Item.dataset_id == dataset_id)))
            s.delete(d)
            for table in (Item, PoseSource):  # its number goes to the next dataset, which has settled nothing yet
                s.execute(update(table).where(table.settled_with == dataset_id).values(settled_with=0))
        self._drop_files(items)  # their ids go to the next items, which must not find these masks

    # ------------------------------------------------------------------ items
    def add_files(self, dataset_id: int, paths: Iterable[str | Path], root: str | Path | None = None,
                  batch: int = 2000) -> int:
        """Register image and video files (not copied). Already registered paths are skipped.
        Returns the number added."""
        root_p = Path(root).resolve() if root else None
        added = 0
        parts: dict[str, str] = {}  # path -> the part its folders name
        with self.Session() as s:
            task = self._project(s, self._dataset(s, dataset_id).project_id).task
            if task == "action":
                raise ValueError("an action project labels the tracks of finished pose-tracking jobs, not files: open "
                                 "the job's tracking page and label its tracks there")
            existing = set(s.scalars(select(Item.path).where(Item.dataset_id == dataset_id)))
        chunk: list[Item] = []
        only, others = FILE_KIND.get(task), 0

        def flush() -> None:
            nonlocal chunk
            if chunk:
                with self.Session.begin() as s:
                    s.add_all(chunk)
                chunk = []

        for p in paths:
            p = Path(p).resolve()
            key = str(p)
            if key in existing or p.suffix.lower() not in MEDIA_SUFFIXES or not p.is_file():
                continue
            if only and (p.suffix.lower() in VIDEO_SUFFIXES) != (only == "video"):
                others += 1
                continue
            existing.add(key)
            try:
                name = p.relative_to(root_p).as_posix() if root_p else p.name
            except ValueError:
                name = p.name
            if part := part_of_path(name):
                parts[key] = part
            if p.suffix.lower() in VIDEO_SUFFIXES:
                w, h, n, fps = video_info(p)
                chunk.append(Item(dataset_id=dataset_id, kind="video", path=key, name=name, width=w, height=h,
                                  frames=n, fps=fps))
            else:
                w, h = image_size(p)
                chunk.append(Item(dataset_id=dataset_id, kind="image", path=key, name=name, width=w, height=h))
            added += 1
            if len(chunk) >= batch:
                flush()
        flush()
        if others and not added:
            raise ValueError(f"this project labels {only}s, and there is none among the {others} files")
        if task != "anomaly":  # whose folders train/ and test/ say something else
            self._keep_parts(dataset_id, parts)
        return added

    def _keep_parts(self, dataset_id: int, parts: dict[str, str]) -> None:
        """Take over the split of a dataset that comes divided into folders. One part alone says nothing (it may be a
        class of trains), and without a validation part the training images stay free to give one."""
        found = set(parts.values())
        if "train" not in found or len(found) < 2:
            return
        with self.Session.begin() as s:
            for it in s.scalars(select(Item).where(Item.dataset_id == dataset_id)):
                part = parts.get(it.path, "")
                if part and (part != "train" or "val" in found):
                    it.split = part

    def _chosen(self, dataset_id: int, q: str | None, status: str | None, split: str | None,
                who: str | None = None) -> Any:
        """The condition of the items whose name contains ``q``, with one of the statuses, fixed for ``split``
        ("auto": not fixed), and assigned to ``who`` ("-": to nobody)."""
        cond = [Item.dataset_id == dataset_id]
        if q:
            cond.append(Item.name.contains(q, autoescape=True))  # "_" and "%" are literal
        if status:
            cond.append(Item.status.in_(status.split(",")))
        if split:
            cond.append(Item.split == ("" if split == "auto" else split))
        if who:
            cond.append(Item.assignee == ("" if who == NOBODY else who))
        return and_(*cond)

    def set_split(self, dataset_id: int, split: str | None = None, group: str | None = None, q: str | None = None,
                  status: str | None = None, ids: Sequence[int] | None = None) -> int:
        """Fix the part (``train``, ``val``, ``test``, "" = snapshots decide) or the group of items: those of ``ids``,
        or whose name contains ``q``. Snapshots taken before stay as they are. Returns how many items it was."""
        if split not in (None, "", *PARTS):
            raise ValueError(f"split must be one of {', '.join(PARTS)} or empty")
        values = {k: v for k, v in (("split", split), ("group", None if group is None else group.strip()[:200]))
                  if v is not None}
        if not values:
            raise ValueError("nothing to set: give a split or a group")
        self.get_dataset(dataset_id)
        cond = self._chosen(dataset_id, q, status, None)
        if ids is not None:
            cond = and_(cond, Item.id.in_(list(ids)))
        with self.Session.begin() as s:
            return int(s.execute(update(Item).where(cond).values(**values)).rowcount or 0)

    def split_info(self, dataset_id: int, group_by: str = "") -> dict[str, Any]:
        """How many items are fixed for each part, and which groups ``group_by`` makes."""
        SplitPlan(group_by=group_by)
        self.get_dataset(dataset_id)
        parts: Counter[str] = Counter()
        groups: Counter[str] = Counter()
        alone = 0
        with self.Session() as s:
            for name, split, group in s.execute(select(Item.name, Item.split, Item.group)
                                                .where(Item.dataset_id == dataset_id)):
                parts[split or "auto"] += 1
                if key := group or group_key(name, group_by):
                    groups[key] += 1
                else:
                    alone += 1
        return {**{p: parts[p] for p in (*PARTS, "auto")}, "groups": len(groups) + alone,
                "largest": [{"name": k, "items": n} for k, n in groups.most_common(3)]}

    def find_item(self, dataset_id: int, path: str | Path) -> dict[str, Any] | None:
        """The item of a dataset registered for this file, if any."""
        with self.Session() as s:
            self._dataset(s, dataset_id)
            it = s.scalars(select(Item).where(Item.dataset_id == dataset_id, Item.path == str(Path(path).resolve()))
                           ).first()
            return it.to_dict() if it is not None else None

    def item_paths(self, dataset_id: int) -> dict[str, int]:
        """``{path of the file: item id}`` of a dataset."""
        with self.Session() as s:
            return {p: int(i) for p, i in s.execute(select(Item.path, Item.id).where(Item.dataset_id == dataset_id))}

    def item_names(self, dataset_id: int) -> set[str]:
        with self.Session() as s:
            return set(s.scalars(select(Item.name).where(Item.dataset_id == dataset_id)))

    def import_folder(self, dataset_id: int, folder: str | Path, recursive: bool = True) -> int:
        folder = Path(folder).expanduser()
        if not folder.is_dir():
            raise ValueError(f"not a folder: {folder}")
        files = folder.rglob("*") if recursive else folder.iterdir()
        return self.add_files(dataset_id, sorted(f for f in files if f.suffix.lower() in MEDIA_SUFFIXES),
                              root=folder)

    def _fill_doubt(self, dataset_id: int) -> None:
        """Work out ``doubt`` for predictions made before items had it."""
        with self.Session.begin() as s:
            rows = s.scalars(select(Annotation).join(Item, Item.id == Annotation.item_id).where(
                Item.dataset_id == dataset_id, Item.n_pending > 0, Item.doubt.is_(None),
                Annotation.shape_type != "mask", Annotation.flag == "")).all()
            by_item: dict[int, list[Annotation]] = {}
            for a in rows:
                by_item.setdefault(a.item_id, []).append(a)
            for i, anns in by_item.items():
                if (doubt := _doubt(anns)) is not None:
                    s.execute(update(Item).where(Item.id == i).values(doubt=doubt))

    def list_items(self, dataset_id: int, status: str | None = None, after: int | None = None, limit: int = 200,
                   order: str = "id", q: str | None = None, split: str | None = None,
                   who: str | None = None) -> dict[str, Any]:
        """One page of items. ``order``: id (cursor = last id), or what comes first and what is left out: errors,
        pending (most predictions to review), unsure (where the model is least sure). Their cursor is an offset."""
        limit = max(1, min(int(limit), 1000))
        with self.Session() as s:
            stmt = select(Item).where(self._chosen(dataset_id, q, status, split, who))
            if order == "id":
                if after is not None:
                    stmt = stmt.where(Item.id > after)
                rows = list(s.scalars(stmt.order_by(Item.id).limit(limit + 1)))
                more = len(rows) > limit
                rows = rows[:limit]
                nxt = rows[-1].id if more and rows else None
            else:
                if order == "unsure" and not after:
                    self._fill_doubt(dataset_id)
                key = ORDERS[order]
                stmt = stmt.where(key > 0).order_by(key.desc(), Item.id)
                offset = int(after or 0)
                rows = list(s.scalars(stmt.offset(offset).limit(limit + 1)))
                more = len(rows) > limit
                rows = rows[:limit]
                nxt = offset + limit if more else None
            items = [r.to_dict() for r in rows]
            # image-level tags of the page (a classification image's class, accepted or suggested), one query
            tags: dict[int, dict[str, Any]] = {}
            if rows:
                for item_id, label_id, st, geometry in s.execute(
                        select(Annotation.item_id, Annotation.label_id, Annotation.status, Annotation.geometry)
                        .where(Annotation.item_id.in_([r.id for r in rows]), Annotation.shape_type == "tag")
                        .order_by(Annotation.id)):
                    of = tags.setdefault(item_id, {"accepted": [], "pending": []})
                    if not geometry:
                        of.setdefault(st, []).append(label_id)
                    else:  # labelled stretches of a video: each class once, and how many there are
                        of["segments"] = of.get("segments", 0) + 1
                        if label_id not in of.setdefault(st, []):
                            of[st].append(label_id)
            for it in items:
                it["tags"] = tags.get(it["id"], {"accepted": [], "pending": []})
            return {"items": items, "next": nxt}

    def get_item(self, item_id: int) -> dict[str, Any]:
        with self.Session() as s:
            return self._item(s, item_id).to_dict()

    def neighbours(self, item_id: int, status: str | None = None, order: str = "id",
                   who: str | None = None) -> dict[str, int | None]:
        """Previous / next item ids in the order of :meth:`list_items`, optionally among items with the given statuses
        or assigned to ``who``.
        An item that the order leaves out (it was just reviewed) is followed by the first one."""
        with self.Session() as s:
            it = self._item(s, item_id)
            base = select(Item.id).where(self._chosen(it.dataset_id, None, status, None, who))
            if order != "id":
                key = ORDERS[order]
                mine = s.scalar(select(key).where(Item.id == item_id)) or 0
                base = base.where(key > 0, Item.id != item_id)
                first = base.order_by(key.desc(), Item.id)
                if not mine:
                    return {"prev": None, "next": s.scalar(first.limit(1))}
                after = or_(key < mine, and_(key == mine, Item.id > item_id))
                return {"prev": s.scalar(base.where(not_(after)).order_by(key, Item.id.desc()).limit(1)),
                        "next": s.scalar(first.where(after).limit(1))}
            prev = s.scalar(base.where(Item.id < item_id).order_by(Item.id.desc()).limit(1))
            nxt = s.scalar(base.where(Item.id > item_id).order_by(Item.id).limit(1))
            return {"prev": prev, "next": nxt}

    def set_status(self, item_ids: Sequence[int], status: str) -> int:
        if status not in ITEM_STATUSES:
            raise ValueError(f"status must be one of {', '.join(ITEM_STATUSES)}")
        with self.Session.begin() as s:
            res = s.execute(update(Item).where(Item.id.in_(list(item_ids)))
                            .values(status=status, updated_at=time.time()))
            return int(res.rowcount or 0)

    def delete_items(self, item_ids: Sequence[int]) -> int:
        with self.Session.begin() as s:
            s.execute(delete(Annotation).where(Annotation.item_id.in_(list(item_ids))))
            n = int(s.execute(delete(Item).where(Item.id.in_(list(item_ids)))).rowcount or 0)
        self._drop_files(list(item_ids))
        return n

    # ------------------------------------------------------------------ annotations
    def get_annotations(self, item_id: int, frame: int | None = None) -> list[dict[str, Any]]:
        if self._original and (before := self._answers(item_id)) is not None:
            return [a for a in before if frame is None or a["frame"] == frame]
        with self.Session() as s:
            self._item(s, item_id)
            stmt = select(Annotation).where(Annotation.item_id == item_id)
            if frame is not None:
                stmt = stmt.where(Annotation.frame == frame)
            return [a.to_dict() for a in s.scalars(stmt.order_by(Annotation.id))]

    def save_annotations(self, item_id: int, annotations: Iterable[dict[str, Any]],
                         status: str | None = None, frame: int | None = None) -> dict[str, Any]:
        """Replace all annotations of an item (what the editor's autosave sends) and update its counters. With ``frame``
        only the annotations of that video frame are replaced (all given ones must be on it)."""
        if status is not None and status not in ITEM_STATUSES:
            raise ValueError(f"status must be one of {', '.join(ITEM_STATUSES)}")
        now = time.time()
        with self.Session.begin() as s:
            it = self._item(s, item_id)
            project = self._project(s, self._dataset(s, it.dataset_id).project_id)
            valid = {"tag": {t["id"] for t in project.tags}, "box": {lb["id"] for lb in project.labels}}
            # boxes of a label removed from the project stay (Checks lists them), so the item must stay
            # savable with them; only labels the item does not have yet must exist
            for shape, label in s.execute(select(Annotation.shape_type, Annotation.label_id)
                                          .where(Annotation.item_id == item_id).distinct()):
                valid["tag" if shape == "tag" else "box"].add(int(label))
            rows = []
            skeleton = None
            for a in annotations:
                shape = a.get("shape_type", "bbox")
                if shape not in SHAPE_TYPES:
                    raise ValueError(f"unknown shape_type {shape!r}")
                if project.task == "semantic_seg":
                    raise ValueError("a semantic segmentation project labels pixels: save class masks, not shapes")
                if project.task in CLASS_TASKS and shape != "tag":
                    kind = FILE_KIND.get(project.task, "image")
                    raise ValueError(f"a classification project labels whole {kind}s: only {kind} classes (tags), "
                                     "no boxes or polygons")
                if project.task == "keypoint" and shape not in ("keypoints", "tag"):
                    raise ValueError("a keypoint project labels instances: a box with the skeleton's keypoints "
                                     "(shape keypoints), no plain boxes or polygons")
                if project.task != "keypoint" and shape == "keypoints":
                    raise ValueError("keypoint instances belong in a keypoint project")
                if project.task in ("panoptic", "vos"):
                    raise ValueError(f"a {project.task} project labels pixels: save masks, not shapes")
                if project.task in SHAPES and shape not in SHAPES[project.task]:
                    raise ValueError(f"a project of the task {project.task} holds {', '.join(SHAPES[project.task])}, "
                                     f"not {shape}")
                label = int(a["label_id"])
                if label not in valid["tag" if shape == "tag" else "box"]:
                    raise ValueError(f"label {label} is not defined in the project")
                try:
                    geom = [float(v) for v in a.get("geometry") or []]
                except (TypeError, ValueError):
                    raise ValueError("a shape's geometry is a flat list of numbers") from None
                if not all(math.isfinite(v) for v in geom):
                    raise ValueError("a shape's geometry must be finite numbers")
                if shape == "tag" and geom and (project.task != "video" or len(geom) != 2
                                                or any(v != int(v) for v in geom)):
                    raise ValueError("a tag has no geometry; only in a video classification project it can have "
                                     "[first frame, last frame]")
                if shape == "bbox" and (len(geom) != 4 or geom[2] <= 0 or geom[3] <= 0):
                    raise ValueError("a bbox needs [x, y, w, h] with positive width and height")
                if shape == "polygon" and (len(geom) < 6 or len(geom) % 2 or polygon_area(geom) <= 0):
                    raise ValueError("a polygon needs at least 3 points [x1, y1, x2, y2, ...] and a positive area")
                if shape == "rotated_box" and (len(geom) != 5 or geom[2] <= 0 or geom[3] <= 0):
                    raise ValueError("a rotated box needs [cx, cy, w, h, angle in degrees] with positive width and "
                                     "height")
                attrs = dict(a.get("attributes") or {})
                if project.task == "ocr":
                    attrs["text"] = shape_text({"attributes": attrs})
                    if a.get("status", "accepted") != "pending":
                        attrs.pop("_drawn", None)
                if shape == "keypoints":
                    if len(geom) != 4 or geom[2] <= 0 or geom[3] <= 0:
                        raise ValueError("a keypoint instance needs its box [x, y, w, h] with positive width and "
                                         "height")
                    if skeleton is None:
                        skeleton = project_skeleton({"labels": project.labels})
                    attrs = normalise_instance(attrs, skeleton.num_keypoints)
                f = int(a.get("frame", 0) if frame is None else a.get("frame", frame))
                if f < 0 or (it.kind == "video" and it.frames and f >= it.frames):
                    raise ValueError(f"frame {a.get('frame')} is outside the item")
                if frame is not None and f != frame:
                    raise ValueError(f"an annotation of frame {f} in the annotations of frame {frame}")
                rows.append(Annotation(
                    item_id=item_id, frame=f, shape_type=shape, geometry=geom, label_id=label,
                    attributes=attrs, track_id=a.get("track_id"),
                    source=a.get("source", "manual"), status=a.get("status", "accepted"),
                    confidence=a.get("confidence"), flag=a.get("flag", "") or "",
                    created_by=int(a.get("created_by", 1)), updated_at=float(a.get("updated_at") or now)))
            if project.task == "video":
                _check_segments(it, rows)
            old = delete(Annotation).where(Annotation.item_id == item_id)
            s.execute(old if frame is None else old.where(Annotation.frame == frame))
            s.add_all(rows)
            s.flush()
            _count(it, rows if frame is None else s.scalars(select(Annotation).where(Annotation.item_id == item_id)))
            if status is not None:
                it.status = status
            elif it.status == "unlabeled" and rows:
                it.status = "in_progress"
            it.updated_at = now
            s.flush()
            return {"item": it.to_dict(), "annotations": [r.to_dict() for r in rows]}

    def resolve_predictions(self, dataset_id: int, accept: bool, min_confidence: float = 0.0,
                            label_ids: Sequence[int] | None = None, item_ids: list[int] | None = None) -> int:
        """Accept (or drop) what a model proposed, in the way of the project's task; ``item_ids``: only of these."""
        task = self.task_of(dataset_id)
        if task == "keypoint":
            return self.resolve_keypoint_pending(dataset_id, accept, min_confidence, item_ids)
        if task == "semantic_seg":
            return self.resolve_mask_pending(dataset_id, accept, item_ids)
        if task == "panoptic":
            return self.resolve_segments_pending(dataset_id, accept, item_ids, min_confidence)
        if task == "vos":
            return self.resolve_videos_pending(dataset_id, accept, item_ids)
        return self.resolve_pending(dataset_id, accept, min_confidence, label_ids, item_ids)

    def resolve_pending(self, dataset_id: int, accept: bool, min_confidence: float = 0.0,
                        label_ids: Sequence[int] | None = None, item_ids: Sequence[int] | None = None) -> int:
        """Accept (or delete) pending predictions at or above a confidence, optionally for some labels or items only."""
        with self.Session.begin() as s:
            items = select(Item.id).where(Item.dataset_id == dataset_id).scalar_subquery()
            cond = [Annotation.item_id.in_(items), Annotation.status == "pending",
                    or_(Annotation.confidence.is_(None), Annotation.confidence >= min_confidence)]
            if label_ids:
                cond.append(Annotation.label_id.in_(list(label_ids)))
            if item_ids is not None:
                cond.append(Annotation.item_id.in_(list(item_ids)))
            touched = set(s.scalars(select(Annotation.item_id).where(*cond).distinct()))
            if not accept:  # a text read in a box somebody drew: the box stays
                for r in list(s.scalars(select(Annotation).where(*cond))):
                    if (r.attributes or {}).get("_drawn"):
                        r.attributes, r.status, r.confidence = {**r.attributes, "text": ""}, "accepted", None
                s.flush()
            if accept:  # an accepted prediction is no longer a false positive, as in the editor
                n = s.execute(update(Annotation).where(*cond).values(status="accepted", flag="",
                                                                     updated_at=time.time()))
            else:
                n = s.execute(delete(Annotation).where(*cond))
            self._recount(s, touched)
            return int(n.rowcount or 0)

    def _recount(self, s: Session, item_ids: Iterable[int]) -> None:
        for iid in item_ids:
            it = s.get(Item, iid)
            if it is None:
                continue
            anns = list(s.scalars(select(Annotation).where(Annotation.item_id == iid)))
            _count(it, anns)
            if it.status == "unlabeled" and anns:
                it.status = "in_progress"
            it.updated_at = time.time()

    def across(self, dataset_id: int, also: Sequence[int]) -> AnnotationStore:
        """This store, but reading ``dataset_id`` gives the items of the datasets ``also`` of the same project too. A
        file that several of them have is taken once: from the first dataset, in the order given, that has it finished.
        Only for reading labels: snapshots and their readiness."""
        ids = list(dict.fromkeys([dataset_id, *also]))
        with self.Session() as s:
            projects = {self._dataset(s, i).project_id for i in ids}
        if len(projects) > 1:
            raise ValueError("only datasets of one project have the same classes and can be trained on together")
        view = copy.copy(self)
        view._together = {dataset_id: ids}
        return view

    def _in_dataset(self, dataset_id: int) -> Any:
        """The condition of the items of a dataset, or of those that :meth:`across` put together under its number."""
        ids = self._together.get(dataset_id, [dataset_id])
        if len(ids) == 1:
            return Item.dataset_id == dataset_id
        other = aliased(Item)

        def rank(it: Any) -> Any:  # finished ones first, then the order of the datasets
            order = case({d: k for k, d in enumerate(ids)}, value=it.dataset_id)
            return order + case((it.status.in_(DONE), 0), else_=len(ids))

        better = select(other.id).where(other.dataset_id.in_(ids), other.path == Item.path, rank(other) < rank(Item))
        return and_(Item.dataset_id.in_(ids), not_(better.exists()))

    def iter_annotations(self, dataset_id: int, statuses: Sequence[str] | None = None,
                         include_pending: bool = False,
                         batch: int = 500) -> Iterator[tuple[dict[str, Any], list[dict[str, Any]]]]:
        """Yield ``(item_dict, [annotation dicts])`` for every item, in id order, ``batch`` items at a time (two
        queries per batch, not one per item). The rows are read as they are: making an object of the ORM of each takes
        most of the time in a large dataset."""
        item_cols = [c for c in Item.__table__.columns if c.name != "before"]  # as Item.to_dict
        ann_cols = list(Annotation.__table__.columns)
        item_keys, ann_keys = [c.name for c in item_cols], [c.name for c in ann_cols]
        after = 0
        while True:
            with self.Session() as s:
                stmt = (select(*item_cols).where(self._in_dataset(dataset_id), Item.id > after)
                        .order_by(Item.id).limit(batch))
                if statuses:
                    stmt = stmt.where(Item.status.in_(list(statuses)))
                items = [dict(zip(item_keys, row)) for row in s.execute(stmt)]
                if not items:
                    return
                after = items[-1]["id"]
                q = (select(*ann_cols).where(Annotation.item_id.in_([it["id"] for it in items]))
                     .order_by(Annotation.id))
                if not include_pending:
                    q = q.where(Annotation.status == "accepted")
                rows: dict[int, list[dict[str, Any]]] = {}
                for row in s.execute(q):
                    a = dict(zip(ann_keys, row))
                    rows.setdefault(a["item_id"], []).append(a)
            for it in items:
                yield it, rows.get(it["id"], [])

    # ------------------------------------------------------------------ quality
    def stats(self, dataset_id: int) -> dict[str, Any]:
        """Per-label counts, box-size distribution and an imbalance warning."""
        ds = self.get_dataset(dataset_id)
        labels = {lb["id"]: lb["name"] for lb in ds["project"]["labels"]}
        tags = {t["id"]: t["name"] for t in ds["project"]["tags"]}
        per_label: Counter[int] = Counter()
        per_tag: Counter[int] = Counter()
        sizes = {"small": 0, "medium": 0, "large": 0}  # COCO area thresholds 32² / 96²
        hist = [0] * 10  # sqrt(area) / max side of the image, in tenths
        for it, anns in self.iter_annotations(dataset_id):
            for a in anns:
                if a["shape_type"] == "tag":
                    per_tag[a["label_id"]] += 1
                    continue
                box = shape_box(a)
                if box is None or is_outside(a):
                    continue
                per_label[a["label_id"]] += 1
                area = shape_area(a)
                sizes["small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"] += 1
                side = max(it["width"], it["height"], 1)
                hist[min(9, int(area ** 0.5 / side * 10))] += 1
        counts = [{"label_id": k, "name": v, "count": per_label.get(k, 0)} for k, v in labels.items()]
        used = [c["count"] for c in counts if c["count"] > 0]
        warn = None
        if len(used) > 1 and max(used) >= 10 * min(used):
            lo = min(counts, key=lambda c: c["count"] if c["count"] else float("inf"))
            hi = max(counts, key=lambda c: c["count"])
            warn = {"most": hi["name"], "least": lo["name"], "ratio": round(hi["count"] / lo["count"], 1)}
        out = {"labels": counts, "tags": [{"label_id": k, "name": v, "count": per_tag.get(k, 0)}
                                          for k, v in tags.items()],
               "boxes": sum(per_label.values()), "sizes": sizes, "size_hist": hist, "imbalance": warn,
               "status_counts": ds["status_counts"]}
        if ds["project"].get("task") in CLASS_TASKS:
            out["classification"] = self.classification_stats(dataset_id)
        if ds["project"].get("task") == "semantic_seg":
            out["segmentation"] = self.segmentation_stats(dataset_id)
        if ds["project"].get("task") == "keypoint":
            out["keypoints"] = self.keypoint_stats(dataset_id)
        ready = self.readiness(dataset_id, ds["project"]["task"])
        if ready is not None:
            out["readiness"] = ready
        return out

    def readiness(self, dataset_id: int, task: str) -> dict[str, Any] | None:
        """What a snapshot of a text, anomaly, panoptic or video object dataset uses, and what is missing:
        ``{unit, used, total, rows: [{key, count, example item}], classes: [{name, count}], ...}``."""
        fn = {"ocr": self.text_readiness, "anomaly": self.anomaly_readiness, "panoptic": self.panoptic_readiness,
              "vos": self.vos_readiness}.get(task)
        return fn(dataset_id) if fn else None

    def classification_stats(self, dataset_id: int, examples: int = 20) -> dict[str, Any]:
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
        ds = self.get_dataset(dataset_id)
        classes, stills = ds["project"]["tags"], ds["project"]["task"] != "video"
        counts = {"total": 0, "labeled": 0, "unlabeled": 0, "pending": 0, "multiple": 0, "not_done": 0, "videos": 0,
                  "segments": 0}
        per_class: Counter[int] = Counter()
        ex: dict[str, list[int]] = {k: [] for k in ("unlabeled", "pending", "multiple", "not_done", "videos")}

        def note(kind: str, item_id: int) -> None:
            counts[kind] += 1
            if len(ex[kind]) < examples:
                ex[kind].append(item_id)

        known = {c["id"] for c in classes}  # tags of a class removed from the project no longer count
        for it, anns in self.iter_annotations(dataset_id, include_pending=True):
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

    def checks(self, dataset_id: int, min_size: float = 4.0, dup_iou: float = 0.9,
               limit: int = 1000) -> dict[str, Any]:
        """Automatic checks: tiny boxes, boxes outside the image, near-duplicates, unknown labels,
        finished images that still hold pending predictions."""
        ds = self.get_dataset(dataset_id)
        labels = {lb["id"] for lb in ds["project"]["labels"]}
        tags = {t["id"] for t in ds["project"]["tags"]}
        video_masks = ds["project"]["task"] == "vos"  # an object is a number, not a label
        issues: list[dict[str, Any]] = []
        totals: Counter[str] = Counter()

        def add(kind: str, it: dict[str, Any], ann: dict[str, Any] | None = None, **extra: Any) -> None:
            totals[kind] += 1
            if len(issues) < limit:
                issues.append({"kind": kind, "item_id": it["id"], "item": it["name"],
                               "annotation_id": ann["id"] if ann else None, **extra})

        for it, anns in self.iter_annotations(dataset_id, include_pending=True):
            groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}  # only boxes of one can be duplicates
            for a in anns:
                known = tags if a["shape_type"] == "tag" else labels
                if a["label_id"] not in known and not video_masks:
                    add("unknown_label", it, a, label_id=a["label_id"])
                box = shape_box(a)
                if box is None or is_outside(a):
                    continue
                x, y, w, h = box
                if a["status"] == "pending":
                    continue
                if w < min_size or h < min_size:
                    add("tiny", it, a, size=[round(w, 1), round(h, 1)])
                if a["shape_type"] == "rotated_box":  # its corners may stick out of the image, its middle may not
                    (x, y), w, h = a["geometry"][:2], 0, 0
                if it["width"] and (x < -1 or y < -1 or x + w > it["width"] + 1 or y + h > it["height"] + 1):
                    add("out_of_bounds", it, a)
                groups.setdefault((a.get("frame", 0), a["label_id"], a["shape_type"]), []).append(dict(a, box=box))
            for boxes in groups.values():
                for i, a in enumerate(boxes):
                    for b in boxes[i + 1:]:
                        if box_iou(a["box"], b["box"]) >= dup_iou:
                            add("duplicate", it, b, other=a["id"])
            if it["status"] in DONE and it["n_pending"]:
                add("pending_in_done", it, count=it["n_pending"])
        return {"totals": dict(totals), "issues": issues, "truncated": sum(totals.values()) > len(issues)}

    # ------------------------------------------------------------------ snapshots
    def frame_path(self, item: dict[str, Any], frame: int) -> Path:
        """A video frame as a JPEG file (extracted once, then reused)."""
        import cv2

        from cvlib.imageio import imwrite_atomic

        src = Path(item["path"])
        dest = self.files_dir / "frames" / f"{item['id']:06d}-{cache_key(src)}" / f"{frame:06d}.jpg"
        if not dest.exists():
            img = READER.read(src, frame)
            if img is None:
                raise ValueError(f"cannot read frame {frame} of {item['name']}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not imwrite_atomic(dest, img, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"cannot write {dest}")
        return dest

    def coco(self, dataset_id: int, statuses: Sequence[str] | None = DONE, include_pending: bool = False,
             item_ids: set[int] | None = None, absolute: bool = True, frame_step: int = 1) -> dict[str, Any]:
        """The dataset as a COCO dict (category ids = label ids). cvlib's extra fields ride along.

        A video becomes one image per exported frame (keyframes and every ``frame_step``-th frame its
        tracks cover), with interpolated boxes. With ``absolute`` the frames are extracted to JPEG files
        and referenced by path; otherwise they are named ``<video name>/<frame>.jpg``."""
        project = self.get_dataset(dataset_id)["project"]
        images: list[dict[str, Any]] = []
        annotations: list[dict[str, Any]] = []

        known = {lb["id"] for lb in project["labels"]}

        def add_box(a: dict[str, Any], image_id: int) -> None:
            box = shape_box(a)
            if box is None or a["label_id"] not in known:  # boxes of a removed label (Checks lists them)
                return
            seg = {"segmentation": [list(a["geometry"])]} if a["shape_type"] == "polygon" else {}
            if a["shape_type"] == "rotated_box":
                corners = [round(float(v), 2) for v in box_corners(a["geometry"]).reshape(-1)]
                seg = {"obb": normal_box(a["geometry"]), "segmentation": [corners]}
                if project["task"] == "ocr":
                    seg["obb"] = list(a["geometry"])  # its width is the reading direction
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": a["label_id"],
                                "bbox": box, "area": shape_area(a),
                                "iscrowd": 0, **seg,
                                "attributes": {k: v for k, v in a["attributes"].items() if not k.startswith("_")},
                                "source": a["source"], "reviewed": a["status"] == "accepted",
                                "score": a["confidence"], "created_by": a["created_by"], "updated_at": a["updated_at"],
                                **({"track_id": a["track_id"]} if a.get("track_id") is not None else {})})

        for it, anns in self.iter_annotations(dataset_id, statuses, include_pending):
            if item_ids is not None and it["id"] not in item_ids:
                continue
            tags = [a["label_id"] for a in anns if a["shape_type"] == "tag"]
            if it["kind"] != "video":
                images.append({"id": it["id"], "file_name": it["path"] if absolute else it["name"],
                               "width": it["width"], "height": it["height"], "status": it["status"], "tags": tags})
                for a in anns:
                    add_box(a, it["id"])
                continue
            by_track = tracks(anns)
            for f in annotated_frames(anns, it["frames"], frame_step):
                image_id = VIDEO_IMAGE_ID + it["id"] * 10**7 + f
                name = str(self.frame_path(it, f)) if absolute else f"{it['name']}/{f:06d}.jpg"
                images.append({"id": image_id, "file_name": name, "width": it["width"], "height": it["height"],
                               "status": it["status"], "tags": tags, "video": it["name"], "frame": f,
                               "item_id": it["id"]})
                for a in shapes_at(anns, f, by_track):
                    add_box(a, image_id)
        return {"info": {"description": project["name"], "date_created": time.strftime("%Y-%m-%d %H:%M:%S")},
                "categories": [{"id": lb["id"], "name": lb["name"]} for lb in project["labels"]],
                "tags": project["tags"], "images": images, "annotations": annotations}

    def snapshot(self, dataset_id: int, name: str | None = None, val_fraction: float = 0.2,
                 seed: int = 0, frame_step: int = 5, include_partial: bool = False, test_fraction: float = 0.0,
                 group_by: str = "", also: Sequence[int] = ()) -> dict[str, Any]:
        """Freeze the finished items into ``train.json`` / ``val.json`` (absolute paths; ``img_dir`` "/" keeps them).

        ``include_partial`` (semantic segmentation only) also takes images that are not marked done but have
        labelled pixels; their unlabelled pixels are ignored in training. With ``test_fraction``, or items
        fixed for the test, a ``test.json`` is written that no training reads. Who lands where:
        :func:`~cvlib.annotate.snapshot.divide`. The snapshot belongs to ``dataset_id``; ``also`` names further datasets
        of the project that go into it (:meth:`across`)."""
        if others := [i for i in dict.fromkeys(also) if i != dataset_id]:
            snap = self.across(dataset_id, others).snapshot(dataset_id, name, val_fraction, seed, frame_step,
                                                            include_partial, test_fraction, group_by)
            with self.Session.begin() as s:
                row = s.get(Snapshot, snap["id"])
                row.counts = {**row.counts, "datasets": [dataset_id, *others]}
                return row.to_dict()
        plan = SplitPlan(val_fraction, test_fraction, seed, group_by)
        task = self.get_dataset(dataset_id)["project"].get("task")
        if task in CLASS_TASKS:
            return self._classification_snapshot(dataset_id, name, plan)
        if task == "semantic_seg":
            return self._segmentation_snapshot(dataset_id, name, plan, include_partial)
        if task == "keypoint":
            return self._keypoint_snapshot(dataset_id, name, plan)
        if task == "action":
            return self._action_snapshot(dataset_id, name, plan)
        other = {"ocr": self._text_snapshot, "anomaly": self._anomaly_snapshot, "panoptic": self._panoptic_snapshot,
                 "vos": self._vos_snapshot}.get(task)
        if other:
            return other(dataset_id, name, plan)
        full = self.coco(dataset_id, frame_step=frame_step)
        # frames of one video stay in the same split, or val would hold near-copies of training frames
        group = {im["id"]: im.get("item_id", im["id"]) for im in full["images"]}
        groups = list(dict.fromkeys(group.values()))
        if not groups:
            raise ValueError("no finished items: mark images as done before taking a snapshot")
        held = divide(self.Session, dataset_id, groups, plan).of(group)

        def build(keep: Callable[[int], bool], _: Path, part_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
            part = coco_part(full, keep)
            return part, {"images": len(part["images"]), "boxes": len(part["annotations"]),
                          "polygons": sum(1 for a in part["annotations"] if a.get("segmentation"))}

        return write_snapshot(self.Session, self.files_dir, dataset_id, name, plan, held, build)

    def classification_coco(self, dataset_id: int) -> dict[str, Any]:
        """The usable images of a classification dataset (see :meth:`classification_stats`) as a classification
        file: categories are the project's classes (tag ids), one annotation per image. In the file of a video
        classification dataset (``"task": "video"``) ``images`` lists the videos, and a labelled segment is an
        annotation with ``"segment": [first frame, last frame]``."""
        ds = self.get_dataset(dataset_id)
        task = ds["project"]["task"]
        classes = ds["project"]["tags"]
        known = {c["id"] for c in classes}
        images, annotations = [], []
        for it, anns in self.iter_annotations(dataset_id, DONE):
            tags = [a for a in anns if a["shape_type"] == "tag" and a["label_id"] in known]
            accepted, cut = {a["label_id"] for a in tags}, [a for a in tags if segment_of(a)]
            if (it["kind"] == "video") != (task == "video") or not (cut or len(accepted) == 1):
                continue  # same rule as classification_stats
            images.append({"id": it["id"], "file_name": it["path"], "width": it["width"], "height": it["height"],
                           "status": it["status"]})
            for a in sorted(cut, key=lambda a: a["geometry"]) or tags[:1]:
                annotations.append({"id": len(annotations) + 1, "image_id": it["id"], "category_id": a["label_id"],
                                    **({"segment": list(segment_of(a))} if cut else {})})
        return {"task": task, "info": {"description": ds["project"]["name"]},
                "categories": [{"id": c["id"], "name": c["name"]} for c in classes],
                "images": images, "annotations": annotations}

    def _classification_snapshot(self, dataset_id: int, name: str | None, plan: SplitPlan) -> dict[str, Any]:
        """Stratified split: each class gives ``val_fraction`` of its images (at least one when it has two)."""
        stats = self.classification_stats(dataset_id)
        full = self.classification_coco(dataset_id)
        if not full["categories"]:
            raise ValueError("the project has no classes: add classes before taking a snapshot")
        if len(full["categories"]) < 2:
            raise ValueError("a classifier needs at least two classes")
        if not full["images"]:
            c = stats["counts"]
            raise ValueError(f"no {FILE_KIND.get(full['task'], 'image')} is ready: {c['unlabeled']} have no accepted "
                             f"class ({c['pending']} with pending predictions), {c['not_done']} are not marked done, "
                             f"{c['multiple']} have several classes")
        # videos with labelled segments, usually of several classes, give their share together; none is cut in two
        of = {a["image_id"]: 0 if "segment" in a else a["category_id"] for a in full["annotations"]}
        held = divide(self.Session, dataset_id, sorted(of), plan, of)
        names = {c["id"]: c["name"] for c in full["categories"]}

        def build(keep: Callable[[int], bool], _: Path, part_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
            part = coco_part(full, keep)
            per = Counter(a["category_id"] for a in part["annotations"])
            cut = {"segments": n} if (n := sum("segment" in a for a in part["annotations"])) else {}
            return part, {"images": len(part["images"]), **cut,
                          "per_class": {n: per.get(c, 0) for c, n in names.items()}}

        counts = {"task": full["task"], "skipped": {k: v for k, v in stats["counts"].items()
                                                  if k not in ("total", "labeled", "segments")}}
        return write_snapshot(self.Session, self.files_dir, dataset_id, name, plan, held, build, counts)

    def training_name(self, snapshot_id: int, recipe: str | Path) -> str:
        """Name of a training job on a snapshot that got none: the project and the recipe."""
        with self.Session() as s:
            snap = s.get(Snapshot, snapshot_id)
            if snap is None:
                raise KeyError(f"no snapshot {snapshot_id}")
            project = self._project(s, self._dataset(s, snap.dataset_id).project_id).name
        return f"{project} {Path(recipe).stem}"[:200]

    def snapshot_counts(self, snapshot_id: int) -> dict[str, Any]:
        with self.Session() as s:
            snap = s.get(Snapshot, snapshot_id)
            if snap is None:
                raise KeyError(f"no snapshot {snapshot_id}")
            return dict(snap.counts or {})

    def snapshot_overrides(self, snapshot_id: int) -> list[str]:
        """Recipe ``--set`` entries that train on a snapshot."""
        with self.Session() as s:
            snap = s.get(Snapshot, snapshot_id)
            if snap is None:
                raise KeyError(f"no snapshot {snapshot_id}")
            project = self._project(s, self._dataset(s, snap.dataset_id).project_id)
            n = len(project.tags if project.task in CLASS_TASKS else project.labels)
        p = Path(snap.path)
        other = {"ocr": self._text_overrides, "anomaly": self._anomaly_overrides, "panoptic": self._panoptic_overrides,
                 "vos": self._vos_overrides}.get((snap.counts or {}).get("task", ""))
        if other:
            return other(p)
        if (snap.counts or {}).get("task") == "keypoint":  # the skeleton frozen with the snapshot
            cats = json.loads((p / "train.json").read_text(encoding="utf-8"))["categories"]
            # num_classes too: a detector trained on the instance boxes (keypoint heads ignore it) records its
            # class count in the job, so pipelines and pre-labelling build the same head
            return [f"data.train.ann_file={(p / 'train.json').as_posix()}", "data.train.img_dir=/",
                    f"data.val.ann_file={(p / 'val.json').as_posix()}", "data.val.img_dir=/",
                    f"num_keypoints={len(cats[0]['keypoints'])}", f"num_classes={len(cats)}"]
        if (snap.counts or {}).get("task") == "action":
            data = json.loads((p / "train.json").read_text(encoding="utf-8"))
            return [f"data.train.ann_file={(p / 'train.json').as_posix()}",
                    f"data.val.ann_file={(p / 'val.json').as_posix()}",
                    f"num_keypoints={len(data['skeleton']['keypoints'])}", f"num_classes={len(data['categories'])}"]
        if (snap.counts or {}).get("task") in (*CLASS_TASKS, "semantic_seg"):  # classes frozen with the snapshot
            n = len(json.loads((p / "train.json").read_text(encoding="utf-8"))["categories"])
            folders = ["data.train.root=null", "data.val.root=null"]  # which a recipe of a published dataset may name
        else:
            folders = []
        return [*folders, f"data.train.ann_file={(p / 'train.json').as_posix()}", "data.train.img_dir=/",
                f"data.val.ann_file={(p / 'val.json').as_posix()}", "data.val.img_dir=/", f"num_classes={n}"]

    # ------------------------------------------------------------------ helpers
    def _drop_files(self, item_ids: list[int]) -> None:
        self.drop_masks(item_ids)
        self.drop_frame_masks(item_ids)
        self.drop_answers(item_ids)

    @staticmethod
    def _project(s: Session, project_id: int) -> Project:
        p = s.get(Project, project_id)
        if p is None:
            raise KeyError(f"no project {project_id}")
        return p

    @staticmethod
    def _dataset(s: Session, dataset_id: int) -> Dataset:
        d = s.get(Dataset, dataset_id)
        if d is None:
            raise KeyError(f"no dataset {dataset_id}")
        return d

    @staticmethod
    def _item(s: Session, item_id: int) -> Item:
        it = s.get(Item, item_id)
        if it is None:
            raise KeyError(f"no item {item_id}")
        return it

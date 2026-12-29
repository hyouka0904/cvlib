"""2D keypoints in the annotation store: skeleton projects, keypoint instances, readiness, snapshots, COCO
keypoints export / import and per-point pre-labelling.

**Project.** A keypoint project (task ``keypoint``) has exactly one label (the object category, e.g. ``person``)
that carries its ``skeleton``: ``{"keypoints": [names in order], "edges": [[i, j], ...], "flip_pairs":
[[left, right], ...], "sigmas": [...] | null}`` (0-based, see :class:`cvlib.data.keypoints.Skeleton`).

**Instance.** One annotation per object: ``shape_type "keypoints"``, ``geometry`` = its box ``[x, y, w, h]``
(continuous pixel coordinates, like every box) and ``attributes``:

* ``keypoints``: flat ``[x1, y1, v1, ..., xK, yK, vK]`` in skeleton order, COCO visibility ``v`` (0 not labelled,
  1 occluded with coordinates, 2 visible); ``v = 0`` points have coordinates 0.
* ``kp_state``: per point ``""`` (confirmed: drawn by hand, imported or an accepted prediction), ``"manual"``
  (a prediction the user moved: confirmed), ``"pending"`` (a model prediction waiting for review) or
  ``"rejected"`` (a prediction the user rejected: the point stays unlabelled and pre-labelling leaves it alone).
* ``kp_conf``: per point the model's confidence (heatmap peak, 0..1) or ``null``; kept apart from visibility.

Pending points never reach training, snapshots or exports (unless asked). Pre-labelling writes only points
that are unlabelled and not rejected, or still pending: confirmed and corrected points survive every rerun.
``n_pending`` of an item counts its instances with pending points.

**Videos** hold instances per frame and Track ID, see :mod:`cvlib.annotate.posevideo`.

**Editing the skeleton** of a project that has instances keeps the stored points' meaning: renaming points,
appending new ones (existing instances get them as unlabelled), and changing edges, flip pairs or sigmas are
allowed; removing or reordering points is refused with the exact difference.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from cvlib.annotate.db import DONE, Annotation, Dataset, Item, Project
from cvlib.annotate.label_task import Labels, LabelTask, Statuses, with_ids
from cvlib.annotate.snapshot import SplitPlan, coco_part, divide, write_snapshot
from cvlib.annotate.video import is_outside
from cvlib.data.keypoints import TEMPLATES, Skeleton, SkeletonError, compare_skeletons

if TYPE_CHECKING:
    from cvlib.annotate.store import AnnotationStore

KP_STATES = ("", "manual", "pending", "rejected")


def project_skeleton(project: dict[str, Any]) -> Skeleton:
    labels = project.get("labels") or []
    if not labels or not labels[0].get("skeleton"):
        raise SkeletonError("the keypoint project has no skeleton: define its keypoints first")
    return Skeleton.from_any({**labels[0]["skeleton"], "name": labels[0]["skeleton"].get("name") or labels[0]["name"]})


def normalise_labels(labels: list[dict[str, Any]], skeleton: Any = None) -> list[dict[str, Any]]:
    """Exactly one category with a valid skeleton (from its ``skeleton``, its ``template`` or ``skeleton``)."""
    if len(labels) > 1:
        raise ValueError("a keypoint project has one object category with one skeleton (v1); found "
                         f"{len(labels)}: {', '.join(str(lb.get('name')) for lb in labels)}")
    lb = dict(labels[0]) if labels else {}
    sk = lb.get("skeleton") or skeleton
    if isinstance(sk, str) or lb.get("template"):
        name = lb.pop("template", None) or sk
        if name not in TEMPLATES:
            raise ValueError(f"unknown skeleton template {name!r}; templates: {', '.join(TEMPLATES)}")
        sk = TEMPLATES[name]
    if not sk:
        raise ValueError("a keypoint project needs a skeleton: pick a template (" + ", ".join(TEMPLATES) +
                         ") or list the keypoints")
    s = Skeleton.from_any(sk)
    lb["name"] = (lb.get("name") or s.name or "object").strip() or "object"
    d = s.to_dict()
    d["name"] = lb["name"]
    lb["skeleton"] = d
    return [lb]


def check_skeleton_edit(old: Skeleton, new: Skeleton) -> list[str]:
    """Errors when a project with instances would change the meaning of stored points."""
    errors = []
    for i, n in enumerate(old.keypoints):
        if n in new.keypoints and new.keypoints.index(n) != i:
            errors.append(f"'{n}' would move from #{i} to #{new.keypoints.index(n)}")
    if new.num_keypoints < old.num_keypoints:
        gone = [n for n in old.keypoints[new.num_keypoints:]]
        errors.append(f"{', '.join(gone)} would be removed")
    if errors:
        return ["the project has labelled instances whose points are stored in skeleton order: "
                + "; ".join(errors) + ". Rename points, append new ones at the end or change edges / flip pairs "
                "instead (or export, start a new project and import)"]
    return []


# COCO image ids of video frames: VIDEO_IMAGE_ID + item_id * 10**7 + frame
VIDEO_IMAGE_ID = 1 << 40


def blank_instance(k: int) -> dict[str, Any]:
    return {"keypoints": [0.0] * (3 * k), "kp_state": [""] * k, "kp_conf": [None] * k}


def normalise_instance(attrs: dict[str, Any], k: int, width: int = 0, height: int = 0) -> dict[str, Any]:
    """Validate a keypoint instance's attributes (raises ValueError) and return them cleaned up."""
    a = dict(attrs or {})
    vals = a.get("keypoints")
    if vals is None:
        vals = [0.0] * (3 * k)
    if len(vals) != 3 * k:
        raise ValueError(f"an instance has {len(vals) // 3 if len(vals) % 3 == 0 else len(vals) / 3:g} keypoints "
                         f"but the skeleton has {k} (keypoints is a flat [x, y, v] list in skeleton order)")
    out = []
    for i in range(k):
        v = vals[3 * i + 2]
        if isinstance(v, bool) or v not in (0, 1, 2):
            raise ValueError(f"keypoint #{i} has visibility {v!r}; use 0 (not labelled), 1 (occluded) or 2 (visible)")
        v = int(v)
        if v == 0:  # not labelled: its coordinates mean nothing (COCO writes 0, some tools null)
            out += [0.0, 0.0, 0]
            continue
        try:
            x, y = float(vals[3 * i]), float(vals[3 * i + 1])
        except (TypeError, ValueError):
            raise ValueError(f"keypoint #{i} has coordinates {vals[3 * i]!r}, {vals[3 * i + 1]!r}; "
                             "a labelled point needs numbers") from None
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"keypoint #{i} has a non-finite coordinate")
        out += [round(x, 3), round(y, 3), v]
    state = list(a.get("kp_state") or [""] * k)
    conf = list(a.get("kp_conf") or [None] * k)
    if len(state) != k or len(conf) != k:
        raise ValueError(f"kp_state and kp_conf need one entry per keypoint ({k})")
    for i, st in enumerate(state):
        if st not in KP_STATES:
            raise ValueError(f"keypoint #{i} has state {st!r}; states: confirmed '', manual, pending, rejected")
        if st == "pending" and out[3 * i + 2] == 0:
            state[i] = ""  # a pending point without coordinates is nothing to review
    try:
        conf = [None if c is None or not math.isfinite(float(c)) else round(min(max(float(c), 0.0), 1.0), 4)
                for c in conf]
    except (TypeError, ValueError):
        raise ValueError("kp_conf holds a confidence that is not a number") from None
    a.update(keypoints=out, kp_state=state, kp_conf=conf)
    return a


def confirmed_keypoints(attrs: dict[str, Any], k: int, include_pending: bool = False) -> list[float]:
    """COCO flat keypoints of the points that count (confirmed; pending too with ``include_pending``)."""
    vals = list(attrs.get("keypoints") or [])
    if len(vals) != 3 * k:
        return []
    state = list(attrs.get("kp_state") or [""] * k)
    out = []
    for i in range(k):
        st = state[i] if i < len(state) else ""
        keep = vals[3 * i + 2] > 0 and (st in ("", "manual") or (include_pending and st == "pending"))
        out += [float(vals[3 * i]), float(vals[3 * i + 1]), int(vals[3 * i + 2])] if keep else [0.0, 0.0, 0]
    return out


def has_pending(attrs: dict[str, Any]) -> bool:
    return "pending" in (attrs.get("kp_state") or [])


class KeypointStore:
    """Mixin of :class:`cvlib.annotate.store.AnnotationStore`."""

    # ------------------------------------------------------------------ readiness
    # ------------------------------------------------------------------ COCO keypoints
    # ------------------------------------------------------------------ snapshot
    # ------------------------------------------------------------------ pending points
    def resolve_keypoint_pending(self, dataset_id: int, accept: bool, min_confidence: float = 0.0,
                                 item_ids: list[int] | None = None) -> int:
        """Accept (confirm) or reject the pending points of a dataset at or above ``min_confidence``;
        returns the number of points changed."""
        n = 0
        for it, anns in list(self.iter_annotations(dataset_id, include_pending=True)):  # type: ignore
            if (item_ids is not None and it["id"] not in item_ids) or not it["n_pending"]:
                continue
            changed = False
            for a in anns:
                attrs = a.get("attributes") or {}
                if a["shape_type"] != "keypoints" or not has_pending(attrs):
                    continue
                state, conf, kps = list(attrs["kp_state"]), list(attrs.get("kp_conf") or []), list(attrs["keypoints"])
                for i, st in enumerate(state):
                    c = conf[i] if i < len(conf) else None
                    if st != "pending" or (c is not None and c < min_confidence):
                        continue
                    if accept:
                        state[i] = ""
                    else:
                        state[i] = "rejected"
                        kps[3 * i:3 * i + 3] = [0.0, 0.0, 0]
                    n += 1
                    changed = True
                a["attributes"] = {**attrs, "kp_state": state, "keypoints": kps}
            if changed:
                self.save_annotations(it["id"], anns)  # type: ignore[attr-defined]
        return n


class Keypoints(LabelTask):
    report = "keypoints"

    def labels(self, labels: Iterable[dict[str, Any]], floor: int = 0, skeleton: Any = None) -> Labels:
        named = with_ids(labels, colours=True, floor=floor)
        return with_ids(normalise_labels(named, skeleton), colours=True, floor=floor)

    def edited(self, store: AnnotationStore, s: Session, project: Project, labels: Labels, floor: int) -> Labels:
        """Validate a skeleton edit; pad stored instances with the appended points."""
        new = normalise_labels(labels)
        if project.labels and project.labels[0].get("skeleton"):
            if new[0].get("id") is None:
                new[0]["id"] = project.labels[0]["id"]
            old_sk = project_skeleton({"labels": project.labels})
            new_sk = project_skeleton({"labels": new})
            rows = list(s.scalars(select(Annotation).join(Item, Item.id == Annotation.item_id)
                                  .join(Dataset, Dataset.id == Item.dataset_id)
                                  .where(Dataset.project_id == project.id, Annotation.shape_type == "keypoints")))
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
        return with_ids(new, colours=True, floor=floor)

    def check_shape(self, shape: str) -> None:
        if shape not in ("keypoints", "tag"):
            raise ValueError("a keypoint project labels instances: a box with the skeleton's keypoints "
                             "(shape keypoints), no plain boxes or polygons")

    def complete(self, labels: Labels, it: Item, rows: Sequence[Annotation]) -> None:
        shapes = [r for r in rows if r.shape_type == "keypoints"]
        k = project_skeleton({"labels": labels}).num_keypoints if shapes else 0
        for r in shapes:
            r.attributes = normalise_instance(r.attributes, k)

    def resolve(self, store: AnnotationStore, dataset_id: int, accept: bool, min_confidence: float = 0.0,
                label_ids: Sequence[int] | None = None, item_ids: list[int] | None = None) -> int:
        return store.resolve_keypoint_pending(dataset_id, accept, min_confidence, item_ids)

    def overrides(self, folder: Path, classes: int) -> list[str]:
        cats = json.loads((folder / "train.json").read_text(encoding="utf-8"))["categories"]
        # num_classes too: a detector trained on the instance boxes (keypoint heads ignore it) records its class count
        # in the job, so pipelines and pre-labelling build the same head
        *files, n = super().overrides(folder, len(cats))
        return [*files, f"num_keypoints={len(cats[0]['keypoints'])}", n]

    def export(self, store: AnnotationStore, dataset_id: int, fmt: str, statuses: Statuses, include_pending: bool,
               frame_step: int) -> tuple[bytes, str]:
        from cvlib.annotate.formats import pack, video_frames

        if fmt == "pose":
            lines, meta = store.pose_tracks(dataset_id, statuses, include_pending)
            return pack({"poses.jsonl": "".join(line + "\n" for line in lines),
                         "poses.meta.json": json.dumps(meta, indent=1)}), "poses.zip"
        if fmt != "coco":
            raise ValueError("a keypoint project exports COCO keypoints (format coco) and, for videos, pose tracks "
                             "(format pose); YOLO, VOC and MOT hold boxes only")
        data = self.coco(store, dataset_id, statuses, include_pending, absolute=False, usable_only=False)
        cat = re.sub(r"[^\w-]+", "_", str(data["categories"][0]["name"])).strip("_") or "object"
        text = json.dumps(data, indent=1)
        frames = video_frames(store, data)
        if frames:
            return pack({f"{cat}_keypoints.json": text, **frames}), f"{cat}_keypoints.zip"
        return text.encode(), f"{cat}_keypoints.json"  # COCO's naming: person_keypoints

    def files(self, fmt: str) -> str:
        return "COCO keypoints file"

    def read(self, store: AnnotationStore, dataset_id: int, fmt: str, files: dict[str, bytes], mode: str,
             status: str | None, progress: Callable[[int], None] | None, polygons: bool) -> dict[str, Any]:
        from cvlib.annotate.formats import with_pictures

        if fmt != "coco":
            raise ValueError("a keypoint project imports COCO keypoints (format coco: a category listing the "
                             "keypoints and skeleton, annotations with bbox and keypoints)")
        match, added = with_pictures(store, dataset_id, files)
        return {**self._read(store, dataset_id, files, mode, status, progress, match), "added": added}

    def _pictures(self, store: AnnotationStore, dataset_id: int, statuses: Statuses = None
                 ) -> Iterator[tuple[dict[str, Any], int | None, list[dict[str, Any]]]]:
        """``(item, frame, instances)`` for every image (frame None) and every video frame that holds an instance."""
        for it, anns in store.iter_annotations(dataset_id, statuses, include_pending=True):
            shapes = [a for a in anns if a["shape_type"] == "keypoints" and not is_outside(a)]
            if it["kind"] != "video":
                yield it, None, shapes
                continue
            frames: dict[int, list[dict[str, Any]]] = {}
            for a in shapes:
                frames.setdefault(int(a["frame"]), []).append(a)
            for f in sorted(frames):
                yield it, f, frames[f]

    def readiness(self, store: AnnotationStore, dataset_id: int, examples: int = 20) -> dict[str, Any]:
        """Which instances a snapshot uses, and how each other one is handled.

        Items: ``videos`` (their labelled frames count like images; ``frames`` is their number), ``not_done`` (left
        out until marked done / reviewed). Instances of finished images: ``usable`` (a box and at least one confirmed
        point), ``no_box`` (left out), ``no_keypoints`` (box only: left out; pre-labelling can fill it),
        ``pending_only`` (only unreviewed predictions: left out until accepted), ``wrong_length`` (point count
        other than the skeleton's: left out), ``other_label`` (an instance of a removed category: left out),
        ``pending_points`` (points still waiting for review; they never count)."""
        ds = store.get_dataset(dataset_id)
        project = ds["project"]
        sk = project_skeleton(project)
        k = sk.num_keypoints
        label_id = project["labels"][0]["id"]
        items = {"total": 0, "done": 0, "not_done": 0, "videos": 0, "frames": 0, "with_instances": 0}
        inst = {"total": 0, "usable": 0, "no_box": 0, "no_keypoints": 0, "pending_only": 0, "wrong_length": 0,
                "other_label": 0, "pending_points": 0, "rejected_points": 0}
        ex: dict[str, list[int]] = {key: [] for key in ("videos", "not_done", "no_box", "no_keypoints",
                                                        "pending_only", "wrong_length", "other_label")}
        per_kp = [{"index": i, "name": n, "visible": 0, "occluded": 0, "unlabelled": 0, "pending": 0}
                  for i, n in enumerate(sk.keypoints)]

        def note(kind: str, item_id: int, counter: dict[str, int]) -> None:
            counter[kind] += 1
            if len(ex[kind]) < examples and item_id not in ex[kind]:
                ex[kind].append(item_id)

        for it, _ in store.iter_annotations(dataset_id):
            items["total"] += 1
            done = it["status"] in DONE
            items["done" if done else "not_done"] += 1
            if not done and len(ex["not_done"]) < examples:
                ex["not_done"].append(it["id"])
            if it["kind"] == "video":
                note("videos", it["id"], items)
        for it, frame, shapes in self._pictures(store, dataset_id):
            done = it["status"] in DONE
            if shapes:
                items["with_instances"] += 1
                items["frames"] += frame is not None
            for a in shapes:
                attrs = a.get("attributes") or {}
                state = attrs.get("kp_state") or []
                inst["pending_points"] += state.count("pending")
                inst["rejected_points"] += state.count("rejected")
                if not done:
                    continue
                inst["total"] += 1
                if a["label_id"] != label_id:
                    note("other_label", it["id"], inst)
                    continue
                g = a.get("geometry") or []
                if len(g) != 4 or g[2] <= 0 or g[3] <= 0:
                    note("no_box", it["id"], inst)
                    continue
                if len(attrs.get("keypoints") or []) != 3 * k:
                    note("wrong_length", it["id"], inst)
                    continue
                kps = confirmed_keypoints(attrs, k)
                if not any(kps[2::3]):
                    note("pending_only" if "pending" in state else "no_keypoints", it["id"], inst)
                    continue
                inst["usable"] += 1
                for i in range(k):
                    v = kps[3 * i + 2]
                    per_kp[i]["visible" if v == 2 else "occluded" if v == 1 else "unlabelled"] += 1
                    if i < len(state) and state[i] == "pending":
                        per_kp[i]["pending"] += 1
        handling = {"videos": "their labelled frames are used", "not_done": "left out until marked done",
                    "no_box": "left out", "no_keypoints": "left out (box only; pre-labelling can fill it)",
                    "pending_only": "left out until its predicted points are accepted",
                    "wrong_length": "left out (point count differs from the skeleton)",
                    "other_label": "left out (category no longer in the project)",
                    "pending_points": "not used until accepted"}
        return {"skeleton": sk.to_dict(), "items": items, "instances": inst, "per_keypoint": per_kp,
                "examples": ex, "handling": handling,
                "empty_keypoints": [p["name"] for p in per_kp if not p["visible"] and not p["occluded"]]}

    def coco(self, store: AnnotationStore, dataset_id: int, statuses: Statuses = DONE,
             include_pending: bool = False,
             absolute: bool = True, usable_only: bool = True) -> dict[str, Any]:
        """A COCO keypoints file (``"task": "keypoint"``): one category with the skeleton (1-based edges and
        flip pairs), one annotation per instance (confirmed points; pending ones too with ``include_pending``).
        A video gives one image per labelled frame, ``<video name>/<frame>.jpg`` (extracted with ``absolute``), and
        its annotations carry their ``track_id``."""
        ds = store.get_dataset(dataset_id)
        project = ds["project"]
        sk = project_skeleton(project)
        k = sk.num_keypoints
        label = project["labels"][0]
        images, anns = [], []
        for it, frame, rows in self._pictures(store, dataset_id, statuses):
            image = {"id": it["id"], "file_name": it["path"] if absolute else it["name"],
                     "width": it["width"], "height": it["height"], "status": it["status"]}
            if frame is not None:
                image.update(id=VIDEO_IMAGE_ID + it["id"] * 10**7 + frame, file_name=f"{it['name']}/{frame:06d}.jpg",
                             video=it["name"], frame=frame, item_id=it["id"])
            before = len(anns)
            for a in rows:
                if a["label_id"] != label["id"]:
                    continue
                attrs = a.get("attributes") or {}
                kps = confirmed_keypoints(attrs, k, include_pending)
                g = [float(v) for v in a.get("geometry") or []]
                if usable_only and (len(g) != 4 or not kps or not any(kps[2::3])):
                    continue
                ann = {"id": len(anns) + 1, "image_id": image["id"], "category_id": label["id"], "iscrowd": 0,
                       "bbox": g, "area": g[2] * g[3] if len(g) == 4 else 0.0, "keypoints": kps,
                       "num_keypoints": int(sum(1 for v in kps[2::3] if v > 0))}
                if include_pending:
                    ann["kp_state"] = attrs.get("kp_state")
                    ann["kp_conf"] = attrs.get("kp_conf")
                if a["track_id"] is not None:
                    ann["track_id"] = a["track_id"]
                anns.append(ann)
            if frame is not None and usable_only and len(anns) == before:
                continue  # nothing usable: do not extract the frame
            if frame is not None and absolute:
                image["file_name"] = str(store.frame_path(it, frame))
            images.append(image)
        return {"task": "keypoint", "info": {"description": project["name"],
                                             "date_created": time.strftime("%Y-%m-%d %H:%M:%S")},
                "categories": [sk.to_category(label["id"], label["name"])], "images": images, "annotations": anns}

    def _read(self, store: AnnotationStore, dataset_id: int, files: dict[str, bytes], mode: str = "replace",
              status: str | None = "done", progress: Callable[[int], None] | None = None,
              match: Any = None) -> dict[str, Any]:
        """Import COCO keypoints files. The file's keypoint category must have the project's keypoints in the
        same order and the same flip pairs (else a ValueError names the difference); different drawn edges only
        warn. Annotations whose keypoint count differs are refused (file and annotation id named); annotations
        without a box are skipped and counted."""
        from cvlib.data.keypoints import keypoint_category

        if mode not in ("replace", "append"):
            raise ValueError("mode must be replace or append")
        project = store.get_dataset(dataset_id)["project"]
        sk = project_skeleton(project)
        k = sk.num_keypoints
        label_id = project["labels"][0]["id"]
        per_item: dict[int, list[dict[str, Any]]] = {}
        unmatched: list[str] = []
        warnings: list[str] = []
        skipped = {"no_box": 0, "crowd": 0, "other_category": 0}
        for fname, data in files.items():
            if not fname.lower().endswith(".json"):
                continue
            coco = json.loads(data)
            try:
                cat = keypoint_category(coco)
                file_sk = Skeleton.from_category(cat)
            except SkeletonError as e:
                raise ValueError(f"{fname}: {e}") from None
            errors, warns = compare_skeletons(sk, file_sk, "the project", fname)
            if errors:
                raise ValueError("; ".join(errors))
            warnings += warns
            by_image: dict[Any, list[dict[str, Any]]] = {}
            for a in coco.get("annotations") or []:
                if a.get("category_id") != cat["id"]:
                    skipped["other_category"] += 1
                    continue
                if a.get("iscrowd"):
                    skipped["crowd"] += 1
                    continue
                vals = a.get("keypoints") or []
                if len(vals) != 3 * k:
                    raise ValueError(f"{fname}: annotation {a.get('id')} has {len(vals)} keypoint values; the "
                                     f"skeleton needs {3 * k} ({k} x [x, y, v])")
                box = a.get("bbox") or []
                if len(box) != 4 or float(box[2]) <= 0 or float(box[3]) <= 0:
                    skipped["no_box"] += 1
                    continue
                by_image.setdefault(a["image_id"], []).append(a)
            for im in coco.get("images") or []:
                it, frame = match.file(im["file_name"]), 0
                p = PurePosixPath(im["file_name"].replace("\\", "/"))
                if it is None and p.stem.isdigit():  # <video name>/<frame>.jpg
                    it, frame = match.file(str(p.parent)), int(p.stem)
                    it = it if it and it["kind"] == "video" else None
                if it is None:
                    unmatched.append(im["file_name"])
                    continue
                rows = []
                for a in by_image.get(im["id"], []):
                    attrs = normalise_instance({"keypoints": a["keypoints"], "kp_state": a.get("kp_state"),
                                                "kp_conf": a.get("kp_conf")}, k)
                    rows.append({"shape_type": "keypoints", "geometry": [float(v) for v in a["bbox"]],
                                 "label_id": label_id, "attributes": attrs, "source": a.get("source", "import"),
                                 "confidence": a.get("score"), "frame": frame, "track_id": a.get("track_id")})
                per_item.setdefault(it["id"], []).extend(rows)
        n_rows = 0
        for n, (iid, rows) in enumerate(per_item.items()):
            if mode == "append":
                rows = store.get_annotations(iid) + rows
            store.save_annotations(iid, rows, status=status)
            n_rows += len(rows)
            if progress:
                progress(n + 1)
        return {"items": len(per_item), "annotations": n_rows, "unmatched": unmatched[:100],
                "unmatched_count": len(unmatched), "skipped": skipped, "warnings": warnings}

    def snapshot(self, store: AnnotationStore, dataset_id: int, name: str | None, plan: SplitPlan,
                 **_: Any) -> dict[str, Any]:
        stats = self.readiness(store, dataset_id)
        full = self.coco(store, dataset_id)
        used_images = sorted({a["image_id"] for a in full["annotations"]})
        # frames of one video stay in the same split, or val would hold near-copies of training frames
        group = {im["id"]: im.get("item_id", im["id"]) for im in full["images"]}
        if not used_images:
            i = stats["instances"]
            raise ValueError(f"no instance is ready: of {i['total']} instances on finished images, {i['no_box']} have "
                             f"no box, {i['no_keypoints']} no labelled point, {i['pending_only']} only unreviewed "
                             f"predictions; {stats['items']['not_done']} images are not marked done")
        used = set(used_images)
        full["images"] = [im for im in full["images"] if im["id"] in used]

        def build(keep: Callable[[int], bool], _: Path, part_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
            part = coco_part(full, keep)
            return part, {"images": len(part["images"]), "instances": len(part["annotations"]),
                          "keypoints": sum(a["num_keypoints"] for a in part["annotations"])}

        counts = {"task": "keypoint", "skeleton": stats["skeleton"],
                  "skipped": {key: v for key, v in stats["instances"].items() if key not in ("total", "usable")},
                  "not_done": stats["items"]["not_done"], "videos": stats["items"]["videos"]}
        held = divide(store.Session, dataset_id, list(dict.fromkeys(group[i] for i in used_images)),
                      plan).of({i: group[i] for i in used_images})
        return write_snapshot(store.Session, store.files_dir, dataset_id, name, plan, held, build,
                              counts)

"""Import and export of annotations: COCO JSON, YOLO txt, Pascal VOC XML (docs/en/features/annotation.md) and
MOTChallenge tracks for videos.

The internal format is COCO-like (see ``AnnotationStore.coco``); YOLO and VOC are
converted only at the boundary. Imports match files to existing items by their
name relative to the import root, then by bare file name.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import yaml

from cvlib.annotate.db import DONE
from cvlib.annotate.folders import add_pictures, same_pictures
from cvlib.annotate.label_task import Labels, LabelTask, Statuses
from cvlib.annotate.shapes import shape_box, turned_box
from cvlib.annotate.store import AnnotationStore
from cvlib.annotate.video import shapes_at, tracks
from cvlib.projects import EXPORT_FORMATS, TASK_FORMATS

Put = Callable[[dict[str, Any] | None, str, Labels], None]  # item (None: there is none), its name in the file, shapes
Reader = Callable[["AnnotationStore", int, dict[str, bytes], "Matcher", Put, bool], None]  # see import_shapes


# ---------------------------------------------------------------------- bundles
def read_bundle(path: str | Path) -> dict[str, bytes]:
    """Files of a zip, a folder or a single file as ``{relative posix path: bytes}``."""
    path = Path(path)
    if path.is_dir():
        return {f.relative_to(path).as_posix(): f.read_bytes() for f in sorted(path.rglob("*")) if f.is_file()}
    data = path.read_bytes()
    return bundle_from_bytes(data, path.name)


def bundle_from_bytes(data: bytes, name: str) -> dict[str, bytes]:
    if zipfile.is_zipfile(io.BytesIO(data)):
        out = {}
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for info in z.infolist():
                n = PurePosixPath(info.filename)
                if info.is_dir() or ".." in n.parts or n.is_absolute():
                    continue
                if info.file_size > 512 * 1024 * 1024:
                    raise ValueError(f"{info.filename} is too large")
                out[n.as_posix()] = z.read(info)
        return out
    return {name: data}


def pack(files: dict[str, str | bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(name, content)
    return buf.getvalue()


# ---------------------------------------------------------------------- export
def video_frames(store: AnnotationStore, coco: dict[str, Any]) -> dict[str, str | bytes]:
    """Video frames are not files the user has, so they travel in the archive under ``images/``."""
    frames: dict[str, str | bytes] = {}
    items: dict[int, dict[str, Any]] = {}
    for im in coco["images"]:
        if "video" in im:
            it = items.get(im["item_id"]) or items.setdefault(im["item_id"], store.get_item(im["item_id"]))
            frames[f"images/{im['file_name']}"] = store.frame_path(it, im["frame"]).read_bytes()
    return frames


def export(store: AnnotationStore, dataset_id: int, fmt: str, statuses: tuple[str, ...] | None = DONE,
           include_pending: bool = False, frame_step: int = 1) -> tuple[bytes, str]:
    """Returns ``(content, file name)``. COCO is one JSON file (a zip with the frames when the dataset
    holds videos); YOLO, VOC and MOT are zips; ``masks`` (semantic segmentation projects) is a zip of class-id
    PNGs, colour previews and ``classes.json``."""
    task = store.label_task(dataset_id)
    _check_format(task.name, fmt)
    return task.export(store, dataset_id, fmt, statuses, include_pending, frame_step)


def export_shapes(store: AnnotationStore, dataset_id: int, fmt: str, statuses: Statuses, include_pending: bool,
                  frame_step: int) -> tuple[bytes, str]:
    """The formats of boxes and polygons."""
    if fmt == "pose":
        raise ValueError("pose tracks (format pose) are exported from keypoint projects")
    if fmt == "mot":
        return _mot(store, dataset_id, statuses, include_pending), "mot.zip"
    coco = store.coco(dataset_id, statuses, include_pending, absolute=False, frame_step=frame_step)
    frames = video_frames(store, coco)
    if fmt == "coco":
        text = json.dumps(coco, indent=1)
        if frames:
            return pack({"annotations.json": text, **frames}), "coco.zip"
        return text.encode(), "annotations.json"
    by_image: dict[int, list[dict[str, Any]]] = {}
    for a in coco["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    cats = coco["categories"]
    if fmt == "dota":
        names = {c["id"]: re.sub(r"\s+", "-", c["name"].strip()) for c in cats}
        if len(set(names.values())) != len(names):
            raise ValueError("two labels have the same name in DOTA files, where a name has no spaces")
        return pack({str(PurePosixPath(im["file_name"]).with_suffix(".txt")): "".join(
            " ".join(f"{v:.1f}" for v in a["segmentation"][0])
            + f" {names[a['category_id']]} {int(bool(a['attributes'].get('difficult')))}\n"
            for a in by_image.get(im["id"], []) if a.get("segmentation")) for im in coco["images"]}), "dota.zip"
    if fmt == "yolo":
        index = {c["id"]: i for i, c in enumerate(cats)}
        names = ", ".join(json.dumps(c["name"]) for c in cats)
        data_yaml = ("# Ultralytics-style dataset file: point train / val at your image folders; labels/ mirrors them\n"
                     f"path: .\ntrain: images\nval: images\nnc: {len(cats)}\nnames: [{names}]\n")
        files: dict[str, str | bytes] = {"classes.txt": "\n".join(c["name"] for c in cats) + "\n",
                                         "data.yaml": data_yaml, **frames}
        for im in coco["images"]:
            w, h = max(im["width"], 1), max(im["height"], 1)
            lines = []
            for a in by_image.get(im["id"], []):
                x, y, bw, bh = a["bbox"]
                if a.get("obb"):  # YOLO OBB: the four corners
                    pts = a["segmentation"][0]
                    lines.append(f"{index[a['category_id']]} " + " ".join(
                        f"{v / (h if i % 2 else w):.6f}" for i, v in enumerate(pts)))
                    continue
                lines.append(f"{index[a['category_id']]} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} "
                             f"{bw / w:.6f} {bh / h:.6f}")
            files[f"labels/{PurePosixPath(im['file_name']).with_suffix('.txt')}"] = "\n".join(lines) + (
                "\n" if lines else "")
        return pack(files), "yolo.zip"
    if fmt == "voc":
        names = {c["id"]: c["name"] for c in cats}
        files = dict(frames)
        for im in coco["images"]:
            root = ET.Element("annotation")
            ET.SubElement(root, "filename").text = PurePosixPath(im["file_name"]).name
            size = ET.SubElement(root, "size")
            for k, v in (("width", im["width"]), ("height", im["height"]), ("depth", 3)):
                ET.SubElement(size, k).text = str(v)
            for a in by_image.get(im["id"], []):
                x, y, bw, bh = a["bbox"]
                obj = ET.SubElement(root, "object")
                ET.SubElement(obj, "name").text = names[a["category_id"]]
                ET.SubElement(obj, "difficult").text = "1" if a["attributes"].get("difficult") else "0"
                box = ET.SubElement(obj, "bndbox")
                for k, v in (("xmin", x), ("ymin", y), ("xmax", x + bw), ("ymax", y + bh)):
                    ET.SubElement(box, k).text = f"{v:.1f}"
            ET.indent(root)
            files[f"Annotations/{PurePosixPath(im['file_name']).with_suffix('.xml')}"] = ET.tostring(
                root, encoding="unicode")
        return pack(files), "voc.zip"
    raise ValueError(f"format must be one of {', '.join(EXPORT_FORMATS)}")


def _check_format(task: str, fmt: str) -> None:
    """Refuse a format that cannot hold what a project of ``task`` labels."""
    own = TASK_FORMATS.get(task)
    if own and fmt not in own:
        raise ValueError(f"a project of the task {task} exchanges {', '.join(own)}, not {fmt}")
    if not own and fmt in ("dota", "icdar", "mvtec", "davis", "folders", "masks"):
        task = next(t for t, f in TASK_FORMATS.items() if fmt in f)
        raise ValueError(f"the format {fmt} is for projects of the task {task}")


def _mot(store: AnnotationStore, dataset_id: int, statuses: tuple[str, ...] | None,
         include_pending: bool) -> bytes:
    """MOTChallenge ground truth, one sequence per video: ``<video>/gt/gt.txt`` with a line per box and
    frame (``frame,id,x,y,w,h,1,class,1``, frames from 1, interpolated boxes included), ``seqinfo.ini``,
    and ``labels.txt`` for the class numbers (project label order, from 1)."""
    project = store.get_dataset(dataset_id)["project"]
    cls = {lb["id"]: i + 1 for i, lb in enumerate(project["labels"])}
    files: dict[str, str | bytes] = {"labels.txt": "\n".join(lb["name"] for lb in project["labels"]) + "\n"}
    for it, anns in store.iter_annotations(dataset_id, statuses, include_pending):
        if it["kind"] != "video":
            continue
        by_track = tracks(anns)
        # boxes outside any track get ids of their own, after the track ids
        loose = iter(range(max(by_track, default=0) + 1, 1 << 31))
        loose_ids: dict[int, int] = {}
        lines = []
        for f in range(it["frames"]):
            for a in shapes_at(anns, f, by_track):
                box = shape_box(a)
                if box is None or a["label_id"] not in cls:  # a removed label
                    continue
                tid = a.get("track_id")
                if tid is None:
                    tid = loose_ids.setdefault(id(a), next(loose))
                x, y, w, h = box
                lines.append(f"{f + 1},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,{cls[a['label_id']]},1")
        name = stem = PurePosixPath(it["name"]).stem
        n = 1
        while f"{name}/gt/gt.txt" in files:  # clips of the same name in different folders
            n += 1
            name = f"{stem}-{n}"
        files[f"{name}/gt/gt.txt"] = "\n".join(lines) + ("\n" if lines else "")
        files[f"{name}/seqinfo.ini"] = (f"[Sequence]\nname={name}\nimDir=img1\nframeRate={it['fps'] or 25:g}\n"
                                        f"seqLength={it['frames']}\nimWidth={it['width']}\nimHeight={it['height']}\n"
                                        "imExt=.jpg\n")
    if len(files) == 1:
        raise ValueError("MOT export needs finished videos with tracks; this dataset has none")
    return pack(files)


# ---------------------------------------------------------------------- import
class Matcher:
    """Finds the item a file in an import refers to. An uploaded file may be called ``<8 hex digits>-<its name>``."""

    def __init__(self, store: AnnotationStore, dataset_id: int) -> None:
        self.by_name: dict[str, dict[str, Any]] = {}
        self.by_stem: dict[str, dict[str, Any]] = {}
        self.by_base: dict[str, dict[str, Any] | None] = {}
        self.by_base_stem: dict[str, dict[str, Any] | None] = {}
        for it, _ in store.iter_annotations(dataset_id, include_pending=False):
            p = PurePosixPath(it["name"])
            self.by_name[it["name"]] = it
            self.by_stem[str(p.with_suffix(""))] = it
            # a bare name that is not unique cannot be matched
            for table, key in ((self.by_base, p.name), (self.by_base_stem, p.stem)):
                table[key] = None if key in table else it
        self.ids = {it["id"]: it for it in self.by_name.values()}
        self.same: dict[str, int] = {}  # pictures of the import that are items, by their name in the import
        for table in (self.by_base, self.by_base_stem):
            short: dict[str, dict[str, Any] | None] = {}
            for key, found in table.items():
                if m := re.fullmatch(r"[0-9a-f]{8}-(.+)", key):
                    short[m[1]] = None if m[1] in short else found
            for key, found in short.items():  # the item that has the very name comes first
                table.setdefault(key, found)

    def file(self, name: str) -> dict[str, Any] | None:
        name = name.replace("\\", "/")
        return self.by_name.get(name) or self.by_base.get(PurePosixPath(name).name)

    def picture(self, name: str) -> dict[str, Any] | None:
        """The item of a picture that is part of the import."""
        return self.ids.get(self.same[name]) if name in self.same else self.file(name) or self.stem(name)

    def stem(self, rel: str) -> dict[str, Any] | None:
        """For label files: ``labels/a/b.txt`` matches item ``a/b.jpg`` or ``images/a/b.jpg`` (or ``b.jpg`` if
        unique)."""
        p = PurePosixPath(rel.replace("\\", "/")).with_suffix("")
        pictures = PurePosixPath(*("images" if x in ("labels", "labelTxt") else x for x in p.parts))
        for q in (p, pictures):
            for i in range(len(q.parts)):
                hit = self.by_stem.get(str(PurePosixPath(*q.parts[i:])))
                if hit:
                    return hit
        return self.by_base_stem.get(p.name)


def tags_by_name(store: AnnotationStore, dataset_id: int, names: list[str]) -> dict[str, int]:
    """Map class names to the project's tag ids, adding the classes it does not have yet."""
    project = store.get_dataset(dataset_id)["project"]
    tags = list(project["tags"])
    have = {t["name"]: t["id"] for t in tags}
    missing = [n for n in dict.fromkeys(names) if n not in have]
    if missing:
        tags = store.update_project(project["id"], tags=tags + [{"name": n} for n in missing])["tags"]
        have = {t["name"]: t["id"] for t in tags}
    return have


def labels_by_name(store: AnnotationStore, dataset_id: int, names: list[str]) -> dict[str, int]:
    """Map label names to ids, adding the ones the project does not have yet."""
    project = store.get_dataset(dataset_id)["project"]
    labels = list(project["labels"])
    have = {lb["name"]: lb["id"] for lb in labels}
    missing = [n for n in dict.fromkeys(names) if n not in have]
    if missing:
        labels += [{"name": n} for n in missing]
        labels = store.update_project(project["id"], labels=labels)["labels"]
        have = {lb["name"]: lb["id"] for lb in labels}
    return have


def _yolo_names(files: dict[str, bytes]) -> list[str] | None:
    """The class names of a YOLO dataset: ``classes.txt`` / ``obj.names``, or ``names`` in its ``data.yaml``."""
    for k in files:
        if PurePosixPath(k).name in ("classes.txt", "obj.names"):
            return [ln.strip() for ln in text_of(files[k]).splitlines() if ln.strip()]
    for k in sorted(files):
        if PurePosixPath(k).suffix.lower() in (".yaml", ".yml"):
            try:
                names = (yaml.safe_load(text_of(files[k])) or {}).get("names")
            except (yaml.YAMLError, AttributeError) as e:
                raise ValueError(f"{k}: cannot read the class names ({type(e).__name__})") from None
            if isinstance(names, dict):
                if sorted(names) != list(range(len(names))):
                    raise ValueError(f"{k}: the numbers in names must be 0 to {len(names) - 1}")
                names = [names[i] for i in range(len(names))]
            if names:
                return [str(n) for n in names]
    return None


def _read_coco(store: AnnotationStore, dataset_id: int, files: dict[str, bytes], match: Matcher, put: Put,
               polygons: bool) -> None:
    task = store.label_task(dataset_id)
    for fname, data in files.items():
        if not fname.lower().endswith(".json"):
            continue
        for im, rows in task.coco_rows(store, dataset_id, fname, json.loads(data), polygons):
            # next to the COCO file first: several parts of a dataset may use the same names
            it = match.by_name.get(str(PurePosixPath(fname).parent / im["file_name"])) or match.file(im["file_name"])
            put(it, im["file_name"], rows)


def _read_yolo(store: AnnotationStore, dataset_id: int, files: dict[str, bytes], match: Matcher, put: Put,
               polygons: bool) -> None:
    task = store.label_task(dataset_id)
    class_names = _yolo_names(files)
    project = store.get_dataset(dataset_id)["project"]
    if class_names:
        ids = labels_by_name(store, dataset_id, class_names)
        index = [ids[n] for n in class_names]
    else:
        index = [lb["id"] for lb in project["labels"]]
    for fname, data in files.items():
        if not fname.endswith(".txt") or PurePosixPath(fname).name in ("classes.txt", "obj.names") \
                or PurePosixPath(fname).name.lower().startswith("readme"):
            continue
        it = match.stem(fname)
        rows = []
        for n_line, ln in enumerate(text_of(data).splitlines(), 1):
            parts = ln.split()
            if not parts:
                continue
            # "c cx cy w h" (a box, optionally + confidence) or "c x1 y1 x2 y2 x3 y3 ..." (YOLO segmentation)
            polygon = len(parts) >= 7
            if len(parts) < 5 or (polygon and (len(parts) - 1) % 2):
                raise ValueError(f"{fname} line {n_line}: expected 'class cx cy w h' (a box) or 'class x1 y1 "
                                 f"x2 y2 x3 y3 ...' (a polygon), got {len(parts)} values")
            try:
                c, vals = int(parts[0]), [float(v) for v in parts[1:]]
            except ValueError:
                raise ValueError(f"{fname} line {n_line}: not numbers: {ln.strip()!r}") from None
            if it is None or not 0 <= c < len(index):
                if it is not None:
                    raise ValueError(f"{fname}: class {c} is not in the class list")
                continue
            rows.append({**task.yolo_shape(vals, polygon, it["width"], it["height"]), "label_id": index[c],
                         "source": "import"})
        put(it, fname, rows)


def _read_voc(store: AnnotationStore, dataset_id: int, files: dict[str, bytes], match: Matcher, put: Put,
              polygons: bool) -> None:
    parsed = []
    for fname, data in files.items():
        if fname.lower().endswith(".xml"):
            try:
                root = ET.fromstring(data)
            except ET.ParseError as e:
                raise ValueError(f"{fname}: not valid XML ({e})") from None
            if root.tag == "annotation":
                parsed.append((fname, root))
    ids = labels_by_name(store, dataset_id, [o.findtext("name", "").strip() for _, r in parsed
                                              for o in r.iter("object")])
    for fname, root in parsed:
        rows = []
        for o in root.iter("object"):
            b = o.find("bndbox")
            if b is None:
                raise ValueError(f"{fname}: object {o.findtext('name', '').strip()!r} has no bndbox")
            x1, y1, x2, y2 = (float(b.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax"))
            if x2 > x1 and y2 > y1:
                attrs = {"difficult": True} if o.findtext("difficult", "0").strip() == "1" else {}
                label = ids[o.findtext("name", "").strip()]
                rows.append({"geometry": [x1, y1, x2 - x1, y2 - y1], "label_id": label, "attributes": attrs,
                             "source": "import"})
        it = match.file(root.findtext("filename", "")) or match.stem(fname)
        put(it, fname, rows)


def _read_dota(store: AnnotationStore, dataset_id: int, files: dict[str, bytes], match: Matcher, put: Put,
               polygons: bool) -> None:
    parsed: list[tuple[str, list[tuple[np.ndarray, str, bool]]]] = []
    for fname, data in sorted(files.items()):
        if not fname.lower().endswith(".txt"):
            continue
        rows = []
        for n, line in enumerate(text_of(data).splitlines(), 1):
            v = line.split()
            if not v or (len(v) < 9 and ":" in v[0]):  # "imagesource:..." and "gsd:..." head the files
                continue
            try:
                quad = np.array(v[:8], float).reshape(4, 2)
                rows.append((quad, v[8], len(v) > 9 and v[9] != "0"))
            except (ValueError, IndexError):
                raise ValueError(f"{fname} line {n}: expected 'x1 y1 x2 y2 x3 y3 x4 y4 class difficult'") from None
        parsed.append((fname, rows))
    if not parsed:
        raise ValueError("no text files in the DOTA format")
    names = {re.sub(r"\s+", "-", lb["name"].strip()): lb["name"]
             for lb in store.get_dataset(dataset_id)["project"]["labels"]}
    ids = labels_by_name(store, dataset_id, sorted({names.get(c, c) for _, rows in parsed for _, c, _ in rows}))
    for fname, rows in parsed:
        put(match.stem(fname), fname, [
            {"shape_type": "rotated_box", "geometry": turned_box(q), "label_id": ids[names.get(c, c)],
             "source": "import", "attributes": {"difficult": True} if hard else {}} for q, c, hard in rows])


def text_of(data: bytes) -> str:
    """Decode a text file; Windows editors often start UTF-8 files with a byte-order mark."""
    return data.decode("utf-8-sig")


def import_annotations(store: AnnotationStore, dataset_id: int, fmt: str, files: dict[str, bytes],
                       mode: str = "replace", status: str | None = "done",
                       progress: Callable[[int], None] | None = None, polygons: bool = False) -> dict[str, Any]:
    """Import into existing items. See :func:`import_shapes`. A malformed file raises ValueError (a missing key
    would otherwise surface as KeyError, which the API reports as "not found")."""
    task = store.label_task(dataset_id)  # an unknown dataset stays a KeyError
    _check_format(task.name, fmt)
    try:
        return task.read(store, dataset_id, fmt, files, mode, status, progress, polygons)
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        raise ValueError(f"malformed {task.files(fmt)}: {type(e).__name__} {e}") from None


def import_shapes(store: AnnotationStore, task: LabelTask, dataset_id: int, fmt: str, files: dict[str, bytes],
                  mode: str, status: str | None, progress: Callable[[int], None] | None, polygons: bool
                  ) -> dict[str, Any]:
    """Import into existing items. ``mode``: replace the items' annotations or append to them.
    With ``polygons``, COCO annotations whose segmentation is made of polygons are kept as one polygon.
    Pictures that come with the labels and are not in the dataset are added to it.
    Returns counts and the file names that matched no item."""
    if mode not in ("replace", "append"):
        raise ValueError("mode must be replace or append")
    match, added = with_pictures(store, dataset_id, files, by_content=fmt == "mvtec",
                                  **({"skip": lambda n: True} if fmt == "mot" else {}))
    per_item: dict[int, list[dict[str, Any]]] = {}
    unmatched: list[str] = []

    def put(it: dict[str, Any] | None, name: str, anns: list[dict[str, Any]]) -> None:
        if it is None:
            unmatched.append(name)
        else:
            per_item.setdefault(it["id"], []).extend(anns)

    task.reader(fmt)(store, dataset_id, files, match, put, polygons)
    boxes = 0
    for n, (iid, rows) in enumerate(per_item.items()):
        if mode == "append":
            old = store.get_annotations(iid)
            top = max((a["track_id"] for a in old if a.get("track_id") is not None), default=0)
            if top:  # tracks of the import keep their own ids after the item's tracks
                rows = [dict(a, track_id=a["track_id"] + top) if a.get("track_id") is not None else a
                        for a in rows]
            rows = old + task.added(old, rows)
        store.save_annotations(iid, rows, status=status)
        boxes += len(rows)
        if progress:
            progress(n + 1)
    return {"items": len(per_item), "annotations": boxes, "added": added, "unmatched": unmatched[:100],
            "unmatched_count": len(unmatched)}


def with_pictures(store: AnnotationStore, dataset_id: int, files: dict[str, bytes], by_content: bool = False,
                   skip: Callable[[str], bool] = lambda n: "ground_truth" in PurePosixPath(n).parts
                   ) -> tuple[Matcher, int]:
    """Add the pictures of an import that the dataset does not hold; how to find the items afterwards, and how many are
    new. ``by_content``: names say nothing, as every folder of the layout starts with 000.png. A dataset with videos
    gets none: their exports carry single frames."""
    match = Matcher(store, dataset_id)
    if any(it["kind"] == "video" for it in match.ids.values()):
        return match, 0
    pictures = {n: d for n, d in files.items() if not skip(n)}
    same = same_pictures(store, dataset_id, pictures)
    new = add_pictures(store, dataset_id, pictures,
                       lambda n: n in same or (not by_content and match.file(n) is not None))
    if new:
        match = Matcher(store, dataset_id)
    match.same = {**same, **new}
    return match, len(new)


def _mot_sequence(name: str) -> str | None:
    """The video a MOT file belongs to: ``<video>/gt/gt.txt``, ``<video>/gt.txt`` or ``<video>.txt``."""
    p = PurePosixPath(name.replace("\\", "/"))
    if p.suffix != ".txt" or p.name in ("labels.txt", "classes.txt"):
        return None
    if p.name == "gt.txt":
        parts = p.parts[:-2] if len(p.parts) > 2 and p.parts[-2] == "gt" else p.parts[:-1]
        return str(PurePosixPath(*parts)) if parts else None
    return str(p.with_suffix(""))


def _read_mot(store: AnnotationStore, dataset_id: int, files: dict[str, bytes], match: Matcher, put: Put,
              polygons: bool) -> None:
    """MOTChallenge files (``frame,id,x,y,w,h,flag,class,...``, frames from 1) as keyframe tracks of the
    video items of the same name; ``labels.txt`` names the classes (else the project's label order).
    Rows marked 0 in column 7 (ignored ground truth) are skipped."""
    from cvlib.tracking.annotation import keyframe_tracks
    from cvlib.tracking.mot import parse_mot

    names_file = next((files[k] for k in files if PurePosixPath(k).name == "labels.txt"), None)
    if names_file is not None:
        class_names = [ln.strip() for ln in text_of(names_file).splitlines() if ln.strip()]
        ids = labels_by_name(store, dataset_id, class_names)
        index = [ids[n] for n in class_names]
    else:
        index = [lb["id"] for lb in store.get_dataset(dataset_id)["project"]["labels"]]
    for fname, data in files.items():
        seq = _mot_sequence(fname)
        if seq is None:
            continue
        it = match.stem(seq)
        if it is not None and it["kind"] != "video":
            it = None
        if it is None:
            put(None, fname, [])
            continue
        tracks_ = parse_mot(text_of(data), it["frames"] or None)
        points: dict[int, list] = {}
        for f, fb in tracks_.data.items():
            if it["frames"] and f >= it["frames"]:
                raise ValueError(f"{fname}: frame {f + 1} is past the end of '{it['name']}' ({it['frames']} frames)")
            for tid, b, c, flag in zip(fb.ids.tolist(), fb.boxes.tolist(), fb.classes.tolist(), fb.scores.tolist()):
                if flag == 0 or b[2] <= b[0] or b[3] <= b[1]:
                    continue
                if not 1 <= c <= len(index):
                    raise ValueError(f"{fname}: class {c} is not in the class list")
                points.setdefault(int(tid), []).append((f, [b[0], b[1], b[2] - b[0], b[3] - b[1]], 1.0, c - 1))
        rows = keyframe_tracks(range(tracks_.frames), points, lambda c: index[c], first_id=None, tol=0.01,
                               source="import",
                               status="accepted")
        for a in rows:
            a["confidence"] = None
        put(it, fname, rows)


READERS: dict[str, Reader] = {"coco": _read_coco, "yolo": _read_yolo, "voc": _read_voc, "dota": _read_dota,
                              "mot": _read_mot}

"""Anomaly projects (task ``anomaly``): normal images, defective ones, and where the defect is.

The labels of the project are the kinds of defects. The image tags are derived from them: ``good`` for a normal image
and one tag per kind for a defective image whose defect was not outlined. A polygon or box marks a defect, and the image
counts as defective from it; ``good`` together with a defect is a conflict that is left out.

A snapshot has the MVTec AD layout of :mod:`cvlib.kits.anomaly`: normal images for training, held-out normal ones and
every defective one for the test, and a mask per defective image with an outline.
"""

from __future__ import annotations

import os
import re
import shutil
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from cvlib.annotate.shapes import outline, shape_mask
from cvlib.annotate.snapshot import SplitPlan, divide, write_snapshot

DONE = ("done", "reviewed")
GOOD = 1  # the tag id of a normal image; the tag of a defect is its label id + 1


def defect_tags(labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The image tags of a project with these kinds of defects."""
    if any(str(lb["name"]).lower() == "good" for lb in labels):
        raise ValueError("'good' is the name of the normal images; a kind of defect needs another name")
    return [{"id": GOOD, "name": "good", "color": "#68d391"},
            *({"id": int(lb["id"]) + 1, "name": lb["name"], "color": lb.get("color")} for lb in labels)]


def image_state(anns: list[dict[str, Any]], labels: dict[int, str]) -> str | None:
    """``good``, the name of the defect that covers most of the image, ``conflict``, or ``None``: not decided."""
    tags = {int(a["label_id"]) for a in anns if a["shape_type"] == "tag"}
    area: Counter[int] = Counter()
    for a in anns:
        p = outline(a) if a["shape_type"] != "tag" and int(a["label_id"]) in labels else None
        if p is not None:
            x, y = p[:, 0], p[:, 1]
            area[int(a["label_id"])] += abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))) / 2 + 1e-6
    for t in tags:
        if t - 1 in labels:
            area[t - 1] += 0  # a tag alone names the kind
    if GOOD in tags:
        return "conflict" if area else "good"
    if not area:
        return None
    return labels[max(area, key=lambda k: (area[k], -k))]


def folder_name(name: str) -> str:
    """The name of a defect as a folder."""
    s = re.sub(r"[^\w.-]+", "_", name).strip("._") or "defect"
    return f"{s}_" if s.lower() == "good" else s


def place(src: str | Path, dest: Path) -> None:
    """The file under a second name: a hard link, or a copy where links do not work."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dest)
    except OSError:
        shutil.copyfile(src, dest)


class AnomalyStore:
    """Mixin of :class:`cvlib.annotate.store.AnnotationStore`."""

    files_dir: Path

    def _defects(self, dataset_id: int) -> dict[int, str]:
        project = self.get_dataset(dataset_id)["project"]  # type: ignore[attr-defined]
        return {int(lb["id"]): lb["name"] for lb in project["labels"]}

    def anomaly_readiness(self, dataset_id: int) -> dict[str, Any]:
        labels = self._defects(dataset_id)
        n: Counter[str] = Counter()
        kinds: Counter[str] = Counter()
        first: dict[str, int] = {}

        def note(key: str, item: int) -> None:
            n[key] += 1
            first.setdefault(key, item)

        for it, anns in self.iter_annotations(dataset_id, include_pending=True):  # type: ignore[attr-defined]
            n["total"] += 1
            if any(a["status"] == "pending" for a in anns):
                note("pending", it["id"])
            mine = [a for a in anns if a["status"] == "accepted"]
            state = image_state(mine, labels)
            if state in (None, "conflict"):
                note("undecided" if state is None else "conflict", it["id"])
            elif it["status"] not in DONE:
                note("not_done", it["id"])
            else:
                n["used"] += 1
                kinds[state] += 1
                if state != "good" and all(a["shape_type"] == "tag" for a in mine):
                    note("no_region", it["id"])
        warnings = []
        if kinds["good"] < 2:
            warnings.append("few_good")
        if not sum(v for k, v in kinds.items() if k != "good"):
            warnings.append("no_defect")
        return {"unit": "images", "used": n["used"], "total": n["total"], "warnings": warnings,
                "rows": [{"key": k, "count": n[k], "example": first.get(k)}
                         for k in ("undecided", "conflict", "not_done", "no_region", "pending")],
                "classes": [{"name": k, "count": kinds[k]} for k in ("good", *labels.values())]}

    def _decided(self, dataset_id: int, statuses: tuple[str, ...] | None = DONE
                 ) -> list[tuple[dict[str, Any], str, list[dict[str, Any]]]]:
        labels = self._defects(dataset_id)
        out = []
        for it, anns in self.iter_annotations(dataset_id, statuses):  # type: ignore[attr-defined]
            state = image_state(anns, labels)
            if state not in (None, "conflict") and it["kind"] != "video":
                out.append((it, state, [a for a in anns if a["shape_type"] != "tag" and a["label_id"] in labels]))
        return out

    def _anomaly_snapshot(self, dataset_id: int, name: str | None, plan: SplitPlan) -> dict[str, Any]:
        from cvlib.imageio import imwrite

        rows = self._decided(dataset_id)
        good = [it["id"] for it, s, _ in rows if s == "good"]
        bad = [it["id"] for it, s, _ in rows if s != "good"]
        if len(good) < 2 or not bad:
            raise ValueError("an anomaly model needs at least two normal images and a defective one, marked done; "
                             f"there are {len(good)} normal and {len(bad)} defective")
        if plan.test:
            raise ValueError("the validation part of an anomaly dataset is its test: it has every defective "
                             "image, which no training sees; a second test part is not made")
        plan = replace(plan, val=max(plan.val, 1e-9))  # the test needs a normal image
        chosen = divide(self.Session, dataset_id, good, plan)  # type: ignore[attr-defined]
        held = chosen.val | chosen.test
        if not held:
            raise ValueError("every normal image is fixed for training; an anomaly model needs one to be tested on")

        def build(keep: Callable[[int], bool], out: Path, _: str) -> tuple[dict[str, Any], dict[str, Any]]:
            images, per = [], Counter()
            for it, state, shapes in rows:
                if not keep(it["id"]):
                    continue
                split = "train" if state == "good" and it["id"] not in held else "test"
                kind = "good" if state == "good" else folder_name(state)
                src = Path(it["path"])
                rel = f"{split}/{kind}/{it['id']:06d}{src.suffix.lower()}"
                if not src.is_file():
                    raise ValueError(f"the file of {it['name']} is missing")
                place(src, out / rel)
                if state != "good" and shapes:
                    m = shape_mask(shapes, it["height"], it["width"])
                    dest = out / "ground_truth" / kind / f"{it['id']:06d}_mask.png"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not imwrite(str(dest), m.astype(np.uint8) * 255):
                        raise OSError(f"cannot write {dest}")
                images.append({"id": it["id"], "file_name": it["path"], "copy": rel, "state": state})
                per[state] += 1
            return {"task": "anomaly", "images": images}, {"images": len(images), "per_class": dict(per)}

        return write_snapshot(self.Session, self.files_dir, dataset_id, name, plan,  # type: ignore
                              replace(chosen, val=held | set(bad), test=set()), build, {"task": "anomaly"})

    def _anomaly_overrides(self, folder: Path) -> list[str]:
        return [f"data.train.root={folder.as_posix()}", "data.train.split=train",
                f"data.val.root={folder.as_posix()}", "data.val.split=test"]

    # ------------------------------------------------------------------ MVTec folders
    def export_mvtec(self, dataset_id: int, statuses: tuple[str, ...] | None) -> dict[str, bytes]:
        """The images in the MVTec AD layout with the masks. Normal images that came from ``test/good`` stay there,
        all others are training images."""
        import cv2

        files: dict[str, bytes] = {}
        for it, state, shapes in self._decided(dataset_id, statuses):
            p = PurePosixPath(it["name"].replace("\\", "/"))
            kind = "good" if state == "good" else folder_name(state)
            stem, n = p.stem, 1
            split = "test" if state != "good" or Path(it["path"]).parts[-3:-1] == ("test", "good") else "train"
            while f"{split}/{kind}/{stem}{p.suffix}" in files:  # files of one name in several folders
                n += 1
                stem = f"{p.stem}-{n}"
            files[f"{split}/{kind}/{stem}{p.suffix}"] = Path(it["path"]).read_bytes()
            if state != "good" and shapes:
                ok, png = cv2.imencode(".png", shape_mask(shapes, it["height"], it["width"]).astype(np.uint8) * 255)
                if not ok:
                    raise OSError(f"cannot encode the mask of {it['name']}")
                files[f"ground_truth/{kind}/{stem}_mask.png"] = png.tobytes()
        return files

    def read_mvtec(self, dataset_id: int, files: dict[str, bytes], match: Any
                   ) -> list[tuple[dict[str, Any] | None, str, list[dict[str, Any]]]]:
        """The labels an MVTec AD folder gives to the images of the dataset: the folder says good or which defect, and
        the masks of ``ground_truth`` become polygons."""
        import cv2

        from cvlib.annotate.formats import _labels_by_name
        from cvlib.annotate.store import IMAGE_SUFFIXES
        from cvlib.ops.masks import _contours, polygon_area

        found = []
        for name in sorted(files):
            p = PurePosixPath(name)
            if p.suffix.lower() in IMAGE_SUFFIXES and len(p.parts) >= 3 and p.parts[-3] in ("train", "test"):
                found.append((p, p.parts[-2]))
        if not found:
            raise ValueError("no images in train/good, test/good or test/<defect>: this is not the MVTec layout")
        ids = _labels_by_name(self, dataset_id, [k for _, k in found if k != "good"])  # type: ignore[arg-type]
        out = []
        for p, kind in found:
            it = match.picture(str(p))
            tag = {"shape_type": "tag", "geometry": [], "source": "import",
                   "label_id": GOOD if kind == "good" else ids[kind] + 1}
            rows = [tag]
            truth = PurePosixPath(*p.parts[:-3]) / "ground_truth" / kind
            data = files.get(str(truth / f"{p.stem}_mask.png")) or files.get(str(truth / f"{p.stem}.png"))
            if kind != "good" and data and it is not None:
                m = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
                if m is None or m.shape != (it["height"], it["width"]):
                    raise ValueError(f"the mask of {p} cannot be read or has another size than its image")
                polys = [c for c in _contours(m > 0) if len(c) >= 3 and polygon_area(c) > 0]
                if polys:
                    rows = [{"shape_type": "polygon", "geometry": [round(float(v), 1) for v in c.reshape(-1)],
                             "label_id": ids[kind], "source": "import"} for c in polys]
            out.append((it, str(p), rows))
        return out

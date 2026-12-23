"""Text projects (task ``ocr``): boxes around words or lines, each with the text it shows.

A shape is a ``bbox``, a ``rotated_box`` whose width runs in reading direction, or a ``polygon`` of four corners that
starts at the left top of the text and goes clockwise. Its text is the attribute ``text``. A model that reads boxes a
person drew writes the text as a *pending* prediction and marks the shape with ``_drawn``: rejecting it empties the
text and keeps the box.

A snapshot cuts every text out of its image, turned upright, and lists the pictures the way
:mod:`cvlib.kits.ocr` reads them (``path<TAB>text``). The images are split, not the texts, so that the words of one
sign stay on one side.
"""

from __future__ import annotations

import csv
import io
import json
import random
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from cvlib.annotate.shapes import box_corners, outline, polygon_to_box, quad_to_box
from cvlib.annotate.snapshot import split_val, write_snapshot

DONE = ("done", "reviewed")
UNREADABLE = "###"  # ICDAR's text of a word nobody can read


def shape_text(a: dict[str, Any]) -> str:
    return " ".join(str((a.get("attributes") or {}).get("text") or "").split())


def text_quad(a: dict[str, Any]) -> np.ndarray | None:
    """Corners of a text in reading order: left top, right top, right bottom, left bottom."""
    p = outline(a)
    if p is None:
        return None
    if a.get("shape_type") == "polygon":
        if len(p) != 4:  # a curved text: the box around it, read in the direction closest to horizontal
            cx, cy, w, h, deg = polygon_to_box(p)
            if abs(deg) > 45:
                w, h, deg = h, w, deg - 90 if deg > 0 else deg + 90
            return box_corners([cx, cy, w, h, deg])
        x, y = p[:, 0], p[:, 1]
        if np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)) < 0:  # drawn counterclockwise
            p = p[[0, 3, 2, 1]]
    return p


def quad_shape(quad: np.ndarray) -> dict[str, Any]:
    """Corners in reading order as the shape that is easiest to edit."""
    box = quad_to_box(quad)
    if box is not None:
        return {"shape_type": "rotated_box", "geometry": box}
    return {"shape_type": "polygon", "geometry": [round(float(v), 2) for v in np.asarray(quad).reshape(-1)]}


class TextStore:
    """Mixin of :class:`cvlib.annotate.store.AnnotationStore`."""

    files_dir: Path

    def text_readiness(self, dataset_id: int) -> dict[str, Any]:
        """Texts a snapshot trains on, and what is missing."""
        rows: dict[str, list[int]] = {"no_text": [], "pending": [], "not_done": [], "videos": []}
        counts: Counter[str] = Counter()
        chars: Counter[str] = Counter()
        for it, anns in self.iter_annotations(dataset_id, include_pending=True):  # type: ignore[attr-defined]
            done = it["status"] in DONE
            counts["images"] += done
            if not done and anns:
                rows["not_done"].append(it["id"])
            for a in anns:
                counts["total"] += 1
                if a["status"] == "pending":
                    counts["pending"] += 1
                    rows["pending"].append(it["id"])
                elif not shape_text(a):
                    counts["no_text"] += 1
                    rows["no_text"].append(it["id"])
                elif done:
                    counts["used"] += 1
                    chars.update(shape_text(a))
        counts["not_done"] = len(rows["not_done"])
        return {"unit": "texts", "used": counts["used"], "total": counts["total"],
                "rows": [{"key": k, "count": counts[k], "example": rows[k][0] if rows[k] else None}
                         for k in ("no_text", "pending", "not_done")],
                "characters": "".join(sorted(chars)), "classes": []}

    def _text_snapshot(self, dataset_id: int, name: str | None, val_fraction: float, seed: int) -> dict[str, Any]:
        from cvlib.imageio import imread, imwrite
        from cvlib.kits.ocr import cut_word

        ready = []
        for it, anns in self.iter_annotations(dataset_id, DONE):  # type: ignore[attr-defined]
            found = [a for a in anns if shape_text(a) and a["shape_type"] != "tag"]
            if found and it["kind"] != "video":
                ready.append((it, found))
        if not ready:
            r = self.text_readiness(dataset_id)
            missing = {row["key"]: row["count"] for row in r["rows"]}
            raise ValueError(f"no text is ready: {missing['no_text']} boxes have no text, {missing['pending']} texts "
                             f"wait for review and {missing['not_done']} images are not marked done")
        val_ids = split_val([it["id"] for it, _ in ready], val_fraction, random.Random(seed))
        files = iter(("train.txt", "val.txt"))

        def build(keep: Callable[[int], bool], out: Path) -> tuple[dict[str, Any], dict[str, Any]]:
            lines, images = [], 0
            for it, anns in ready:
                if not keep(it["id"]):
                    continue
                image = imread(it["path"])
                if image is None:
                    raise ValueError(f"cannot read {it['name']}")
                images += 1
                for a in anns:
                    rel = f"words/{a['id']}.png"
                    quad = text_quad(a)
                    assert quad is not None
                    (out / "words").mkdir(exist_ok=True)
                    if not imwrite(str(out / rel), cut_word(image, quad)):
                        raise OSError(f"cannot write {out / rel}")
                    lines.append((rel, shape_text(a)))
            (out / next(files)).write_text("".join(f"{p}\t{t}\n" for p, t in lines), encoding="utf-8")
            chars = "".join(sorted({c for _, t in lines for c in t}))
            return ({"task": "ocr", "texts": [{"file": p, "text": t} for p, t in lines]},
                    {"images": images, "texts": len(lines), "characters": chars})

        snap = write_snapshot(self.Session, self.files_dir, dataset_id, name, val_fraction,  # type: ignore
                              seed, val_ids, build, {"task": "ocr"})
        val = Path(snap["path"]) / "val.txt"
        if not val.is_file():  # nothing was held out
            val.write_bytes((Path(snap["path"]) / "train.txt").read_bytes())
        return snap

    def _text_overrides(self, folder: Path) -> list[str]:
        out = []
        for split in ("train", "val"):
            out += [f"data.{split}.ann_file={(folder / f'{split}.txt').as_posix()}",
                    f"data.{split}.root={folder.as_posix()}", f"data.{split}.format=null"]
        return out

    # ------------------------------------------------------------------ ICDAR files
    def export_icdar(self, dataset_id: int, statuses: tuple[str, ...] | None, include_pending: bool) -> dict[str, str]:
        """``gt_<image>.txt`` per image, a line per text: ``x1,y1,x2,y2,x3,y3,x4,y4,text``; ``###`` has no text."""
        files: dict[str, str] = {}
        for it, anns in self.iter_annotations(dataset_id, statuses, include_pending):  # type: ignore[attr-defined]
            lines = []
            for a in anns:
                q = text_quad(a)
                if q is not None:
                    text = shape_text(a) or UNREADABLE
                    if '"' in text or text != text.strip():
                        text = '"' + text.replace('"', '""') + '"'
                    lines.append(",".join(f"{v:g}" for v in np.round(q.reshape(-1), 2)) + f",{text}")
            p = PurePosixPath(it["name"].replace("\\", "/"))
            files[str(p.with_name(f"gt_{p.stem}.txt"))] = "\n".join(lines) + ("\n" if lines else "")
        return files


def read_icdar(name: str, text: str) -> list[dict[str, Any]]:
    """The shapes of an ICDAR ground truth file: four corners (2015) or ``left,top,right,bottom`` (2013) and a text."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        m = (re.match(r"\s*((?:-?[\d.]+\s*,\s*){8})(.*)$", line)
             or re.match(r"\s*((?:-?[\d.]+[\s,]\s*){4})(.*)$", line))
        try:
            v = [float(x) for x in re.split(r"[\s,]+", m[1].strip(" ,"))] if m else []
        except ValueError:
            v = []
        if m is None or len(v) not in (4, 8):
            raise ValueError(f"{name} line {n}: expected 'x1,y1,x2,y2,x3,y3,x4,y4,text' or "
                             "'left,top,right,bottom,text'")
        content = m[2].strip()
        if len(content) >= 2 and content[0] == content[-1] == '"':
            content = next(csv.reader(io.StringIO(content)), [""])[0]
        if len(v) == 4:
            v = [v[0], v[1], v[2], v[1], v[2], v[3], v[0], v[3]]
        quad = np.array(v).reshape(4, 2)
        if np.ptp(quad[:, 0]) <= 0 or np.ptp(quad[:, 1]) <= 0:
            continue
        out.append({**quad_shape(quad), "attributes": {"text": "" if content == UNREADABLE else content}})
    return out


def text_charset(path: str | Path) -> str:
    """The characters of a snapshot's training texts."""
    data = json.loads((Path(path) / "train.json").read_text(encoding="utf-8"))
    return "".join(sorted({c for t in data["texts"] for c in t["text"]}))

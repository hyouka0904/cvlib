"""Snapshots: the train / val split and the files of a frozen dataset, shared by every project task."""

from __future__ import annotations

import json
import random
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from cvlib.annotate.db import Snapshot


def split_val(ids: Sequence[Any], val_fraction: float, rng: random.Random) -> set[Any]:
    """Shuffle ``ids`` and hold out ``val_fraction`` of them: at least one, and never all (training needs one).
    Empty with ``val_fraction`` 0 or a single id."""
    ids = list(ids)
    rng.shuffle(ids)
    if val_fraction <= 0 or len(ids) < 2:
        return set()
    return set(ids[:min(len(ids) - 1, max(1, round(len(ids) * val_fraction)))])


def coco_part(full: dict[str, Any], keep: Callable[[int], bool]) -> dict[str, Any]:
    """The images of a COCO dict that ``keep`` accepts, with their annotations."""
    images = [im for im in full["images"] if keep(im["id"])]
    ids = {im["id"] for im in images}
    return dict(full, images=images, annotations=[a for a in full["annotations"] if a["image_id"] in ids])


# build(keep, folder) -> (COCO data of the items keep(item id) accepts, their counts)
Build = Callable[[Callable[[int], bool], Path], tuple[dict[str, Any], dict[str, Any]]]


def write_snapshot(session: Any, files_dir: Path, dataset_id: int, name: str | None, val_fraction: float, seed: int,
                   val_ids: set[int], build: Build,
                   counts: dict[str, Any] | None = None) -> dict[str, Any]:
    """Register a snapshot and write its ``train.json`` / ``val.json``.

    ``build(keep, folder)`` returns the file and the counts of the images whose id ``keep`` accepts, and may write
    other files (masks) into ``folder``. With no ``val_ids`` nothing is held out and ``val.json`` repeats the
    training images. When writing fails, neither the record nor the folder stays."""
    with session.begin() as s:
        snap = Snapshot(dataset_id=dataset_id, name=name or "", path="", val_fraction=val_fraction, seed=seed)
        s.add(snap)
        s.flush()
        sid = snap.id
    # SQLite reuses the id of a deleted snapshot, but recipes and jobs may still point at the files of that one
    root, n = files_dir / "snapshots", 1
    out = root / f"{sid:05d}"
    while out.exists():
        n += 1
        out = root / f"{sid:05d}-{n}"
    counts = dict(counts or {})
    try:
        out.mkdir(parents=True)
        data, counts["train"] = build(lambda i: i not in val_ids, out)
        (out / "train.json").write_text(json.dumps(data), encoding="utf-8")
        if val_ids:
            data, counts["val"] = build(lambda i: i in val_ids, out)
        else:
            counts["val"] = dict(counts["train"])
        (out / "val.json").write_text(json.dumps(data), encoding="utf-8")
        with session.begin() as s:
            snap = s.get(Snapshot, sid)
            snap.path, snap.counts = str(out), counts
            snap.name = snap.name or f"snapshot-{sid}"
            return snap.to_dict()
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        with session.begin() as s:
            gone = s.get(Snapshot, sid)
            if gone is not None:
                s.delete(gone)
        raise

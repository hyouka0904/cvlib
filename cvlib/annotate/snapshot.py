"""Snapshots: the train / val / test split and the files of a frozen dataset, shared by every project task."""

from __future__ import annotations

import json
import random
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any

from sqlalchemy import select

from cvlib.annotate.db import Item, Snapshot

PARTS = ("train", "val", "test")
GROUP_BY = ("", "folder", "name")  # which items stay in one part, besides those with the same group text


@dataclass(frozen=True)
class SplitPlan:
    """How a snapshot divides its items. ``group_by`` keeps together what lies in one ``folder``, or whose ``name``
    differs only in the number at its end (``cam1_001.jpg``, ``cam1_002.jpg``)."""

    val: float = 0.2
    test: float = 0.0
    seed: int = 0
    group_by: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= self.val < 1.0:
            raise ValueError("val_fraction must be in [0, 1)")
        if not 0.0 <= self.test < 1.0 or self.val + self.test >= 1.0:
            raise ValueError("test_fraction must be in [0, 1) and leave something for training")
        if self.group_by not in GROUP_BY:
            raise ValueError("group_by must be folder, name or empty")


@dataclass
class Division:
    """The ids held out, and how the choice came about (``split.json`` of the snapshot)."""

    val: set[int] = field(default_factory=set)
    test: set[int] = field(default_factory=set)
    items: dict[int, str] = field(default_factory=dict)  # item id -> part
    fixed: int = 0  # items whose part the user, or the folders they came from, had set
    kept: int = 0  # items that stay where the last snapshot of the same settings had them

    def of(self, item_ids: dict[int, int]) -> Division:
        """The same division for images that belong to the items: ``{image id: item id}``."""
        return replace(self, val={i for i, it in item_ids.items() if it in self.val},
                       test={i for i, it in item_ids.items() if it in self.test})


def group_key(name: str, by: str) -> str:
    """What the items of one group share, "" for an item on its own."""
    path = PurePosixPath(name)
    if by == "folder":
        return "" if str(path.parent) == "." else str(path.parent)
    if by == "name":
        return re.sub(r"[\s_.\-]*\(?\d+\)?$", "", path.stem)
    return ""


def part_of_path(name: str) -> str:
    """The part a dataset's own folders give a file (``images/val2017/1.jpg``), "" if they say nothing."""
    for folder in PurePosixPath(name).parts[:-1]:
        m = re.fullmatch(r"(train|val|test)(?:ing|id|idation)?[_-]?(?:set|\d*)", folder.lower())
        if m:
            return m[1]
    return ""


def _target(n: int, fraction: float) -> int:
    """How many of ``n`` are held out: at least one, and never all (training needs one)."""
    return 0 if fraction <= 0 or n < 2 else min(n - 1, max(1, round(n * fraction)))


def divide(session: Any, dataset_id: int, ids: Sequence[int], plan: SplitPlan,
           classes: dict[int, int] | None = None) -> Division:
    """Divide the items ``ids``. In this order: parts fixed on the items; where the last snapshot of the same plan had
    them, so that models trained before and after new items came in are measured on a set that only grows; chance.
    The items can be of several datasets; the last snapshot of ``dataset_id`` counts before those of the others.
    Groups are never cut, except by fixed parts. With ``classes`` (``{item id: class}``) every class gives its share."""
    with session() as s:
        rows = {r.id: r for k in range(0, len(ids), 500)
                for r in s.scalars(select(Item).where(Item.id.in_(ids[k:k + 500])))}
        others = sorted({r.dataset_id for r in rows.values()} - {dataset_id})
        snaps = [[(x.path, x.val_fraction, x.test_fraction, x.seed) for x in s.scalars(
            select(Snapshot).where(Snapshot.dataset_id == d).order_by(Snapshot.id.desc()))]
            for d in (*others, dataset_id)]
    groups: dict[Any, list[int]] = {}
    for i in ids:
        r = rows[i]
        key = ("group", r.group) if r.group else ("by", k) if (k := group_key(r.name, plan.group_by)) else ("item", i)
        groups.setdefault(key, []).append(i)
    if plan.group_by and len(groups) < 2 < len(ids) and plan.val + plan.test > 0:
        raise ValueError(f"all {len(ids)} items belong to one group by {plan.group_by}, so nothing can be held out")
    out = Division()
    fixed = {i: rows[i].split for i in ids if rows[i].split}
    before = {i: part for one in snaps for i, part in _last(one, plan).items()}
    known = {**before, **fixed}
    if len(ids) > 1 and all(i in known for i in ids) and any(
            f > 0 and part not in {known[i] for i in ids} for part, f in (("val", plan.val), ("test", plan.test))):
        before = {}  # small datasets that had nothing to hold out, now put together: nobody new could fill the part
    open_: list[Any] = []
    for key, members in groups.items():
        said = [fixed[i] for i in members if i in fixed] or [before[i] for i in members if i in before]
        if not said:
            open_.append(key)
            continue
        part = max(said, key=PARTS.index)  # held out wins: nothing of a group may leak into training
        for i in members:
            out.items[i] = fixed.get(i, part)
            out.fixed += i in fixed
            out.kept += i not in fixed and before.get(i) == part
    rng = random.Random(plan.seed)
    strata: dict[int, list[int]] = {}
    for i in ids:
        strata.setdefault((classes or {}).get(i, 0), []).append(i)
    for c in sorted(strata):
        members = strata[c]
        inside = set(members)
        free = [k for k in open_ if groups[k][0] not in out.items and inside.intersection(groups[k])]
        rng.shuffle(free)
        for part, fraction in (("val", plan.val), ("test", plan.test)):
            have = sum(out.items.get(i) == part for i in members)
            want = _target(len(members), fraction)
            for key in list(free):
                if have >= want:
                    break
                size = len(inside.intersection(groups[key]))
                trains = any(out.items.get(i) == "train" for i in members)
                if len(free) == 1 and not trains:  # the last one is for training
                    break
                if have and have + size / 2 > want:  # a big group would overshoot by more than is missing
                    continue
                out.items.update(dict.fromkeys(groups[key], part))
                free.remove(key)
                have += size
        for key in free:
            out.items.update(dict.fromkeys(groups[key], "train"))
    if "train" not in out.items.values():
        raise ValueError("every item is held out for validation or test, none is left for training")
    out.val = {i for i, p in out.items.items() if p == "val"}
    out.test = {i for i, p in out.items.items() if p == "test"}
    return out


def _last(snaps: list[tuple[str, float, float, int]], plan: SplitPlan) -> dict[int, str]:
    """``{item id: part}`` of the newest snapshot that was divided by the same plan."""
    for path, val, test, seed in snaps:
        file = Path(path) / "split.json"
        if (val, test, seed) == (plan.val, plan.test, plan.seed) and path and file.is_file():
            data = json.loads(file.read_text(encoding="utf-8"))
            if data["group_by"] == plan.group_by:
                return {int(i): p for i, p in data["items"].items()}
    return {}


def coco_part(full: dict[str, Any], keep: Callable[[int], bool]) -> dict[str, Any]:
    """The images of a COCO dict that ``keep`` accepts, with their annotations."""
    images = [im for im in full["images"] if keep(im["id"])]
    ids = {im["id"] for im in images}
    return dict(full, images=images, annotations=[a for a in full["annotations"] if a["image_id"] in ids])


# build(keep, folder, part) -> (COCO data of the items keep(item id) accepts, their counts)
Build = Callable[[Callable[[int], bool], Path, str], tuple[dict[str, Any], dict[str, Any]]]


def write_snapshot(session: Any, files_dir: Path, dataset_id: int, name: str | None, plan: SplitPlan,
                   held: Division, build: Build, counts: dict[str, Any] | None = None) -> dict[str, Any]:
    """Register a snapshot and write its ``train.json`` / ``val.json``, and ``test.json`` when there is a test part.

    ``build(keep, folder, part)`` returns the file and the counts of the images whose id ``keep`` accepts, and may
    write other files (masks) into ``folder``. With nothing in ``held.val``, ``val.json`` repeats the training
    images. When writing fails, neither the record nor the folder stays."""
    with session.begin() as s:
        snap = Snapshot(dataset_id=dataset_id, name=name or "", path="", val_fraction=plan.val,
                        test_fraction=plan.test, seed=plan.seed)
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
        data, counts["train"] = build(lambda i: i not in held.val and i not in held.test, out, "train")
        (out / "train.json").write_text(json.dumps(data), encoding="utf-8")
        if held.val:
            data, counts["val"] = build(lambda i: i in held.val, out, "val")
        else:
            counts["val"] = dict(counts["train"])
        (out / "val.json").write_text(json.dumps(data), encoding="utf-8")
        if held.test:
            data, counts["test"] = build(lambda i: i in held.test, out, "test")
            (out / "test.json").write_text(json.dumps(data), encoding="utf-8")
        if held.items:
            counts["split"] = {"fixed": held.fixed, "kept": held.kept}
            (out / "split.json").write_text(json.dumps({"group_by": plan.group_by, "items": held.items}),
                                            encoding="utf-8")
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

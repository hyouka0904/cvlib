"""One version out of two people's labels: for every file that both finished, somebody decides whose labels count.

The first of two datasets of a project (:mod:`cvlib.annotate.people`) is the one that is trained on, so the decision is
written there and the item becomes *reviewed*. What its annotator had answered is kept: the comparison of the two
(:mod:`cvlib.annotate.agreement`) reads that, so settling does not make them look more alike than they were, and a
decision can be made again or taken back.

Shapes of images, and labelled stretches of videos, are decided one by one. Classes, pixels and videos with tracks or
masks are taken whole from one of the two; what fits neither is corrected by hand afterwards.
"""

from __future__ import annotations

import copy
import shutil
from collections.abc import Iterable
from typing import Any

import numpy as np
from sqlalchemy import select

from cvlib.annotate.db import Dataset, Item, PoseSource

DONE = ("done", "reviewed")
SIDES = ("first", "second")
WHOLE = ("classify", "semantic_seg", "panoptic", "vos", "anomaly")


def choose(two: dict[str, Any], take: str | dict[str, Iterable[int]]) -> list[dict[str, Any]]:
    """The shapes of :meth:`SettleStore.differences` that ``take`` asks for: a side, or the ids of each."""
    if isinstance(take, str):
        if take not in SIDES:
            raise ValueError("take the labels of the first or of the second")
        return list(two[take]["annotations"])
    if two["whole"]:
        raise ValueError("these labels are taken from one side as a whole")
    picked = {k: set(take.get(k) or ()) for k in SIDES}
    unknown = [i for k in SIDES for i in picked[k] - {x["id"] for x in two[k]["annotations"]}]
    if unknown:
        raise ValueError(f"no shapes {sorted(unknown)} in these labels")
    return [x for k in SIDES for x in two[k]["annotations"] if x["id"] in picked[k]]


class SettleStore:
    """Mixin of :class:`cvlib.annotate.store.AnnotationStore`."""

    Session: Any
    files_dir: Any
    _original = False  # this view reads settled items as they were before

    def original(self) -> Any:
        """This store, but settled items have the labels of their first annotator. Only for reading."""
        view = copy.copy(self)
        view._original = True
        return view

    def _answers(self, item_id: int) -> list[dict[str, Any]] | None:
        """The annotations a settled item had before; ``None`` for the other items."""
        with self.Session() as s:
            it = s.get(Item, item_id)
            return None if it is None or it.settled_with is None else (it.before or {}).get("annotations", [])

    @staticmethod
    def kept_labels(s: Any, project_id: int, tags: bool) -> list[int]:
        """The label (or tag) ids in the answers kept from before a decision: a new class must not get one of them."""
        out = []
        for table, key in ((Item, "annotations"), (PoseSource, "segments")):
            rows = s.scalars(select(table.before).join(Dataset, Dataset.id == table.dataset_id)
                             .where(Dataset.project_id == project_id, table.settled_with.is_not(None)))
            for before in rows:
                out += [int(a["label_id"]) for a in (before or {}).get(key, [])
                        if key == "segments" or (a["shape_type"] == "tag") == tags]
        return out

    def _masks_of(self, item_id: int) -> Any:
        """The folder with the mask files of an item."""
        if self._original and self._answers(item_id) is not None:
            return self.files_dir / "masks" / "settled" / str(item_id)
        return self.files_dir / "masks"

    def _two(self, first: int, second: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        a, b = self.get_item(first), self.get_item(second)  # type: ignore[attr-defined]
        da, db = (self.get_dataset(x["dataset_id"]) for x in (a, b))  # type: ignore[attr-defined]
        if da["id"] == db["id"] or da["project_id"] != db["project_id"] or a["path"] != b["path"]:
            raise ValueError("only the same file in two datasets of one project can be settled")
        for x, ds in ((a, da), (b, db)):
            if x["status"] not in DONE:
                raise ValueError(f"{x['name']} is not finished in '{ds['name']}'")
        return a, b, da["project"]

    def differences(self, first: int, second: int, iou: float = 0.5) -> dict[str, Any]:
        """The answers of both annotators for an item, and in ``rows`` which shapes are the same object:
        ``{first, second, iou, differs}`` with the ids of the shapes (``None``: only the other one has it). ``whole``:
        there are no rows, one side is taken as it is."""
        from cvlib.annotate.agreement import pair_up, same_answer

        a, b, project = self._two(first, second)
        view = self.original()
        sides = [[x for x in view.get_annotations(i) if x["status"] == "accepted"] for i in (first, second)]
        cut = project["task"] == "video" and all(x["geometry"] for xs in sides for x in xs) and any(sides)
        whole = not cut and (project["task"] in WHOLE or project["task"] == "video" or a["kind"] == "video")
        rows: list[dict[str, Any]] = []
        if not whole:
            xs, ys = sides
            pairs = pair_up(xs, ys, iou)
            rows = [{"first": xs[i]["id"], "second": ys[j]["id"], "iou": v, "differs": not same_answer(xs[i], ys[j], v)}
                    for i, j, v in pairs]
            left, right = {p[0] for p in pairs}, {p[1] for p in pairs}
            rows += [{"first": x["id"], "second": None, "iou": 0.0, "differs": True}
                     for i, x in enumerate(xs) if i not in left]
            rows += [{"first": None, "second": y["id"], "iou": 0.0, "differs": True}
                     for j, y in enumerate(ys) if j not in right]
        return {"task": project["task"], "whole": whole, "rows": rows, "settled": a["settled_with"] == b["dataset_id"],
                "first": {"item": a, "annotations": sides[0]}, "second": {"item": b, "annotations": sides[1]}}

    def settle(self, first: int, second: int, take: str | dict[str, Iterable[int]]) -> dict[str, Any]:
        """Write the decision into the item ``first``: all labels of one side (``"first"`` or ``"second"``), or the
        shapes ``{"first": [ids], "second": [ids]}`` of :meth:`differences`. Returns the item."""
        two = self.differences(first, second)
        a, b = two["first"]["item"], two["second"]["item"]
        shapes, source = choose(two, take), second if take == "second" else first
        fresh = a["settled_with"] is None
        if fresh:
            self._keep(a, b["dataset_id"])
        try:
            self._write_labels(first, source, shapes, "reviewed", two["task"])
        except ValueError:  # refused labels, for example stretches of a video that overlap
            if fresh:
                self._forget([first])
            raise
        with self.Session.begin() as s:
            it = s.get(Item, first)
            it.settled_with, it.reviewed_by = b["dataset_id"], ""
            s.flush()
            return it.to_dict()

    def unsettle(self, item_id: int) -> dict[str, Any]:
        """Give an item the labels back that it had before it was settled."""
        with self.Session() as s:
            it = s.get(Item, item_id)
            if it is None:
                raise KeyError(f"no item {item_id}")
            if it.settled_with is None:
                raise ValueError(f"{it.name} was not settled")
            before = dict(it.before)
        task = self.get_dataset(self.get_item(item_id)["dataset_id"])["project"]["task"]  # type: ignore
        self._write_labels(item_id, item_id, before["annotations"], before["status"], task, pending=True)
        self._forget([item_id])
        with self.Session.begin() as s:
            it = s.get(Item, item_id)
            it.reviewed_by = before["reviewed_by"]
            s.flush()
            return it.to_dict()

    def _keep(self, item: dict[str, Any], other: int) -> None:
        i, masks = item["id"], self.files_dir / "masks"
        keep = masks / "settled" / str(i)
        shutil.rmtree(keep, ignore_errors=True)
        files = [p for p in (masks / f"{i}.png", masks / f"{i}.pending.png", masks / f"v{i}") if p.exists()]
        if files:
            keep.mkdir(parents=True)
        for p in files:
            (shutil.copytree if p.is_dir() else shutil.copy2)(p, keep / p.name)
        before = {"annotations": self.get_annotations(i), "status": item["status"],  # type: ignore[attr-defined]
                  "reviewed_by": item["reviewed_by"]}
        with self.Session.begin() as s:
            it = s.get(Item, i)
            it.settled_with, it.before = other, before

    def _forget(self, item_ids: Iterable[int]) -> None:
        with self.Session.begin() as s:
            for i in item_ids:
                it = s.get(Item, i)
                if it is not None:
                    it.settled_with, it.before = None, None
        self.drop_answers(item_ids)

    def drop_answers(self, item_ids: Iterable[int]) -> None:
        for i in item_ids:
            shutil.rmtree(self.files_dir / "masks" / "settled" / str(i), ignore_errors=True)

    def _write_labels(self, target: int, source: int, shapes: list[dict[str, Any]], status: str, task: str,
                      pending: bool = False) -> None:
        """Replace the labels of ``target`` by the ``shapes``, or in pixel tasks by the masks of ``source``."""
        view: Any = self.original()
        store: Any = self
        if task in ("semantic_seg", "panoptic"):
            it = self.get_item(target)  # type: ignore[attr-defined]
            empty = np.zeros((it["height"], it["width"]), np.uint8)
            label, waiting = (view.read_item_mask(source, k) for k in ("label", "pending"))
            label = empty if label is None else label
            waiting = waiting if pending and waiting is not None else empty
            if task == "panoptic":
                store.save_segments(target, label, waiting, view.segments(source), status)
            else:
                store.save_item_mask(target, label, "label", status)
                store.save_item_mask(target, waiting, "pending", status)
        elif task == "vos":
            frames = [f for f in view.mask_frames(source)["frames"] if pending or f["state"] == "confirmed"]
            masks = [(f["frame"], *view.read_frame_mask(source, f["frame"])) for f in frames]
            for f in store.mask_frames(target)["frames"]:
                store.save_frame_mask(target, f["frame"], None)
            for f, m, state in masks:
                store.save_frame_mask(target, f, m, state == "confirmed")
            store.set_status([target], status)
        else:
            store.save_annotations(target, shapes, status)

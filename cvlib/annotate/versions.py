"""Two people with one item open: a save on top of labels that changed meanwhile is refused instead of losing them.

The version of an item is a digest of its labels as they are stored (for a video whose frames are saved one by one, of
the labels of a frame). Whoever loads an item gets it, sends it back with the save, and learns that somebody else was
faster. A save without a version is not checked: scripts and jobs write what they have.
"""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any

MASK_TASKS = ("semantic_seg", "panoptic")


class Conflict(Exception):
    """The labels are not the ones the save was made from. ``by`` is who changed them, "" when it is not known."""

    def __init__(self, name: str, by: str = "") -> None:
        super().__init__(f"{name} was changed by {by or 'somebody else or a job'} since it was opened")
        self.by = by


class VersionStore:
    """Mixin of :class:`cvlib.annotate.store.AnnotationStore`."""

    def version(self, item_id: int, frame: int | None = None) -> str:
        it = self.get_item(item_id)  # type: ignore[attr-defined]
        task = self.get_dataset(it["dataset_id"])["project"]["task"]  # type: ignore[attr-defined]
        if task in MASK_TASKS or task == "vos":
            if task == "vos":
                files = [self.frame_mask_path(item_id, frame or 0, sure) for sure in (True, False)]  # type: ignore
            else:
                files = [self.mask_path(item_id, layer) for layer in ("label", "pending")]  # type: ignore
            what: Any = []
            for f in files:
                try:
                    what.append(hashlib.sha1(f.read_bytes()).hexdigest())
                except FileNotFoundError:
                    what.append("")
            if task == "panoptic":  # the same pixels can get another class
                what.append(sorted(self.segments(item_id).items()))  # type: ignore[attr-defined]
        else:
            what = [[a[k] for k in ("frame", "shape_type", "geometry", "label_id", "attributes", "track_id", "status")]
                    for a in self.get_annotations(item_id, frame)]  # type: ignore[attr-defined]
        return hashlib.sha1(json.dumps(what, sort_keys=True).encode()).hexdigest()[:16]


class Watch:
    """Compares versions for the one process that serves the annotation pages, and remembers who wrote what."""

    def __init__(self, store: Any) -> None:
        self.store, self.lock = store, threading.RLock()
        self.last: dict[tuple[int, int | None], tuple[str, str]] = {}

    def check(self, item_id: int, frame: int | None, base: str) -> None:
        now = self.store.version(item_id, frame)
        if base and base != now:
            version, by = self.last.get((item_id, frame), ("", ""))
            raise Conflict(self.store.get_item(item_id)["name"], by if version == now else "")

    def note(self, item_id: int, frame: int | None, who: str) -> str:
        version = self.store.version(item_id, frame)
        self.last[item_id, frame] = (version, who)
        return version

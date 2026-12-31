"""Two people with one item open: a save on top of labels that changed meanwhile is refused instead of losing them.

The version of an item is a digest of its labels as they are stored (for a video whose frames are saved one by one, of
the labels of a frame). Whoever loads an item gets it, sends it back with the save, and learns that somebody else was
faster. A save without a version is not checked: scripts and jobs write what they have.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from typing import Any

from cvlib.annotate.people import person


class Conflict(Exception):
    """The labels are not the ones the save was made from. ``by`` is who changed them, "" when it is not known."""

    def __init__(self, name: str, by: str = "") -> None:
        super().__init__(f"{name} was changed by {by or 'somebody else or a job'} since it was opened")
        self.by = by


class VersionStore:
    """Mixin of :class:`cvlib.annotate.store.AnnotationStore`."""

    def version(self, item_id: int, frame: int | None = None) -> str:
        task = self.label_task(self.get_item(item_id)["dataset_id"])  # type: ignore[attr-defined]
        what = task.content(self, item_id, frame)
        return hashlib.sha1(json.dumps(what, sort_keys=True).encode()).hexdigest()[:16]


class Watch:
    """Compares versions for the one process that serves the annotation pages, and remembers who wrote what."""

    def __init__(self, store: Any) -> None:
        self.store, self.lock = store, threading.RLock()
        self.last: dict[tuple[int, int | None], tuple[str, str]] = {}

    def save(self, item_id: int, frame: int | None, name: str | None, base: str, write: Callable[[], dict[str, Any]]
             ) -> dict[str, Any]:
        """A save by a person that replaces the labels of an item, or of a ``frame``. ``base`` is the version they had
        when they were loaded, "" for a save that is not checked; ``Conflict`` when they are others by now. Returns
        what ``write`` does, an item or a record with an ``item``, with the names in it and the new ``version``."""
        who = person(name)
        with self.lock:
            now = self.store.version(item_id, frame)
            if base and base != now:
                version, by = self.last.get((item_id, frame), ("", ""))
                raise Conflict(self.store.get_item(item_id)["name"], by if version == now else "")
            out = self.store.signed([item_id], who, write)
            item = self.store.get_item(item_id)
            out.get("item", out).update({k: item[k] for k in ("labeled_by", "reviewed_by")})
            version = self.store.version(item_id, frame)
            self.last[item_id, frame] = (version, who)
        return {**out, "version": version}

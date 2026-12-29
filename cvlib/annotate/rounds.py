"""One model going through a data set, for every task the same way: which items, in which order, what became of them.

The rule of a round: **what people do meanwhile stays.** A round takes hours and the editors stay open. An item is
saved only when its labels are still the ones the model started from and its status still belongs to the round;
otherwise it is left as it is and counted as ``changed``, and a later round fills it in.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any

from cvlib.annotate.db import DONE

if TYPE_CHECKING:
    from cvlib.annotate.store import AnnotationStore

Progress = Callable[[int, int], None] | None
STATUSES = {"unlabeled": ("unlabeled",), "all": ("unlabeled", "in_progress"), "analyze": DONE}
MODES = tuple(STATUSES)


def without_predictions(anns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What a new round keeps: everything but the model predictions still waiting for review."""
    return [a for a in anns if not (a["status"] == "pending" and a["source"] == "model")]


class Round:
    """``for work in round`` gives every item that is still to be done. ``totals`` counts what became of them."""

    def __init__(self, store: AnnotationStore, dataset_id: int, mode: str, counts: Iterable[str],
                 progress: Progress = None, wanted: Callable[[list[dict[str, Any]]], bool] | None = None) -> None:
        """``wanted``: whether an item with these labels takes part."""
        self.store, self.mode, self.statuses, self.progress = store, mode, STATUSES[mode], progress
        self.totals = {**dict.fromkeys(counts, 0), "changed": 0}
        self.todo = [it for it, anns in store.iter_annotations(dataset_id, self.statuses)
                     if wanted is None or wanted(anns)]
        self.started = time.time()

    def __iter__(self) -> Iterator[Work]:
        for n, it in enumerate(self.todo):
            work = Work(self, it)
            if work.unchanged():
                yield work
            if self.progress:
                self.progress(n + 1, len(self.todo))

    def report(self, **more: Any) -> dict[str, Any]:
        return {**self.totals, "mode": self.mode, "seconds": round(time.time() - self.started, 1),
                "total": len(self.todo), **more}


class Work:
    """An item as the model gets it, or one frame of a video. ``labels`` are a copy to change and save."""

    def __init__(self, round_: Round, item: dict[str, Any], frame: int | None = None) -> None:
        self.round, self.item, self.frame = round_, item, frame
        self.version = self._version()  # before the labels: what changes in between counts as changed
        self.labels = round_.store.get_annotations(item["id"], frame) if self.version else []

    def _version(self) -> str | None:
        """None when the item was deleted or its status left the round."""
        try:
            self.item = self.round.store.get_item(self.item["id"])
            if self.item["status"] in self.round.statuses:
                return self.round.store.version(self.item["id"], self.frame)
        except KeyError:
            pass
        return None

    def at(self, frame: int) -> Work:
        return Work(self.round, self.item, frame)

    def unchanged(self) -> bool:
        """Whether the item may be saved now; counts it as ``changed`` when not."""
        if self.version is not None and self._version() == self.version:
            return True
        self.round.totals["changed"] += 1
        return False

    def save(self, labels: list[dict[str, Any]]) -> bool:
        """Replace the labels, unless somebody changed the item."""
        if not self.unchanged():
            return False
        self.round.store.save_annotations(self.item["id"], labels, status=self.item["status"], frame=self.frame)
        return True

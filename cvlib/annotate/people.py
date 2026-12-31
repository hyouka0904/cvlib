"""Several people labelling one dataset: whose work is what, and second opinions.

A person is a name, not an account: everyone who has the server's key can use every name. An item knows

* ``assignee``: who shall label it ("" = nobody in particular);
* ``labeled_by``: who labelled it. The name follows the last person who saves until the item is finished; whoever
  corrects it later does not take it over;
* ``reviewed_by``: who set it to *reviewed*.

A second opinion is a dataset of its own in the same project: the same files without any label, so the second person
does not see what the first one did, and snapshots of the first dataset stay as they are.
:func:`cvlib.annotate.agreement.agreement` compares the two.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from sqlalchemy import and_, func, select, update

from cvlib.annotate.db import Item

T = TypeVar("T")
NAME_LENGTH = 60
NOBODY = "-"  # in filters: items that are assigned to nobody


def person(name: str | None) -> str:
    """A name in its stored form; "" for none."""
    text = " ".join((name or "").split())
    if len(text) > NAME_LENGTH:
        raise ValueError(f"a name has at most {NAME_LENGTH} characters")
    if text == NOBODY or not text.isprintable():
        raise ValueError(f"{text!r} is not a name")
    return text


class PeopleStore:
    """Mixin of :class:`cvlib.annotate.store.AnnotationStore`."""

    Session: Any

    def assign(self, dataset_id: int, names: Sequence[str], q: str | None = None, status: str | None = None,
               ids: Sequence[int] | None = None, only_free: bool = False) -> dict[str, int]:
        """Assign the items whose name contains ``q``, with one of the statuses, or those of ``ids``. Several names get
        equal shares, each a run of neighbouring files; ``[""]`` takes the items from everyone. ``only_free``: leave
        out items that are assigned already. Returns how many each name got."""
        people = list(dict.fromkeys(person(n) for n in names))
        if not people or ("" in people and len(people) > 1):
            raise ValueError("give the names of the people")
        if self.task_of(dataset_id) == "action":  # type: ignore[attr-defined]
            return self._assign_sources(dataset_id, people, q, status, ids, only_free)  # type: ignore[attr-defined]
        cond = self._chosen(dataset_id, q, status, None, NOBODY if only_free else None)  # type: ignore[attr-defined]
        if ids is not None:
            cond = and_(cond, Item.id.in_(list(ids)))
        out: dict[str, int] = {}
        with self.Session.begin() as s:
            chosen = list(s.scalars(select(Item.id).where(cond).order_by(Item.id)))
            for i, name in enumerate(people):
                part = chosen[len(chosen) * i // len(people):len(chosen) * (i + 1) // len(people)]
                out[name] = len(part)
                for k in range(0, len(part), 500):
                    s.execute(update(Item).where(Item.id.in_(part[k:k + 500])).values(assignee=name))
        return out

    def people(self, dataset_id: int) -> list[dict[str, Any]]:
        """For everyone who has work or did some: items assigned, how many of them are finished, items labelled and
        reviewed. The entry with the name "" counts the items assigned to nobody."""
        action = self.task_of(dataset_id) == "action"  # type: ignore[attr-defined]
        rows: dict[str, dict[str, Any]] = {}

        def of(name: str) -> dict[str, Any]:
            return rows.setdefault(name, {"name": name, "assigned": 0, "finished": 0, "labeled": 0, "reviewed": 0})

        done = Item.status.in_(("done", "reviewed"))
        if action:
            for assignee, by, finished, reviewer in self._people_of_sources(dataset_id):  # type: ignore[attr-defined]
                of(assignee)["assigned"] += 1
                of(assignee)["finished"] += finished
                for name, key in ((by, "labeled"), (reviewer, "reviewed")):
                    if name:
                        of(name)[key] += 1
            return sorted(rows.values(), key=lambda r: (not r["name"], r["name"].lower()))
        with self.Session() as s:
            for name, finished, n in s.execute(select(Item.assignee, done, func.count())
                                               .where(Item.dataset_id == dataset_id).group_by(Item.assignee, done)):
                of(name)["assigned"] += n
                of(name)["finished"] += n if finished else 0
            for column, key in ((Item.labeled_by, "labeled"), (Item.reviewed_by, "reviewed")):
                for name, n in s.execute(select(column, func.count()).where(Item.dataset_id == dataset_id, column != "")
                                         .group_by(column)):
                    of(name)[key] = n
        return sorted(rows.values(), key=lambda r: (not r["name"], r["name"].lower()))

    def signed(self, item_ids: Sequence[int], name: str | None, write: Callable[[], T]) -> T:
        """What ``write`` returns, which changes the items for a person: the name is checked before anything is
        written, and noted afterwards. Whoever changes an open item labelled it; a correction of a finished one does
        not take it over. Jobs and scripts write without a name and do not need this."""
        who = person(name)
        before = self._unfinished(item_ids)
        out = write()
        self._sign(item_ids, who, before)
        return out

    def _unfinished(self, item_ids: Sequence[int]) -> list[int]:
        with self.Session() as s:
            return list(s.scalars(select(Item.id).where(Item.id.in_(list(item_ids)),
                                                        Item.status.not_in(("done", "reviewed")))))

    def _sign(self, item_ids: Sequence[int], who: str, unfinished: Sequence[int]) -> None:
        """``unfinished``: those that were open before the save. An item set back to *unlabeled* forgets both names."""
        ids = list(item_ids)
        with self.Session.begin() as s:
            s.execute(update(Item).where(Item.id.in_(ids), Item.status == "unlabeled")
                      .values(labeled_by="", reviewed_by="", settled_with=None))
            s.execute(update(Item).where(Item.id.in_(ids), Item.status != "reviewed").values(reviewed_by=""))
            if not who:
                return
            s.execute(update(Item).where(Item.id.in_(list(unfinished)), Item.status.in_(("in_progress", "done")))
                      .values(labeled_by=who))
            s.execute(update(Item).where(Item.id.in_(ids), Item.status == "reviewed", Item.reviewed_by == "")
                      .values(reviewed_by=who))

    def second_dataset(self, dataset_id: int, share: float = 0.1, assignee: str = "", name: str | None = None,
                       status: str | None = None, seed: int = 0) -> dict[str, Any]:
        """A new dataset with a random ``share`` of the files (at least one) and no labels, for somebody else to
        label."""
        if not 0 < share <= 1:
            raise ValueError("the share must be above 0 and at most 1")
        who = person(assignee)
        ds = self.get_dataset(dataset_id)  # type: ignore[attr-defined]
        title = (name or "").strip() or f"{ds['name']} ({who or 'second opinion'})"
        if ds["project"]["task"] == "action":
            if not self._people_of_sources(dataset_id):  # type: ignore[attr-defined]
                raise ValueError("there is no video to label a second time")
            new = self.create_dataset(ds["project_id"], title)  # type: ignore[attr-defined]
            self._copy_sources(dataset_id, new["id"], share, who, seed)  # type: ignore[attr-defined]
            return self.get_dataset(new["id"])  # type: ignore[attr-defined]
        with self.Session() as s:
            rows = list(s.scalars(select(Item).where(self._chosen(dataset_id, None, status, None))  # type: ignore
                                  .order_by(Item.id)))
        if not rows:
            raise ValueError("there is no file to label a second time")
        picked = sorted(random.Random(seed).sample(rows, max(1, round(len(rows) * share))), key=lambda r: r.id)
        new = self.create_dataset(ds["project_id"], title)  # type: ignore[attr-defined]
        now = time.time()
        with self.Session.begin() as s:
            s.add_all(Item(dataset_id=new["id"], assignee=who, updated_at=now,
                           **{k: getattr(r, k) for k in ("kind", "path", "name", "width", "height", "frames", "fps",
                                                         "split", "group")}) for r in picked)
        return self.get_dataset(new["id"])  # type: ignore[attr-defined]

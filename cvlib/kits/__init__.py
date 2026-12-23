"""Task kits: one module per task that shares the generic trainer, evaluation report, prediction and GUI pages.

See :class:`cvlib.kits.base.Kit`. The kit of a task is named by ``Task.kit`` in :mod:`cvlib.tasks`.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cvlib.kits.base import Kit


def kit_class(name: str) -> type[Kit]:
    """The kit class called ``name`` (``Task.kit``, ``module:Class``)."""
    module, _, cls = name.partition(":")
    return getattr(import_module(f"cvlib.kits.{module}"), cls)

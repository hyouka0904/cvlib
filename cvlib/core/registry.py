"""Component registries.

``MODULES`` holds graph components (backbone / neck / head building blocks).
A graph component is an ``nn.Module`` subclass with these class attributes:

* ``Args``: an :class:`cvlib.core.schema.Args` subclass.
* ``ports_in``: number of inputs, or ``"*"`` for one or more.
* ``ports_out``: number of outputs.
* ``infer_shape(in_shapes, args)``: static method mapping input shapes to output
  shapes. A shape is a :class:`cvlib.graph.shapes.Shape`.

Its constructor takes the input shapes and the validated args:
``Module(in_shapes, args)``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Entry:
    name: str
    obj: Any
    category: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


class Registry:
    def __init__(self, name: str) -> None:
        self.name = name
        self._entries: dict[str, Entry] = {}

    def register(self, name: str | None = None, category: str = "", **meta: Any) -> Callable[[Any], Any]:
        def deco(obj: Any) -> Any:
            key = name or obj.__name__
            if key in self._entries:
                raise KeyError(f"{self.name}: '{key}' is already registered")
            self._entries[key] = Entry(key, obj, category, dict(meta))
            return obj

        return deco

    def get(self, name: str) -> Any:
        try:
            return self._entries[name].obj
        except KeyError:
            known = ", ".join(sorted(self._entries)) or "(none)"
            raise KeyError(f"{self.name}: unknown '{name}'. Known: {known}") from None

    def entry(self, name: str) -> Entry:
        self.get(name)
        return self._entries[name]

    def build(self, cfg: dict[str, Any], **extra: Any) -> Any:
        """Build ``cfg = {"type": name, **kwargs}``."""
        cfg = dict(cfg)
        kind = cfg.pop("type")
        return self.get(kind)(**cfg, **extra)

    def names(self) -> list[str]:
        return sorted(self._entries)

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def __iter__(self):
        return iter(self._entries.values())


MODULES = Registry("modules")
CRITERIA = Registry("criteria")
POSTPROCESS = Registry("postprocess")
TRANSFORMS = Registry("transforms")
DATASETS = Registry("datasets")
TRACKERS = Registry("trackers")  # multi-object trackers (cvlib.tracking), inference only
PIPELINE_NODES = Registry("pipeline_nodes")  # pipeline node types (cvlib.pipeline)

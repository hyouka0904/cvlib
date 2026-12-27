"""Graph specification: the YAML format that describes a model's structure.

Nodes reference their inputs by id (never by index), so inserting or removing a
node in the editor does not shift other connections.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError


class Scale(BaseModel):
    model_config = ConfigDict(extra="forbid")
    depth: float = 1.0
    width: float = 1.0


class InputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    channels: int = 3


class NodeSpec(BaseModel):
    id: str
    type: str
    inputs: list[str] = Field(alias="in")
    args: dict[str, Any] = Field(default_factory=dict)
    group: str | None = None  # editor grouping, e.g. "backbone"

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class GraphSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    task: str = "detect"
    scale: Scale = Field(default_factory=Scale)
    scales: dict[str, Scale] = Field(default_factory=dict)  # named presets, e.g. n/s/m/l/x
    inputs: list[InputSpec] = Field(default_factory=lambda: [InputSpec(id="image")])
    nodes: list[NodeSpec]
    outputs: list[str]
    layout: dict[str, list[float]] = Field(default_factory=dict)  # editor positions {node_id: [x, y]}; no effect
    # the folder with the own modules of a finished run (cvlib.custom.snapshot); never read from a file
    _code: str | None = PrivateAttr(None)

    @property
    def code(self) -> str | None:
        return self._code

    def with_code(self, code: str | None) -> GraphSpec:
        """A copy whose own modules come from ``code``."""
        out = self.model_copy()
        out._code = code
        return out

    def with_scale(self, name: str | None) -> GraphSpec:
        """Return a copy that uses the named scale preset."""
        if name is None:
            return self
        if name not in self.scales:
            raise KeyError(f"graph '{self.name}' has no scale '{name}'. Known: {sorted(self.scales)}")
        return self.model_copy(update={"scale": self.scales[name], "name": f"{self.name}-{name}"})

    def override_args(self, overrides: dict[str, dict[str, Any]]) -> GraphSpec:
        """Return a copy with ``{node_id: {arg: value}}`` merged into node args."""
        ids = {n.id for n in self.nodes}
        unknown = set(overrides) - ids
        if unknown:
            raise KeyError(f"override for unknown node(s): {sorted(unknown)}")
        nodes = [
            n.model_copy(update={"args": {**n.args, **overrides[n.id]}}) if n.id in overrides else n
            for n in self.nodes
        ]
        return self.model_copy(update={"nodes": nodes})

    def to_yaml(self) -> str:
        data = self.model_dump(by_alias=True, exclude_defaults=False)
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def load_graph_spec(source: str | Path | dict[str, Any]) -> GraphSpec:
    if isinstance(source, dict):
        return GraphSpec.model_validate(source)
    path = Path(source)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as e:
        raise ValueError(f"{path.name} is no valid YAML: {e}") from None
    if not isinstance(data, dict) or "nodes" not in data:
        raise ValueError(f"{path.name} is no model graph: it has no nodes")
    try:
        return GraphSpec.model_validate(data)
    except ValidationError as e:
        found = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:5])
        raise ValueError(f"{path.name} is no valid model graph: {found}") from None

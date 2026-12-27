"""Pipeline files: a named graph of nodes saved as YAML, and its validation.

.. code-block:: yaml

    version: 1
    name: track-video
    nodes:
      video:    {type: video_input, params: {path: clip.mp4}}
      detector: {type: detection_model, params: {recipe: yolox_s_coco, weights: yolox_s},
                 inputs: {image: video.frame}}
      tracker:  {type: bytetrack, inputs: {detections: detector.detections}}
      mot:      {type: mot_output, inputs: {tracks: tracker.tracks}}

An input is ``<node>.<output port>``. ``position`` (editor layout) is optional. Overrides use the same
dotted keys as recipes: ``nodes.tracker.params.track_thresh=0.6``, ``nodes.tracker.type=sort``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from cvlib.core.config import parse_overrides, set_by_path

SPEC_VERSION = 1
NODE_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")


@dataclass
class Issue:
    level: str  # "error" | "warning"
    message: str
    node: str | None = None
    field: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"level": self.level, "message": self.message, "node": self.node, "field": self.field}

    def __str__(self) -> str:
        where = f"[{self.node}{'.' + self.field if self.field else ''}] " if self.node else ""
        return f"{self.level}: {where}{self.message}"


class PipelineError(ValueError):
    def __init__(self, issues: list[Issue]) -> None:
        self.issues = issues
        super().__init__("; ".join(str(i) for i in issues if i.level == "error"))


@dataclass
class NodeSpec:
    id: str
    type: str
    params: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)
    position: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": self.type}
        if self.params:
            d["params"] = copy.deepcopy(self.params)
        if self.inputs:
            d["inputs"] = dict(self.inputs)
        if self.position is not None:
            d["position"] = [round(float(v), 1) for v in self.position]
        return d


@dataclass
class PipelineSpec:
    name: str
    nodes: dict[str, NodeSpec]
    description: str = ""
    version: int = SPEC_VERSION

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PipelineSpec:
        if not isinstance(d, dict):
            raise PipelineError([Issue("error", "a pipeline file must be a mapping")])
        nodes_in = d.get("nodes") or {}
        if not isinstance(nodes_in, dict):
            raise PipelineError([Issue("error", "'nodes' must map node ids to nodes")])
        nodes = {}
        for nid, nd in nodes_in.items():
            nid = str(nid)
            if not isinstance(nd, dict) or "type" not in nd:
                raise PipelineError([Issue("error", "a node needs a 'type'", nid)])
            inputs = nd.get("inputs") or {}
            params = nd.get("params") or {}
            if not isinstance(inputs, dict) or not isinstance(params, dict):
                raise PipelineError([Issue("error", "'inputs' and 'params' must be mappings", nid)])
            pos = nd.get("position")
            ok_pos = isinstance(pos, (list, tuple)) and len(pos) == 2 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in pos)
            nodes[nid] = NodeSpec(nid, str(nd["type"]), dict(params), {str(k): str(v) for k, v in inputs.items()},
                                  [float(v) for v in pos] if ok_pos else None)  # layout only: a bad one is dropped
        version = d.get("version") or SPEC_VERSION
        if isinstance(version, bool) or not isinstance(version, int):
            raise PipelineError([Issue("error", f"'version' must be a whole number, got {version!r}")])
        return cls(str(d.get("name") or "pipeline"), nodes, str(d.get("description") or ""), version)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"version": self.version, "name": self.name}
        if self.description:
            out["description"] = self.description
        out["nodes"] = {nid: n.to_dict() for nid, n in self.nodes.items()}
        return out

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    @classmethod
    def from_yaml(cls, text: str) -> PipelineSpec:
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as e:
            raise PipelineError([Issue("error", f"not valid YAML: {e}")]) from None
        return cls.from_dict(data or {})

    @classmethod
    def load(cls, path: str | Path, overrides: list[str] | None = None) -> PipelineSpec:
        try:
            text = Path(path).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise PipelineError([Issue("error", f"{Path(path).name} is no text file")]) from None
        spec = cls.from_yaml(text)
        return spec.with_overrides(overrides) if overrides else spec

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_yaml(), encoding="utf-8")
        return path

    def with_overrides(self, overrides: list[str] | None) -> PipelineSpec:
        """Apply ``nodes.<id>.params.<key>=value`` / ``nodes.<id>.type=...`` / ``name=...``. Changing a
        node's type drops the parameters the new type does not have."""
        import cvlib.pipeline.nodes  # noqa: F401  (register the node types)
        from cvlib.core.registry import PIPELINE_NODES

        d = self.to_dict()
        for k, v in parse_overrides(overrides):
            parts = k.split(".")
            if parts[0] == "nodes" and len(parts) < 3:
                raise PipelineError([Issue("error", f"override '{k}': use nodes.<id>.type, nodes.<id>.params.<name> "
                                                    "or nodes.<id>.inputs.<port>")])
            if parts[0] == "nodes" and parts[1] not in d["nodes"]:
                raise PipelineError([Issue("error", f"override '{k}': no node '{parts[1]}'")])
            try:
                set_by_path(d, k, v)
            except (KeyError, TypeError) as e:
                raise PipelineError([Issue("error", f"override '{k}': {e.args[0] if e.args else e}")]) from None
            if parts[0] == "nodes" and parts[2] == "type":
                nd = d["nodes"][parts[1]]
                if str(v) in PIPELINE_NODES:
                    allowed = set(PIPELINE_NODES.get(str(v)).Params.model_fields)
                    nd["params"] = {pk: pv for pk, pv in (nd.get("params") or {}).items() if pk in allowed}
        return PipelineSpec.from_dict(d)

    def digest(self) -> str:
        """Hash of the pipeline without the editor layout."""
        d = self.to_dict()
        for n in d["nodes"].values():
            n.pop("position", None)
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


# ---------------------------------------------------------------------- validation
def _ref(ref: str) -> tuple[str, str] | None:
    node, dot, port = ref.rpartition(".")
    return (node, port) if dot and node and port else None


def topo_order(spec: PipelineSpec) -> tuple[list[str], list[str]]:
    """``(order, nodes on a cycle)``: Kahn's algorithm over the input references."""
    deps = {nid: {r[0] for r in map(_ref, n.inputs.values()) if r and r[0] in spec.nodes}
            for nid, n in spec.nodes.items()}
    order: list[str] = []
    ready = [nid for nid in spec.nodes if not deps[nid]]
    remaining = {nid: set(d) for nid, d in deps.items()}
    while ready:
        nid = ready.pop(0)
        order.append(nid)
        for other, d in remaining.items():
            if nid in d:
                d.discard(nid)
                if not d and other not in order and other not in ready:
                    ready.append(other)
    cycle = [nid for nid in spec.nodes if nid not in order]
    return order, cycle


@dataclass
class CheckContext:
    """What a node's own check can look at: the whole pipeline and whether to touch files and models."""

    spec: PipelineSpec
    deep: bool
    params: dict[str, Any]  # validated params of every node that has valid params

    def upstream(self, node_id: str, port: str) -> NodeSpec | None:
        ref = self.spec.nodes[node_id].inputs.get(port)
        r = _ref(ref) if ref else None
        return self.spec.nodes.get(r[0]) if r else None


def validate(spec: PipelineSpec, deep: bool = True) -> list[Issue]:
    """Every problem in the pipeline, each pointing at its node (and parameter) where it has one.
    ``deep`` also opens files and loads model checkpoints to check them."""
    import cvlib.pipeline.nodes  # noqa: F401  (register the node types)
    from cvlib.core.registry import PIPELINE_NODES
    from cvlib.pipeline.types import compatible

    issues: list[Issue] = []
    err: Callable[..., None] = lambda msg, node=None, fld=None: issues.append(Issue("error", msg, node, fld))  # noqa: E731
    if spec.version != SPEC_VERSION:
        err(f"unsupported pipeline version {spec.version} (this cvlib reads version {SPEC_VERSION})")
    if not spec.nodes:
        err("the pipeline has no nodes")
        return issues
    classes = {}
    params: dict[str, Any] = {}
    for nid, n in spec.nodes.items():
        if not NODE_ID.match(nid):
            err("node ids use letters, digits, '_' and '-' and start with a letter", nid)
        if n.type not in PIPELINE_NODES:
            err(f"unknown node type '{n.type}' (known: {', '.join(PIPELINE_NODES.names())})", nid)
            continue
        cls = classes[nid] = PIPELINE_NODES.get(n.type)
        try:
            params[nid] = cls.Params(**n.params)
        except ValueError as e:
            items = e.errors() if hasattr(e, "errors") else [{"loc": (), "msg": str(e)}]
            for item in items:
                loc = ".".join(str(x) for x in item.get("loc", ())) or None
                msg = item.get("msg", str(e))
                if item.get("type") == "extra_forbidden":
                    msg = "unknown parameter"
                elif item.get("type") == "missing":
                    msg = "required parameter is missing"
                err(msg, nid, loc)
    # wiring
    for nid, n in spec.nodes.items():
        cls = classes.get(nid)
        if cls is None:
            continue
        for port, ref in n.inputs.items():
            if port not in cls.inputs:
                err(f"no input port '{port}' (ports: {', '.join(cls.inputs) or 'none'})", nid, port)
                continue
            r = _ref(ref)
            if r is None or r[0] not in spec.nodes:
                err(f"input '{port}' refers to '{ref}', which is not '<node>.<port>' of an existing node", nid, port)
                continue
            src_cls = classes.get(r[0])
            if src_cls is None:
                continue
            if r[1] not in src_cls.outputs:
                outs = ", ".join(src_cls.outputs) or "none"
                err(f"node '{r[0]}' has no output '{r[1]}' (outputs: {outs})", nid, port)
                continue
            want, got = cls.inputs[port].type, src_cls.outputs[r[1]]
            if not compatible(want, got):
                err(f"input '{port}' takes {want}, but '{ref}' gives {got}", nid, port)
        for port, p in cls.inputs.items():
            if p.required and port not in n.inputs:
                err(f"required input '{port}' ({p.type}) is not connected", nid, port)
        if cls.inputs and not n.inputs and not any(p.required for p in cls.inputs.values()):
            err("no input is connected", nid)
        if cls.one_of_inputs and not any(p in n.inputs for p in cls.one_of_inputs):
            err(f"connect at least one of: {', '.join(cls.one_of_inputs)}", nid)
        both = [p for p in getattr(cls, "exclusive_inputs", ()) if p in n.inputs]
        if len(both) > 1:
            err(f"connect only one of: {', '.join(both)}", nid, both[-1])
    _, cycle = topo_order(spec)
    if cycle:
        for nid in cycle:
            err("the pipeline has a cycle through this node", nid)
    sources = [nid for nid, c in classes.items() if c.category == "input"]
    if len(sources) != 1:
        err(f"a pipeline needs exactly one input node (image, video or pose tracks), found {len(sources)}",
            sources[1] if len(sources) > 1 else None)
    if not any(c.category == "output" for c in classes.values()):
        err("the pipeline has no output node, so nothing would be saved")
    if len(sources) == 1 and not cycle:
        src_cls = classes[sources[0]]
        for nid, c in classes.items():
            if c.needs_video and not src_cls.is_video:
                err(f"{c.label} needs a video input; '{sources[0]}' gives still images", nid)
    # node-specific checks (files, models, parameter combinations) once the structure is sound
    if not any(i.level == "error" for i in issues):
        ctx = CheckContext(spec, deep, params)
        for nid, cls in classes.items():
            if nid in params:
                try:
                    issues.extend(cls.check(nid, params[nid], ctx))
                except Exception as e:  # a broken check must not hide the other issues
                    err(f"check failed: {e}", nid)
    return issues


def check_pipeline_file(path: str | Path, overrides: list[str] | None = None,
                        deep: bool = True) -> tuple[list[str], list[str]]:
    """``(errors, warnings)`` as strings, for the scheduler."""
    try:
        spec = PipelineSpec.load(path, overrides)
    except PipelineError as e:
        return [str(i) for i in e.issues], []
    except OSError as e:
        return [f"cannot read {path}: {e}"], []
    issues = validate(spec, deep)
    return [str(i) for i in issues if i.level == "error"], [str(i) for i in issues if i.level == "warning"]

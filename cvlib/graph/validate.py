"""Static validation and shape inference for graph specs.

Every error names the node it belongs to, so the editor can mark it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args, scale_depth, scale_width
from cvlib.custom.sources import is_own
from cvlib.graph.shapes import Shape
from cvlib.graph.spec import GraphSpec, NodeSpec


@dataclass
class Issue:
    node: str | None
    message: str

    def __str__(self) -> str:
        return f"[{self.node}] {self.message}" if self.node else self.message


class GraphError(ValueError):
    def __init__(self, issues: list[Issue]) -> None:
        self.issues = issues
        super().__init__("graph is invalid:\n" + "\n".join(f"  - {i}" for i in issues))


@dataclass
class ResolvedNode:
    spec: NodeSpec
    cls: Any  # a component class, or the stand-in of an own module (cvlib.custom.adapt.OwnComponent)
    args: Args
    in_shapes: list[Shape]
    out_shapes: list[Shape]


@dataclass
class ResolvedGraph:
    spec: GraphSpec
    order: list[ResolvedNode]
    input_shapes: dict[str, Shape]
    shapes: dict[str, list[Shape]] = field(default_factory=dict)

    def node(self, node_id: str) -> ResolvedNode:
        for n in self.order:
            if n.spec.id == node_id:
                return n
        raise KeyError(node_id)


def _apply_scale(args_cls: type[Args], raw: dict[str, Any], depth: float, width: float) -> dict[str, Any]:
    scaled = dict(raw)
    for name, kind in args_cls.scaled_fields().items():
        if name not in scaled:
            continue
        value = scaled[name]
        if isinstance(value, list):
            scaled[name] = [scale_width(v, width) if kind == "width" else scale_depth(v, depth) for v in value]
        elif isinstance(value, int):
            scaled[name] = scale_width(value, width) if kind == "width" else scale_depth(value, depth)
    return scaled


def _topological_order(spec: GraphSpec, issues: list[Issue]) -> list[NodeSpec]:
    by_id = {n.id: n for n in spec.nodes}
    sources = {i.id for i in spec.inputs}
    state: dict[str, int] = {}  # 1 = visiting, 2 = done
    order: list[NodeSpec] = []

    def visit(node_id: str, trail: list[str]) -> None:
        if state.get(node_id) == 2:
            return
        if state.get(node_id) == 1:
            cycle = " -> ".join(trail[trail.index(node_id):] + [node_id])
            issues.append(Issue(node_id, f"cycle detected: {cycle}"))
            return
        state[node_id] = 1
        for src in by_id[node_id].inputs:
            if src in by_id:
                visit(src, trail + [node_id])
        state[node_id] = 2
        order.append(by_id[node_id])

    for node in spec.nodes:
        for src in node.inputs:
            if src not in by_id and src not in sources:
                issues.append(Issue(node.id, f"input '{src}' does not exist"))
    for node in spec.nodes:
        visit(node.id, [])
    return order


def _own_component(kind: str, code: str | None) -> Any:
    from cvlib.custom.loader import component

    return component(kind, code)


def resolve(spec: GraphSpec) -> ResolvedGraph:
    """Validate ``spec`` and infer every node's input / output shapes.

    Raises :class:`GraphError` listing every problem found.
    """
    issues: list[Issue] = []

    seen: set[str] = set()
    classes: dict[str, Any] = {}
    for i in spec.inputs:
        if i.id in seen:
            issues.append(Issue(i.id, "duplicate id"))
        seen.add(i.id)
    for n in spec.nodes:
        if n.id in seen:
            issues.append(Issue(n.id, "duplicate id"))
        elif not n.id or "." in n.id or hasattr(nn.ModuleDict, n.id):  # the module and its parameters bear this name
            issues.append(Issue(n.id, "this name is reserved (or empty, or contains a dot): choose another id"))
        seen.add(n.id)
        if is_own(n.type):
            try:
                classes[n.type] = _own_component(n.type, spec.code)
            except ValueError as e:
                issues.append(Issue(n.id, str(e)))
        elif n.type in MODULES:
            classes[n.type] = MODULES.get(n.type)
        else:
            issues.append(Issue(n.id, f"unknown component type '{n.type}'"))
    for out in spec.outputs:
        if out not in seen:
            issues.append(Issue(None, f"output '{out}' does not exist"))
    if issues:
        raise GraphError(issues)

    order = _topological_order(spec, issues)
    if issues:
        raise GraphError(issues)

    shapes: dict[str, list[Shape]] = {i.id: [Shape.feature(i.channels, 1)] for i in spec.inputs}
    input_shapes = {i.id: shapes[i.id][0] for i in spec.inputs}
    resolved: list[ResolvedNode] = []
    failed: set[str] = set()
    own = {n.id for n in spec.nodes if is_own(n.type)}

    for node in order:
        if any(src in failed for src in node.inputs):
            failed.add(node.id)
            continue
        cls = classes[node.type]
        ports_in = getattr(cls, "ports_in", 1)
        if ports_in == "*":
            if len(node.inputs) < 1:
                issues.append(Issue(node.id, "needs at least one input"))
                failed.add(node.id)
                continue
        elif len(node.inputs) != ports_in:
            issues.append(Issue(node.id, f"expects {ports_in} input(s), got {len(node.inputs)}"))
            failed.add(node.id)
            continue
        try:
            raw = _apply_scale(cls.Args, node.args, spec.scale.depth, spec.scale.width)
            args = cls.Args.model_validate(raw)
        except ValidationError as e:
            for err in e.errors():
                loc = ".".join(str(p) for p in err["loc"])
                if is_own(node.type) and loc == "num_classes" and err["type"] == "extra_forbidden":
                    issues.append(Issue(node.id, f"{node.type} is the output of the model, but its constructor has no "
                                                 "argument num_classes to set the number of classes with"))
                    continue
                issues.append(Issue(node.id, f"argument '{loc}': {err['msg']}"))
            failed.add(node.id)
            continue
        in_shapes: list[Shape] = []
        for src in node.inputs:
            src_shapes = shapes[src]
            if getattr(cls, "takes_all", False):
                in_shapes += src_shapes
                continue
            if len(src_shapes) != 1:
                issues.append(Issue(node.id, f"input '{src}' has {len(src_shapes)} outputs; put a Pick component "
                                             "between them to choose one"))
            elif src in own and src_shapes[0].kind == "head_output":
                issues.append(Issue(node.id, f"the output of '{src}' cannot be connected: it is not [B, C, H, W], "
                                             "[B, C, T, H, W] or [B, C]"))
            elif src_shapes[0].kind == "tokens" and not getattr(cls, "takes_tokens", False):
                issues.append(Issue(node.id, f"'{src}' gives the tokens of a transformer; put TokensToMap (a feature "
                                             "map) or TokensToVector between them"))
            in_shapes.append(src_shapes[0])
        try:
            out_shapes = list(cls.infer_shape(in_shapes, args))
        except ValueError as e:
            issues.append(Issue(node.id, str(e)))
            failed.add(node.id)
            continue
        ports_out = getattr(cls, "ports_out", 1)
        if ports_out is not None and len(out_shapes) != ports_out:
            issues.append(Issue(node.id, f"internal: produced {len(out_shapes)} outputs, declared {ports_out}"))
        shapes[node.id] = out_shapes
        resolved.append(ResolvedNode(node, cls, args, in_shapes, out_shapes))

    if issues:
        raise GraphError(issues)
    return ResolvedGraph(spec=spec, order=resolved, input_shapes=input_shapes, shapes=shapes)

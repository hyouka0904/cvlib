"""Build an executable ``nn.Module`` from a resolved graph."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from cvlib.graph.spec import GraphSpec
from cvlib.graph.validate import ResolvedGraph, resolve


class GraphModel(nn.Module):
    """Runs graph nodes in topological order.

    Parameters live under ``nodes.<node_id>.*`` so checkpoints map directly to
    the graph's node ids. Nodes whose class sets ``uses_targets = True`` (e.g.
    DETR decoders with denoising queries) also receive ``targets`` and the
    input ``image_size`` as keyword arguments.
    """

    def __init__(self, graph: ResolvedGraph) -> None:
        super().__init__()
        self.graph = graph
        self.spec = graph.spec
        self.nodes = nn.ModuleDict()
        self._plan: list[tuple[str, list[str], bool]] = []
        self._own: dict[str, Any] = {}  # nodes of own modules (cvlib.custom)
        self._outputs: dict[str, int] = {}  # and how many tensors they gave when tried out
        for node in graph.order:
            self.nodes[node.spec.id] = node.cls(node.in_shapes, node.args)
            if hasattr(node.cls, "call"):
                self._own[node.spec.id] = node.cls
                self._outputs[node.spec.id] = len(node.out_shapes)
            self._plan.append((node.spec.id, list(node.spec.inputs), bool(getattr(node.cls, "uses_targets", False))))
        self.input_ids = [i.id for i in graph.spec.inputs]
        self.output_ids = list(graph.spec.outputs)
        self.keep: tuple[str, ...] = ()  # nodes whose outputs of the last run are left in ``kept``
        self.kept: dict[str, Any] = {}

    def forward(self, *inputs: torch.Tensor, targets: list[dict[str, torch.Tensor]] | None = None) -> Any:
        if len(inputs) != len(self.input_ids):
            raise ValueError(f"expected {len(self.input_ids)} inputs, got {len(inputs)}")
        values: dict[str, Any] = dict(zip(self.input_ids, inputs))
        image_size = tuple(inputs[0].shape[-2:])
        if not torch.compiler.is_exporting():  # an exported graph may leave the size free
            image_size = (int(image_size[0]), int(image_size[1]))
        for node_id, srcs, uses_targets in self._plan:
            args = [values[s] for s in srcs]
            own = self._own.get(node_id)
            if own is not None:
                out = own.call(self.nodes[node_id], args, {"targets": targets, "image_size": image_size})
                if node_id not in self.output_ids:
                    n = len(out) if isinstance(out, (list, tuple)) else 1
                    if n != self._outputs[node_id]:
                        raise ValueError(f"node '{node_id}': {own.kind} gives {n} outputs here, but "
                                         f"{self._outputs[node_id]} when it was tried out (a different output while "
                                         "training works only for the output of the model)")
                    if isinstance(out, (list, tuple)) and n == 1:
                        out = out[0]
                values[node_id] = out
            elif uses_targets:
                values[node_id] = self.nodes[node_id](*args, targets=targets, image_size=image_size)
            else:
                values[node_id] = self.nodes[node_id](*args)
        self.kept = {n: values[n] for n in self.keep}
        outs = [values[o] for o in self.output_ids]
        return outs[0] if len(outs) == 1 else tuple(outs)


def build_graph_model(spec: GraphSpec) -> GraphModel:
    return GraphModel(resolve(spec))

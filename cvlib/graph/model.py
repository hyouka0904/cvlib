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
    the graph's node ids.
    """

    def __init__(self, graph: ResolvedGraph) -> None:
        super().__init__()
        self.graph = graph
        self.spec = graph.spec
        self.nodes = nn.ModuleDict()
        self._plan: list[tuple[str, list[str]]] = []
        for node in graph.order:
            self.nodes[node.spec.id] = node.cls(node.in_shapes, node.args)
            self._plan.append((node.spec.id, list(node.spec.inputs)))
        self.input_ids = [i.id for i in graph.spec.inputs]
        self.output_ids = list(graph.spec.outputs)

    def forward(self, *inputs: torch.Tensor) -> Any:
        if len(inputs) != len(self.input_ids):
            raise ValueError(f"expected {len(self.input_ids)} inputs, got {len(inputs)}")
        values: dict[str, Any] = dict(zip(self.input_ids, inputs))
        for node_id, srcs in self._plan:
            values[node_id] = self.nodes[node_id](*[values[s] for s in srcs])
        outs = [values[o] for o in self.output_ids]
        return outs[0] if len(outs) == 1 else tuple(outs)


def build_graph_model(spec: GraphSpec) -> GraphModel:
    return GraphModel(resolve(spec))

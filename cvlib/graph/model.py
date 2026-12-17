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
        for node in graph.order:
            self.nodes[node.spec.id] = node.cls(node.in_shapes, node.args)
            self._plan.append((node.spec.id, list(node.spec.inputs), bool(getattr(node.cls, "uses_targets", False))))
        self.input_ids = [i.id for i in graph.spec.inputs]
        self.output_ids = list(graph.spec.outputs)

    def forward(self, *inputs: torch.Tensor, targets: list[dict[str, torch.Tensor]] | None = None) -> Any:
        if len(inputs) != len(self.input_ids):
            raise ValueError(f"expected {len(self.input_ids)} inputs, got {len(inputs)}")
        values: dict[str, Any] = dict(zip(self.input_ids, inputs))
        image_size = (int(inputs[0].shape[-2]), int(inputs[0].shape[-1]))
        for node_id, srcs, uses_targets in self._plan:
            args = [values[s] for s in srcs]
            if uses_targets:
                values[node_id] = self.nodes[node_id](*args, targets=targets, image_size=image_size)
            else:
                values[node_id] = self.nodes[node_id](*args)
        outs = [values[o] for o in self.output_ids]
        return outs[0] if len(outs) == 1 else tuple(outs)


def build_graph_model(spec: GraphSpec) -> GraphModel:
    return GraphModel(resolve(spec))

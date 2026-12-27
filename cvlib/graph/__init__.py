"""Model graphs: their description, checks and the PyTorch model built from them."""

from cvlib.core.lazy import lazy

_NAMES = {
    "GraphModel": "cvlib.graph.model",
    "build_graph_model": "cvlib.graph.model",
    "Shape": "cvlib.graph.shapes",
    "GraphSpec": "cvlib.graph.spec",
    "NodeSpec": "cvlib.graph.spec",
    "load_graph_spec": "cvlib.graph.spec",
    "GraphError": "cvlib.graph.validate",
    "ResolvedGraph": "cvlib.graph.validate",
    "resolve": "cvlib.graph.validate",
}
__getattr__, __dir__ = lazy(__name__, _NAMES)

__all__ = [
    "GraphModel", "build_graph_model", "Shape", "GraphSpec", "NodeSpec", "load_graph_spec", "GraphError",
    "ResolvedGraph", "resolve",
]

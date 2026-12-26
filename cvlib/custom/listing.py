"""What a file of the user's offers besides components: functions and classes for losses and metrics; experiments."""

from __future__ import annotations

import ast
import inspect
from typing import Any

from cvlib.custom.errors import CustomError
from cvlib.custom.sources import Source, parse

MANY = 300  # a folder may hold a whole project
LIKELY = {"target", "targets", "label", "labels", "mask", "masks", "boxes", "gt", "y", "y_true", "truth", "depth",
          "flow", "predictions"}


def own_functions(source: Source) -> list[dict[str, Any]]:
    """Everything that a ``losses`` or ``metrics`` section can name, the likely ones first; the files are not run.
    ``collects``: a class with ``update`` and ``compute``, which is a metric only."""
    out = []
    for path in source.files() if source.path.exists() else ():
        try:
            tree = parse(path)
        except (CustomError, OSError):
            continue  # a problem of the source, listed there
        prefix = _prefix(source, path)
        for n in tree.body:
            if isinstance(n, ast.FunctionDef) and not n.name.startswith("_") and (n.args.args or n.args.posonlyargs):
                call, collects = n, False
            elif isinstance(n, ast.ClassDef) and not n.name.startswith("_"):
                methods = {m.name: m for m in n.body if isinstance(m, ast.FunctionDef)}
                collects = "update" in methods and "compute" in methods
                found = methods.get("update" if collects else "forward") or methods.get("__call__")
                if found is None or "training_step" in methods:
                    continue
                call = found
            else:
                continue
            args = [a.arg for a in (*call.args.posonlyargs, *call.args.args, *call.args.kwonlyargs) if a.arg != "self"]
            out.append({"name": f"{prefix}.{n.name}", "line": n.lineno, "args": args, "collects": collects,
                        "doc": (ast.get_docstring(n) or "").split("\n\n")[0].replace("\n", " "),
                        "likely": bool(LIKELY & set(args[1:])) or collects})
    out.sort(key=lambda f: not f["likely"])
    return out[:MANY]


def _prefix(source: Source, path: Any) -> str:
    if source.is_file:
        return source.name
    parts = path.relative_to(source.path).with_suffix("").parts
    return ".".join([source.name, *(parts[:-1] if parts[-1] == "__init__" else parts)])


def describe_experiment(kind: str, cls: type, line: int) -> dict[str, Any]:
    from cvlib.experiment import Experiment

    args = {}
    for p in list(inspect.signature(cls.__init__).parameters.values())[1:]:
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
            args[p.name] = None if p.default is p.empty else p.default
    metrics = getattr(cls, "metrics", None)
    has_data = getattr(cls, "dataset", None) not in (None, Experiment.dataset)
    return {"name": kind, "line": line, "doc": (cls.__doc__ or "").strip().split("\n\n")[0].replace("\n", " "),
            "args": {k: v if isinstance(v, (int, float, str, bool, list)) or v is None else str(v)
                     for k, v in args.items()},
            "metrics": dict(metrics) if isinstance(metrics, dict) else {}, "data": has_data,
            "scene": any(c.__module__ == "cvlib.scene.experiment" for c in cls.__mro__),
            "optimizers": getattr(cls, "optimizers", None) not in (None, Experiment.optimizers)}

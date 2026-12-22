"""What the server offers: recipes, model graphs, components, benchmark records, weights.
Edited graphs and derived recipes are written under the ``user`` root only.

Configs are addressed by an id ``<root>/<relative path>``: ``builtin/...`` for the repository's ``configs``
directory and ``user/...`` for ``$CVLIB_HOME/configs``. Ids never escape their root.
"""

from __future__ import annotations

import os
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import yaml

import cvlib
from cvlib.core.config import PATH_KEYS, expand_vars, load_yaml
from cvlib.weights.download import cvlib_home


def config_roots() -> dict[str, Path]:
    roots = {}
    builtin = Path(cvlib.__file__).resolve().parents[1] / "configs"
    if builtin.is_dir():
        roots["builtin"] = builtin
    roots["user"] = cvlib_home() / "configs"
    return roots


def resolve_config(ref: str) -> Path:
    """Config id (``builtin/recipes/x.yaml``) or an existing absolute path -> file path."""
    root_name, _, rel = ref.partition("/")
    roots = config_roots()
    if root_name in roots and rel:
        root = roots[root_name].resolve()
        path = (root / rel).resolve()
        if not path.is_relative_to(root):
            raise KeyError(f"'{ref}' points outside its config root")
        if not path.is_file():
            raise KeyError(f"no config '{ref}'")
        return path
    path = Path(ref)
    if path.is_absolute() and path.is_file():
        return path
    raise KeyError(f"no config '{ref}'")


def config_id(path: Path) -> str | None:
    path = Path(path).resolve()
    for name, root in config_roots().items():
        root = root.resolve()
        if path.is_relative_to(root):
            return f"{name}/{path.relative_to(root).as_posix()}"
    return None


def _files(kind: str) -> list[tuple[str, Path]]:
    out = []
    for name, root in config_roots().items():
        d = root / kind
        if d.is_dir():
            out += [(f"{name}/{kind}/{p.relative_to(d).as_posix()}", p) for p in sorted(d.rglob("*.yaml"))]
    return out


def _get(d: Any, *keys: str) -> Any:
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def recipe_summary(rid: str, path: Path) -> dict[str, Any]:
    try:
        r = load_yaml(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as e:
        return {"id": rid, "name": path.stem, "error": str(e)}
    if not isinstance(r, dict):
        return {"id": rid, "name": path.stem, "error": "a recipe is a YAML mapping"}
    model = r.get("model")
    model_id = config_id((path.parent / expand_vars(model)).resolve()) if isinstance(model, str) else None
    return {
        "id": rid, "name": path.stem, "model": model_id or model, "task": _graph_task(path, model),
        "scale": r.get("scale"),
        "num_classes": r.get("num_classes"), "img_size": _get(r, "data", "img_size"),
        "train_set": _get(r, "data", "train", "ann_file"), "val_set": _get(r, "data", "val", "ann_file"),
        "epochs": _get(r, "schedule", "epochs"), "schedule": _get(r, "schedule", "type"),
        "augment": _get(r, "augment", "pipeline"), "optimizer": _get(r, "optim", "type"),
        "lr": _get(r, "optim", "lr"), "batch": _get(r, "train", "batch"),
        "criterion": _get(r, "criterion", "type"), "pretrained": r.get("pretrained"),
    }


def _graph_task(recipe_path: Path, model: Any) -> str | None:
    """Task declared by a recipe's model graph (None when the graph cannot be read)."""
    if not isinstance(model, str):
        return None
    try:
        g = yaml.safe_load((recipe_path.parent / expand_vars(model)).resolve().read_text(encoding="utf-8"))
        return str((g or {}).get("task", "detect"))
    except (OSError, yaml.YAMLError, AttributeError):
        return None


def list_recipes() -> list[dict[str, Any]]:
    return [recipe_summary(rid, p) for rid, p in _files("recipes")]


def list_graphs() -> list[dict[str, Any]]:
    out = []
    for gid, p in _files("models"):
        try:
            g = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            nodes = g.get("nodes") or []
            groups: dict[str, int] = {}
            for n in nodes:
                groups[n.get("group") or "other"] = groups.get(n.get("group") or "other", 0) + 1
            out.append({"id": gid, "name": g.get("name", p.stem), "task": g.get("task", "detect"),
                        "scales": sorted(g.get("scales") or {}), "nodes": len(nodes), "groups": groups})
        except (OSError, yaml.YAMLError, AttributeError) as e:
            out.append({"id": gid, "name": p.stem, "error": str(e)})
    return out


def _stride(s: Fraction) -> float | str:
    return int(s) if s.denominator == 1 else f"{s.numerator}/{s.denominator}"


def _shape(s: Any) -> dict[str, Any]:
    return {"channels": s.channels, "stride": _stride(s.stride), "kind": s.kind}


def graph_info(source: str | Path | dict[str, Any], scale: str | None = None, params: bool = False) -> dict[str, Any]:
    """A graph for the editor: nodes with raw and resolved args, output shapes and (optionally) parameter counts.

    An invalid graph still returns its nodes, plus ``issues`` naming the node at fault.
    """
    from pydantic import ValidationError

    import cvlib.modules  # noqa: F401
    from cvlib.core.registry import MODULES
    from cvlib.graph import GraphError, build_graph_model, load_graph_spec, resolve

    try:
        spec = load_graph_spec(source)
        spec = spec.with_scale(scale)
    except (ValidationError, KeyError, yaml.YAMLError, TypeError, ValueError) as e:
        return {"valid": False, "issues": [{"node": None, "message": str(e)}], "nodes": []}
    info: dict[str, Any] = {
        "name": spec.name, "task": spec.task, "scale": spec.scale.model_dump(),
        "scales": {k: v.model_dump() for k, v in spec.scales.items()},
        "inputs": [i.model_dump() for i in spec.inputs], "outputs": spec.outputs, "layout": spec.layout,
        "nodes": [{"id": n.id, "type": n.type, "group": n.group, "inputs": n.inputs, "args": n.args,
                   "category": MODULES.entry(n.type).category if n.type in MODULES else None}
                  for n in spec.nodes],
        "valid": True, "issues": [],
    }
    from cvlib.tasks import check_graph

    task_issues = [{"node": n, "message": m} for n, m in check_graph(spec)]
    if task_issues:
        info["valid"], info["issues"] = False, task_issues
    try:
        graph = resolve(spec)
    except GraphError as e:
        info["valid"] = False
        info["issues"] = task_issues + [{"node": i.node, "message": i.message} for i in e.issues]
        return info
    by_id = {n["id"]: n for n in info["nodes"]}
    for rn in graph.order:
        n = by_id[rn.spec.id]
        n["resolved_args"] = rn.args.model_dump(mode="json")
        n["in_shapes"] = [_shape(s) for s in rn.in_shapes]
        n["out_shapes"] = [_shape(s) for s in rn.out_shapes]
    if params:
        model = build_graph_model(spec)
        for nid, n in by_id.items():
            n["params"] = sum(p.numel() for p in model.nodes[nid].parameters())
        info["total_params"] = sum(p.numel() for p in model.parameters())
    return info


NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")


def _user_file(kind: str, name: str, overwrite: bool) -> Path:
    stem = name[:-5] if name.endswith(".yaml") else name
    if not NAME_RE.match(stem) or ".." in stem:
        raise ValueError("names use letters, digits, '.', '_' and '-' (at most 80)")
    path = config_roots()["user"] / kind / f"{stem}.yaml"
    if path.exists() and not overwrite:
        raise FileExistsError(f"user/{kind}/{path.name} exists")
    return path


def save_graph(name: str, text: str, overwrite: bool = False) -> dict[str, Any]:
    """Store an edited graph as ``user/models/<name>.yaml``. The YAML must parse as a graph spec;
    wiring problems are reported but do not stop saving a draft."""
    from cvlib.graph import load_graph_spec

    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("expected a YAML mapping")
    load_graph_spec(data)
    path = _user_file("models", name, overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    info = graph_info(path)
    return {"id": config_id(path), "valid": info["valid"], "issues": info["issues"]}


def derive_recipe(base_ref: str, graph_ref: str, name: str, overwrite: bool = False) -> dict[str, Any]:
    """Copy a recipe as ``user/recipes/<name>.yaml`` with its ``model`` pointing at another graph.
    Relative paths of the base recipe are made absolute so they keep pointing at the same files."""
    base = resolve_config(base_ref)
    graph = resolve_config(graph_ref)
    data = load_yaml(base.read_text(encoding="utf-8")) or {}

    def fix(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: (str((base.parent / v).resolve()) if k in PATH_KEYS and isinstance(v, str) and v
                        and "${" not in v and not Path(v).expanduser().is_absolute() else fix(v))
                    for k, v in node.items()}
        if isinstance(node, list):
            return [fix(v) for v in node]
        return node

    data = fix(data)
    _check_task(data, graph, base_ref)
    path = _user_file("recipes", name, overwrite)
    try:
        data["model"] = Path(os.path.relpath(graph, path.parent)).as_posix()
    except ValueError:  # another drive on Windows
        data["model"] = str(graph)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"# Derived from {config_id(base) or base} with the graph {config_id(graph) or graph}.\n"
    path.write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    rid = config_id(path)
    return recipe_summary(rid, path)


def _check_task(recipe: dict[str, Any], graph: Path, base_ref: str) -> None:
    """Refuse a base recipe whose criterion / postprocess / augmentation do not fit the graph's task."""
    from cvlib.graph.spec import load_graph_spec
    from cvlib.tasks import check_compatibility, get_task

    task = get_task(load_graph_spec(graph).task)
    errors = check_compatibility(task, recipe)
    if errors:
        fitting = [r["name"] for r in list_recipes() if r.get("task") == task.name and not r.get("error")]
        hint = f" Pick a base recipe made for {task.label.lower()}" + (f", e.g. {', '.join(fitting[:3])}." if fitting
                                                                       else ".")
        raise ValueError(f"base recipe {base_ref} does not fit this graph: {'; '.join(errors)}.{hint}")


def components() -> list[dict[str, Any]]:
    import cvlib.modules  # noqa: F401
    from cvlib.core.registry import MODULES

    out = []
    for e in sorted(MODULES, key=lambda e: e.name):
        cls = e.obj
        doc = (cls.__doc__ or "").strip().split("\n\n")[0].replace("\n", " ")
        out.append({"name": e.name, "category": e.category, "ports_in": getattr(cls, "ports_in", 1),
                    "ports_out": getattr(cls, "ports_out", 1), "uses_targets": bool(getattr(cls, "uses_targets", 0)),
                    "doc": doc, "args_schema": cls.Args.model_json_schema(), "scaled": cls.Args.scaled_fields()})
    return out


def benchmark_records(results_dir: Path | None) -> list[dict[str, Any]]:
    from cvlib.engine.report import load_records

    if results_dir is None or not Path(results_dir).is_dir():
        return []
    out = []
    for rec in load_records([results_dir]):
        rec["_file"] = Path(rec["_file"]).relative_to(results_dir).as_posix()
        out.append(rec)
    return out


def weights() -> list[dict[str, Any]]:
    from cvlib.weights.download import SOURCES

    cache = cvlib_home() / "weights"
    out = []
    for name, s in SOURCES.items():
        out.append({"name": name, "url": s.url, "converter": s.converter, "license": s.license,
                    "downloaded": (cache / Path(s.url).name).exists()})
    return out


PAPER_DATASET = ("instances_val2017", 5000)  # what the published box AP is measured on


def leaderboard(results_dir: Path | None, paper_file: Path | None) -> list[dict[str, Any]]:
    """Published AP per model, joined with cvlib's own records (size / speed from bench, AP from eval).
    A record of another dataset or of a part of COCO val2017 (a trial run) says nothing about the published AP."""
    if paper_file is None or not Path(paper_file).is_file():
        return []
    models = (yaml.safe_load(Path(paper_file).read_text(encoding="utf-8")) or {}).get("models") or []
    records = benchmark_records(results_dir)
    out = []
    for m in models:
        mine = [r for r in records if Path(str(r.get("recipe", ""))).stem == m["recipe"]]
        bench = next((r for r in reversed(mine) if r["kind"] == "bench"), None)
        evals = [r for r in mine if r["kind"] == "eval" and (r.get("metrics") or {}).get("AP") is not None
                 and (r.get("dataset"), r.get("images")) == PAPER_DATASET]
        best = max(evals, key=lambda r: r["metrics"]["AP"], default=None)
        speed = [r["speed"] for r in mine if r["kind"] == "bench" and r.get("speed")]
        size = (bench or {}).get("size", {})
        out.append({
            **m, "recipe_id": f"builtin/recipes/{m['recipe']}.yaml",
            "params": size.get("params"), "gflops": size.get("gflops"),
            "speed": speed[-1] if speed else None,
            "cvlib_ap": round(best["metrics"]["AP"] * 100, 1) if best else None,
            "verified": bool(best) and abs(best["metrics"]["AP"] * 100 - float(m["ap"])) <= 0.3,
        })
    return sorted(out, key=lambda r: -float(r["ap"]))

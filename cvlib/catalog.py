"""What the server offers: recipes, model graphs, components, benchmark records, weights.
Edited graphs and derived recipes are written under the ``user`` root only.

Configs are addressed by an id ``<root>/<relative path>``: ``builtin/...`` for the repository's ``configs``
directory and ``user/...`` for ``$CVLIB_HOME/configs``. Ids never escape their root.
"""

from __future__ import annotations

import json
import os
import re
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from cvlib.core.config import PATH_KEYS, expand_vars, load_recipe, load_yaml
from cvlib.home import cvlib_home, share_dir


def config_roots() -> dict[str, Path]:
    roots = {}
    builtin = share_dir() / "configs"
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


def find_recipe(name: str) -> Path | None:
    """A recipe by the short name to type, or by its file; a user's recipe hides a built-in one of that name."""
    path = Path(name).expanduser()
    if path.suffix in (".yaml", ".yml") and path.is_file():
        return path.resolve()
    found = {rid.split("/recipes/", 1)[1]: p for rid, p in _files("recipes")}
    return found.get(f"{name.removesuffix('.yaml')}.yaml")


def recipe_names() -> list[str]:
    """The names :func:`find_recipe` takes."""
    return [rid.split("/recipes/", 1)[1].removesuffix(".yaml") for rid, _ in _files("recipes")]


def config_id(path: Path) -> str | None:
    path = Path(path).resolve()
    for name, root in config_roots().items():
        root = root.resolve()
        if path.is_relative_to(root):
            return f"{name}/{path.relative_to(root).as_posix()}"
    # a job of an earlier version: its recipe is kept beside the ones of this version (cvlib.selfinstall)
    share = share_dir()
    if share.parent.name == "share" and path.is_relative_to(share.parent.resolve()):
        parts = path.relative_to(share.parent.resolve()).parts
        if len(parts) > 2 and parts[1] == "configs":
            return f"builtin/{'/'.join(parts[2:])}"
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


# Lists read every recipe and graph again and again. Known by their text, so an edited file is never served old; the
# results are shared: read them only.
_recipe_of = lru_cache(maxsize=1024)(load_yaml)


@lru_cache(maxsize=1024)
def _graph_of(text: str) -> Any:
    return yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))  # noqa: S506  (both are safe)


def recipe_summary(rid: str, path: Path) -> dict[str, Any]:
    try:
        r = _recipe_of(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as e:
        return {"id": rid, "name": path.stem, "error": str(e)}
    if not isinstance(r, dict):
        return {"id": rid, "name": path.stem, "error": "a recipe is a YAML mapping"}
    model = r.get("model")
    model_id = config_id((path.parent / expand_vars(model)).resolve()) if isinstance(model, str) else None
    return {
        "id": rid, "name": path.stem, "model": model_id or model, "task": recipe_task_name(path, r),
        "experiment": r.get("experiment"), "own": own_parts(path, r),
        "losses": r.get("losses"), "metrics": r.get("metrics"), "lora": r.get("lora"), "distill": r.get("distill"),
        "scale": r.get("scale"),
        "num_classes": r.get("num_classes"), "img_size": _get(r, "data", "img_size"),
        "train_set": _get(r, "data", "train", "ann_file"), "val_set": _get(r, "data", "val", "ann_file"),
        "epochs": _get(r, "schedule", "epochs"), "schedule": _get(r, "schedule", "type"),
        "augment": _get(r, "augment", "pipeline"), "optimizer": _get(r, "optim", "type"),
        "lr": _get(r, "optim", "lr"), "batch": _get(r, "train", "batch"),
        "criterion": _get(r, "criterion", "type"), "pretrained": r.get("pretrained"),
    }


def recipe_task_name(recipe_path: Path, recipe: dict[str, Any]) -> str | None:
    """Task of a recipe: ``own`` for an own experiment, else the one of its model graph."""
    return "own" if recipe.get("experiment") else _graph_task(recipe_path, recipe.get("model"))


def own_parts(recipe_path: Path, recipe: dict[str, Any]) -> list[str]:
    """The own losses, metrics, experiment and model components that a recipe names. Read loosely: what is wrong with a
    recipe is said when it is used."""
    from cvlib.custom.sources import is_own

    nodes = (_graph(recipe_path, recipe.get("model")) or {}).get("nodes")
    if isinstance(nodes, dict):
        nodes = list(nodes.values())
    entries = [e for part in (nodes, recipe.get("losses"), recipe.get("metrics")) if isinstance(part, list)
               for e in part]
    names = [recipe.get("experiment"), *(e.get("type") if isinstance(e, dict) else e for e in entries)]
    return sorted({n for n in names if isinstance(n, str) and is_own(n)})


def _graph_task(recipe_path: Path, model: Any) -> str | None:
    """Task declared by a recipe's model graph (None when the graph cannot be read)."""
    g = _graph(recipe_path, model)
    return None if g is None else str(g.get("task", "detect"))


def _graph(recipe_path: Path, model: Any) -> dict[str, Any] | None:
    if not isinstance(model, str):
        return None
    try:
        g = _graph_of((recipe_path.parent / expand_vars(model)).resolve().read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None
    return g if isinstance(g, dict) else None


def task_list() -> list[dict[str, Any]]:
    from cvlib.kits import kit_class
    from cvlib.tasks import TASKS

    out = []
    for t in TASKS.values():
        kit = kit_class(t.kit) if t.kit else None
        better = kit.metric_info[kit.best].better if kit and kit.best else "higher"
        out.append({"name": t.name, "label": t.label, "metric": kit.best if kit else t.primary_metric,
                    "better": better, "kit": kit is not None,
                    "inputs": kit.inputs if kit else "poses" if t.sequence else "image",
                    "frames": kit.frames if kit else True})
    return out


def list_recipes() -> list[dict[str, Any]]:
    return [recipe_summary(rid, p) for rid, p in _files("recipes")]


def list_graphs() -> list[dict[str, Any]]:
    out = []
    for gid, p in _files("models"):
        try:
            g = _graph_of(p.read_text(encoding="utf-8")) or {}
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
    from cvlib.custom import helper
    from cvlib.custom.snapshot import own_types
    from cvlib.custom.sources import is_own

    if own_types(spec) and not helper.inside():  # the user's code runs in a process of its own
        try:
            return helper.ask_about(own_types(spec), "graph_info", scale=scale, params=params,
                                    source=source if isinstance(source, dict) else {"path": str(source)})
        except helper.CustomError as e:
            problem = str(e)
    else:
        problem = ""
    info: dict[str, Any] = {
        "name": spec.name, "task": spec.task, "scale": spec.scale.model_dump(),
        "scales": {k: v.model_dump() for k, v in spec.scales.items()},
        "inputs": [i.model_dump() for i in spec.inputs], "outputs": spec.outputs, "layout": spec.layout,
        "nodes": [{"id": n.id, "type": n.type, "group": n.group, "inputs": n.inputs, "args": n.args,
                   "category": "own" if is_own(n.type) else
                   MODULES.entry(n.type).category if n.type in MODULES else None}
                  for n in spec.nodes],
        "valid": True, "issues": [],
    }
    if problem:
        return {**info, "valid": False, "issues": [{"node": n.id, "message": problem} for n in spec.nodes
                                                   if is_own(n.type)]}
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
        try:
            model = build_graph_model(spec)
        except (RuntimeError, ValueError, TypeError) as e:  # sizes that no layer can have
            info["valid"], info["issues"] = False, [{"node": None, "message": f"the model cannot be built: {e}"}]
            return info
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
                        and "${" not in v and not Path(v).expanduser().is_absolute() else v if k == "args"
                        else fix(v)) for k, v in node.items()}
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


def experiment_recipe(kind: str, name: str | None = None, overwrite: bool = False,
                      scene: str | None = None) -> dict[str, Any]:
    """Write ``user/recipes/<name>.yaml`` that trains the user's experiment ``kind``. One that learns a scene
    (:class:`cvlib.scene.experiment.SceneExperiment`) gets ``scene``, or the scene added last."""
    from cvlib.custom.helper import own_components

    found = next((e for s in own_components()["sources"] for e in s["experiments"] if e["name"] == kind), None)
    if found is None:
        raise ValueError(f"no experiment {kind} among your modules (a class with a training_step)")
    if found.get("scene"):
        from cvlib.scene.scene import list_scenes

        rows = [s for s in list_scenes() if not s.get("error")]
        scene = scene or (max(rows, key=lambda s: s["created"])["name"] if rows else None)
        if scene is None:
            raise ValueError(f"{kind} learns a scene, and there is none yet: add one (Data page, or cvlib scene)")
        if scene not in [s["name"] for s in rows]:
            raise ValueError(f"there is no scene {scene}")
    elif scene:
        raise ValueError(f"{kind} is no experiment on scenes")
    path = _user_file("recipes", name or kind.rsplit(".", 1)[-1], overwrite)
    needed = [k for k, v in found["args"].items() if v is None]
    text = f"# Trains {kind} (docs/en/features/own-training.md).\nexperiment: {kind}\n"
    args = {k: v for k, v in found["args"].items() if v is not None}
    text += yaml.safe_dump({"args": args}, sort_keys=False, allow_unicode=True) if args or not needed else "args:\n"
    text += "".join(f"  # {k}: ...\n" for k in needed)
    if scene:
        text += yaml.safe_dump({"data": {"train": {"scene": scene}, "val": {"scene": scene, "lpips": "none"}}},
                               sort_keys=False, allow_unicode=True)
        text += "# the example arguments near, far and radius are lengths of the scene: set them to fit it\n" \
            if {"near", "far"} & set(found["args"]) else ""
    else:
        text += "# data:                     # what the class's dataset() gets for each split\n" \
                "#   train: {root: /path}\n"
    if found["data"] and not scene:
        text += "train: {batch: 16, seed: 0}\nschedule: {epochs: 10}      # {type: cosine, warmup_epochs: 1} scales " \
                "the learning rate\n"
    else:
        text += "train: {steps: 1000, eval_steps: 100, seed: 0}\n"
    if not found["optimizers"]:
        text += "optim: {type: AdamW, lr: 0.001}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return {**recipe_summary(config_id(path), path), "path": str(path)}


def _check_task(recipe: dict[str, Any], graph: Path, base_ref: str) -> None:
    """Refuse a base recipe whose criterion / postprocess / augmentation do not fit the graph's task."""
    from cvlib.graph.spec import load_graph_spec
    from cvlib.tasks import check_compatibility, check_head, get_task, output_heads

    spec = load_graph_spec(graph)
    task, heads = get_task(spec.task), output_heads(spec)
    errors = check_compatibility(task, recipe) or check_head(spec, recipe)
    if errors:
        def same_head(ref: str) -> bool:
            try:
                return output_heads(load_graph_spec(resolve_config(ref))) == heads
            except (OSError, ValueError):
                return False

        fitting = [r["name"] for r in list_recipes() if r.get("task") == task.name and not r.get("error")
                   and r.get("model") and same_head(r["model"])]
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


def _paper(paper_file: Path | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if paper_file is None or not Path(paper_file).is_file():
        return {}, []
    data = yaml.safe_load(Path(paper_file).read_text(encoding="utf-8")) or {}
    return data.get("protocols") or {}, data.get("models") or []


def published(paper_file: Path) -> list[dict[str, Any]]:
    """The published models as listed, without measurements."""
    return _paper(paper_file)[1]


# published weights of whole models that have no line in the leaderboard, as cvlib knows no score of theirs that a paper
# reports under the same conditions
OTHER_WEIGHTS = {"crnn_english": "crnn_english_g2", "midas_small_nyu": "midas_v21_small", "raft_things": "raft_things",
                 "r2plus1d_r18_k400": "r2plus1d_r18_k400", "stcn_davis": "stcn"}


def published_weights(paper_file: Path | None) -> dict[str, str]:
    """The weights that make a built-in recipe the published model, by recipe id."""
    known = {**OTHER_WEIGHTS, **{m["recipe"]: m["weights"] for m in _paper(paper_file)[1] if m.get("weights")}}
    return {f"builtin/recipes/{r}.yaml": w for r, w in known.items()}


def queue_models(scheduler: Any, recipes: list[str], kind: str = "eval", limit: int | None = None,
                 gpus: int | None = None, half: bool = False,
                 paper_file: Path | None = None) -> tuple[list[Any], list[dict[str, str]]]:
    """Queue the evaluation (or speed measurement: ``bench``) of several models of the leaderboard, each with its
    official weights. Returns the jobs, and the models that cannot run here (missing data) with the reason."""
    rows = {r["recipe"]: r for r in leaderboard(None, paper_file)}
    if unknown := [r for r in recipes if r not in rows]:
        raise ValueError(f"not in the table: {', '.join(unknown)}")
    jobs, errors = [], []
    for name in dict.fromkeys(recipes):
        row = rows[name]
        extra = ["--weights", row["weights"]]
        if kind == "eval":
            extra += [str(share_dir() / a) if a.startswith("configs/") else a for a in row["eval_args"]]
        if kind == "eval" and limit:
            extra += ["--limit", str(limit)]
        if kind == "bench" and half:
            extra += ["--half"]
        try:
            path = resolve_config(row["recipe_id"])
            if kind == "eval" and (missing := missing_data(path)):
                raise ValueError(f"no validation data at {missing}")
            label = "trial" if kind == "eval" and limit else kind
            jobs.append(scheduler.add(path, kind=kind, name=f"{row['name']} {label}", gpus=gpus, extra_args=extra))
        except (ValueError, KeyError) as e:
            errors.append({"recipe": name, "error": str(e.args[0]) if e.args else str(e)})
    return jobs, errors


def leaderboard(results_dir: Path | None, paper_file: Path | None,
                jobs: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Published numbers per model and task, joined with cvlib's own records: those in ``results_dir`` and the ones of
    finished jobs (``jobs``). ``measured`` is the best result on the whole validation set of the paper's protocol; a
    record of another dataset or of a part of it says nothing about the published number and goes to ``trial``.
    Records of external models (:mod:`cvlib.external`) are never taken for a reproduction."""
    protocols, models = _paper(paper_file)
    records = benchmark_records(results_dir) + list(jobs or [])
    records = [r for r in records if not r.get("external")]
    out = []
    for m in models:
        task = m.get("task", "detect")
        proto = protocols.get(task) or {}
        metric = proto.get("metric", "AP")
        mine = [r for r in records if Path(str(r.get("recipe", ""))).stem == m["recipe"]]
        sizes = [r["size"] for r in mine if r["kind"] == "bench" and r.get("size")]
        speed = [r["speed"] for r in mine if r["kind"] == "bench" and r.get("speed")]
        evals = [r for r in mine if r["kind"] == "eval" and (r.get("metrics") or {}).get(metric) is not None]
        full = [r for r in evals if m.get("comparable", True) and r.get("dataset") == proto.get("dataset")
                and r.get("images") == proto.get("images")
                and r.get("protocol") == proto.get("protocol")]
        best = max(full, key=lambda r: r["metrics"][metric], default=None)
        measured = float(best["metrics"][metric]) * 100 if best else None
        other = [r for r in evals if r not in full]
        out.append({
            "note": None, **m, "task": task, "recipe_id": f"builtin/recipes/{m['recipe']}.yaml", "metric": metric,
            "metric_label": proto.get("label", metric), "set": proto.get("set"),
            "dataset": proto.get("dataset"), "protocol": proto.get("protocol"),
            "comparable": bool(m.get("comparable", True)), "images": proto.get("images"),
            "params": sizes[-1].get("params") if sizes else None, "gflops": sizes[-1].get("gflops") if sizes else None,
            "speed": speed[-1] if speed else None, "measured": None if measured is None else round(measured, 1),
            "verified": measured is not None and abs(measured - float(m["published"])) <= proto.get("tolerance", 0.3),
            "eval_args": list(proto.get("args") or []),
            "trial": {"value": round(float(other[-1]["metrics"][metric]) * 100, 1), "images": other[-1].get("images"),
                      "job": other[-1].get("_job")} if other else None,
        })
    order = {t: i for i, t in enumerate(protocols)}
    return sorted(out, key=lambda r: (order.get(r["task"], len(order)), -float(r["published"])))


def job_records(jobs: list[Any]) -> list[dict[str, Any]]:
    """Result records of finished eval / bench jobs that ran a recipe as it is: settings that do not change what is
    measured (data loading, device, paths) are allowed, anything else makes it another experiment."""
    harmless = ("data.num_workers", "train.", "optim.", "schedule.", "data.val.", "data.train.")
    out = []
    for j in jobs:
        if j.kind not in ("eval", "bench") or j.status != "done":
            continue
        if any(not str(o).startswith(harmless) for o in j.overrides or []):
            continue
        ref = config_id(Path(j.recipe))
        if not ref or not ref.startswith("builtin/"):
            continue
        try:
            rec = json.loads((Path(j.work_dir) / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict) and rec.get("kind") in ("eval", "bench"):
            out.append({**rec, "_job": j.id})
    return out


def external_records(results_dir: Path | None, jobs: list[Any]) -> list[dict[str, Any]]:
    """Evaluations of external models, newest first: of finished jobs, then of the results folder."""
    out = []
    for j in jobs:
        if j.kind != "external" or j.status != "done":
            continue
        try:
            rec = json.loads((Path(j.work_dir) / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict) and rec.get("external"):
            out.append({**rec, "_job": j.id})
    out += [r for r in benchmark_records(results_dir) if r.get("external")]
    keep = ("name", "task", "metric", "metrics", "dataset", "images", "trial", "protocol", "external", "size", "speed",
            "_job", "_file")
    return [{k: r.get(k) for k in keep} for r in out]


def missing_data(recipe_path: Path) -> str | None:
    """The first validation path of a recipe that does not exist, or ``None``."""
    val = (load_recipe(recipe_path).get("data") or {}).get("val") or {}
    for key in ("root", "ann_file", "img_dir"):
        if val.get(key) and not Path(str(val[key])).exists():
            return str(val[key])
    return None

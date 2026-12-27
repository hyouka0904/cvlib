"""Studies: several trainings that belong together, to be read as one table.

A study is a recipe, a number of random seeds and variants of the recipe: a part removed, replaced or set differently.
Every variant is trained with every seed. The file form::

    recipe: yolox_s_coco            # name or path; the first row of the table (the baseline)
    seeds: 3                        # or a list: [0, 1, 2]
    baseline: full model
    set: [schedule.epochs=50]       # for all of them
    variants:
      no attention: {without: node:att}
      no dice loss: {without: loss:dice}
      no mixup: {without: aug:mixup_prob}
      ReLU: {nodes: {act: {type: my_file.ReLU}}}
      lr 0.02: {set: [optim.lr=0.02]}
      other model: {recipe: rtmdet_s_coco}
    stop: {after: 0.3, margin: 0.1}  # end clearly worse trainings early; without it none is

:func:`plan` checks all of it before anything is queued, :func:`queue` queues it. The results are read by
:mod:`cvlib.study_report`. See docs/en/features/experiment-design.md.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from cvlib.core.config import load_recipe, parse_overrides, recipe_model
from cvlib.graph.spec import GraphSpec, NodeSpec, load_graph_spec

if TYPE_CHECKING:
    from cvlib.scheduler import Job, Scheduler
    from cvlib.scheduler.db import Sweep

SEED = "train.seed"
MAX_JOBS = 500
# numbers that mean something else than "how much of it": 0 would not switch a part off, but break the training
NOT_ZERO = re.compile(r"(.*[._])?(lr|epochs|batch|base_batch|steps|interval|scale|size|topk|power|seed|gamma|radius|"
                      r"flow|factor|cache|milestones|accumulate|window|stride)|.*\.(max|min|num)_[^.]*|"
                      r"(input|graph_overrides)\..*")
# of the settings outside augment, those whose part in the result people ask about
OFFERED = re.compile(r".*(weight|decay|smoothing|clip_grad|momentum|nesterov|ema|sigma|dropout|noise)[^.]*")
TOP = ("losses", "metrics", "pretrained", "lora", "distill", "scale", "num_classes", "eval",
       "postprocess")  # may be missing
KINDS = ("node", "loss", "aug")  # what "without" names; anything else is a key of the recipe


class StudyError(ValueError):
    """A study that cannot be made."""


def _listed(v: Any) -> Any:
    return [v] if isinstance(v, str) else v


class NodeChange(BaseModel):
    """What replaces a node: another component, other arguments or other inputs."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    type: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    inputs: list[str] | None = Field(None, alias="in")


class Variant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    without: list[str] = Field(default_factory=list, description="node:<id>, loss:<name>, aug:<key> or a recipe key")
    nodes: dict[str, NodeChange] = Field(default_factory=dict)
    set: list[str] = Field(default_factory=list, description="recipe overrides, key=value")
    recipe: str | None = Field(None, description="another recipe instead of the study's")

    _lists = field_validator("without", "set", mode="before")(_listed)

    @model_validator(mode="after")
    def _not_empty(self) -> Variant:
        if not (self.without or self.nodes or self.set or self.recipe):
            raise ValueError("changes nothing: give it without, nodes, set or recipe")
        return self


class StopRule(BaseModel):
    """When a training of the study ends early (:func:`cvlib.scheduler.stopping.verdict`)."""

    model_config = ConfigDict(extra="forbid")
    after: float = Field(0.3, ge=0, lt=1, description="share of the training that every one gets")
    margin: float = Field(0.1, ge=0, le=10, description="how much worse than the median, as a share of it")
    others: int = Field(3, ge=1, le=100, description="so many others must have come as far")


class StudySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipe: str
    name: str | None = Field(None, max_length=120)
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    baseline: str = "baseline"
    set: list[str] = Field(default_factory=list)
    variants: dict[str, Variant] = Field(default_factory=dict)
    stop: StopRule | None = None

    _lists = field_validator("set", mode="before")(_listed)

    @field_validator("seeds", mode="before")
    @classmethod
    def _seeds(cls, v: Any) -> Any:
        if isinstance(v, int) and not isinstance(v, bool):
            if not 1 <= v <= 100:
                raise ValueError("between 1 and 100 seeds")
            return list(range(v))
        return v

    @field_validator("seeds")
    @classmethod
    def _different_seeds(cls, v: list[int]) -> list[int]:
        if not v or len(set(v)) != len(v) or len(v) > 100 or any(not 0 <= s < 2**32 for s in v):
            raise ValueError("a list of different numbers from 0 on, or how many")
        return v

    @field_validator("stop", mode="before")
    @classmethod
    def _switch(cls, v: Any) -> Any:
        return {} if v is True else None if v is False else v

    @field_validator("variants", mode="before")
    @classmethod
    def _names(cls, v: Any) -> Any:
        return {str(k): x for k, x in v.items()} if isinstance(v, dict) else {} if v is None else v

    @model_validator(mode="after")
    def _names_differ(self) -> StudySpec:
        names = [self.baseline, *self.variants]
        for n in names:
            if not n.strip() or len(n) > 80 or not n.isprintable():
                raise ValueError(f"'{n}' cannot be the name of a variant (1 to 80 characters in one line)")
        if len({n.strip().lower() for n in names}) != len(names):
            raise ValueError("two variants have the same name (the baseline's counts too)")
        return self


def parse(data: Any) -> StudySpec:
    if not isinstance(data, dict):
        raise StudyError("a study is a mapping with at least  recipe:")
    try:
        return StudySpec.model_validate(data)
    except ValidationError as e:
        raise StudyError("; ".join(_said(x) for x in e.errors())) from None


def _said(error: Any) -> str:
    where = ".".join(str(x) for x in error["loc"])
    text = "unknown setting" if error["type"] == "extra_forbidden" else error["msg"].removeprefix("Value error, ")
    return f"{where}: {text}" if where else text


def load(path: str | Path) -> StudySpec:
    """A study file. A recipe it names by a path is looked for beside it first."""
    path = Path(path).expanduser()
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as e:
        raise StudyError(f"cannot read {path}: {e}") from None
    except yaml.YAMLError as e:
        raise StudyError(f"{path.name} is no valid YAML: {e}") from None
    spec = parse(data)
    spec.recipe = _beside(spec.recipe, path.parent)
    for v in spec.variants.values():
        v.recipe = _beside(v.recipe, path.parent) if v.recipe else None
    return spec


def _beside(name: str, folder: Path) -> str:
    p = folder / Path(name).expanduser()
    return str(p.resolve()) if p.suffix in (".yaml", ".yml") and p.is_file() else name


def find(name: str) -> Path:
    from cvlib import catalog

    try:
        return catalog.resolve_config(name)
    except KeyError:
        if path := catalog.find_recipe(name):
            return path
    raise StudyError(f"no recipe '{name}'")


# ---------------------------------------------------------------------------- the plan
@dataclass
class Planned:
    """One variant, ready to be queued once per seed."""

    name: str
    recipe: str
    overrides: list[str]
    changes: list[dict[str, Any]] = field(default_factory=list)  # {"part", "value"}: value None: taken out
    graph: str | None = None  # YAML of its changed model
    params: int | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class Plan:
    name: str
    recipe: str
    seeds: list[int]
    baseline: str
    stop: dict[str, Any] | None
    variants: list[Planned]

    @property
    def jobs(self) -> int:
        return len(self.seeds) * len(self.variants)

    @property
    def errors(self) -> list[str]:
        return [f"{v.name}: {e}" for v in self.variants for e in v.errors]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "jobs": self.jobs, "errors": self.errors,
                "parts": parts_table(self.variants, self.recipe)}


def plan(spec: StudySpec, count: bool = True) -> Plan:
    """Every variant with what is wrong with it. ``count``: also the parameters of the models."""
    from cvlib.compare import data_id

    base = str(find(spec.recipe))
    jobs = len(spec.seeds) * (1 + len(spec.variants))
    if jobs > MAX_JOBS:
        raise StudyError(f"{jobs} trainings are more than a study may have ({MAX_JOBS})")
    if jobs == 1:
        raise StudyError("one variant with one seed is a single training: ask for several seeds or name variants")
    out, seen = Plan(spec.name or f"{Path(base).stem}-study", base, spec.seeds, spec.baseline,
                     spec.stop.model_dump() if spec.stop else None, []), {}
    for name, v in [(spec.baseline, None), *spec.variants.items()]:
        p = _planned(name, base, spec.set, v, count)
        out.variants.append(p)
        if p.errors:
            continue
        same = seen.setdefault((p.recipe, p.graph, json.dumps(_plain(load_recipe(p.recipe, p.overrides)),
                                                              sort_keys=True, default=str)), name)
        if same != name:
            p.errors.append(f"is the same as '{same}': the change has no effect on the recipe")
    first = out.variants[0]
    if first.errors:
        return out
    one, task = load_recipe(first.recipe, first.overrides), _task(first)
    for p in out.variants[1:]:
        if p.errors:
            continue
        if _task(p) != task:
            p.errors.append(f"is a model for another task ({_task(p)} instead of {task}): the results do not compare")
            continue
        a, b = (data_id((r.get("data") or {}).get("val")) for r in (one, load_recipe(p.recipe, p.overrides)))
        if a and b and a.key and b.key and a.key != b.key:
            p.errors.append("is evaluated on other data than the baseline: the results do not compare")
    return out


def _plain(recipe: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in recipe.items() if not k.startswith("_")}


def _task(p: Planned) -> str:
    recipe = load_recipe(p.recipe, p.overrides)
    if recipe.get("experiment"):
        return "own"
    return yaml.safe_load(p.graph)["task"] if p.graph else load_graph_spec(recipe_model(recipe)).task


def _planned(name: str, base: str, common: list[str], v: Variant | None, count: bool) -> Planned:
    from cvlib.tasks import check_recipe

    p = Planned(name, base, list(common))
    try:
        if v and v.recipe:
            p.recipe = str(find(v.recipe))
            p.changes.append({"part": "recipe", "value": Path(p.recipe).stem})
        recipe = _loaded(p.recipe, p.overrides)
        spec = spec_before = None if recipe.get("experiment") else load_graph_spec(recipe_model(recipe))
        if v:
            p.warnings += _new_keys(recipe, v.set)
            changed = _apply(p, v, recipe, spec)
            if changed is not None:
                spec = changed
                p.graph = changed.to_yaml()
        if any(k == SEED for k, _ in parse_overrides(p.overrides)):
            raise StudyError(f"the study sets {SEED} itself: name the numbers in seeds")
        recipe = _loaded(p.recipe, p.overrides)
        if recipe.get("experiment"):
            errors, warnings = check_recipe(recipe, "train")
        else:
            if p.graph:
                recipe["model"] = yaml.safe_load(p.graph)
            errors, warnings = check_recipe(recipe, "train")
            wrong = _check_model(p, recipe, count)
            if wrong and v and any(c["part"].startswith("node:") for c in p.changes):
                wrong[-1] += _instead(spec_before, v)
            errors += wrong
        p.errors += dict.fromkeys(errors)
        p.warnings += dict.fromkeys(warnings)
    except (ValueError, KeyError, OSError, TypeError, yaml.YAMLError) as e:
        p.errors.append(str(e.args[0]) if isinstance(e, KeyError) and e.args else str(e))
    return p


def _new_keys(recipe: dict[str, Any], given: list[str]) -> list[str]:
    """A misspelled setting changes nothing, and the variant would look like one that makes no difference."""
    out = []
    for key, _ in parse_overrides(given):
        try:
            value_at(recipe, key)
        except StudyError:
            if key not in TOP and key.split(".")[0] not in ("lora", "distill"):  # those check their names
                out.append(f"the recipe does not mention {key}: if the name is wrong, setting it changes nothing")
    return out


def _loaded(path: str, overrides: list[str]) -> dict[str, Any]:
    recipe = load_recipe(path, overrides)
    if not recipe.get("experiment") and not recipe.get("model"):
        raise StudyError(f"{Path(path).name} is no recipe: it names neither a model nor an experiment")
    return recipe


def _check_model(p: Planned, recipe: dict[str, Any], count: bool) -> list[str]:
    """Whether the parts of the model still fit together, seen as the training will build it."""
    from cvlib import catalog
    from cvlib.api import graph_spec_from_recipe

    spec = graph_spec_from_recipe(recipe)
    frozen = [n for n in (recipe.get("train") or {}).get("freeze_nodes") or [] if n not in {x.id for x in spec.nodes}]
    if frozen:
        return [f"train.freeze_nodes names '{frozen[0]}', which the model does not have"]
    info = catalog.graph_info(spec.model_dump(by_alias=True), params=count)
    if info["valid"]:
        p.warnings += _side_effects(p, info)
        p.params = info.get("total_params")
        return []
    return [f"node '{i['node']}': {i['message']}" if i["node"] else i["message"] for i in info["issues"]]


def _instead(spec: GraphSpec | None, v: Variant) -> str:
    """What to do about a node that cannot simply go."""
    gone = [i.split(":", 1)[1].partition("=")[0] for i in v.without if i.startswith("node:")]
    if not gone or spec is None:
        return ""
    return (f" (without '{gone[0]}' the parts do not fit: put something simple with the same output in its place, for "
            f"example  nodes: {{{gone[0]}: {{type: ConvNorm, args: {{out_ch: ..., k: 1, s: ...}}}}}})")


def _side_effects(p: Planned, info: dict[str, Any]) -> list[str]:
    """Taking a node out may change more than that node: say where."""
    if not any(c["value"] is None and c["part"].startswith("node:") for c in p.changes):
        return []
    from cvlib import catalog

    recipe = load_recipe(p.recipe, p.overrides)
    before = {n["id"]: n for n in catalog.graph_info(load_graph_spec(recipe_model(recipe)).with_scale(
        recipe.get("scale")).model_dump(by_alias=True))["nodes"]}
    now = {n["id"]: n for n in info["nodes"]}
    gone = [n for n in before if n not in now]
    out = []
    asked = {c["part"].partition(":")[2] for c in p.changes}
    if more := [n for n in gone if n not in asked]:
        out.append(f"{', '.join(more)} only led to it and went too")
    wider = [n for n, x in now.items() if n in before and [s["stride"] for s in x.get("out_shapes") or []] !=
             [s["stride"] for s in before[n].get("out_shapes") or []]]
    if wider:
        out.append(f"the removed part made its input smaller: {', '.join(wider[:4])}"
                   f"{' and others' if len(wider) > 4 else ''} now work at another resolution, which changes accuracy "
                   "and speed by itself")
    return out


# ---------------------------------------------------------------------------- what a variant changes
def _apply(p: Planned, v: Variant, recipe: dict[str, Any], spec: GraphSpec | None) -> GraphSpec | None:
    """Adds the overrides of ``v`` to ``p`` and returns the changed model, if it changes."""
    changed = None
    for item in v.without:
        kind, sep, what = item.partition(":")
        if kind == "node" and sep:
            if spec is None:
                raise StudyError("an own experiment has no nodes: give its class an argument that switches the part "
                                 "off and use  set: [args.<name>=false]")
            node, _, through = what.partition("=")
            changed = without_node(changed or spec, node, through or None)
            p.changes.append({"part": f"node:{node}", "value": None})
        elif kind == "loss" and sep:
            p.overrides.append(_without_loss(recipe, what))
            p.changes.append({"part": item, "value": None})
        else:
            key = f"augment.{what}" if kind == "aug" and sep else item
            p.overrides.append(f"{key}={json.dumps(off(key, value_at(recipe, key)))}")
            p.changes.append({"part": item, "value": None})
    for node, change in v.nodes.items():
        if spec is None:
            raise StudyError("an own experiment has no nodes: use  set: [args.<name>=...]")
        changed = with_node(changed or spec, node, change)
        now = next(n for n in changed.nodes if n.id == node)
        args = ", ".join(f"{k}={json.dumps(x)}" for k, x in change.args.items())
        p.changes.append({"part": f"node:{node}", "value": f"{now.type}({args})" if args else now.type})
    for k, value in parse_overrides(v.set):
        p.changes.append({"part": k, "value": value})
    p.overrides += v.set
    if changed is not None and any(k in ("model", "scale") for k, _ in parse_overrides(v.set)):
        raise StudyError("a variant either changes nodes or takes another model, not both")
    return changed


def value_at(cfg: Any, dotted: str) -> Any:
    """The value of a recipe key; ``StudyError`` when the recipe does not have it."""
    from cvlib.core.config import _entry

    cur = cfg
    for k in dotted.split("."):
        at = _entry(cur, k) if isinstance(cur, list) else k
        if at is None or not isinstance(cur, (dict, list)) or (isinstance(cur, dict) and k not in cur):
            raise StudyError(f"the recipe has no '{dotted}' to take out (its default may be on: use  set)")
        cur = cur[at]
    return cur


def off(key: str, value: Any) -> Any:
    """What switches a setting off: 0, false, no change of size, or nothing for a whole section."""
    if isinstance(value, bool):
        if not value:
            raise StudyError(f"{key} is off already")
        return False
    if isinstance(value, (int, float)):
        if NOT_ZERO.fullmatch(key):
            raise StudyError(f"{key} cannot be taken out, only changed: use  set: [{key}=...]")
        if not value:
            raise StudyError(f"{key} is 0 already")
        return 0
    if isinstance(value, dict):
        return None
    if isinstance(value, list) and len(value) == 2 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in value) and value[0] <= 1 <= value[1]:
        if value[0] == value[1]:
            raise StudyError(f"{key} is {value} already, which changes nothing")
        return [1.0, 1.0]  # a range of factors
    raise StudyError(f"there is no way to switch {key} off by itself (it is {value!r}); say what it becomes with  "
                     f"set: [{key}=...]")


def _without_loss(recipe: dict[str, Any], name: str) -> str:
    from cvlib.detectors.losses import entries

    names = [e["name"] for e in entries(recipe, "losses", ("weight",)) if e.get("weight", 1.0)]
    if name not in names:
        crit = [k for k, v in (recipe.get("criterion") or {}).items() if "weight" in k and isinstance(v, (int, float))]
        raise StudyError(f"the recipe has no loss term '{name}'" + (
            f" (it has {', '.join(names)})" if names else "") + (
            f"; the parts of its criterion are switched off with  without: criterion.{crit[0]}" if crit else ""))
    return f"losses.{name}.weight=0"


def _node(spec: GraphSpec, node: str) -> NodeSpec:
    found = next((n for n in spec.nodes if n.id == node), None)
    if found is None:
        raise StudyError(f"the model has no node '{node}' (its nodes: {', '.join(n.id for n in spec.nodes)})")
    return found


def without_node(spec: GraphSpec, node: str, through: str | None = None) -> GraphSpec:
    """The graph without a node: what read it now reads its input. ``through``: which of several inputs."""
    n = _node(spec, node)
    if node in spec.outputs:
        raise StudyError(f"'{node}' is the output of the model; replace it with nodes, or name another recipe")
    if through is not None and through not in n.inputs:
        raise StudyError(f"'{through}' is no input of '{node}' (they are {', '.join(n.inputs)})")
    if through is None and len(n.inputs) != 1:
        raise StudyError(f"'{node}' has {len(n.inputs)} inputs: say which one takes its place, for example  "
                         f"without: node:{node}={n.inputs[0]}")
    src = through or n.inputs[0]
    nodes = [x.model_copy(update={"inputs": [src if i == node else i for i in x.inputs]})
             for x in spec.nodes if x.id != node]
    return _only_used(spec, spec.model_copy(update={"nodes": nodes}))


def _only_used(before: GraphSpec, after: GraphSpec) -> GraphSpec:
    """Without the nodes that nothing reads any more: a branch that led only into the removed node."""
    def used(spec: GraphSpec) -> set[str]:
        inputs, out, todo = {n.id: n.inputs for n in spec.nodes}, set(), list(spec.outputs)
        while todo:
            n = todo.pop()
            if n not in out:
                out.add(n)
                todo += inputs.get(n, [])
        return out

    lost = used(before) - used(after)
    ids = {n.id for n in after.nodes} - lost
    return after.model_copy(update={"nodes": [n for n in after.nodes if n.id in ids],
                                    "layout": {k: v for k, v in after.layout.items() if k in ids}})


def with_node(spec: GraphSpec, node: str, change: NodeChange) -> GraphSpec:
    n = _node(spec, node)
    new = change.type is not None and change.type != n.type
    if not (new or change.args or change.inputs):
        raise StudyError(f"nodes: '{node}' gets neither another type nor other args or inputs")
    after = n.model_copy(update={"type": change.type or n.type,
                                 "args": dict(change.args) if new else {**n.args, **change.args},
                                 "inputs": change.inputs or n.inputs})
    return _only_used(spec, spec.model_copy(update={"nodes": [after if x.id == node else x for x in spec.nodes]}))


# ---------------------------------------------------------------------------- what can be taken out
def parts(recipe_name: str, overrides: list[str] | None = None) -> dict[str, Any]:
    """What a variant of the recipe can do without: ``{nodes, losses, augment, settings}``, each entry with the
    ``without`` that removes it and, where it cannot be removed alone, the ``problem``."""
    from cvlib import catalog
    from cvlib.api import graph_spec_from_recipe

    path = find(recipe_name)
    recipe = _loaded(str(path), list(overrides or []))
    out: dict[str, Any] = {"recipe": Path(path).stem, "nodes": [], "losses": [], "augment": [], "settings": []}
    if not recipe.get("experiment"):
        spec = load_graph_spec(recipe_model(recipe))
        built = catalog.graph_info(graph_spec_from_recipe(recipe).model_dump(by_alias=True))
        shapes = {n["id"]: n for n in built["nodes"]}
        for n in spec.nodes:
            row: dict[str, Any] = {"id": n.id, "type": n.type, "group": n.group, "args": n.args, "inputs": n.inputs,
                                   "out": [_size(s) for s in shapes.get(n.id, {}).get("out_shapes") or []],
                                   "without": f"node:{n.id}", "problem": ""}
            try:
                trial = {**recipe, "model": without_node(spec, n.id).model_dump(by_alias=True)}
                info = catalog.graph_info(graph_spec_from_recipe(trial).model_dump(by_alias=True))
                if n.id in ((recipe.get("train") or {}).get("freeze_nodes") or []):
                    row["problem"] = "the recipe freezes it (train.freeze_nodes)"
                elif not info["valid"]:
                    i = info["issues"][0]
                    row["problem"] = f"node '{i['node']}': {i['message']}" if i["node"] else i["message"]
            except (ValueError, KeyError) as e:
                row["problem"] = str(e.args[0]) if e.args else str(e)
            out["nodes"].append(row)
    losses = recipe.get("losses")
    if losses:
        from cvlib.detectors.losses import entries

        out["losses"] = [{"name": e["name"], "weight": e.get("weight", 1.0), "without": f"loss:{e['name']}"}
                         for e in entries(recipe, "losses", ("weight",)) if e.get("weight", 1.0)]
    for key, value in _leaves({k: v for k, v in _plain(recipe).items() if k not in ("model", "data", "losses")}):
        try:
            off(key, value)
            can = True
        except StudyError:
            can = False
        aug = key.startswith("augment.") and "." not in key.removeprefix("augment.")
        if aug and can:
            name = key.removeprefix("augment.")
            out["augment"].append({"name": name, "value": value, "without": f"aug:{name}"})
        elif not isinstance(value, dict):
            out["settings"].append({"key": key, "value": value,
                                    "without": key if can and OFFERED.fullmatch(key) else None})
    return out


def _size(s: dict[str, Any]) -> str:
    return s["kind"] if s["channels"] is None else f"{s['channels']} /{s['stride']}"


def _leaves(cfg: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    for k, v in cfg.items():
        if isinstance(v, dict) and v:
            out += _leaves(v, f"{prefix}{k}.")
        else:
            out.append((f"{prefix}{k}", v))
    return out


def parts_table(variants: list[Planned], recipe: str) -> list[dict[str, Any]]:
    """The columns that say what a row has: ``{"part", "cells"}`` with one cell per variant: true (as in the
    baseline), false (taken out) or the value it has instead. Values of settings are also given for the baseline."""
    names = list(dict.fromkeys(c["part"] for v in variants for c in v.changes))
    out = []
    try:
        base = load_recipe(recipe, variants[0].overrides if variants else [])
    except (OSError, ValueError, KeyError, yaml.YAMLError):  # moved since
        base = {}
    for name in names:
        taken = [next((c for c in v.changes if c["part"] == name), None) for v in variants]
        same: Any = True
        if any(c and c["value"] is not None for c in taken):
            if name == "recipe":
                same = Path(recipe).stem
            elif not name.startswith("node:"):
                try:
                    same = value_at(base, name)
                except StudyError:
                    same = "–"
                same = "–" if same is None else same
        out.append({"part": name, "cells": [same if c is None else False if c["value"] is None else c["value"]
                                            for c in taken]})
    return out


# ---------------------------------------------------------------------------- the queue
def studies_dir() -> Path:
    from cvlib.home import cvlib_home

    return cvlib_home() / "studies"


def try_variants(p: Plan) -> None:
    """Send one batch through the training of every variant; what goes wrong is added to its errors."""
    from cvlib.engine.trial import trial_apart

    with tempfile.TemporaryDirectory() as folder:
        for i, v in enumerate(p.variants):
            given = list(v.overrides)
            if v.graph and not any(o.startswith("model=") for o in given[-1:]):
                file = Path(folder) / f"{i}.yaml"
                file.write_text(v.graph, encoding="utf-8")
                given.append(f"model={json.dumps(file.as_posix(), ensure_ascii=False)}")
            result = trial_apart(v.recipe, given)
            if not result["ok"]:
                v.errors.append(f"one batch did not go through: {result['problems'][0]['message']}")


def queue(sch: Scheduler, spec: StudySpec, gpus: int | None = None, priority: int | None = None,
          try_first: bool = False) -> tuple[Sweep, list[Job], Plan]:
    """All trainings of the study, or none when one could not run. One seed of every variant comes first, so that a
    study that is stopped half way has compared all of them."""
    p = plan(spec)
    if try_first and not p.errors:
        try_variants(p)
    if p.errors:
        raise StudyError("; ".join(p.errors))
    folder = studies_dir() / f"{re.sub(r'[^A-Za-z0-9_.-]+', '-', p.name).strip('-.')[:40] or 'study'}-" \
                             f"{uuid.uuid4().hex[:8]}"
    try:
        for i, v in enumerate(p.variants):
            if v.graph:
                file = folder / f"{i:02d}-{re.sub(r'[^A-Za-z0-9_-]+', '-', v.name).strip('-')[:40] or 'model'}.yaml"
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(v.graph, encoding="utf-8")
                v.overrides.append(f"model={json.dumps(file.as_posix(), ensure_ascii=False)}")
        sweep, jobs = sch.add_study(p, gpus=gpus, priority=priority)
        return sweep, jobs, p
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)  # made above, under a name of its own
        raise

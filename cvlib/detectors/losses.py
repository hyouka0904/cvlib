"""Own losses: the recipe's ``losses`` section, a weighted sum of terms.

.. code-block:: yaml

    losses:
      - criterion                                   # the recipe's own criterion
      - {type: my_losses.dice, weight: 0.5}         # a function or class of the user's file
      - {type: my_losses.Focal, args: {gamma: 3}, name: focal}
      - {type: my_losses.sparse, node: neck, weight: 0.01}   # gets the output of a node instead of the model's

Without the section the criterion alone is used. See docs/en/features/own-training.md. The terms of a ``distill``
section (:mod:`cvlib.distill`) join them.
"""

from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from cvlib import distill
from cvlib.core.registry import CRITERIA
from cvlib.custom.binding import OwnCall, to_float
from cvlib.custom.errors import CustomError
from cvlib.custom.sources import is_own

BUILTIN = "criterion"
DISTILL = "distill"  # the type of the terms that a teacher gives
NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,39}")
TAKEN = ("loss", "lr", "epoch", "progress", "time", "step", "phase")  # keys of the training log


class LossError(CustomError):
    """A ``losses`` or ``metrics`` section, or a value of an own loss, that cannot be used."""


@dataclass
class Term:
    type: str
    name: str
    weight: float = 1.0
    args: dict[str, Any] = field(default_factory=dict)
    node: str | None = None


def entries(recipe: dict[str, Any], section: str, allowed: tuple[str, ...]) -> list[dict[str, Any]]:
    """The entries of ``losses`` or ``metrics``, each with a ``type`` and a ``name`` of its own."""
    given = recipe.get(section)
    if given is None:
        return []
    if not isinstance(given, list):
        raise LossError(f"{section} is a list, for example  {section}: [{{type: my_file.my_function}}]")
    out: list[dict[str, Any]] = []
    for e in given:
        e = {"type": e} if isinstance(e, str) else e
        if not isinstance(e, dict) or not isinstance(e.get("type"), str):
            raise LossError(f"an entry of {section} needs a type, for example {{type: my_file.my_function}}, not {e!r}")
        unknown = [k for k in e if k not in ("type", "name", "args", "node", *allowed)]
        if unknown:
            raise LossError(f"{section}: {e['type']} has the unknown setting '{unknown[0]}' (arguments of the function "
                            "go under args)")
        if e.get("args") is not None and not isinstance(e["args"], dict):
            raise LossError(f"{section}: the args of {e['type']} are a mapping, for example {{gamma: 2}}")
        name = str(e.get("name") or e["type"].rsplit(".", 1)[-1])
        if not NAME_RE.fullmatch(name):
            raise LossError(f"{section}: '{name}' cannot be a name (letters, digits, _ and -)")
        if name in TAKEN or any(o["name"] == name for o in out):
            raise LossError(f"{section}: the name '{name}' is taken; give {e['type']} another one with name:")
        out.append({**e, "name": name, "args": dict(e.get("args") or {})})
    return out


def terms(recipe: dict[str, Any]) -> list[Term]:
    """The terms that take part (a weight of 0 switches one off)."""
    out = []
    for e in entries(recipe, "losses", ("weight",)):
        weight = e.get("weight", 1.0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight):
            raise LossError(f"losses: the weight of {e['name']} must be a number, not {weight!r}")
        if e["type"] == BUILTIN:
            if e.get("node") or e["args"]:
                raise LossError("losses: the settings of the built-in criterion are in its criterion section")
            if not (recipe.get("criterion") or {}).get("type"):
                raise LossError("losses names the criterion, but the recipe has no criterion section")
        elif not is_own(e["type"]):
            raise LossError(f"losses: '{e['type']}' is neither the word {BUILTIN} nor one of your functions "
                            "(<file>.<name>)")
        out.append(Term(e["type"], e["name"], float(weight), e["args"], e.get("node")))
    if recipe.get("losses") is not None and not any(t.weight for t in out) and not recipe.get("distill"):
        raise LossError("losses has no term with a weight; remove the section to use the criterion alone")
    return [t for t in out if t.weight]


def total_of(result: Any, what: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """``(what is minimised, values to log)`` of what a loss returned: a number, or a dictionary of them. With a key
    ``loss`` that is the total and the others are only logged, otherwise they are added up."""
    def number(name: str, v: Any) -> torch.Tensor:
        if not isinstance(v, torch.Tensor):
            if isinstance(v, (int, float)):
                return torch.tensor(float(v))
            raise LossError(f"{name} must be a tensor with one number, not {type(v).__name__}")
        if v.numel() != 1:
            raise LossError(f"{name} must be one number, but has the shape {list(v.shape)}; is a .mean() missing?")
        return v.reshape(())

    if not isinstance(result, dict):
        return number(what, result), {}
    if not result:
        raise LossError(f"{what} returned an empty dictionary")
    values = {str(k): number(f"{what}: {k}", v) for k, v in result.items()}
    total = values.pop("loss") if "loss" in values else torch.stack([v.float() for v in values.values()]).sum()
    return total, values


class CombinedLoss(nn.Module):
    """Stands where a criterion stands. The logged value of a term includes its weight: the terms add up to ``loss``."""

    wants_images = True

    def __init__(self, recipe: dict[str, Any]) -> None:
        super().__init__()
        self.terms = terms(recipe) if recipe.get("losses") is not None else [Term(BUILTIN, BUILTIN)]
        self.parts = nn.ModuleDict({
            t.name: CRITERIA.build(recipe["criterion"]) if t.type == BUILTIN
            else OwnCall(t.type, t.args, recipe.get("_code")) for t in self.terms})
        self.teacher: distill.Teacher | None = None
        if given := distill.build(recipe):
            self.teacher, added = given
            for name, weight, part in added:
                if name in self.parts:
                    raise LossError(f"losses: the name '{name}' belongs to a term of distill; choose another one")
                self.terms.append(Term(DISTILL, name, weight, node=getattr(part, "node", None)))
                self.parts[name] = part
        self.nodes = tuple(dict.fromkeys(t.node for t in self.terms if t.node))  # outputs of these nodes are wanted
        self.clock = {"epoch": 0, "step": 0, "progress": 0.0}

    def forward(self, output: Any, targets: list[dict[str, torch.Tensor]], images: torch.Tensor | None = None,
                nodes: dict[str, Any] | None = None, model: nn.Module | None = None, **kwargs: Any
                ) -> dict[str, torch.Tensor]:
        parts = self.values(output, targets, images, nodes, model, **kwargs)
        log: dict[str, torch.Tensor] = {}
        for t in self.terms:
            total, others = parts[t.name]
            if t.type == BUILTIN and len(self.terms) == 1 and t.weight == 1:
                log.update(others)
                continue
            log[t.name] = (t.weight * total).detach()
            for k, v in others.items():
                log[k if t.type == BUILTIN and k not in log else f"{t.name}_{k}"] = v.detach()
        loss = torch.stack([(t.weight * parts[t.name][0]).float() for t in self.terms]).sum()
        return {"loss": loss, **log}

    def values(self, output: Any, targets: list[dict[str, torch.Tensor]], images: torch.Tensor | None = None,
               nodes: dict[str, Any] | None = None, model: nn.Module | None = None, **kwargs: Any
               ) -> dict[str, tuple[torch.Tensor, dict[str, torch.Tensor]]]:
        """``(total, values to log)`` of every term, without its weight."""
        device = _device(output)
        context = {**self.clock, "images": images, "model": model,
                   "image_size": tuple(images.shape[-2:]) if images is not None else None}
        out = {}
        if self.teacher is not None:
            context |= {"teacher": self.teacher, "teacher_output": self.teacher(images), "nodes": nodes or {}}
        for t in self.terms:
            part = self.parts[t.name]
            if t.type == DISTILL:
                with torch.autocast(device.type, enabled=False):
                    out[t.name] = (part(output, context), {})
                continue
            if t.type == BUILTIN:
                result = dict(part(output, targets, **kwargs))
                out[t.name] = (result.pop("loss"), result)
                continue
            if t.node and t.node not in (nodes or {}):
                raise LossError(f"losses: {t.name} wants the output of the node '{t.node}', which there is not here")
            value = nodes[t.node] if t.node and nodes else output
            with torch.autocast(device.type, enabled=False):
                total, others = total_of(part(to_float(value), targets, context), t.name)
            out[t.name] = (total.to(device), {k: v.to(device) for k, v in others.items()})
        return out


def _device(value: Any) -> torch.device:
    if isinstance(value, torch.Tensor):
        return value.device
    if dataclasses.is_dataclass(value):
        value = vars(value)
    for v in value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else ():
        if (d := _device(v)).type != "meta":
            return d
    return torch.device("cpu")


def build_criterion(recipe: dict[str, Any]) -> nn.Module | None:
    """The recipe's criterion, or the combination in its ``losses`` section."""
    if recipe.get("losses") is not None or recipe.get("distill"):
        return CombinedLoss(recipe)
    return CRITERIA.build(recipe["criterion"]) if recipe.get("criterion") else None

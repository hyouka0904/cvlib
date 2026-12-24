"""LoRA (Hu et al., 2021): the weights of a pretrained model stay as they are, and a small matrix product learned beside
each of them is added: ``W + scale * B @ A``.

.. code-block:: yaml

    pretrained: {source: dinov2_vits14}
    lora: {rank: 8}                          # the layers of the backbone; the neck and the head train as a whole
    # lora: {rank: 8, alpha: 16, layers: ["blocks*.attn.qkv"], train: ["embed.pos_embed"]}

It works on the weight, not on the layer, so it fits every ``nn.Linear`` and ``nn.Conv2d`` (and the projections of
``nn.MultiheadAttention``), also inside the user's own modules, however their code uses the weight.

The checkpoints of a run hold both parts, so it can be resumed. Whoever reads one for anything else (evaluation,
export, ``pretrained``) gets ordinary weights with the product added in (:func:`merged`).
"""

from __future__ import annotations

import fnmatch
import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn
from torch.nn.utils import parametrize

MARK = ".parametrizations."
SETTINGS = ("rank", "alpha", "layers", "train")
LAYERS = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)


class LoRAError(ValueError):
    """A ``lora`` section that cannot be used."""


class LowRank(nn.Module):
    """What is added to a weight. It starts at zero: the model first behaves as before."""

    def __init__(self, weight: torch.Tensor, rank: int, alpha: float) -> None:
        super().__init__()
        rows, columns = weight.shape[0], weight[0].numel()
        rank = min(rank, rows, columns)
        self.a = nn.Parameter(weight.new_empty(rank, columns))
        self.b = nn.Parameter(weight.new_zeros(rows, rank))
        self.register_buffer("scale", torch.tensor(alpha / rank, dtype=weight.dtype, device=weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return add(weight, self.a, self.b, self.scale)


def add(weight: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    with torch.autocast(weight.device.type, enabled=False):  # merged weights are to be the same numbers
        return weight + scale * (b @ a).view(weight.shape)


@dataclass
class Settings:
    rank: int = 8
    alpha: float = 8.0  # the product is multiplied by alpha / rank
    layers: list[str] = field(default_factory=list)  # empty: all of the backbone, or of an own experiment
    train: list[str] = field(default_factory=list)  # parameters that train as a whole


def settings(recipe: dict[str, Any]) -> Settings | None:
    given = recipe.get("lora")
    if not given:
        return None
    if not isinstance(given, dict):
        raise LoRAError(f"lora is a section with settings of its own, for example  lora: {{rank: 8}}, not {given!r}")
    if unknown := [k for k in given if k not in SETTINGS]:
        raise LoRAError(f"lora has no setting '{unknown[0]}' (it has {', '.join(SETTINGS)})")
    rank = given.get("rank", 8)
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
        raise LoRAError(f"lora.rank is a whole number, not {rank!r}")
    if rank == 0:  # switched off, for example in a study
        return None
    alpha = given.get("alpha", rank)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < math.inf:
        raise LoRAError(f"lora.alpha is a number above 0, not {alpha!r}")
    lists = {}
    for k in ("layers", "train"):
        v = given.get(k) or []
        v = [v] if isinstance(v, str) else v
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            raise LoRAError(f"lora.{k} is a list of names or patterns, for example [\"blocks*.attn.qkv\"], not {v!r}")
        lists[k] = v
    return Settings(rank, float(alpha), **lists)


def _fits(name: str, patterns: list[str]) -> list[str]:
    """Those of ``patterns`` that name ``name``: the whole of it, or something that holds it."""
    parts = name.split(".")
    heads = [".".join(parts[:i]) for i in range(1, len(parts) + 1)]
    return [p for p in patterns if any(fnmatch.fnmatchcase(h, p) for h in heads)]


def _weights(module: nn.Module) -> list[str]:
    if isinstance(module, LAYERS):
        return ["weight"]
    if isinstance(module, nn.MultiheadAttention):
        names = ("in_proj_weight", "q_proj_weight", "k_proj_weight", "v_proj_weight")
        return [n for n in names if getattr(module, n, None) is not None]
    return []


def _worth(weight: torch.Tensor, rank: int) -> bool:
    """Whether the two factors are smaller than the weight itself; those of a depthwise convolution are not."""
    rows, columns = weight.shape[0], weight[0].numel()
    return min(rank, rows, columns) * (rows + columns) < weight.numel()


def apply(detector: nn.Module, cfg: Settings) -> str:
    """Freeze ``detector`` except for what LoRA adds and what is not pretrained; what was done, in words.

    Names are those within the graph (``blocks1.layers.0.attn.qkv``) or within the experiment. In a graph the backbone
    and every node with a LoRA layer are frozen; in an experiment everything is."""
    graph = getattr(detector, "model", None)
    if hasattr(graph, "nodes") and hasattr(graph, "spec"):
        root: nn.Module = graph.nodes
        backbone = {n.id for n in graph.spec.nodes if n.group == "backbone"}
        if not backbone and not cfg.layers:
            raise LoRAError("no node of this model is in the group backbone: say which layers get LoRA, with "
                            "lora.layers")
    else:
        root, backbone = detector, None

    found: list[tuple[str, nn.Module, str]] = []
    used: set[str] = set()
    names: list[str] = []
    for name, module in root.named_modules():
        for w in _weights(module):
            names.append(name)
            weight = getattr(module, w)
            if isinstance(weight, nn.parameter.UninitializedParameter):
                continue
            if cfg.layers:
                fits = _fits(name, cfg.layers)
                used.update(fits)
                if fits:
                    found.append((name, module, w))
            elif (backbone is None or name.split(".")[0] in backbone) and _worth(weight, cfg.rank):
                found.append((name, module, w))
    if missing := [p for p in cfg.layers if p not in used]:
        raise LoRAError(f"lora.layers: no linear layer or convolution is called '{missing[0]}'; there are "
                        f"{', '.join(names[:6])}{' ...' if len(names) > 6 else ''}")
    if not found:
        raise LoRAError("there is no linear layer or convolution that LoRA would make smaller")

    frozen = None if backbone is None else backbone | {name.split(".")[0] for name, _, _ in found}
    kept: set[str] = set()
    for name, p in root.named_parameters():
        fits = _fits(name, cfg.train)
        kept.update(fits)
        if fits:
            p.requires_grad_(True)
        elif frozen is None or name.split(".")[0] in frozen:
            p.requires_grad_(False)
    if missing := [p for p in cfg.train if p not in kept]:
        raise LoRAError(f"lora.train: no parameter is called '{missing[0]}'")
    for _, module, w in found:
        parametrize.register_parametrization(module, w, LowRank(getattr(module, w).detach(), cfg.rank, cfg.alpha),
                                             unsafe=True)  # the shape stays, no need to try
    every = {id(p): p for p in detector.parameters()}.values()
    learned = sum(p.numel() for p in every if p.requires_grad)
    return (f"LoRA of rank {cfg.rank} in {len(found)} layers: {learned:,} of {sum(p.numel() for p in every):,} "
            "parameters train")


def merge(module: nn.Module) -> int:
    """Turn every LoRA layer in ``module`` into an ordinary one with the same numbers; how many there were."""
    done = 0
    for m in list(module.modules()):
        for name, chain in list(getattr(m, "parametrizations", {}).items()):
            if any(isinstance(x, LowRank) for x in chain):
                parametrize.remove_parametrizations(m, name, leave_parametrized=True)
                done += 1
    return done


def has_lora(state: dict[str, Any]) -> bool:
    return any(isinstance(k, str) and k.endswith(".0.scale") and MARK in k for k in state)


def merged(state: dict[str, Any]) -> dict[str, Any]:
    """A state dictionary without LoRA: the products added to their weights."""
    if not isinstance(state, dict) or not has_lora(state):
        return state
    out = {}
    for k, v in state.items():
        head, mark, tail = k.rpartition(MARK)
        name, _, what = tail.partition(".")
        base = f"{head}{MARK}{name}.0."
        if not mark or base + "scale" not in state:
            out[k] = v
        elif what == "original":
            out[f"{head}.{name}"] = add(v, state[base + "a"], state[base + "b"], state[base + "scale"])
    return out

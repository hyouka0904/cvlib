"""How an own loss or metric is called: by the names of its arguments.

The first argument gets the output of the model. The others are filled by name::

    def focal(logits, labels, gamma=2.0): ...            # a target of the task, as one tensor for the batch
    def boundary(logits, target): ...                    # any other name: the only target the task has, or `targets`
    def smooth(flow, images, step): ...                  # what the training knows

``targets`` is what the datasets give: a list with one dictionary of tensors per image.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from cvlib.custom.errors import CustomError, problem_of
from cvlib.custom.loader import own_object

CONTEXT = ("targets", "images", "image_size", "epoch", "step", "progress", "model", "predictions")
# targets with another shape for every image: a batch that happens to agree must not look different to the function
VARIABLE = ("boxes", "masks", "has_mask", "text", "angles")


def stacked(targets: list[dict[str, torch.Tensor]], key: str) -> Any:
    """One target of a batch: a tensor ``[B, ...]`` (one number per image: ``[B]``), or a list where the images differ
    in shape."""
    values = [t[key] for t in targets]
    if key in VARIABLE or (key == "labels" and any(k in targets[0] for k in VARIABLE)):
        return values
    if any(v.shape != values[0].shape for v in values):
        return values
    out = torch.stack(values)
    return out[:, 0] if out.dim() == 2 and out.shape[1] == 1 else out


def shapes(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return str(list(value.shape))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return f"{type(value).__name__} {shapes(vars(value))}"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {shapes(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        inner = [shapes(v) for v in value[:3]] + (["..."] if len(value) > 3 else [])
        return f"{len(value)} x ({', '.join(inner)})"
    return type(value).__name__ if value is not None and not isinstance(value, (int, float, str)) else str(value)


def to_float(value: Any) -> Any:
    """Outputs of mixed precision as 32-bit numbers: a sum over an image overflows in 16 bits."""
    if isinstance(value, torch.Tensor):
        return value.float() if value.is_floating_point() else value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.replace(value, **{f.name: to_float(getattr(value, f.name)) for f in dataclasses.fields(value)
                                             if f.init})
    if isinstance(value, dict):
        return {k: to_float(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)) and not hasattr(value, "_fields"):
        return type(value)(to_float(v) for v in value)
    return value


class OwnCall(nn.Module):
    """An own class (made with ``args``, then called) or function (called with ``args`` too)."""

    def __init__(self, kind: str, args: dict[str, Any] | None = None, code: str | None = None) -> None:
        super().__init__()
        self.kind = kind
        found, self.root = own_object(kind, code)
        args = dict(args or {})
        self.args: dict[str, Any] = {}
        self.fn: Callable[..., Any]
        if inspect.isclass(found):
            try:
                self.fn = found(**args)
            except (Exception, SystemExit) as e:  # noqa: BLE001
                raise CustomError(problem_of(e, self.root, kind)) from e
            if not callable(self.fn) and not hasattr(self.fn, "update"):
                raise CustomError(f"{kind} cannot be called: give the class a forward (or __call__) method")
            entry: Any = getattr(self.fn, "update", None) if self.collects else self.fn
            entry = self.fn.forward if isinstance(self.fn, nn.Module) and not self.collects else entry
        else:
            self.fn, self.args, entry = found, args, found
        try:
            params = list(inspect.signature(entry).parameters.values())
        except (TypeError, ValueError):
            raise CustomError(f"{kind}: Python cannot tell its arguments") from None
        self.params = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
        names = {p.name for p in self.params}
        extra = [k for k in self.args if k not in names]
        if extra and not any(p.kind is p.VAR_KEYWORD for p in params):
            raise CustomError(f"{kind} has no argument '{extra[0]}'")

    @property
    def collects(self) -> bool:
        """Has ``update`` and ``compute`` (a metric over the whole dataset) instead of being called."""
        return callable(getattr(self.fn, "update", None)) and callable(getattr(self.fn, "compute", None))

    def forward(self, output: Any, targets: list[dict[str, torch.Tensor]], context: dict[str, Any]) -> Any:
        positional: list[Any] = []
        named = dict(self.args)
        given = answered = False
        for p in self.params:
            if p.name in named:
                continue
            if p.name in CONTEXT:
                value = targets if p.name == "targets" else context.get(p.name)
                answered |= p.name == "targets"
            elif not given:
                value, given = output, True
            elif targets and p.name in targets[0]:
                value, answered = stacked(targets, p.name), True
            elif p.default is not p.empty:
                continue
            elif not answered and targets:
                keys, answered = list(targets[0]), True
                value = stacked(targets, keys[0]) if len(keys) == 1 else targets
            else:
                known = [*(targets[0] if targets else ()), *CONTEXT]
                raise CustomError(f"{self.kind}: the argument '{p.name}' has no value; set it under args, or use "
                                  f"one of the names {', '.join(known)}")
            if p.kind is p.KEYWORD_ONLY or len(positional) < self._before(p):
                named[p.name] = value
            else:
                positional.append(value)
        try:
            return (self.fn.update if self.collects else self.fn)(*positional, **named)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            problem = problem_of(e, self.root, self.kind)
            seen = ", ".join(f"{p.name} {shapes(v)}" for p, v in zip(self.params, positional))
            raise CustomError(type(problem)(f"{problem.message} (called with {seen or 'nothing'})", problem.file,
                                            problem.line, self.kind)) from e

    def _before(self, p: inspect.Parameter) -> int:
        return self.params.index(p)

"""A plain ``nn.Module`` class as a graph component: arguments from its constructor, shapes from a trial run.

What a class may say about itself, all of it optional:

* ``cvlib_shapes(inputs, **arguments)``, a static method: ``[(channels, stride), ...]`` of the outputs from those of the
  inputs; then nothing is tried out.
* the attributes of a built-in component (``Args`` and ``infer_shape``, see :mod:`cvlib.core.registry`): used as it is.
"""

from __future__ import annotations

import inspect
import json
import math
import random
import types
import typing
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin

import numpy as np
import torch
from pydantic import ConfigDict, Field, create_model, model_validator
from torch import nn
from torch.nn.parameter import UninitializedParameter

from cvlib.core.schema import Args
from cvlib.custom.errors import CustomError, problem_of
from cvlib.graph.shapes import Shape

# names that constructors use for the number of input channels: taken from the connection unless the user sets them
IN_CHANNELS = {"in_channels", "in_channel", "in_ch", "in_chs", "in_chans", "in_chan", "in_planes", "inplanes", "in_dim",
               "in_dims", "in_features", "in_c", "inc", "inp", "c1", "ch_in", "cin", "c_in", "nin", "n_in", "input_dim",
               "input_channels", "input_channel", "num_channels", "in_channels_list", "channels_list"}
# the same width goes in and out: only when the argument has no default and comes first
WIDTH = {"dim", "dims", "channels", "channel", "ch", "chs", "chns", "embed_dim", "d_model", "planes", "width", "c",
         "features", "num_features", "hidden_dim", "n_channels"}
CLASSES = ("nc", "n_classes", "num_class", "class_num", "n_class", "classes")
TRIAL_SIZES = (256, 224, 320, 384, 512, 640)  # some modules are made for one image size


class OwnArgs(Args):
    model_config = ConfigDict(protected_namespaces=())


class _Unsupported(Exception):
    pass


def _simple(tp: Any) -> Any:
    """The part of a type hint that a form can offer; ``_Unsupported`` for a class, a function, a module ..."""
    if tp in (int, float, bool, str, type(None)) or tp is Any:
        return tp
    if tp in (list, tuple) or tp is typing.Sequence:
        return list[Any]
    origin, args = get_origin(tp), get_args(tp)
    if origin is Literal:
        return tp
    if origin in (Union, types.UnionType):
        kept = []
        for a in args:
            try:
                kept.append(_simple(a))
            except _Unsupported:
                continue
        if not [k for k in kept if k is not type(None)]:
            raise _Unsupported
        return Union[tuple(kept)]  # noqa: UP007  (built from a list)
    if origin in (list, tuple, set, frozenset) or (inspect.isclass(origin) and issubclass(origin, Iterable)
                                                   and not issubclass(origin, (Mapping, Iterator))):
        inner = [_simple(a) for a in args if a is not Ellipsis]
        return list[Union[tuple(inner)]] if inner else list[Any]  # type: ignore[misc]  # noqa: UP007
    raise _Unsupported


def _from_default(value: Any) -> Any:
    if value is None:
        return Any
    if isinstance(value, bool):
        return bool
    if isinstance(value, int):
        return int | float  # ``dropout=0`` takes 0.1 too
    if isinstance(value, float):
        return float
    if isinstance(value, str):
        return str
    if isinstance(value, (list, tuple)):
        return list[Any]
    raise _Unsupported


def _is_plain(value: Any) -> bool:
    try:
        json.dumps(value)
        return True
    except (TypeError, ValueError):
        return False


class OwnComponent:
    """Stands where the class of a built-in component stands: the graph asks it for shapes and calls it for a module."""

    ports_out: int | None = None  # known from the trial run

    def __init__(self, kind: str, cls: type[nn.Module], root: Path, line: int = 0) -> None:
        self.kind, self.cls, self.root, self.line = kind, cls, root, line
        self.__name__ = cls.__name__
        self.__doc__ = inspect.getdoc(cls) if cls.__doc__ else ""
        self.auto: str | None = None  # the argument that takes the number of input channels
        self.auto_list = False
        self.tuples: set[str] = set()
        self.unusable = ""  # why it cannot stand in a graph
        self._shapes: dict[str, list[Shape]] = {}
        self.native = isinstance(getattr(cls, "Args", None), type) and issubclass(cls.Args, Args) \
            and callable(getattr(cls, "infer_shape", None))
        if self.native:
            self.Args = cls.Args
            self.ports_in = getattr(cls, "ports_in", 1)
            self.ports_out = getattr(cls, "ports_out", 1)
            self.takes = ("targets", "image_size") if getattr(cls, "uses_targets", False) else ()
            self.pack = False
            return
        self.Args = self._make_args()
        self._read_forward()

    # ------------------------------------------------------------------ what the class wants
    def _hints(self, fn: Any) -> dict[str, Any]:
        try:
            return typing.get_type_hints(fn)
        except Exception:  # noqa: BLE001  (a name only a type checker knows)
            return {k: v for k, v in getattr(fn, "__annotations__", {}).items() if not isinstance(v, str)}

    def _make_args(self) -> type[Args]:
        init = self.cls.__init__
        hints = self._hints(init)
        fields: dict[str, Any] = {}
        params = [p for p in list(inspect.signature(init).parameters.values())[1:]
                  if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
        for i, p in enumerate(params):
            required = p.default is p.empty
            try:
                tp = _simple(hints[p.name]) if p.name in hints else Any if required else _from_default(p.default)
                if p.name.startswith("_") or not (required or _is_plain(p.default)):
                    raise _Unsupported
            except _Unsupported:
                if required and not self.unusable:
                    self.unusable = (f"its argument '{p.name}' is not a number, a text or a list; give it a default "
                                     "or write a class that sets it")
                continue
            if isinstance(p.default, tuple) or get_origin(hints.get(p.name)) is tuple or hints.get(p.name) is tuple:
                self.tuples.add(p.name)
            low = p.name.lower()
            if self.auto is None and (low in IN_CHANNELS or (low in WIDTH and required and i == 0)):
                self.auto = p.name
                self.auto_list = low.endswith("_list") or get_origin(hints.get(p.name)) in (list, tuple) \
                    or isinstance(p.default, (list, tuple))
                fields[p.name] = (tp | None if tp is not Any else Any,
                                  Field(None, description="taken from the input when empty"))
            else:
                fields[p.name] = (tp, ... if required else Field(p.default))
        classes = next((c for c in CLASSES if c in fields), None) if "num_classes" not in fields else None
        validators = {}
        if classes:  # the recipe sets num_classes on the head
            def rename(cls: Any, data: Any) -> Any:
                if isinstance(data, dict) and "num_classes" in data:
                    data = dict(data)
                    data[classes] = data.pop("num_classes")
                return data

            validators["_rename"] = model_validator(mode="before")(classmethod(rename))
        return create_model(f"{self.cls.__name__}Args", __base__=OwnArgs, __validators__=validators, **fields)

    def _read_forward(self) -> None:
        params = list(inspect.signature(self.cls.forward).parameters.values())[1:]
        hints = self._hints(self.cls.forward)
        named = {p.name for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
        self.takes = tuple(n for n in ("targets", "image_size") if n in named)
        inputs = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty
                  and p.name not in self.takes]
        self.pack = False  # the inputs go in as one list
        self.ports_in: int | str = len(inputs)
        if any(p.kind is p.VAR_POSITIONAL for p in params):
            self.ports_in = "*"
        elif len(inputs) == 1:
            hint = hints.get(inputs[0].name)
            if hint is None:  # ``forward(self, feats)``: one connection gives a tensor, several give a list
                self.ports_in = "*"
            elif get_origin(hint) in (list, tuple) or hint in (list, tuple) or hint is typing.Sequence \
                    or getattr(get_origin(hint), "__name__", "") == "Sequence":
                self.ports_in, self.pack = "*", True
        elif not inputs and not self.unusable:
            optional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                        and p.name not in self.takes]
            self.ports_in = 1
            if not optional:
                self.unusable = "its forward takes no input"

    # ------------------------------------------------------------------ use in a graph
    def kwargs(self, in_shapes: list[Shape], args: Args) -> dict[str, Any]:
        out = {}
        for name in args.model_fields_set:
            value = getattr(args, name)
            if name == self.auto and value is None:
                continue
            out[name] = tuple(value) if name in self.tuples and isinstance(value, list) else value
        if self.auto and self.auto not in out:
            channels = [s.channels for s in in_shapes]
            out[self.auto] = channels if self.auto_list else channels[0]
        return out

    def __call__(self, in_shapes: list[Shape], args: Args) -> nn.Module:
        module = self._new(in_shapes, args)
        if any(isinstance(p, UninitializedParameter) for p in module.parameters()):  # nn.LazyConv2d and the like
            training = module.training
            try:
                self._run(module.eval(), in_shapes, 8 * math.ceil(max([float(s.stride) for s in in_shapes] + [8.0])),
                          "cpu")
            except Exception as e:  # noqa: BLE001
                raise CustomError(problem_of(e, self.root, self.kind)) from e
            module.train(training)
        return module

    def _new(self, in_shapes: list[Shape], args: Args) -> nn.Module:
        self._check_usable()
        try:
            return self.cls(in_shapes, args) if self.native else self.cls(**self.kwargs(in_shapes, args))
        except Exception as e:  # noqa: BLE001
            raise CustomError(problem_of(e, self.root, self.kind)) from e

    def call(self, module: nn.Module, inputs: list[Any], extra: dict[str, Any] | None = None) -> Any:
        """Run ``module`` with the inputs the way its ``forward`` takes them."""
        kw = {k: v for k, v in (extra or {}).items() if k in self.takes}
        if self.pack or (self.ports_in == "*" and len(inputs) > 1 and not self._variadic()):
            return module(list(inputs), **kw)
        return module(*inputs, **kw)

    def _variadic(self) -> bool:
        return self.native or any(p.kind is p.VAR_POSITIONAL
                                  for p in inspect.signature(self.cls.forward).parameters.values())

    def _check_usable(self) -> None:
        if self.unusable:
            raise CustomError(f"{self.kind} cannot be used in a graph: {self.unusable}")

    def infer_shape(self, in_shapes: list[Shape], args: Args) -> list[Shape]:
        self._check_usable()
        key = repr((in_shapes, sorted((k, repr(getattr(args, k))) for k in args.model_fields_set)))
        if key not in self._shapes:
            if len(self._shapes) > 200:
                self._shapes.clear()
            self._shapes[key] = self._infer(in_shapes, args)
        return self._shapes[key]

    def _infer(self, in_shapes: list[Shape], args: Args) -> list[Shape]:
        try:
            if self.native:
                return list(self.cls.infer_shape(in_shapes, args))
            if callable(getattr(self.cls, "cvlib_shapes", None)):
                declared = self.cls.cvlib_shapes([(s.channels, s.stride) for s in in_shapes],
                                                 **self.kwargs(in_shapes, args))
                return [Shape(int(c), Fraction(st)) for c, st in declared]
        except Exception as e:  # noqa: BLE001
            raise CustomError(problem_of(e, self.root, self.kind)) from e
        with _same_random_state():
            return self._try_out(in_shapes, args)

    # ------------------------------------------------------------------ the trial run
    def _try_out(self, in_shapes: list[Shape], args: Args) -> list[Shape]:
        strides = [s.stride for s in in_shapes if s.kind != "vector"] or [Fraction(1)]
        multiple = math.lcm(*(s.numerator for s in strides))
        deepest = max(float(s) for s in strides)

        def size(base: float) -> int:
            return max(1, math.ceil(base / multiple)) * multiple

        module = self._new(in_shapes, args).eval()
        first: BaseException | None = None
        try:  # without computing anything
            module.to("meta")
            for base in TRIAL_SIZES:
                try:
                    return self._shapes_of(module, in_shapes, size(max(base, 8 * deepest)), "meta")
                except CustomError:
                    raise
                except Exception as e:  # noqa: BLE001
                    first = first or e
        except CustomError:
            raise
        except Exception as e:  # noqa: BLE001
            first = first or e
        module = self._new(in_shapes, args).eval()  # something needs real numbers: small ones
        errors: list[BaseException] = []
        for base in (max(64, 8 * deepest), 224):
            try:
                return self._shapes_of(module, in_shapes, size(base), "cpu")
            except CustomError:
                raise
            except Exception as e:  # noqa: BLE001
                errors.append(e)
        problem = problem_of(errors[0], self.root, self.kind)
        given = ", ".join(str(s) for s in in_shapes)
        raise CustomError(type(problem)(f"{problem.message} (tried with {given})", problem.file, problem.line,
                                        self.kind)) from errors[0]

    def _run(self, module: nn.Module, in_shapes: list[Shape], size: int, device: str) -> Any:
        inputs = []
        for s in in_shapes:
            side = int(size / s.stride)
            dims = {"vector": (2, s.channels), "clip": (2, s.channels, 4, side, side)}.get(
                s.kind, (2, s.channels, side, side))
            inputs.append(torch.zeros(dims, device=device))
        with torch.no_grad():
            return self.call(module, inputs, {"targets": None, "image_size": (size, size)})

    def _shapes_of(self, module: nn.Module, in_shapes: list[Shape], size: int, device: str) -> list[Shape]:
        out = self._run(module, in_shapes, size, device)
        tensors = [out] if isinstance(out, torch.Tensor) else list(out) if isinstance(out, (list, tuple)) else []
        if not tensors or not all(isinstance(t, torch.Tensor) for t in tensors):
            return [Shape(0, Fraction(1), "head_output")]  # its own format: only as the output of the graph
        shapes = []
        for t in tensors:
            kind = {2: "vector", 4: "feature", 5: "clip"}.get(t.dim(), "head_output")
            if kind in ("feature", "clip"):
                if t.shape[-1] == 0 or t.shape[-2] == 0:
                    raise ValueError("the output is empty")
                stride = Fraction(size, int(t.shape[-1]))
                if stride * int(t.shape[-1]) != size or int(t.shape[-2]) != int(t.shape[-1]):
                    raise ValueError("the output is not square")
            else:
                stride = max((s.stride for s in in_shapes), default=Fraction(1))
            shapes.append(Shape(int(t.shape[1]) if t.dim() > 1 else 1, stride, kind))
        if any(s.kind in ("feature", "clip") for s in shapes):
            self._check_scale(module, in_shapes, size, device, tensors)
        return shapes

    def _check_scale(self, module: nn.Module, in_shapes: list[Shape], size: int, device: str,
                     tensors: list[torch.Tensor]) -> None:
        """An output that is some pixels smaller than the input (a convolution without padding) has no stride."""
        try:
            again = self._run(module, in_shapes, size * 2, device)
        except Exception:  # noqa: BLE001  (made for one image size)
            return
        again = [again] if isinstance(again, torch.Tensor) else list(again)
        for a, b in zip(tensors, again):
            if a.dim() >= 4 and b.shape[-1] != a.shape[-1] * 2 and b.shape[-1] != a.shape[-1]:
                raise CustomError(f"{self.kind}: an input of {int(size / in_shapes[0].stride)} pixels gives "
                                  f"{a.shape[-1]}, twice of it gives {b.shape[-1]}: the output must be the input "
                                  "divided by a fixed number (is a padding missing?)")

    def describe(self) -> dict[str, Any]:
        """The entry in the list of components (:func:`cvlib.catalog.components`)."""
        doc = (self.__doc__ or "").strip().split("\n\n")[0].replace("\n", " ")
        return {"name": self.kind, "category": "own", "ports_in": self.ports_in, "ports_out": self.ports_out,
                "uses_targets": "targets" in self.takes, "doc": doc, "args_schema": self.Args.model_json_schema(),
                "scaled": self.Args.scaled_fields(), "source": self.kind.split(".")[0], "line": self.line,
                "auto": self.auto, "unusable": self.unusable}


@contextmanager
def _same_random_state() -> Iterator[None]:
    """A trial draws random numbers for weights; the training that follows must not notice."""
    py, np_state = random.getstate(), np.random.get_state()
    training = torch.is_grad_enabled()
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_grad_enabled(training)
        random.setstate(py)
        np.random.set_state(np_state)

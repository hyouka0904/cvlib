"""Where a model looks: heat maps over the picture as the model got it.

* ``gradcam`` (Selvaraju et al., 2017): the features of a node, weighted by how much each of them raises a score.
* ``activation``: how strong the features of a node are, whatever the answer.
* ``attention``: how much the queries of an attention layer take from each place.

A normal prediction runs first, and what goes into the model is kept; the model then runs once more with gradients. So
every task that reads one picture (or two) works, and in an own experiment every network that its ``predict`` calls.

A heat map shows a correlation inside the network at one place. It is a hint, no proof of why the model decided so.
"""

from __future__ import annotations

import contextlib
import functools
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
from torch.overrides import TorchFunctionMode

from cvlib.analysis import AnalysisError

SUREST = "the surest"
METHODS = ("gradcam", "activation", "attention")


@dataclass
class Heat:
    image: np.ndarray  # BGR, what the model got
    heat: np.ndarray  # [H, W] of the same size, 0 to 1
    grid: tuple[int, int]  # rows and columns it was made from
    node: str
    method: str
    target: str  # what the gradient belongs to, in words
    notes: list[str] = field(default_factory=list)

    def overlay(self, alpha: float = 0.5) -> np.ndarray:
        color = cv2.applyColorMap((self.heat * 255).round().astype(np.uint8), cv2.COLORMAP_INFERNO)
        a = (alpha * (0.35 + 0.65 * self.heat))[..., None]
        return (self.image * (1 - a) + color * a).round().astype(np.uint8)


@dataclass
class _Call:
    name: str  # of the network within the experiment, "" for a model graph
    module: nn.Module
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


def _copy(v: Any) -> Any:
    if isinstance(v, torch.Tensor):
        with torch.inference_mode(False):  # predictions run in that mode, whose tensors take no gradients
            return v.detach().clone()
    if isinstance(v, (list, tuple)) and not hasattr(v, "_fields"):
        return type(v)(_copy(x) for x in v)
    if isinstance(v, dict):
        return {k: _copy(x) for k, x in v.items()}
    return v


def networks(det: nn.Module) -> list[tuple[str, nn.Module]]:
    """What can run by itself: the graph of a model, or the networks inside an experiment."""
    graph = getattr(det, "model", None)
    if hasattr(graph, "nodes") and hasattr(graph, "output_ids"):
        return [("", graph)]
    return [(n, m) for n, m in det.named_modules() if n]


def record(det: nn.Module, predict: Callable[[], Any]) -> list[_Call]:
    """The outermost network calls of a prediction, in order."""
    calls: list[_Call] = []
    depth = [0]
    hooks = []

    def enter(name: str) -> Callable[..., None]:
        def hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if depth[0] == 0:
                calls.append(_Call(name, module, _copy(args), _copy(kwargs)))
            depth[0] += 1
        return hook

    def leave(*_: Any) -> None:
        depth[0] -= 1

    for name, m in networks(det):
        hooks += [m.register_forward_pre_hook(enter(name), with_kwargs=True),
                  m.register_forward_hook(leave, always_call=True)]
    try:
        predict()
    finally:
        for h in hooks:
            h.remove()
    if not calls:
        raise AnalysisError("the prediction runs no network that could be watched")
    return calls


def _tensors(v: Any) -> list[torch.Tensor]:
    if isinstance(v, torch.Tensor):
        return [v] if v.is_floating_point() else []
    if hasattr(v, "__dataclass_fields__"):
        v = [getattr(v, k) for k in v.__dataclass_fields__]
    items = v.values() if isinstance(v, dict) else v if isinstance(v, (list, tuple)) else ()
    return [t for x in items for t in _tensors(x)]


def parts(call: _Call) -> dict[str, nn.Module]:
    """What a heat map can be made of: the nodes of a graph; the modules inside a network of an experiment."""
    nodes = getattr(call.module, "nodes", None)
    if hasattr(call.module, "output_ids") and nodes is not None:
        return dict(nodes.items())
    inner = {f"{call.name}.{n}": m for n, m in call.module.named_modules() if n}
    return {call.name: call.module, **inner}


def grid_of(t: torch.Tensor, size: tuple[int, int]) -> tuple[int, int, int] | None:
    """``(rows, columns, tokens before them)`` when ``t`` keeps places of a picture of ``size``: ``[1, C, H, W]``, or
    tokens ``[1, N, C]`` that cover it."""
    if t.dim() == 4 and t.shape[-1] * t.shape[-2] > 1:
        return int(t.shape[-2]), int(t.shape[-1]), 0
    return tokens(int(t.shape[1]), size) if t.dim() == 3 else None


def tokens(n: int, size: tuple[int, int]) -> tuple[int, int, int] | None:
    """Rows, columns and leading extra tokens (a class token, registers) of ``n`` tokens over a picture."""
    h, w = size
    for stride in (4, 8, 14, 16, 32, 64):
        rows, cols = h // stride, w // stride
        if h % stride == 0 == w % stride and rows * cols > 1 and 0 <= n - rows * cols <= 8:
            return rows, cols, n - rows * cols
    return None


@contextlib.contextmanager
def _outputs(modules: dict[str, nn.Module]) -> Iterator[dict[str, Any]]:
    kept: dict[str, Any] = {}

    def keep(name: str) -> Callable[..., None]:
        return lambda m, i, o: kept.__setitem__(name, o)

    hooks = [m.register_forward_hook(keep(n)) for n, m in modules.items()]
    try:
        yield kept
    finally:
        for h in hooks:
            h.remove()


def _batch(call: _Call) -> int:
    every = _tensors([list(call.args), call.kwargs])
    return len(every[0]) if every and every[0].dim() else 1


def _size(call: _Call) -> tuple[int, int]:
    x = _picture(call)
    return int(x.shape[-2]), int(x.shape[-1])


def _picture(call: _Call) -> torch.Tensor:
    for x in _tensors([list(call.args), call.kwargs]):
        if x.dim() == 5 and x.shape[1] in (1, 3):  # a pair or a clip: its first picture
            return x[:, :, 0]
        if x.dim() == 4 and x.shape[1] in (1, 3) and min(x.shape[-2:]) > 1:
            return x
        if x.dim() == 3 and x.shape[0] in (1, 3) and min(x.shape[-2:]) > 3:
            return x[None]
    raise AnalysisError("what goes into the network is no picture ([N, 3, H, W]), so there is nothing to draw a heat "
                        "map on")


def _shown(x: torch.Tensor, det: nn.Module) -> np.ndarray:
    """The picture that a network got, as BGR bytes."""
    spec = getattr(det, "input_spec", None)
    if spec is not None and x.shape[1] == 3:  # what Detector.normalize did, undone
        x = (x * det._std.to(x.device) + det._mean.to(x.device)) / spec.scale
        x = x.flip(1) if spec.color == "rgb" else x
    a = x[0].float().cpu().numpy().transpose(1, 2, 0)
    if spec is None:  # made by the user's code: RGB, normalised in a way that only it knows
        lo, hi = float(a.min()), float(a.max())
        a = a * 255 if lo >= 0 and hi <= 1 else (a - lo) / max(hi - lo, 1e-6) * 255 if lo < 0 or hi > 255 else a
        a = a[..., ::-1]
    a = a.clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(np.repeat(a, 3, 2) if a.shape[2] == 1 else a)


# ---------------------------------------------------------------------------- what the gradient belongs to
def score(det: nn.Module, out: Any, names: list[str] | None, wanted: int | None, keypoints: bool = False
          ) -> tuple[torch.Tensor, str]:
    """A number of the output that grows with the answer, and its description."""

    def name(c: int) -> str:
        return names[c] if names and c < len(names) else f"class {c}"

    def check(n: int) -> None:
        if wanted is not None and not 0 <= wanted < n:
            raise AnalysisError(f"the class must be 0 to {n - 1}")

    every, nothing = _tensors(out), ""
    if not every:
        raise AnalysisError("the network gives no number to follow back")
    y = every[0]
    classes = len(names or ())
    # without names two numbers or more may be an embedding, unless the user's own code is asked for a class
    if y.dim() == 2 and len(y) == 1 and y.shape[1] > 1 and (
            y.shape[1] == classes or (not classes and (wanted is not None or not hasattr(det, "input_spec")))):
        check(y.shape[1])
        c = int(y[0].argmax()) if wanted is None else wanted
        return y[0, c], f"the score of {name(c)}"
    if y.dim() == 4 and len(every) == 1 and classes and y.shape[1] == classes and keypoints:
        peaks = y[0].flatten(1).amax(1)
        check(classes)
        if wanted is not None:
            return peaks[wanted], f"the peak of {name(wanted)}"
        return peaks.sum(), "the peaks of all keypoints"
    if y.dim() == 4 and len(every) == 1 and classes and y.shape[1] == classes:
        check(classes)
        won = y[0].argmax(0)
        c = int(torch.bincount(won.flatten(), minlength=classes)[:classes].argmax()) if wanted is None else wanted
        where = won == c
        if not bool(where.any()):
            return y[0, c].mean(), f"the score of {name(c)} (which wins at no pixel)"
        return y[0, c][where].mean(), f"the score of {name(c)} where it wins"
    post = getattr(det, "postprocess", None)
    if post is not None and hasattr(det, "input_spec"):
        with contextlib.suppress(RuntimeError, TypeError, AttributeError, KeyError):
            found = post(out)[0]
            s, labels = found.scores, found.labels
            if s.requires_grad and len(s):
                if wanted is not None:
                    s = s[labels == wanted]
                    if not len(s):
                        raise AnalysisError(f"the model finds no {name(wanted)} in this picture")
                top = s.topk(min(5, len(s))).values
                what = "objects" if wanted is None else name(wanted)
                return top.sum(), f"the scores of {SUREST} {len(top)} {what}"
            nothing = " (the model finds nothing here)" if not len(s) else ""
    if wanted is not None:
        raise AnalysisError("this model names no class for a picture; leave the class out")
    return sum(t.float().square().mean() for t in every).sqrt(), "the strength of the whole output" + nothing


# ---------------------------------------------------------------------------- attention
class _Attention(TorchFunctionMode):
    """Notes the weights of every attention in the usual form while a network runs, whoever wrote it."""

    def __init__(self) -> None:
        super().__init__()
        self.current: str | None = None
        self.maps: dict[str, torch.Tensor] = {}

    def __torch_function__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: Any = None) -> Any:
        kwargs = kwargs or {}
        if func is nn.functional.scaled_dot_product_attention and self.current is not None:
            q, k = (args[i] if len(args) > i else kwargs[n] for i, n in ((0, "query"), (1, "key")))
            mask = args[3] if len(args) > 3 else kwargs.get("attn_mask")
            causal = args[5] if len(args) > 5 else kwargs.get("is_causal", False)
            scale = kwargs.get("scale")
            with torch.no_grad():
                w = q.float() @ k.float().transpose(-1, -2) * (scale or q.shape[-1] ** -0.5)
                if causal:
                    mask = torch.ones(w.shape[-2:], dtype=torch.bool, device=w.device).tril()
                if mask is not None:
                    w = w.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else w + mask
                self.maps[self.current] = w.softmax(-1)
        return func(*args, **kwargs)


def attention_of(call: _Call, modules: dict[str, nn.Module]) -> dict[str, torch.Tensor]:
    """``{part: weights [.., queries, keys]}`` of every part that attends."""
    mode = _Attention()
    stack: list[str | None] = []
    hooks = []
    found: dict[str, torch.Tensor] = {}
    inside = {id(m): n for n, m in modules.items()}

    def enter(name: str) -> Callable[..., None]:
        def hook(*_: Any) -> None:
            stack.append(mode.current)
            mode.current = name
        return hook

    def leave(*_: Any) -> None:
        mode.current = stack.pop()

    def multihead(name: str) -> Callable[..., None]:
        def hook(m: nn.MultiheadAttention, args: tuple[Any, ...], kwargs: dict[str, Any], out: Any) -> None:
            if any(h.get("again") for h in busy):
                return
            busy.append({"again": True})
            try:
                with torch.no_grad():
                    w = m(*args, **{**kwargs, "need_weights": True, "average_attn_weights": False})[1]
                found[name] = w
            finally:
                busy.pop()
        return hook

    busy: list[dict[str, bool]] = []
    for name, m in modules.items():
        hooks += [m.register_forward_pre_hook(enter(name)), m.register_forward_hook(leave, always_call=True)]
        for child in m.modules():
            if isinstance(child, nn.MultiheadAttention) and (child is m or id(child) not in inside):
                hooks.append(child.register_forward_hook(multihead(name), with_kwargs=True))
    try:
        with torch.no_grad(), mode:
            call.module(*_copy(call.args), **_copy(call.kwargs))
    finally:
        for h in hooks:
            h.remove()
    return {**mode.maps, **found}


# ---------------------------------------------------------------------------- one picture
def _locked(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def call(self: Explainer, *args: Any, **kwargs: Any) -> Any:
        with self.lock:
            return fn(self, *args, **kwargs)
    return call


class Explainer:
    """A loaded model with one picture: ``predict`` runs the ordinary prediction."""

    def __init__(self, det: nn.Module, predict: Callable[[], Any], names: list[str] | None = None,
                 keypoints: bool = False, lock: Any = None) -> None:
        self.lock = lock or threading.RLock()  # the model may be asked by others too
        self.det, self.names, self.keypoints = det, names, keypoints
        det.eval()
        with self.lock:
            self.calls = record(det, predict)

    def _call(self, node: str | None) -> _Call:
        last = [*reversed(self.calls)]  # the last time: the last step of a loop
        last.sort(key=lambda c: _batch(c) != 1)  # but the picture before the gallery it is looked up in
        if node:
            for c in last:
                if node in parts(c):
                    return c
        return max(last, key=lambda c: len(parts(c)))

    @_locked
    def nodes(self) -> list[dict[str, Any]]:
        """``[{"id", "type", "shape", "gradcam", "attention"}]`` in the order they run; the last two are ``None`` when
        the method works there, else the reason why not."""
        rows, seen = [], set()
        for call in self.calls:
            modules = {n: m for n, m in parts(call).items() if n not in seen}
            seen |= set(modules)
            if not modules:
                continue
            try:
                size = _size(call)
            except AnalysisError as e:
                rows += [{"id": n, "type": type(m).__name__, "shape": None, "gradcam": str(e), "attention": str(e)}
                         for n, m in modules.items()]
                continue
            with torch.no_grad(), _outputs(modules) as kept:
                call.module(*_copy(call.args), **_copy(call.kwargs))
            maps = attention_of(call, modules)
            for n, out in kept.items():
                t = self._places(out, size)
                shapes = [list(v.shape) for v in _tensors(out)]
                rows.append({"id": n, "type": type(modules[n]).__name__, "shape": shapes[0] if shapes else None,
                             "gradcam": None if t is not None else self._why(shapes),
                             "attention": self._attention_reason(maps.get(n), size)})
        return rows

    @staticmethod
    def _why(shapes: list[list[int]]) -> str:
        if not shapes:
            return "it gives no tensor"
        return f"its output {shapes[0]} keeps no places of the picture"

    @staticmethod
    def _attention_reason(w: torch.Tensor | None, size: tuple[int, int]) -> str | None:
        if w is None:
            return "it has no attention layer"
        if tokens(int(w.shape[-1]), size) is None:
            return f"it attends to {w.shape[-1]} things that are no places of the picture"
        return None

    @staticmethod
    def _places(out: Any, size: tuple[int, int]) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]] | None:
        """The first output with places, and what turns it (or its gradient) into ``[C, H, W]``."""
        for t in _tensors(out):
            if t.dim() == 5 and t.shape[-1] * t.shape[-2] > 1:  # frames: their mean
                return t, lambda v: v[0].mean(1)
            g = grid_of(t, size)
            if g is None:
                continue
            if t.dim() == 4:
                return t, lambda v: v[0]
            return t, lambda v, g=g: v[0, g[2]:].transpose(0, 1).reshape(-1, g[0], g[1])  # type: ignore[misc]
        return None

    @_locked
    def default_node(self, method: str = "gradcam", wanted: int | None = None) -> str:
        """The last part with places before the answer. A detector answers from several maps, one per size of object:
        the one that the answer comes from most."""
        usable = [r for r in self.nodes() if r["gradcam"] is None]
        if not usable:
            raise AnalysisError("no part of this model keeps places of the picture")
        call = self._call(None)
        left = {r["id"] for r in usable}
        found = self._before_answer(call, left)
        if found and method == "gradcam":
            share, target = self._share(call, found, wanted)
            earlier = found
            while share and not any(share.values()):  # the answer uses the class token alone: look before that
                left -= set(earlier)
                earlier = self._before_answer(call, left)
                if not earlier:
                    return found[-1]
                share, target = self._share(call, earlier, wanted)
            found = earlier
            if len(found) > 1 and share and SUREST in target:
                return max(share, key=lambda n: share[n])
        if found:
            return found[-1]
        answers = set(getattr(call.module, "output_ids", ())) | {c.name for c in self.calls}
        inner = [r for r in usable if r["id"] not in answers] or usable
        return inner[-1]["id"]

    def _share(self, call: _Call, names: list[str], wanted: int | None) -> tuple[dict[str, float], str]:
        """How much the answer depends on the places of each part; nothing where there is no gradient."""
        size, modules = _size(call), {n: parts(call)[n] for n in names}
        with torch.enable_grad(), _outputs(modules) as kept:
            out = call.module(*_with_grad(call.args), **_copy(call.kwargs))
            views = {n: v for n in names if (v := self._places(kept.get(n), size)) is not None}
            value, target = score(self.det, out, self.names, wanted, self.keypoints)
            wants = [n for n, (t, _) in views.items() if t.requires_grad]
            if not value.requires_grad or not wants:
                return {}, target
            grads = torch.autograd.grad(value, [views[n][0] for n in wants], allow_unused=True)
        return {n: float((views[n][1](g.float()) * views[n][1](views[n][0].detach().float())).abs().sum())
                for n, g in zip(wants, grads) if g is not None}, target

    @staticmethod
    def _before_answer(call: _Call, usable: set[str]) -> list[str]:
        """In a graph: the nearest nodes with places that the outputs are made from."""
        plan = {n: srcs for n, srcs, _ in getattr(call.module, "_plan", ())}
        ends = [s for o in getattr(call.module, "output_ids", ()) for s in plan.get(o, ())]
        found: list[str] = []
        while ends:
            n = ends.pop(0)
            if n in usable:
                found += [n] if n not in found else []
            else:
                ends += plan.get(n, ())
        return found

    @_locked
    def heat(self, node: str | None = None, method: str = "gradcam", wanted: int | None = None) -> Heat:
        if method not in METHODS:
            raise AnalysisError(f"the methods are {', '.join(METHODS)}")
        if node is None and method == "attention":
            node = next((r["id"] for r in reversed(self.nodes()) if r["attention"] is None), None)
            if node is None:
                raise AnalysisError("this model has no attention over places of the picture")
        node = node or self.default_node(method, wanted)
        call = self._call(node)
        module = parts(call).get(node)
        if module is None:
            raise AnalysisError(f"the model has no part '{node}' (it has {', '.join(list(parts(call))[:12])} …)")
        size, notes = _size(call), []
        same = [c for c in self.calls if c.module is call.module]
        if len(same) > 1:
            notes.append(f"the network runs {len(same)} times for this picture; this is one of them")
        target = ""
        if method == "attention":
            w = attention_of(call, {node: module}).get(node)
            why = self._attention_reason(w, size)
            if why:
                raise AnalysisError(f"{node}: {why}")
            assert w is not None
            rows, cols, extra = tokens(int(w.shape[-1]), size)  # type: ignore[misc]
            w = w.float().reshape(-1, *w.shape[-2:]).mean(0)
            from_class = extra > 0 and w.shape[0] == w.shape[1]
            m = (w[0] if from_class else w.mean(0))[extra:].reshape(rows, cols)
            target = "what the class token attends to" if from_class else "the mean over all queries and heads"
        else:
            with torch.enable_grad(), _outputs({node: module}) as kept:
                args = _with_grad(call.args)
                out = call.module(*args, **_copy(call.kwargs))
                found = self._places(kept.get(node), size)
                if found is None:
                    raise AnalysisError(f"{node}: {self._why([list(t.shape) for t in _tensors(kept.get(node))])}")
                t, view = found
                f = view(t.detach().float())
                if method == "activation":
                    m, target = f.square().mean(0).sqrt(), "the strength of the features"
                else:
                    value, target = score(self.det, out, self.names, wanted, self.keypoints)
                    if not value.requires_grad or not t.requires_grad:
                        raise AnalysisError(f"{node}: no gradient reaches it (the model detaches it, or works without "
                                            "gradients); take the method activation")
                    grad = torch.autograd.grad(value, t, allow_unused=True)[0]
                    if grad is None:
                        raise AnalysisError(f"{node}: the answer does not depend on it")
                    m = (view(grad.float()).mean((1, 2), keepdim=True) * f).sum(0).relu()
                    if not bool(m.any()):
                        notes.append("nothing in this part speaks for the answer: the map is empty")
        a = np.nan_to_num(m.cpu().numpy().astype(np.float32))
        lo, hi = (0.0 if method == "gradcam" else float(a.min())), float(a.max())
        a = (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)
        big = cv2.resize(a, size[::-1], interpolation=cv2.INTER_LINEAR).clip(0, 1)
        return Heat(_shown(_picture(call), self.det), big, a.shape, node, method, target, notes)


def _with_grad(args: tuple[Any, ...]) -> tuple[Any, ...]:
    """The inputs as leaves that take part in gradients, so that a frozen network has some too."""
    def one(v: Any) -> Any:
        if isinstance(v, torch.Tensor):
            v = v.detach().clone()
            return v.requires_grad_() if v.is_floating_point() else v
        return type(v)(one(x) for x in v) if isinstance(v, (list, tuple)) and not hasattr(v, "_fields") else v
    return tuple(one(v) for v in args)


def explainer(recipe: str, weights: str | None, overrides: list[str] | None, images: list[np.ndarray],
              device: str | None = None, service: Any = None) -> Explainer:
    """For a picture (two for a model that compares pictures), with the prediction of ``cvlib predict``."""
    from pathlib import Path

    from cvlib.core.config import load_recipe
    from cvlib.server.inference import InferenceService
    from cvlib.tasks import recipe_task

    if recipe_task(load_recipe(recipe, overrides or [], weights)).name == "action":
        raise AnalysisError("an action model reads poses, not a picture: there is no heat map for it")
    service = service or InferenceService(device)
    m = service.load(Path(recipe), weights, overrides)
    image = images[0]
    if m.kit is not None:
        kit = m.kit.kit
        if kit.inputs not in ("image", "pair") or getattr(kit, "task", "") == "pose3d":
            reads = "a video" if "video" in kit.inputs else "poses"
            raise AnalysisError(f"a model of the task {kit.task} reads {reads}, not a picture: there is no heat map "
                                "for it")
        if kit.inputs == "pair" and len(images) < 2:
            raise AnalysisError("this model compares two pictures: give a second one")

        def predict() -> Any:
            return m.kit.predict(images[:2] if kit.inputs == "pair" else image)
    elif m.classifier is not None:
        def predict() -> Any:
            return m.classifier.classify([image])
    elif m.segmenter is not None:
        def predict() -> Any:
            return m.segmenter.segment(image)
    elif m.keypointer is not None:
        def predict() -> Any:
            return m.keypointer.predict(image, [[0.0, 0.0, float(image.shape[1]), float(image.shape[0])]])
    else:
        def predict() -> Any:
            return service._detect(m, image, 0.3)
    return Explainer(m.det, predict, m.names, m.keypointer is not None, m.lock)

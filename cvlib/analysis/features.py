"""How a model arranges the samples: the features that a part of it gives for each of them, drawn as a map.

``features.json``: ``{"keys", "labels", "classes", "sheets": {"files", "size", "columns", "rows"}, "models": [{"name",
"task", "node", "dims", "pca": [[x, y]], "explained": [2 shares], "tsne": [[x, y]], "scores", "scored_by", "better",
"neighbours"}]}``. A label is a position in ``classes`` or null; sample ``i`` has the small picture ``i`` of the
sheets. ``neighbours`` is the share of the 10 nearest samples (fewer of few), measured
with all features, that have the same label.

Two of many dimensions cannot keep every distance, and t-SNE keeps the near ones only: the distance between two groups
and the size of a group say nothing. ``neighbours`` does not depend on the drawing.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

from cvlib.analysis import AnalysisError
from cvlib.analysis.evaluating import Model, Settings, evaluate, scratch
from cvlib.analysis.pictures import dataset_keys
from cvlib.core.config import load_recipe
from cvlib.engine.probe import Probe
from cvlib.engine.report import write_json_atomic
from cvlib.imageio import imwrite
from cvlib.tasks import recipe_task

FILE = "features.json"
MAX_SAMPLES = 2000
THUMB, COLUMNS, ROWS = 128, 10, 10
NEIGHBOURS = 10


def _tensors(v: Any) -> list[torch.Tensor]:
    from cvlib.analysis.explain import _tensors as every

    return every(v)


def pooled(out: Any, channels: int | None) -> torch.Tensor | None:
    """``[N, C]``: the mean over the places of the first output that has samples. ``channels``: how many a node says it
    gives, to tell ``[N, C, T]`` from ``[N, T, C]``."""
    for t in _tensors(out):
        if t.dim() == 2:
            return t.detach().float().cpu()
        if t.dim() == 3:
            first = channels is not None and t.shape[1] == channels != t.shape[2]
            return t.detach().float().mean(2 if first else 1).cpu()
        if t.dim() > 3:
            return t.detach().float().flatten(2).mean(2).cpu()
    return None


class _Collect(Probe):
    """Keeps what a node gives for every sample of the evaluation, and the samples themselves in small."""

    def __init__(self, node: str | None, names: list[str], own: bool, pictures: bool, limit: int) -> None:
        self.node, self.names, self.own, self.pictures, self.limit = node, names, own, pictures, limit
        self.keys: list[str] | None = None
        self.rows: list[torch.Tensor] = []
        self.labels: list[int | None] = []
        self.thumbs: list[np.ndarray | None] = []
        self.kept: list[tuple[str, torch.Tensor]] = []
        self.on = False

    def choose(self, dataset: Any) -> list[int] | None:
        """All up to the limit, spread evenly; the data set may know what they are called."""
        n = min(self.limit, len(dataset))
        chosen = [i * len(dataset) // n for i in range(n)]
        names = dataset_keys(dataset)
        self.keys = [names[i] for i in chosen] if names else None
        return chosen

    def _modules(self, model: nn.Module) -> dict[str, nn.Module]:
        nodes = getattr(model, "nodes", None)
        if hasattr(model, "output_ids") and nodes is not None:
            if self.node is None:
                plan = {n: srcs for n, srcs, _ in model._plan}  # type: ignore[union-attr]
                last = [s for o in model.output_ids for s in plan[o] if s in nodes]  # type: ignore[union-attr]
                self.node = last[-1] if last else model.output_ids[-1]  # type: ignore[union-attr, index]
            modules = dict(nodes.items())
        else:
            modules = {n: m for n, m in model.named_modules() if n}
            if self.node is None:  # known after the first batch: the one before the last
                return {n: m for n, m in modules.items() if not any(m.children())}
        if self.node not in modules:
            raise AnalysisError(f"the model has no part '{self.node}' (it has {', '.join(list(modules)[:12])} …)")
        return {self.node: modules[self.node]}

    def watch(self, loader: Any, model: nn.Module) -> Any:
        return _Watched(loader, self, model)

    def go(self, loader: Any, model: nn.Module) -> Iterator[Any]:
        graph = getattr(model, "graph", None)
        channels = {r.spec.id: r.out_shapes[0].channels for r in graph.order} if hasattr(graph, "order") else {}

        def keep(name: str) -> Callable[..., None]:
            def hook(m: nn.Module, i: Any, o: Any) -> None:
                if self.on and (f := pooled(o, channels.get(name))) is not None:
                    self.kept.append((name, f))
            return hook

        hooks = [m.register_forward_hook(keep(n)) for n, m in self._modules(model).items()]
        try:
            for batch in loader:
                self.kept, self.on = [], True
                yield batch
                self.on = False
                self._take(batch)
        finally:
            self.on = False
            for h in hooks:
                h.remove()

    def _take(self, batch: Any) -> None:
        n = batch_size(batch)
        if self.node is None:
            order = [k for k, f in self.kept if len(f) % n == 0]
            if not order:
                raise AnalysisError("no part of the experiment gives features for each sample; name one with node")
            earlier = [k for k in order if k != order[-1]]
            self.node = earlier[-1] if earlier else order[-1]
        mine = [f for k, f in self.kept if k == self.node]
        if not mine:
            raise AnalysisError(f"{self.node} gives no features in this evaluation")
        if all(len(f) == n for f in mine):  # several looks at the same samples: their mean
            f = torch.stack(mine).mean(0)
        else:
            f = torch.cat(mine)
            if len(f) % n:
                raise AnalysisError(f"{self.node} gives {len(f)} rows for {n} samples: it does not work sample by "
                                    "sample")
            f = f.reshape(n, len(f) // n, -1).mean(1)
        self.rows.append(f)
        self.labels += labels_of(batch, n, len(self.names))
        if self.pictures:
            self.thumbs += [thumb(p, self.own) for p in pictures_of(batch, n)]


class _Watched:
    def __init__(self, loader: Any, probe: _Collect, model: nn.Module) -> None:
        self._loader, self._probe, self._model = loader, probe, model

    def __iter__(self) -> Iterator[Any]:
        return self._probe.go(self._loader, self._model)

    def __len__(self) -> int:
        return len(self._loader)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)


# ---------------------------------------------------------------------------- what a batch holds
def batch_size(batch: Any) -> int:
    items = _parts(batch)
    for x in items:
        if isinstance(x, torch.Tensor) and x.dim():
            return len(x)
    for x in items:
        if isinstance(x, (list, tuple)) and x:
            return len(x)
    raise AnalysisError("the size of a batch cannot be told")


def _parts(batch: Any) -> list[Any]:
    return list(batch.values()) if isinstance(batch, dict) else list(batch) if isinstance(batch, (list, tuple)) else [
        batch]


def labels_of(batch: Any, n: int, classes: int) -> list[int | None]:
    """One class for each sample when its target says one: of several objects or pixels the largest class."""
    for t in _parts(batch)[1:]:
        if isinstance(t, torch.Tensor) and not t.is_floating_point() and t.shape[:1] == (n,) and t.dim() == 1:
            return [int(v) for v in t]
        if isinstance(t, (list, tuple)) and len(t) == n and all(isinstance(x, dict) for x in t):
            return [_label(x, classes) for x in t]
    return [None] * n


def _label(target: dict[str, Any], classes: int) -> int | None:
    v = target.get("labels")
    if isinstance(v, torch.Tensor):
        if v.is_floating_point():  # one number for each class
            on = (v > 0.5).nonzero().flatten()
            return int(on[0]) if len(on) == 1 else None
        if v.numel() == 1:
            return int(v.flatten()[0])
        b = target.get("boxes")
        if v.dim() == 1 and v.numel() and isinstance(b, torch.Tensor) and b.shape[:1] == v.shape and b.shape[-1] >= 4:
            size = (b[:, 2] - b[:, 0]).abs() * (b[:, 3] - b[:, 1]).abs()
            return int(torch.bincount(v.long(), size.float()).argmax())
        return None
    m = next((target[k] for k in ("mask", "semantic", "sem_seg") if isinstance(target.get(k), torch.Tensor)), None)
    if m is not None and classes and not m.is_floating_point():
        inside = m[(m >= 0) & (m < classes)].long()
        return int(torch.bincount(inside, minlength=classes).argmax()) if inside.numel() else None
    return None


def pictures_of(batch: Any, n: int) -> list[torch.Tensor | None]:
    parts = []
    for x in _parts(batch):  # a sample may have several pictures: ((noisy, clean), label)
        inner = isinstance(x, (list, tuple)) and x and all(
            isinstance(v, torch.Tensor) and v.dim() == 4 and len(v) == n and v.shape[1] in (1, 3) for v in x)
        parts += list(x) if inner else [x]
    for x in parts:
        if isinstance(x, (list, tuple)) and len(x) == n and all(isinstance(v, torch.Tensor) for v in x):
            out = [_picture(v) for v in x]
        elif isinstance(x, torch.Tensor) and len(x) == n:
            out = [_picture(v) for v in x]
        else:
            continue
        if any(p is not None for p in out):
            return out
    return [None] * n


def _picture(x: torch.Tensor) -> torch.Tensor | None:
    """``[C, H, W]`` of a picture, or of the middle frame of clips."""
    if x.dim() == 5:
        x = x[len(x) // 2]
    if x.dim() == 4 and x.shape[0] in (1, 3):
        x = x[:, x.shape[1] // 2]
    elif x.dim() == 4 and x.shape[1] in (1, 3):
        x = x[len(x) // 2]
    return x if x.dim() == 3 and x.shape[0] in (1, 3) and min(x.shape[1:]) > 3 and x.is_floating_point() else None


def thumb(x: torch.Tensor | None, own: bool) -> np.ndarray | None:
    if x is None:
        return None
    a = x.float().cpu().numpy().transpose(1, 2, 0)
    if own:  # RGB in whatever range the user's code works in
        lo, hi = float(a.min()), float(a.max())
        lo, hi = (0.0, 1.0) if lo >= 0 and hi <= 1 else (lo, hi)
        a = (a[..., ::-1] - lo) / max(hi - lo, 1e-6) * 255
    f = THUMB / max(a.shape[:2])
    size = (max(1, round(a.shape[1] * f)), max(1, round(a.shape[0] * f)))
    a = cv2.resize(a.clip(0, 255).astype(np.uint8), size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR) if a.ndim == 2 else a


def sheets(thumbs: list[np.ndarray | None], out: Path) -> dict[str, Any] | None:
    if not any(t is not None for t in thumbs):
        return None
    files = []
    for k in range(0, len(thumbs), COLUMNS * ROWS):
        some = thumbs[k:k + COLUMNS * ROWS]
        sheet = np.full((-(-len(some) // COLUMNS) * THUMB, COLUMNS * THUMB, 3), 32, np.uint8)
        for i, t in enumerate(some):
            if t is not None:
                y, x = i // COLUMNS * THUMB, i % COLUMNS * THUMB
                y, x = y + (THUMB - t.shape[0]) // 2, x + (THUMB - t.shape[1]) // 2
                sheet[y:y + t.shape[0], x:x + t.shape[1]] = t
        name = f"sheet{k // (COLUMNS * ROWS):02d}.jpg"
        if not imwrite(out / name, sheet):
            raise OSError(f"cannot write {out / name}")
        files.append(name)
    return {"files": files, "size": THUMB, "columns": COLUMNS, "rows": ROWS}


# ---------------------------------------------------------------------------- from many dimensions to two
def pca(x: torch.Tensor, dims: int = 2) -> tuple[torch.Tensor, list[float]]:
    """The directions of the largest spread and their shares of it; the signs are fixed."""
    x = x.double() - x.double().mean(0)
    u, s, _ = torch.linalg.svd(x, full_matrices=False)
    dims_here = min(dims, len(s))
    y = u[:, :dims_here] * s[:dims_here]
    sign = torch.sign(y[y.abs().argmax(0), torch.arange(dims_here)])
    y = y * torch.where(sign == 0, 1.0, sign)
    share = s.square() / s.square().sum().clamp(min=1e-30)
    y = torch.cat([y, y.new_zeros(len(y), dims - dims_here)], 1)
    return y, [float(v) for v in share[:dims]] + [0.0] * (dims - dims_here)


def _distances(x: torch.Tensor) -> torch.Tensor:
    s = x.square().sum(1)
    d = (s[:, None] + s[None] - 2 * x @ x.T).clamp(min=0)
    return d.fill_diagonal_(0)


def _affinities(d: torch.Tensor, perplexity: float) -> torch.Tensor:
    """Symmetric neighbourhoods in which every sample has about ``perplexity`` neighbours."""
    n = len(d)
    target = float(np.log(perplexity))
    lo, hi = d.new_zeros(n), d.new_full((n,), torch.inf)
    away = d + torch.diag(d.new_full((n,), torch.inf))
    near = away.amin(1, keepdim=True)
    beta = 1 / (away.masked_fill(away.isinf(), 0).sum(1) / (n - 1)).clamp(min=1e-12)
    p = d
    for _ in range(64):
        e = torch.exp(-(away - near) * beta[:, None])
        p = e / e.sum(1, keepdim=True)
        h = -(p * torch.where(p > 0, p.log(), 0.0)).sum(1)
        high = h > target
        lo, hi = torch.where(high, beta, lo), torch.where(high, hi, beta)
        beta = torch.where(hi.isinf(), beta * 2, (lo + hi) / 2)
    return ((p + p.T) / (2 * n)).clamp(min=1e-12)


def tsne(x: torch.Tensor, perplexity: float = 30.0, steps: int = 750) -> torch.Tensor:
    """t-SNE (van der Maaten and Hinton, 2008) with exact forces. It starts from the main components instead of from
    chance, so the same features give the same map."""
    n = len(x)
    if n < 4:
        return pca(x)[0]
    p = _affinities(_distances(pca(x, min(50, *x.shape))[0]), min(perplexity, (n - 1) / 3)).float()
    y = pca(x)[0].float()
    y = y / y[:, 0].std().clamp(min=1e-12) * 1e-4
    move, gain = torch.zeros_like(y), torch.ones_like(y)
    rate = max(n / 48.0, 50.0)
    for i in range(steps):
        early = i < min(250, steps // 3)
        q = 1 / (1 + _distances(y))
        q.fill_diagonal_(0)
        w = ((12.0 if early else 1.0) * p - q / q.sum()) * q
        grad = 4 * (w.sum(1, keepdim=True) * y - w @ y)
        gain = torch.where(torch.sign(grad) != torch.sign(move), gain + 0.2, gain * 0.8).clamp(min=0.01)
        move = (0.5 if early else 0.8) * move - rate * gain * grad
        y = y + move
        y = y - y.mean(0)
    return y


def agreement(x: torch.Tensor, labels: list[int | None], k: int = NEIGHBOURS) -> float | None:
    """The share of the ``k`` nearest samples that have the same label, over the samples with one."""
    at = [i for i, v in enumerate(labels) if v is not None]
    if len(at) < 3 or len({labels[i] for i in at}) < 2:
        return None
    y = torch.tensor([labels[i] for i in at])
    d = _distances(x[at].double()).fill_diagonal_(torch.inf)
    near = d.topk(max(1, min(k, len(at) // 3)), largest=False).indices
    return float((y[near] == y[:, None]).float().mean())


def _round(v: float | None) -> float | None:
    return None if v is None else round(float(v), 6)


def _points(y: torch.Tensor) -> list[list[float]]:
    y = y - y.mean(0)
    y = y / y.abs().max().clamp(min=1e-12)
    return [[round(float(a), 4), round(float(b), 4)] for a, b in y]


def run(models: list[Model], out: Path, settings: Settings | None = None, node: str | None = None,
        progress: Callable[[float, str], None] | None = None) -> dict[str, Any]:
    from cvlib.data.names import recipe_class_names

    settings = settings or Settings()
    if settings.limit is None or settings.limit > MAX_SAMPLES:
        settings = Settings(MAX_SAMPLES, settings.batch, settings.workers, settings.device)
    say = progress or (lambda f, t: None)
    out.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"keys": [], "labels": [], "classes": [], "sheets": None, "models": []}
    for i, m in enumerate(models):
        recipe = load_recipe(m.recipe, m.overrides, m.weights)
        names = list(recipe_class_names(recipe) or [])
        probe = _Collect(node, names, recipe_task(recipe).name == "own", i == 0, settings.limit or MAX_SAMPLES)
        with scratch() as tmp:
            e = evaluate(m, settings, tmp / "eval", probe)
        if not probe.rows:
            raise AnalysisError(f"{m.name}: its evaluation does not go through a loader, so there are no samples to "
                                "look at")
        x = torch.cat(probe.rows)
        n = len(x)
        if n < 3:
            raise AnalysisError(f"{m.name}: {n} samples are too few for a map")
        if not bool(torch.isfinite(x).all()):
            raise AnalysisError(f"{m.name}: {probe.node} gives numbers that are not finite")
        s = e.scores
        named = probe.keys if probe.keys and len(probe.keys) == n else list(s["keys"]) if s and len(
            s["keys"]) == n else None
        keys = named or [str(k) for k in range(n)]
        values = dict(zip(s["keys"], s["values"])) if s and named else {}
        if i == 0:
            labels = probe.labels
            top = max((v for v in labels if v is not None), default=-1)
            data["classes"] = names + [str(k) for k in range(len(names), top + 1)]
            data["keys"], data["labels"], data["sheets"] = keys, labels, sheets(probe.thumbs, out)
        elif n != len(data["keys"]) or keys != data["keys"]:
            raise AnalysisError(f"{m.name} was measured on other samples than {models[0].name}: their maps cannot be "
                                "compared")
        say((i + 0.5) / len(models), f"{m.name}: {n} samples, {x.shape[1]} numbers each from {probe.node}")
        flat, share = pca(x)
        data["models"].append({
            "name": m.name, "task": e.task, "node": probe.node, "dims": int(x.shape[1]), "pca": _points(flat),
            "explained": [round(v, 4) for v in share], "tsne": _points(tsne(x)),
            "scores": [_round(values.get(k)) for k in keys] if values else None,
            "scored_by": s["name"] if s and values else None, "better": s["better"] if s and values else None,
            "neighbours": agreement(x, probe.labels)})
        write_json_atomic(out / FILE, data)
        say((i + 1) / len(models), f"{m.name}: done")
    return data

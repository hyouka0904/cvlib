"""Own metrics: the recipe's ``metrics`` section, measured along with the task's own ones in every evaluation.

.. code-block:: yaml

    metrics:
      - {type: my_metrics.boundary_f1, better: higher}
      - {type: my_metrics.Calibration, better: lower, args: {bins: 10}}   # a class with update(...) and compute()

A function gets the output of the model and the targets of a batch like an own loss (:mod:`cvlib.custom.binding`) and
returns a number for the batch or one per image; the numbers are averaged over the images.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

from cvlib.custom.binding import OwnCall, to_float
from cvlib.custom.identity import code_hash
from cvlib.custom.sources import is_own
from cvlib.detectors.losses import LossError, entries
from cvlib.engine import dist, probe


def metric_entries(recipe: dict[str, Any]) -> list[dict[str, Any]]:
    out = entries(recipe, "metrics", ("better",))
    for e in out:
        if not is_own(e["type"]):
            raise LossError(f"metrics: '{e['type']}' is none of your functions (<file>.<name>); those of the task are "
                            "always measured")
        if e.get("better") not in ("higher", "lower"):
            raise LossError(f"metrics: say for {e['name']} whether  better: higher  or  better: lower")
    return out


class OwnMetrics:
    """Measures the own metrics while an evaluator runs the model: it only needs the evaluator to loop over
    :meth:`watch` instead of the loader itself."""

    def __init__(self, recipe: dict[str, Any], detector: nn.Module, gather: bool = False) -> None:
        self.recipe, self.detector, self.gather = recipe, detector, gather
        self.entries = metric_entries(recipe)
        self._sums: dict[str, list[float]] = {}
        self._calls: list[tuple[dict[str, Any], OwnCall]] = []

    def info(self) -> dict[str, dict[str, Any]]:
        """``{name: {better, percent, type, code}}``; ``code`` differs when the function does."""
        code = self.recipe.get("_code")
        return {e["name"]: {"better": e["better"], "percent": False, "type": e["type"],
                            "code": code_hash(e["type"], code, e["args"])} for e in self.entries}

    def record(self) -> dict[str, Any]:
        """What a result record says about them."""
        return {"own_metrics": self.info()} if self.entries else {}

    def watch(self, loader: Any) -> Any:
        """``loader`` with the own metrics, and the probe if there is one, behind it."""
        loader = probe.current().watch(loader, getattr(self.detector, "model", self.detector))
        if not self.entries:
            return loader
        self._sums = {}
        self._calls = [(e, OwnCall(e["type"], e["args"], self.recipe.get("_code"))) for e in self.entries]
        if self.gather and any(c.collects for _, c in self._calls) and dist.world_size() > 1:
            raise LossError("metrics: a class with update and compute cannot be measured on several GPUs; evaluate the "
                            "checkpoint with one")
        return _Watched(loader, self)

    # ------------------------------------------------------------------ during the evaluation
    @torch.no_grad()
    def batch(self, images: Any, targets: list[dict[str, torch.Tensor]], outputs: list[Any],
              nodes: list[dict[str, Any]]) -> None:
        merged = self._merge_runs(images, outputs, nodes)
        if merged:
            groups = [(images[i], [targets[i]], o, kept) for i, (o, kept) in enumerate(zip(*merged))]
        elif len(outputs) == 1:
            groups = [(images, targets, outputs[0], nodes[0])]
        elif len(outputs) == len(targets) and all(len(o) == 1 for o in outputs if isinstance(o, torch.Tensor)):
            # images of different sizes go through the model one by one
            groups = [(images[i][None], [targets[i]], outputs[i], nodes[i]) for i in range(len(targets))]
        else:
            raise LossError(f"metrics: this task runs the model {len(outputs)} times for {len(targets)} samples: own "
                            "metrics cannot be matched to them")
        det = self.detector
        for x, t, out, kept in groups:
            t = [{k: v.to(_device_of(out)) for k, v in one.items()} for one in t]
            out = to_float(out)
            context = {"images": x, "model": getattr(det, "model", det), "epoch": 0, "step": 0, "progress": 1.0,
                       "image_size": tuple(x.shape[-2:]) if isinstance(x, torch.Tensor) else None}
            for e, call in self._calls:
                if any(p.name == "predictions" for p in call.params) and "predictions" not in context:
                    post = getattr(det, "postprocess", None)
                    if post is None:
                        raise LossError(f"metrics: {e['name']} asks for predictions, which this task does not have; "
                                        "take the output of the model")
                    context["predictions"] = post(out)
                value = call(to_float(kept[e["node"]]) if e.get("node") else out, t, context)
                if not call.collects:
                    self._add(e["name"], value, len(t))

    def _merge_runs(self, images: Any, outputs: list[Any], nodes: list[dict[str, Any]]) -> Any:
        from cvlib.kits import kit_class
        from cvlib.tasks import recipe_task

        task = recipe_task(self.recipe)
        return kit_class(task.kit).merge_runs(images, outputs, nodes) if task.kit else None

    def _add(self, name: str, value: Any, images: int) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                self._add(f"{name}_{k}", v, images)
            return
        if value is None:
            return
        v = torch.as_tensor(value, dtype=torch.float64).detach().cpu().reshape(-1)
        if len(v) not in (1, images):
            raise LossError(f"metrics: {name} returned {len(v)} numbers for {images} images; give 1 or {images}")
        weight = images if len(v) == 1 else 1
        v = v[torch.isfinite(v)]
        total = self._sums.setdefault(name, [0.0, 0.0])
        total[0] += float(v.sum()) * weight
        total[1] += len(v) * weight

    def result(self) -> dict[str, float]:
        sums = dict(self._sums)
        if self.gather and self.entries:
            sums = {}
            for part in dist.all_gather_objects(self._sums):
                for k, (a, b) in part.items():
                    old = sums.get(k, [0.0, 0.0])
                    sums[k] = [old[0] + a, old[1] + b]
        out = {k: a / n for k, (a, n) in sums.items() if n}
        for e, call in self._calls:
            if call.collects:
                value = call.fn.compute()
                for k, v in (value if isinstance(value, dict) else {"": value}).items():
                    if v is not None and math.isfinite(float(v)):
                        out[f"{e['name']}_{k}" if k else e["name"]] = float(v)
        return out

    def add_to(self, metrics: dict[str, Any]) -> dict[str, Any]:
        """``metrics`` with the own ones behind the task's."""
        for k, v in self.result().items():
            if k in metrics:
                raise LossError(f"metrics: the task measures '{k}' already; give yours another name")
            metrics[k] = v
        return metrics

    def add_to_report(self, report: dict[str, Any]) -> dict[str, Any]:
        """The same for a report, which also says which way is better."""
        if self.entries:
            before = set(report["metrics"])
            self.add_to(report["metrics"])
            info = self.info()
            report["metric_info"] = {**(report.get("metric_info") or {}), **{
                k: next(v for n, v in info.items() if k == n or k.startswith(f"{n}_"))
                for k in report["metrics"] if k not in before}}
        return report


class _Watched:
    """A loader that hands the outputs of the model and the targets of each batch to the metrics."""

    def __init__(self, loader: Any, metrics: OwnMetrics) -> None:
        self.loader, self.metrics = loader, metrics

    def __len__(self) -> int:
        return len(self.loader)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.loader, name)

    def __iter__(self) -> Iterator[Any]:
        graph = getattr(self.metrics.detector, "model", self.metrics.detector)
        outputs: list[Any] = []
        nodes: list[dict[str, Any]] = []
        before = getattr(graph, "keep", ())
        graph.keep = tuple(dict.fromkeys([*before, *(e["node"] for e in self.metrics.entries if e.get("node"))]))

        def seen(_module: nn.Module, _inputs: Any, output: Any) -> None:
            outputs.append(output)
            nodes.append(dict(graph.kept))

        hook = graph.register_forward_hook(seen)
        try:
            for batch in self.loader:
                yield batch
                if outputs:
                    self.metrics.batch(batch[0], batch[1], outputs, nodes)
                outputs.clear()
                nodes.clear()
        finally:
            hook.remove()
            graph.keep = before


def _device_of(value: Any) -> torch.device:
    from cvlib.detectors.losses import _device

    return _device(value)

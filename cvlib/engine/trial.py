"""One batch through a whole training before it is queued: what would stop it, or keep it from learning, shows now.

:func:`trial` builds the trainer of the recipe in a temporary folder, on the CPU unless told otherwise, with a small
batch and random weights, and looks at every term of the loss by itself. Nothing of it is kept.
"""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
from torch import nn

from cvlib.custom.binding import shapes
from cvlib.custom.errors import CustomError, Problem
from cvlib.custom.sources import OFF, enabled
from cvlib.detectors.losses import BUILTIN, CombinedLoss
from cvlib.engine.logger import MetricLogger
from cvlib.engine.precision import autocast
from cvlib.scheduler.proc import popen_kwargs, terminate_tree
from cvlib.tasks import recipe_task

BATCH = 2  # batch normalisation needs two samples
WHOLE = 20  # batches of a validation set that is evaluated as a whole


def trainer_class(recipe: dict[str, Any]) -> Any:
    task = recipe_task(recipe)
    module, cls = {"classify": ("engine.classify", "ClassificationTrainer"),
                   "semantic_seg": ("engine.segment", "SegmentationTrainer"),
                   "keypoint": ("engine.keypoint", "KeypointTrainer"), "own": ("kits.own", "OwnTrainer"),
                   "action": ("engine.action", "ActionTrainer")}.get(
                       task.name, ("kits.run", "KitTrainer") if task.kit else ("engine.trainer", "Trainer"))
    return getattr(import_module(f"cvlib.{module}"), cls)


@dataclass
class Trial:
    """``problems`` stop or spoil a training; ``notes`` are worth a look."""

    steps: list[dict[str, Any]] = field(default_factory=list)  # {name, ok, seconds, detail}
    problems: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    losses: dict[str, float | None] = field(default_factory=dict)
    metrics: dict[str, float | None] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, **vars(self)}

    def text(self) -> str:
        lines = [f"{'ok  ' if s['ok'] else 'FAIL'} {s['name']}{': ' + s['detail'] if s['detail'] else ''}"
                 f" ({s['seconds']:.1f} s)" for s in self.steps]
        lines += [f"     {k} = {'not a number' if v is None else format(v, '.5g')}" for k, v in
                  [*self.losses.items(), *self.metrics.items()]]
        lines += [f"note: {n}" for n in self.notes]
        lines += [f"problem: {Problem(p['message'], p['file'], p['line'])}" for p in self.problems]
        return "\n".join(lines + ["one batch went through: ready to train" if self.ok else "this will not train"])


class _Failed(Exception):
    pass


class _Silent(MetricLogger):
    def log(self, step: int, metrics: dict[str, float], phase: str = "train") -> None:
        pass


class _Step:
    """Times a step and turns its error into a problem."""

    def __init__(self, trial: Trial, name: str) -> None:
        self.trial, self.name, self.detail = trial, name, ""

    def __enter__(self) -> _Step:
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, kind: Any, e: BaseException | None, tb: Any) -> bool:
        if e is not None and not isinstance(e, (Exception, SystemExit)):
            return False
        self.trial.steps.append({"name": self.name, "ok": e is None, "detail": self.detail if e is None else "",
                                 "seconds": round(time.perf_counter() - self.t0, 2)})
        if e is None:
            return False
        if not isinstance(e, _Failed):
            self.trial.problems.append(describe(e))
        raise _Failed from e


def describe(e: BaseException) -> dict[str, Any]:
    if isinstance(e, CustomError):
        return e.problem.to_dict()
    from cvlib.cli.main import _is_wrong_input

    message = str(e).strip("'\"") if isinstance(e, KeyError) else str(e)
    if _is_wrong_input(e) if isinstance(e, Exception) else False:
        return Problem(message or type(e).__name__).to_dict()
    last = traceback.extract_tb(e.__traceback__)[-1]
    return Problem(f"{type(e).__name__}: {message}", last.filename, last.lineno).to_dict()


def trial_apart(recipe: str | Path, overrides: list[str], timeout: float = 300.0,
                started: Callable[[subprocess.Popen[str]], None] | None = None) -> dict[str, Any]:
    """:func:`trial` in a process of its own, for the interfaces."""
    try:
        return apart(["try", str(recipe), *(["--set", *overrides] if overrides else [])], timeout, started)
    except TimeoutError:
        why = f"one batch took longer than {timeout:.0f} s; try it with a smaller input, or queue the training anyway"
    except ChildProcessError as e:
        why = f"the process that tried the training ended unexpectedly ({e})"
    return Trial(problems=[Problem(why).to_dict()]).to_dict()


def apart(args: list[str], timeout: float, started: Callable[[subprocess.Popen[str]], None] | None = None
          ) -> dict[str, Any]:
    """What ``cvlib <args> --json`` prints, from a process of its own and without a GPU: the user's code may crash or
    never end. ``TimeoutError``, or ``ChildProcessError`` when it printed no result."""
    cmd = [sys.executable, "-m", "cvlib", args[0], args[1], "--json", *args[2:]]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True, encoding="utf-8", errors="replace",
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8",
                                 **({} if enabled() else {OFF: "1"})},
                            **popen_kwargs())
    if started:
        started(proc)
    try:
        lines = proc.communicate(timeout=timeout)[0].strip().splitlines()
        return dict(json.loads(lines[-1]))
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"no answer after {timeout:.0f} s") from None
    except (IndexError, ValueError):
        raise ChildProcessError(f"exit code {proc.returncode}") from None
    finally:
        if proc.poll() is None:
            terminate_tree(proc.pid, force=True)
            proc.communicate()


def trial(recipe: dict[str, Any], device: str = "cpu", batch: int | None = None) -> Trial:
    """``batch``: by default 2, and what the recipe says for an own experiment, whose samples may be small."""
    out = Trial()
    recipe = copy.deepcopy(recipe)
    recipe.pop("pretrained", None)  # random weights show the same faults
    recipe.setdefault("data", {})["num_workers"] = 0
    tcfg = recipe.get("train") or {}
    batch = batch or (int(tcfg.get("batch", 16)) if recipe.get("experiment") else BATCH)
    recipe["train"] = {**tcfg, "batch": batch, "device_batch": batch, "tensorboard": False, "ema": False,
                       "multi_scale": None, "accumulate": 1}
    state = torch.get_rng_state()
    try:
        with tempfile.TemporaryDirectory(prefix="cvlib-trial-", ignore_cleanup_errors=True) as tmp:
            own = bool(recipe.get("experiment"))
            with _Step(out, "data and model") as s:
                trainer = trainer_class(recipe)(recipe, Path(tmp) / "run", device=device, logger=_Silent())
                trainer._print = lambda msg: None
                s.detail = f"{sum(p.numel() for p in trainer.detector.parameters()):,} parameters"
            if own and hasattr(trainer.exp, "shrink"):
                trainer.exp.shrink()  # whole photos take minutes without a GPU, and say no more about the code
            (_try_experiment if own else _try_model)(trainer, out)
    except _Failed:
        pass
    finally:
        torch.set_rng_state(state)
    return out


def _first(loader: Any) -> Any:
    try:
        return next(iter(loader))
    except StopIteration:
        raise ValueError("the training set gives no batch") from None


def _value(v: torch.Tensor) -> float | None:
    x = float(v.detach())
    return x if math.isfinite(x) else None


# ---------------------------------------------------------------------------- a model graph with its losses
def _try_model(trainer: Any, out: Trial) -> None:
    det, device = trainer.detector, trainer.device
    if not getattr(getattr(trainer, "kit", None), "trains", True):
        out.notes.append("this model is fitted without a loss: only the data and the model were tried")
        return
    trainer.model.train()
    with _Step(out, "training batch") as s:
        images, targets, _ = _first(trainer._train_loader())
        images = images.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        images, targets = trainer._prepare(images, targets)
        s.detail = f"input {shapes(images)}, targets {shapes(targets[0])}"
    params = [p for p in det.parameters() if p.requires_grad]
    criterion = det.criterion
    if criterion is None:
        out.problems.append(Problem("the recipe has neither a criterion nor losses: there is nothing to train with"
                                    ).to_dict())
        raise _Failed
    if isinstance(criterion, CombinedLoss):
        with _Step(out, "model") as s, autocast(device, trainer.amp_dtype):
            output = det.model(det.normalize(images), targets=targets)
            nodes, det.model.kept = det.model.kept, {}
            s.detail = f"output {shapes(output)}"
        with _Step(out, "loss"):
            parts = criterion.values(output, targets, images, nodes, det.model)
        for t in criterion.terms:
            _judge(t.name, parts[t.name][0], t.weight, params, out, own=t.type != BUILTIN)
        if out.problems:
            raise _Failed
        total = torch.stack([(t.weight * parts[t.name][0]).float() for t in criterion.terms]).sum()
    else:
        with _Step(out, "model and loss"), autocast(device, trainer.amp_dtype):
            losses = trainer._losses(images, targets)
            total = losses["loss"]
        out.losses.update({k: _value(v) for k, v in losses.items()})
        _judge("loss", total, 1.0, params, out, own=False)
        if out.problems:
            raise _Failed
    with _Step(out, "backward"):
        total.backward()
    _judge_gradients({n: list(m.parameters()) for n, m in det.model.nodes.items()}, out)
    if trainer.recipe.get("metrics"):
        with _Step(out, "own metrics"):
            _try_metrics(trainer, out)


def _judge(name: str, value: torch.Tensor, weight: float, params: list[nn.Parameter], out: Trial, own: bool) -> None:
    out.losses[name] = _value(weight * value)
    if out.losses[name] is None:
        out.problems.append(Problem(f"the loss '{name}' is not a finite number ({float(value.detach())})",
                                    component=name).to_dict())
        return
    if not value.requires_grad:
        out.problems.append(Problem(f"the loss '{name}' gives no gradient: it does not depend on the model (a "
                                    "detach(), argmax or .item() on the way?)", component=name).to_dict())
        return
    if not own:
        return
    grads = [g for g in torch.autograd.grad(value, params, retain_graph=True, allow_unused=True) if g is not None]
    if not grads:
        out.problems.append(Problem(f"the loss '{name}' reaches no parameter of the model", component=name).to_dict())
    elif not all(torch.isfinite(g).all() for g in grads):
        out.problems.append(Problem(f"the gradient of the loss '{name}' is not finite (a square root or a logarithm "
                                    "of 0?)", component=name).to_dict())
    elif not any(g.any() for g in grads):
        out.notes.append(f"the gradient of the loss '{name}' is zero for this batch")


def _judge_gradients(groups: dict[str, list[nn.Parameter]], out: Trial) -> None:
    without = [n for n, ps in groups.items() if any(p.requires_grad for p in ps)
               and all(p.grad is None for p in ps if p.requires_grad)]
    bad = [n for n, ps in groups.items() if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in ps)]
    trained = [n for n, ps in groups.items() if any(p.requires_grad for p in ps)]
    if trained and len(without) == len(trained):
        out.problems.append(Problem("no part of the model gets a gradient").to_dict())
    elif without:
        out.notes.append(f"no gradient reaches: {', '.join(without)}")
    if bad:
        out.problems.append(Problem(f"the gradient is not finite in: {', '.join(bad)}").to_dict())


def _try_metrics(trainer: Any, out: Trial) -> None:
    from torch.utils.data import Subset

    if trainer.val_set is None:
        out.notes.append("the recipe has no validation set, so its metrics are never measured")
        return
    trainer.detector.eval()
    trainer.val_set = Subset(trainer.val_set, range(min(len(trainer.val_set), 2 * BATCH + 1)))
    # batches of 3 and 2: a fixed number of values must not pass for one per image
    trainer.device_batch = BATCH + 1
    from cvlib.data.loader import build_loader
    from cvlib.engine.own_metrics import OwnMetrics, metric_entries

    if getattr(trainer, "kit", None):  # its evaluation as it is: some kits run the model in their own way
        names = tuple(e["name"] for e in metric_entries(trainer.recipe))
        report = trainer.evaluate()
        out.metrics.update({k: v for k, v in report["metrics"].items() if k in names or k.startswith(
            tuple(f"{n}_" for n in names))})
        return
    collate = getattr(trainer, "COLLATE", None)
    loader = build_loader(trainer.val_set, trainer.device_batch, shuffle=False, num_workers=0,
                          **({"collate_fn": collate} if collate else {}))
    own = OwnMetrics(trainer.recipe, trainer.detector)
    det = trainer.detector
    with torch.no_grad():
        for images, _, _ in own.watch(loader):
            for x in [images] if isinstance(images, torch.Tensor) else [i[None] for i in images]:
                det.model(det.normalize(x.to(trainer.device)))
    out.metrics.update(own.result())


# ---------------------------------------------------------------------------- an own experiment
def _try_experiment(trainer: Any, out: Trial) -> None:
    trainer.exp.train()
    before = {n: p.detach().clone() for n, p in trainer.exp.named_parameters()}
    from cvlib.kits.own import to_device

    with _Step(out, "training batch") as s:
        group = [to_device(_first(trainer._train_loader()), trainer.device)]
        s.detail = shapes(group[0])
    with _Step(out, "training step"):
        trainer._set_lr()
        log = trainer._step(group)
        out.losses.update({k: _value(v) for k, v in log.items()})
        trainer.step = trainer.exp.run.step = 1
        with torch.no_grad():
            trainer.kit.call(lambda: trainer.exp.after_step(trainer.given))
    for k, v in out.losses.items():
        if v is None:
            out.problems.append(Problem(f"the training step gives '{k}', which is not a finite number").to_dict())
    bad = [n for n, p in trainer.exp.named_parameters() if not torch.isfinite(p).all()]
    if bad:
        out.problems.append(Problem(f"after one step these parameters are not finite: {', '.join(bad[:5])}").to_dict())
    now = dict(trainer.exp.named_parameters())
    still = [n for n, p in before.items() if n in now and now[n].requires_grad and now[n].shape == p.shape
             and torch.equal(now[n], p)]
    if still and not out.problems:
        out.notes.append(f"the step did not change: {', '.join(still[:8])}{' ...' if len(still) > 8 else ''}")
    if out.problems:
        raise _Failed
    if trainer.measured:
        _evaluate(trainer, out)
    else:
        out.notes.append("the experiment measures nothing: the last checkpoint counts as the best one")
    with _Step(out, "checkpoint"):  # now, not when a run of days has to be resumed
        trainer.load_checkpoint(trainer.save_checkpoint("last.pt"))


def _evaluate(trainer: Any, out: Trial) -> None:
    """On the whole validation set when it is small. An evaluation that needs all of a large one cannot be judged by a
    part of it."""
    if trainer.val_set is None or not hasattr(trainer.val_set, "__len__") or \
            len(trainer.val_set) <= WHOLE * trainer.device_batch:
        with _Step(out, "evaluation"):
            out.metrics.update(trainer.evaluate()["metrics"])
        return
    try:
        with _Step(out, "evaluation of one batch"):
            out.metrics.update(trainer.evaluate(limit=1)["metrics"])
    except _Failed:
        p = out.problems.pop()
        out.notes.append(f"the evaluation of one batch failed, which is fine if it needs the whole set: "
                         f"{Problem(p['message'], p['file'], p['line'])}")

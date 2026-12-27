"""Runs an own experiment (:mod:`cvlib.experiment`): training, evaluation, prediction and its report."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import itertools
import json
import math
import shutil
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset

from cvlib.custom.binding import shapes
from cvlib.custom.errors import CustomError, problem_of
from cvlib.custom.identity import code_hash
from cvlib.custom.loader import own_object
from cvlib.custom.snapshot import keep_for_run
from cvlib.data.loader import _seed_worker, build_loader
from cvlib.detectors.losses import total_of
from cvlib.engine import dist, probe, scores
from cvlib.engine.base import BaseTrainer, build_lr_schedule, build_optimizer, rng_state, set_rng_state
from cvlib.engine.ema import ModelEMA
from cvlib.engine.logger import MetricLogger
from cvlib.engine.precision import autocast, resolve_amp
from cvlib.engine.report import save_record, write_json_atomic
from cvlib.experiment import Experiment, Run
from cvlib.kits.base import REPORT_NAME, BestSoFar, Kit, Metric, Prediction, Sample, write_samples
from cvlib.weights.lora import merged

TASK = "own"
FILES = "files"  # folder of the files an evaluation makes


def to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(to_device(v, device) for v in value))
    if isinstance(value, (list, tuple)):
        return type(value)(to_device(v, device) for v in value)
    return value


def batch_size(batch: Any) -> int:
    """Samples in a batch: the length of its first tensor, else of a list."""
    if isinstance(batch, torch.Tensor):
        return len(batch) if batch.dim() else 1
    if isinstance(batch, dict):
        batch = list(batch.values())
    if isinstance(batch, (list, tuple)) and batch:
        return batch_size(batch[0]) if isinstance(batch[0], (torch.Tensor, dict, list, tuple)) else len(batch)
    return 1


class OwnKit(Kit):
    """An experiment as far as the rest of cvlib asks for a task: the class, its metrics and its calls, with errors that
    name the line of the user's file."""

    task = TASK
    no_export = "its calls are your own code: export the model from there"
    best = ""
    metric_info: dict[str, Metric] = {}  # type: ignore[misc]
    has_classes = False
    frames = True

    def __init__(self, recipe: dict[str, Any]) -> None:
        super().__init__(recipe)
        self.kind = str(recipe["experiment"])
        cls, self.root = own_object(self.kind, recipe.get("_code"))
        if not (inspect.isclass(cls) and issubclass(cls, nn.Module) and callable(getattr(cls, "training_step", None))):
            raise CustomError(f"{self.kind} is no experiment: it must be a class with a training_step that is derived "
                              "from cvlib.experiment.Experiment (or from nn.Module)")
        if not issubclass(cls, Experiment):  # the optional methods get their defaults
            cls = type(cls.__name__, (cls, Experiment), {"__module__": cls.__module__})
        self.cls: type[Experiment] = cls
        declared = cls.metrics
        if not isinstance(declared, dict) or any(v not in ("higher", "lower") for v in declared.values()):
            raise CustomError(f"{self.kind}: metrics must say which way is better, for example "
                              '{"psnr": "higher", "error": "lower"}')
        self.metric_info = {str(k): Metric(v, False) for k, v in declared.items()}
        self.best = next(iter(self.metric_info), "")

    def own(self, name: str) -> bool:
        """Whether the user's class has this method."""
        return getattr(self.cls, name) is not getattr(Experiment, name)

    @property
    def measured_by_cvlib(self) -> bool:
        """Whether the class left the evaluation to a base class of cvlib, whose scores compare with other models'."""
        for base in self.cls.__mro__:
            if "evaluate" in vars(base) or "metrics" in vars(base):
                return bool(vars(base).get("measured_by_cvlib"))
        return False

    def check_metrics(self) -> None:
        if (self.own("evaluate") or self.own("validation_step")) and not self.metric_info:
            raise CustomError(f"{self.kind} measures something, but does not say which way is better; add for example  "
                              'metrics = {"psnr": "higher"}  to the class (the first one chooses the best checkpoint)')

    def model(self) -> Experiment:
        args = self.recipe.get("args") or {}
        if not isinstance(args, dict):
            raise CustomError("the args of a recipe are a mapping, for example  args: {width: 64}")
        exp = self.call(lambda: self.cls(**args))
        exp.run = Run(self.recipe)
        return exp

    def call(self, fn: Callable[[], Any], given: Any = None) -> Any:
        """``fn()``; an error in the user's code names its line, and what it had been given."""
        try:
            return fn()
        except CustomError:
            raise
        except (Exception, SystemExit) as e:  # noqa: BLE001
            p = problem_of(e, self.root, self.kind)
            text = f"{p.message} (called with {shapes(given)})" if given is not None else p.message
            raise CustomError(type(p)(text, p.file, p.line, self.kind)) from e

    # ------------------------------------------------------------------ data
    def data(self, exp: Experiment, split: str) -> Any:
        cfg = (self.recipe.get("data") or {}).get(split)
        out = self.call(lambda: exp.dataset(split, dict(cfg) if isinstance(cfg, dict) else {}))
        if out is None or isinstance(out, (DataLoader, IterableDataset)) or (
                hasattr(out, "__len__") and hasattr(out, "__getitem__") and not isinstance(out, (Mapping, str, bytes))):
            return out
        raise CustomError(f"{self.kind}: dataset must return a list, a torch Dataset (an endless one: an "
                          f"IterableDataset) or a DataLoader, not {type(out).__name__}")

    def loader(self, exp: Experiment, dataset: Any, batch: int, train: bool, workers: int, seed: int,
               drop_last: bool = False) -> Any:
        if isinstance(dataset, DataLoader):
            return dataset
        if isinstance(dataset, IterableDataset):
            g = torch.Generator()
            g.manual_seed(seed)
            return DataLoader(dataset, batch, num_workers=workers, collate_fn=exp.collate, generator=g,
                              worker_init_fn=_seed_worker, pin_memory=torch.cuda.is_available())
        return build_loader(dataset, batch, shuffle=train, num_workers=workers, drop_last=drop_last, seed=seed,
                            collate_fn=exp.collate)

    # ------------------------------------------------------------------ results
    def arguments(self) -> dict[str, Any]:
        """The class's arguments, with the defaults for those that the recipe leaves out."""
        out = {p.name: p.default for p in inspect.signature(self.cls.__init__).parameters.values()
               if p.default is not p.empty}
        return {**out, **(self.recipe.get("args") or {})}

    def identity(self) -> str | None:
        """Hash of the code that measures (:mod:`cvlib.custom.identity`); ``cvlib``: ours does."""
        if self.measured_by_cvlib:
            return "cvlib"
        return code_hash(self.kind, self.recipe.get("_code"), self.arguments(),
                         method="evaluate" if self.own("evaluate") else "validation_step")

    def data_identity(self, split: str) -> str | None:
        """What tells the data of two runs apart: the code that makes them and the recipe's ``data`` section for them.
        A comparison lists the other ``args`` of the class that differ."""
        code = self.identity()
        if self.own("dataset"):
            code = code_hash(self.kind, self.recipe.get("_code"), self.arguments(), method="dataset")
        cfg = json.dumps((self.recipe.get("data") or {}).get(split), sort_keys=True, default=str)
        return code and hashlib.sha256(f"{code} {cfg}".encode()).hexdigest()[:16]

    @torch.no_grad()
    def measure(self, exp: Experiment, loader: Any, device: torch.device, amp: torch.dtype | None, out: Path | None,
                split: str = "val") -> dict[str, Any]:
        """The report of an experiment on ``loader``."""
        self.check_metrics()
        exp.eval()
        seen = _Counted(probe.current().watch(loader, exp), device)
        with autocast(device, amp):
            if self.own("evaluate"):
                result = self.call(lambda: exp.evaluate(seen))
            else:
                result = self._by_steps(exp, seen)
        if not isinstance(result, dict):
            raise CustomError(f"{self.kind}: evaluate returned {type(result).__name__}, not a dictionary of metrics")
        result = dict(result)
        given = result.pop("scores", None)
        images, tables, files = (result.pop(k, None) or [] for k in ("images", "tables", "files"))
        metrics = {str(k): self._number(k, v) for k, v in result.items()}
        unknown = [k for k in metrics if k not in self.metric_info]
        if unknown:
            raise CustomError(f"{self.kind}: is a higher or a lower '{unknown[0]}' better? Add it to the class's "
                              "metrics")
        if self.best not in metrics:
            raise CustomError(f"{self.kind}: the evaluation gave no '{self.best}', which chooses the best checkpoint "
                              f"(it gave {', '.join(metrics) or 'nothing'})")
        samples = [self._sample(i, s) for i, s in enumerate(images)]
        report = self.report(metrics, BestSoFar(), seen.samples, out, [self._table(t) for t in tables])
        if given is not None:
            report[scores.KEY] = self._scores(given, metrics[self.best])
        # in the order they came: the user chose them
        report["samples"] = write_samples([Sample(s.name, s.score, -i, s.draw, s.note, panels=s.panels)
                                           for i, s in enumerate(samples)], out)
        for shown, given in zip(report["samples"], images):
            if not isinstance(given, dict) or given.get("score") is None:
                shown["score"] = None
        code = self.identity()
        for info in report["metric_info"].values():
            info["code"] = code
        report["experiment"] = self.kind
        report["data_code"] = exp.data_key if self.measured_by_cvlib else self.data_identity(split)
        if files:
            report["files"] = self._files(files, out)
        return report

    def _scores(self, given: Any, value: float) -> dict[str, Any] | None:
        """The number of every sample that an evaluation gave: ``{name: number}`` or one number after the other."""
        if isinstance(given, (torch.Tensor, np.ndarray)):
            given = given.tolist()
        if not isinstance(given, dict):
            if not isinstance(given, (list, tuple)):
                raise CustomError(f"{self.kind}: scores is a dictionary or a list with one number per sample, not "
                                  f"{type(given).__name__}")
            given = dict(enumerate(given))
        return scores.make(self.best, self.metric_info[self.best].better, given,
                           [self._number("scores", v) for v in given.values()], self.best, value)

    def _by_steps(self, exp: Experiment, loader: Any) -> dict[str, Any]:
        sums: dict[str, list[float]] = {}
        each: list[float] | None = []
        for batch in loader:
            result = self.call(lambda b=batch: exp.validation_step(b), batch)
            if not isinstance(result, dict):
                raise CustomError(f"{self.kind}: validation_step returned {type(result).__name__}, not a dictionary of "
                                  "metrics")
            n = batch_size(batch)
            for k, v in result.items():
                if n > 1 and np.ndim(v) == 1 and len(v) == n:  # one number per sample
                    one = [self._number(k, x) for x in v]
                    v = sum(one) / n
                else:
                    one = [self._number(k, v)] if n == 1 else None
                if str(k) == self.best:
                    each = None if one is None or each is None else each + one
                total = sums.setdefault(str(k), [0.0, 0.0])
                total[0] += self._number(k, v) * n
                total[1] += n
        if not sums:
            raise CustomError("the validation set gives no batch")
        return {**{k: a / n for k, (a, n) in sums.items()}, **({"scores": each} if each else {})}

    def _number(self, name: Any, v: Any) -> float:
        try:
            return float(v)
        except (TypeError, ValueError, RuntimeError):
            raise CustomError(f"{self.kind}: the metric '{name}' must be one number, not {shapes(v)}") from None

    def _sample(self, i: int, s: Any) -> Sample:
        s = s if isinstance(s, dict) else {"image": s}
        picture = to_bgr(s.get("image"), self.kind)
        score = s.get("score")
        return Sample(str(s.get("name") or f"{i:03d}"), 0.0 if score is None else self._number("score", score), 0.0,
                      lambda: picture, str(s.get("note") or ""), panels=lambda: (
                          *(self._shown(s.get(k)) for k in ("input", "truth")), (picture, str(s.get("note") or ""))))

    def _shown(self, value: Any) -> Any:
        """What a comparison shows of an input or a ground truth: a text or a picture."""
        return value if value is None or isinstance(value, str) else to_bgr(value, self.kind)

    def _table(self, t: Any) -> dict[str, Any]:
        if not isinstance(t, dict) or not isinstance(t.get("columns"), (list, tuple)):
            raise CustomError(f"{self.kind}: a table is {{'title': ..., 'columns': [...], 'rows': [[...], ...]}}")

        def cell(v: Any) -> Any:
            v = v.item() if isinstance(v, (torch.Tensor, np.generic)) and np.ndim(v) == 0 else v
            return v if isinstance(v, (int, float, str)) or v is None else str(v)

        return {"title": str(t.get("title") or ""), "columns": [str(c) for c in t["columns"]],
                "rows": [[cell(v) for v in row] for row in t.get("rows") or []]}

    def _files(self, files: Any, out: Path | None) -> list[dict[str, Any]]:
        if not isinstance(files, dict):
            raise CustomError(f"{self.kind}: files is a dictionary, for example {{'mesh.ply': data}}")
        rows = []
        for name, content in files.items():
            name = str(name)
            if Path(name).name != name or name.startswith("."):
                raise CustomError(f"{self.kind}: '{name}' is no plain file name")
            if out is None:
                rows.append({"name": name})
                continue
            to = out / FILES / name
            to.parent.mkdir(parents=True, exist_ok=True)
            if callable(content):
                self.call(lambda c=content, p=to: c(p))
            elif isinstance(content, (bytes, bytearray)):
                to.write_bytes(content)
            elif isinstance(content, (str, Path)) and Path(content).is_file():
                if Path(content).resolve() != to.resolve():
                    shutil.copyfile(content, to)
            else:
                raise CustomError(f"{self.kind}: the file '{name}' must be bytes, the path of a file, or a function "
                                  "that writes to a path")
            if not to.is_file():
                raise CustomError(f"{self.kind}: the function for '{name}' wrote no file")
            rows.append({"name": name, "file": f"{FILES}/{name}", "bytes": to.stat().st_size})
        return rows

    # ------------------------------------------------------------------ one picture
    def predict(self, model: nn.Module, image: Any, device: torch.device) -> Prediction:
        if not self.own("predict"):
            raise ValueError(f"{self.kind} has no predict method, so it cannot be tried on a picture")
        rgb = np.ascontiguousarray(image[..., ::-1])
        result = self.call(lambda: model.predict(rgb), rgb)  # type: ignore[operator]
        result = dict(result) if isinstance(result, dict) else {"image": result}
        picture = result.pop("image", None)
        return Prediction(plain(result), None if picture is None else to_bgr(picture, self.kind))


def plain(value: Any) -> Any:
    """``value`` as JSON takes it."""
    if isinstance(value, (torch.Tensor, np.ndarray, np.generic)):
        return plain(value.tolist())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value if isinstance(value, (int, float, str, bool)) or value is None else str(value)


def to_bgr(image: Any, kind: str) -> np.ndarray:
    a = image.detach().float().cpu().numpy() if isinstance(image, torch.Tensor) and image.is_floating_point() else \
        image.cpu().numpy() if isinstance(image, torch.Tensor) else np.asarray(image)
    if a.ndim == 3 and a.shape[0] in (1, 3) and a.shape[2] not in (1, 3):
        a = a.transpose(1, 2, 0)
    if a.ndim == 2:
        a = a[..., None]
    if a.ndim != 3 or a.shape[2] not in (1, 3) or a.dtype.kind not in "uifb" or 0 in a.shape:
        raise CustomError(f"{kind}: a picture is [H, W, 3] or [3, H, W], not {list(a.shape)} of {a.dtype}")
    if a.dtype.kind == "f":
        a = (np.nan_to_num(a).clip(0, 1) * 255).round()
    elif a.dtype.kind == "b":
        a = a * 255
    a = a.clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(np.repeat(a, 3, 2) if a.shape[2] == 1 else a[..., ::-1])


class _Counted:
    """The validation loader as an experiment sees it: batches on the device, counted."""

    def __init__(self, loader: Any, device: torch.device) -> None:
        self.loader, self.device, self.samples = loader, device, 0

    def __len__(self) -> int:
        return len(self.loader or ())

    def __iter__(self) -> Iterator[Any]:
        self.samples = 0  # a second pass sees the same samples
        for batch in self.loader or ():
            self.samples += batch_size(batch)
            yield to_device(batch, self.device)


def match_shapes(module: nn.Module, state: dict[str, Any]) -> None:
    """Parameters and buffers take the shapes they have in ``state``: their number of rows may have changed during the
    training."""
    own = {**dict(module.named_parameters()), **dict(module.named_buffers())}
    for k, v in state.items():
        if k in own and isinstance(v, torch.Tensor) and own[k].shape != v.shape and own[k].dim() == v.dim() \
                and own[k].shape[1:] == v.shape[1:]:
            own[k].data = torch.empty_like(v, device=own[k].device, dtype=own[k].dtype)


# ---------------------------------------------------------------------------- training
class OwnTrainer(BaseTrainer):
    """The loop around an experiment. One process; a chunk between two checkpoints is an epoch of the data, or
    ``train.eval_steps`` steps when the recipe counts in steps."""

    def __init__(self, recipe: dict[str, Any], work_dir: str | Path, device: str | None = None,
                 resume: str | Path | None = None, logger: MetricLogger | None = None) -> None:
        from cvlib.tasks import check_recipe

        self._open_run(recipe, work_dir, device)
        if self.world > 1:
            raise ValueError("an own experiment trains on one GPU")
        errors, _ = check_recipe(recipe, "train", scan_data=False)
        if errors:
            raise ValueError("; ".join(errors))
        keep_for_run(recipe, self.work_dir, resume, write=dist.is_main())
        tcfg, scfg = recipe.get("train") or {}, dict(recipe.get("schedule") or {})
        self.kit = OwnKit(recipe)
        self.kit.check_metrics()
        self.exp = self.kit.model().to(self.device)
        self.detector = self.model = self.exp
        self.exp.run = Run(recipe, self.device, self.seed, work_dir=self.work_dir)

        # data and length
        self.num_workers = int((recipe.get("data") or {}).get("num_workers", 0))
        self.device_batch = self.total_batch = int(tcfg.get("batch", 16))
        self.accumulate = max(1, int(tcfg.get("accumulate", 1)))
        self.effective_batch = self.device_batch * self.accumulate
        self.train_set = self.kit.data(self.exp, "train")
        measured = self.kit.own("evaluate") or self.kit.own("validation_step")
        self.val_set = self.kit.data(self.exp, "val") if measured else None
        self.measured = measured and (self.val_set is not None or self.kit.own("evaluate"))
        self._length(tcfg, scfg)
        self.exp.run.steps = int(tcfg["steps"]) if self.endless else self.epochs * self.steps_per_epoch
        self.kit.call(self.exp.setup)
        self.exp.to(self.device)  # what setup made

        if recipe.get("pretrained") and resume is None:
            self._print(f"starting from {self._start_from(recipe['pretrained'])}")
        self._add_lora()

        # optimisation
        given = self.kit.call(self.exp.optimizers)
        if given is None:
            given = self._recipe_optimizer(recipe)
        self.given = given
        self.optims: dict[str, torch.optim.Optimizer] = dict(given) if isinstance(given, dict) else {"": given}
        if not self.optims or any(not isinstance(o, torch.optim.Optimizer) for o in self.optims.values()):
            raise CustomError(f"{self.kit.kind}: optimizers returns an optimizer or a dictionary of them")
        self.optimizer = next(iter(self.optims.values()))
        self.named = isinstance(given, dict) and _takes(self.exp.training_step, 2)
        if len(self.optims) > 1 and not self.named:
            raise CustomError(f"{self.kit.kind} has {len(self.optims)} optimizers: training_step(self, batch, "
                              "optimizer) needs the second argument, which says for which one it is called")
        for o in self.optims.values():
            for g in o.param_groups:
                g.setdefault("base_lr", g["lr"])
        self.lr_schedule = build_lr_schedule({"warmup_epochs": 0, **scfg}, 1.0, self.epochs, self.steps_per_epoch, 0) \
            if scfg.get("type") else None
        self.amp_dtype = resolve_amp(str(tcfg.get("amp", "fp32")), self.device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)
        self.ema = (ModelEMA(self.exp, float(tcfg.get("ema_decay", 0.9998)), float(tcfg.get("ema_ramp", 500)))
                    if tcfg.get("ema", False) else None)
        self.clip_grad = tcfg.get("clip_grad")
        self.save_interval = int(tcfg.get("save_interval", 0))
        self.log_interval = int(tcfg.get("log_interval", 20))
        self.max_steps = tcfg.get("max_steps")
        self.best: float | None = None
        self.best_epoch: int | None = None
        info = self.kit.metric_info.get(self.kit.best)
        self.sign = -1.0 if info and info.better == "lower" else 1.0
        self._start(resume, logger)

    def _start_from(self, cfg: Any) -> str:
        """The weights of an earlier run; its optimizer and step are not taken over."""
        path = str(cfg.get("path") if isinstance(cfg, dict) else cfg)
        state, summary = read_weights(path, self.kit.kind)
        load(self.exp, state)
        return f"{path} ({summary})"

    def _length(self, tcfg: dict[str, Any], scfg: dict[str, Any]) -> None:
        """Epochs and steps in each: by passes over the data, or by ``train.steps``."""
        batches = None
        if self.train_set is not None and not isinstance(self.train_set, IterableDataset):
            try:
                n = len(self.train_set)
            except TypeError:
                n = -1
            if n == 0:
                raise ValueError("the training set is empty")
            if n > 0:
                self.drop_last = not isinstance(self.train_set, DataLoader) and n >= self.device_batch
                batches = n if isinstance(self.train_set, DataLoader) else \
                    n // self.device_batch if self.drop_last else 1
        if tcfg.get("steps") is not None:
            steps = int(tcfg["steps"])
            every = int(tcfg.get("eval_steps") or max(1, steps // 10))
            if steps < 1 or every < 1:
                raise ValueError("train.steps and train.eval_steps must be at least 1")
            self.steps_per_epoch = min(every, steps)
            self.epochs = math.ceil(steps / self.steps_per_epoch)
            self.eval_interval = 1
            self.endless = True
            return
        if batches is None:
            raise ValueError("the length of the training set is not known: say in the recipe how long to train, with "
                             "train.steps")
        self.endless = False
        self.epochs = int(scfg.get("epochs", 100))
        self.steps_per_epoch = math.ceil(batches / self.accumulate)
        self.eval_interval = max(1, int(tcfg.get("eval_interval", 1)))

    def _recipe_optimizer(self, recipe: dict[str, Any]) -> torch.optim.Optimizer:
        if not any(p.requires_grad for p in self.exp.parameters()):
            raise CustomError(f"{self.kit.kind} has nothing to train: no parameter in it needs a gradient")
        cfg = dict(recipe.get("optim") or {"type": "AdamW", "lr": 1e-3})
        if cfg.pop("group_lr_mult", None):
            raise ValueError("optim.group_lr_mult is for model graphs; an experiment makes its groups in optimizers()")
        # only what the recipe says: weight decay ruins, for example, a grid of features
        return build_optimizer(self.exp, {"base_batch": self.effective_batch, "weight_decay": 0.0, **cfg},
                               self.effective_batch)

    # ------------------------------------------------------------------ checkpoints
    def _run_info(self) -> dict[str, Any]:
        size = getattr(self.train_set, "__len__", None)
        return {"task": TASK, "experiment": self.kit.kind, "train_samples": size() if size else None,
                "steps": self.exp.run.steps, "metrics": {k: v.better for k, v in self.kit.metric_info.items()}}

    def checkpoint_state(self) -> dict[str, Any]:
        out = {**super().checkpoint_state(), "task": TASK, "experiment": self.kit.kind, "best_metric": self.kit.best,
               "best_value": self.best, "best_epoch": self.best_epoch, "rng": rng_state()}
        out["optimizer"] = {k: o.state_dict() for k, o in self.optims.items()}
        return out

    def _restore(self, ckpt: dict[str, Any], name: str) -> None:
        if ckpt.get("task") != TASK or ckpt.get("experiment") != self.kit.kind:
            raise ValueError(f"cannot resume: {name} is a checkpoint of {ckpt.get('experiment') or ckpt.get('task')}, "
                             f"not of {self.kit.kind}")
        if set(ckpt["optimizer"]) != set(self.optims):
            raise ValueError(f"cannot resume: {name} has the optimizers {sorted(ckpt['optimizer'])}, the experiment "
                             f"{sorted(self.optims)}")
        self._check_lora(ckpt, name)
        load(self.exp, ckpt["model"])
        if self.ema and ckpt.get("ema") is not None:
            load(self.ema.ema, ckpt["ema"])
            self.ema.updates = int(ckpt.get("ema_updates", 0))
        for k, o in self.optims.items():
            o.load_state_dict(ckpt["optimizer"][k])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.epoch, self.step = int(ckpt["epoch"]), int(ckpt["step"])
        if self.endless:  # the recipe may ask for more steps, or for evaluations at another distance, than before
            self.epochs = self.epoch + math.ceil(max(self.exp.run.steps - self.step, 0) / self.steps_per_epoch)
        self.best, self.best_epoch = ckpt.get("best_value"), ckpt.get("best_epoch")
        set_rng_state(ckpt.get("rng") or {})

    # ------------------------------------------------------------------ loop
    def _train_loader(self) -> Any:
        """Every epoch begins its own passes over the data: a resumed run sees the batches of an uninterrupted one."""
        if self.train_set is None:
            return itertools.repeat(None)

        def passes() -> Iterator[Any]:
            for n in itertools.count():
                seed = self.seed + self.epoch + 100_003 * n
                got = False
                for batch in self.kit.loader(self.exp, self.train_set, self.device_batch, True, self.num_workers, seed,
                                             getattr(self, "drop_last", False)):
                    got = True
                    yield batch
                if not self.endless:
                    return
                if not got:
                    raise ValueError("the training set gives no batch")

        return passes()

    def _run_epoch(self, loader: Any) -> bool:
        self.exp.train()
        steps = min(self.steps_per_epoch, self.exp.run.steps - self.step) if self.endless else self.steps_per_epoch
        batches = iter(loader)
        run = self.exp.run
        for _ in range(steps):
            group = [to_device(b, self.device) for b in itertools.islice(batches, self.accumulate)]
            if not group:  # a DataLoader of the user's own that is shorter than it says
                break
            run.epoch, run.step = self.epoch, self.step
            lr = self._set_lr()
            log = self._step(group)
            self.step += 1
            run.step = self.step
            with torch.no_grad():
                self.kit.call(lambda: self.exp.after_step(self.given))
            if self.ema:
                self._update_ema()
            if self._after_step(log, lr):
                return True
        return False

    def _set_lr(self) -> float:
        if self.lr_schedule is not None:
            factor = self.lr_schedule(self.step)
            for o in self.optims.values():
                for g in o.param_groups:
                    g["lr"] = g["base_lr"] * factor * g.get("lr_mult", 1.0)
        return float(self.optimizer.param_groups[0]["lr"])

    def _update_ema(self) -> None:
        assert self.ema is not None
        mine, theirs = self.exp.state_dict(), self.ema.ema.state_dict()
        if any(mine[k].shape != v.shape for k, v in theirs.items() if isinstance(v, torch.Tensor)):
            raise CustomError("train.ema cannot follow parameters whose size changes; switch it off")
        self.ema.update(self.exp)

    def _step(self, group: list[Any]) -> dict[str, torch.Tensor]:
        """One step of every optimizer on the micro-batches of ``group``; the values to log."""
        several = len(self.optims) > 1
        log: dict[str, torch.Tensor] = {}
        for name, opt in self.optims.items():
            mine = [p for g in opt.param_groups for p in g["params"]]
            frozen = self._freeze_others(mine) if several else []
            try:
                values = self._backward(name if self.named else None, group)
            finally:
                for p in frozen:
                    p.requires_grad_(True)
            if values is None:
                continue
            if all(p.grad is None for p in mine):
                raise CustomError(f"{self.kit.kind}: the loss gives no gradient to the parameters of the optimizer"
                                  + (f" '{name}'" if name else ""))
            if self.clip_grad:
                self.scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(mine, float(self.clip_grad))
            self.scaler.step(opt)
            opt.zero_grad(set_to_none=True)
            for k, v in values.items():
                log[f"{name}_{k}" if name else k] = v
        if log:
            self.scaler.update()
        return log

    def _freeze_others(self, mine: list[nn.Parameter]) -> list[nn.Parameter]:
        ids = {id(p) for p in mine}
        others = {id(p): p for o in self.optims.values() for g in o.param_groups for p in g["params"]
                  if id(p) not in ids and p.requires_grad}
        for p in others.values():
            p.requires_grad_(False)
        return list(others.values())

    def _backward(self, name: str | None, group: list[Any]) -> dict[str, torch.Tensor] | None:
        values: dict[str, torch.Tensor] | None = None
        for batch in group:
            with autocast(self.device, self.amp_dtype):
                result = self.kit.call(lambda b=batch: self.exp.training_step(b, *([name] if name else [])), batch)
            if result is None:
                continue
            total, others = total_of(result, "training_step")
            if not total.requires_grad:
                raise CustomError(f"{self.kit.kind}: the loss of training_step does not depend on any parameter (was "
                                  "it detached, or made with .item()?)")
            self.scaler.scale(total / len(group)).backward()
            values = {"loss": total.detach(), **{k: v.detach() for k, v in others.items()}}
        return values

    def evaluate(self, limit: int | None = None) -> dict[str, Any]:
        exp = self.eval_model()
        exp.run = Run(**{**vars(self.exp.run), "epoch": self.epoch})
        loader = None if self.val_set is None else self.kit.loader(exp, self.val_set, self.device_batch, False,
                                                                   self.num_workers, self.seed)
        if limit is not None and loader is not None:
            loader = list(itertools.islice(loader, limit))
        before = rng_state()  # a resumed run may not have evaluated: the training must not notice
        try:
            return self.kit.measure(exp, loader, self.device, self.amp_dtype, self.work_dir)
        finally:
            set_rng_state(before)

    def _validate(self) -> dict[str, float]:
        report = self.evaluate()
        samples = scores.take(report)
        metrics = dict(report["metrics"])
        if self.logger:
            self.logger.log(self.step, metrics, "val")
        self._print(" ".join(f"{k}={v:.5g}" for k, v in metrics.items()) + f" ({report['num_samples']} samples)")
        value = metrics[self.kit.best]
        if math.isfinite(value) and (self.best is None or self.sign * value > self.sign * self.best):
            self.best, self.best_epoch = value, self.epoch
            self._save_best()
            scores.save(samples, self.work_dir)
        report.update({"epoch": self.epoch, "best_epoch": self.best_epoch, "split": "val"})
        write_json_atomic(self.work_dir / REPORT_NAME, report)
        return metrics

    def train(self) -> dict[str, float]:
        self._print(self._describe_run())
        last: dict[str, float] = {}
        stop = False
        while self.epoch < self.epochs and not stop:
            t0 = time.time()
            stop = self._run_epoch(self._train_loader())
            self.epoch += 1
            self._print(f"epoch {self.epoch} done in {time.time() - t0:.1f}s")
            self._save_epoch()
            if self.measured and (self.epoch % self.eval_interval == 0 or self.epoch == self.epochs or stop):
                last = self._validate()
        if self.best is None:  # nothing to choose by: the last epoch is the best
            self.save_checkpoint("best.pt")
        if self.logger:
            self.logger.close()
        return last


def _takes(fn: Callable[..., Any], n: int) -> bool:
    """Whether ``fn`` can be called with ``n`` arguments."""
    try:
        inspect.signature(fn).bind(*range(n))
        return True
    except TypeError:
        return False


def load(exp: nn.Module, state: dict[str, Any]) -> None:
    match_shapes(exp, state)
    try:
        exp.load_state_dict(state)
    except RuntimeError as e:
        raise ValueError(f"the checkpoint does not fit the experiment (were its args or its code changed? layers "
                         f"belong in __init__, not in setup): {e}") from None


def read_weights(path: str, kind: str) -> tuple[dict[str, Any], str]:
    """``(state, where it is from)`` of a checkpoint of the experiment ``kind``."""
    from cvlib.kits.run import checkpoint_dict

    if not Path(path).is_file():
        raise ValueError(f"no weights file {path}")
    ckpt = checkpoint_dict(path)
    if ckpt.get("task") != TASK or ckpt.get("experiment") != kind:
        raise ValueError(f"{path} is no checkpoint of {kind}")
    return merged(ckpt.get("ema") or ckpt["model"]), f"epoch {ckpt['epoch']}, step {ckpt['step']}"


# ---------------------------------------------------------------------------- a trained experiment
class OwnModel:
    """An experiment with weights; stands where :class:`cvlib.kits.run.KitModel` does."""

    def __init__(self, recipe: dict[str, Any], weights: str | None, device: str | None = None,
                 conf: float = 0.3) -> None:
        from cvlib.engine.predictor import pick_device

        self.recipe, self.device = recipe, pick_device(device)
        self.kit = OwnKit(recipe)
        self.kit.conf = conf
        self.det = self.kit.model()
        self.summary = "random initialisation"
        if weights:
            state, self.summary = read_weights(weights, self.kit.kind)
            load(self.det, state)
        self.det.to(self.device).eval()
        self.det.run = Run(recipe, self.device, epoch=0)

    @torch.no_grad()
    def predict(self, source: Any) -> Prediction:
        return self.kit.predict(self.det, source, self.device)


def evaluate_command(args: argparse.Namespace, recipe: dict[str, Any]) -> int:
    from cvlib.engine.bench import count_params
    from cvlib.engine.provenance import provenance

    m = OwnModel(recipe, args.weights, args.device)
    if not (m.kit.own("evaluate") or m.kit.own("validation_step")):
        raise ValueError(f"{m.kit.kind} has neither evaluate nor validation_step")
    print(f"weights: {m.summary}")
    dataset = m.kit.data(m.det, "val")
    if dataset is not None and args.limit and hasattr(dataset, "__len__") and args.limit < len(dataset):
        n = len(dataset)
        dataset = torch.utils.data.Subset(dataset, [i * n // args.limit for i in range(args.limit)])
    loader = None if dataset is None else m.kit.loader(m.det, dataset, args.batch, False, args.workers, 0)
    out = Path(args.save).parent if args.save else None
    torch.manual_seed(int((recipe.get("train") or {}).get("seed", 0)))  # an evaluation may draw samples
    amp = "fp32" if args.amp == "auto" else args.amp  # as in the training, which does not mix precision unasked
    report = m.kit.measure(m.det, loader, m.device, resolve_amp(amp, m.device), out)
    print(json.dumps(report["metrics"], indent=2))
    samples = scores.take(report)
    if args.save:
        write_json_atomic(Path(args.save).with_name(REPORT_NAME), {**report, "split": "val"})
        val = (recipe.get("data") or {}).get("val")
        source = next((str(val[k]) for k in ("ann_file", "root", "path") if val.get(k)), "") \
            if isinstance(val, dict) else ""
        record = {"kind": "eval", "name": args.name or Path(args.recipe).stem, "recipe": str(args.recipe),
                  "weights": args.weights, "dataset": Path(source).stem, "images": report["num_samples"], "task": TASK,
                  "metric": m.kit.best, "metrics": report["metrics"], "size": {"params": count_params(m.det)},
                  "data_code": report["data_code"],
                  "own_metrics": {k: {"type": m.kit.kind, **v} for k, v in report["metric_info"].items()},
                  "provenance": provenance(recipe, args.recipe)}
        print(f"saved {save_record(args.save, record, samples)}", file=sys.stderr)
    return 0

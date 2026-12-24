"""What every trainer shares: device and process setup, batch plan, optimizer and schedule from the recipe,
the epoch loop with AMP and gradient accumulation, logging and atomic checkpoints.

:class:`cvlib.engine.trainer.Trainer` (detection, instance segmentation) and
:class:`cvlib.engine.classify.ClassificationTrainer` (and the segmentation and keypoint trainers built on it)
add their data, evaluation and checkpoint contents.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from cvlib.api import detector_from_recipe, load_pretrained
from cvlib.core.files import replace_file
from cvlib.custom.snapshot import keep_for_run
from cvlib.engine import dist
from cvlib.engine.ema import ModelEMA
from cvlib.engine.logger import MetricLogger, build_logger
from cvlib.engine.precision import autocast, resolve_amp
from cvlib.engine.provenance import provenance
from cvlib.engine.schedule import (
    ExponentialDecay,
    WarmupConstant,
    WarmupCosine,
    WarmupFlatCosine,
    WarmupMultiStep,
    WarmupPoly,
)
from cvlib.weights import lora


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state() -> dict[str, Any]:
    """The state of every random number generator, in types that a checkpoint may hold."""
    _, keys, pos, has_gauss, gauss = np.random.get_state()
    out = {"torch": torch.get_rng_state(), "numpy": [int(x) for x in keys],
           "numpy_pos": [int(pos), int(has_gauss), float(gauss)], "python": random.getstate()[1]}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        out["cuda"] = torch.cuda.get_rng_state()
    return out


def set_rng_state(rng: dict[str, Any]) -> None:
    if "torch" in rng:
        torch.set_rng_state(rng["torch"].cpu())
    if "numpy" in rng:  # checkpoints written before numpy_pos existed: start of the state's next block
        pos, has_gauss, gauss = rng.get("numpy_pos", (624, 0, 0.0))
        np.random.set_state(("MT19937", np.asarray(rng["numpy"], dtype=np.uint32), pos, has_gauss, gauss))
    if "python" in rng:
        random.setstate((3, tuple(rng["python"]), None))
    if "cuda" in rng and torch.cuda.is_available():
        torch.cuda.set_rng_state(rng["cuda"].cpu())


def build_param_groups(model: nn.Module, weight_decay: float,
                       lr_mult: dict[int, float] | None = None) -> list[dict[str, Any]]:
    """No weight decay on normalisation layers, biases and what a module lists as ``no_decay``.

    ``lr_mult`` maps ``id(param)`` to a learning-rate multiplier; each group
    carries ``lr_mult`` (default 1.0), which the trainer applies on every step.
    """
    lr_mult = lr_mult or {}
    groups: dict[tuple[bool, float], list[nn.Parameter]] = {}
    for module in model.modules():
        for name, p in module.named_parameters(recurse=False):
            if not p.requires_grad:
                continue
            no_decay = (isinstance(module, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)) or name == "bias"
                        or name in getattr(module, "no_decay", ()))  # e.g. the positions of a ViT
            groups.setdefault((no_decay, lr_mult.get(id(p), 1.0)), []).append(p)
    return [{"params": ps, "weight_decay": 0.0 if nd else weight_decay, "lr_mult": m}
            for (nd, m), ps in sorted(groups.items())]


def node_group_lr_mult(detector: nn.Module, group_mult: dict[str, float]) -> dict[int, float]:
    """Learning-rate multipliers per graph node group (e.g. ``{"backbone": 0.1}``), and for the parameters of the
    criterion (``{"criterion": 100}``, e.g. the class proxies of a metric-learning loss)."""
    if not group_mult:
        return {}
    graph = detector.model
    out: dict[int, float] = {}
    for node in graph.spec.nodes:
        if node.group in group_mult:
            for p in graph.nodes[node.id].parameters():
                out[id(p)] = float(group_mult[node.group])
    if "criterion" in group_mult and getattr(detector, "criterion", None) is not None:
        out.update({id(p): float(group_mult["criterion"]) for p in detector.criterion.parameters()})
    return out


def freeze_nodes(detector: nn.Module, node_ids: list[str]) -> list[str]:
    """Stop gradient updates for the parameters of the given graph nodes."""
    nodes = detector.model.nodes
    unknown = [n for n in node_ids if n not in nodes]
    if unknown:
        raise KeyError(f"freeze_nodes: unknown node(s) {unknown}")
    for n in node_ids:
        for p in nodes[n].parameters():
            p.requires_grad_(False)
    return list(node_ids)


def plan_batches(total: int, device_batch: int | None, world: int) -> tuple[int, int]:
    """Return ``(device_batch, accumulate)`` so device_batch * world * accumulate ~= total."""
    per_device = device_batch or max(total // world, 1)
    per_device = min(per_device, max(total // world, 1))
    accumulate = max(1, round(total / (per_device * world)))
    return per_device, accumulate


def drops_last(n: int, device_batch: int, world: int) -> bool:
    """Whether the training loader drops its last partial batch: only when each process has a full one, or a
    small dataset split over several processes would give no batch at all."""
    return math.ceil(n / world) >= device_batch


def steps_per_epoch(n: int, device_batch: int, world: int, accumulate: int) -> int:
    """Optimizer steps in one epoch as the training loop runs it: the loader drops the last partial batch
    (when there is a full one), and the micro-batches left over after the last full accumulation still
    make a step."""
    per_rank = math.ceil(n / world)  # a DistributedSampler pads every rank to the same length
    batches = per_rank // device_batch if drops_last(n, device_batch, world) else 1
    return max(1, math.ceil(batches / accumulate))


def build_optimizer(model: nn.Module, optim_cfg: dict[str, Any], effective_batch: int) -> torch.optim.Optimizer:
    """SGD, AdamW, Adam or Adadelta from a recipe's ``optim`` section. The learning rate scales with
    ``effective_batch / base_batch``; norms and biases get no weight decay (:func:`build_param_groups`)."""
    ocfg = dict(optim_cfg or {})
    base_batch = ocfg.pop("base_batch", 64)
    lr = float(ocfg.pop("lr", 0.01)) * effective_batch / base_batch
    wd = float(ocfg.pop("weight_decay", 5e-4))
    kind = ocfg.pop("type", "SGD")
    groups = build_param_groups(model, wd, node_group_lr_mult(model, ocfg.get("group_lr_mult")))
    if kind == "SGD":
        return torch.optim.SGD(groups, lr=lr, momentum=ocfg.get("momentum", 0.9), nesterov=ocfg.get("nesterov", True))
    if kind == "AdamW":
        return torch.optim.AdamW(groups, lr=lr, betas=tuple(ocfg.get("betas", (0.9, 0.999))))
    if kind == "Adam":
        return torch.optim.Adam(groups, lr=lr, betas=tuple(ocfg.get("betas", (0.9, 0.999))))
    if kind == "Adadelta":
        return torch.optim.Adadelta(groups, lr=lr, rho=ocfg.get("rho", 0.95), eps=float(ocfg.get("eps", 1e-6)))
    raise ValueError(f"unknown optimizer '{kind}'; use SGD, AdamW, Adam or Adadelta")


def build_lr_schedule(scfg: dict[str, Any], lr: float, epochs: int, steps_per_epoch: int, no_aug_epochs: int) -> Any:
    """Learning rate per optimizer step from a recipe's ``schedule`` section."""
    stype = scfg.get("type", "cosine")
    if stype == "cosine":
        return WarmupCosine(lr, epochs * steps_per_epoch, int(scfg.get("warmup_epochs", 5)) * steps_per_epoch,
                            no_aug_epochs * steps_per_epoch, float(scfg.get("min_lr_ratio", 0.05)))
    if stype == "constant":
        return WarmupConstant(lr, int(scfg.get("warmup_steps", 0)))
    if stype == "exponential":
        return ExponentialDecay(lr, float(scfg.get("gamma", 0.96)), int(scfg.get("decay_steps", 100000)))
    if stype == "multistep":  # milestones in epochs
        return WarmupMultiStep(lr, [int(e) * steps_per_epoch for e in scfg.get("milestones", [])],
                               float(scfg.get("gamma", 0.1)), int(scfg.get("warmup_steps", 0)),
                               float(scfg.get("warmup_factor", 0.001)))
    if stype == "flat_cosine":  # flat_epochs: where the cosine decay starts
        flat = int(scfg.get("flat_epochs", epochs // 2)) * steps_per_epoch
        return WarmupFlatCosine(lr, epochs * steps_per_epoch, flat, int(scfg.get("warmup_steps", 0)),
                                float(scfg.get("warmup_factor", 1e-5)), float(scfg.get("min_lr_ratio", 0.05)))
    if stype == "poly":  # warmup_ratio: share of all steps, in place of warmup_steps
        total = epochs * steps_per_epoch
        warm = int(scfg.get("warmup_steps", round(float(scfg.get("warmup_ratio", 0)) * total)))
        return WarmupPoly(lr, total, float(scfg.get("power", 0.9)), warm, float(scfg.get("warmup_factor", 0.04)),
                          float(scfg.get("min_lr_ratio", 0.0)))
    raise ValueError(f"unknown schedule type '{stype}' (expected 'cosine', 'constant', 'exponential', 'multistep', "
                     "'flat_cosine' or 'poly')")


class BaseTrainer:
    """Shared state and steps of the trainers. A subclass calls :meth:`_open_run`, builds its data, then
    :meth:`_build_model` and :meth:`_build_training`, and runs :meth:`_run_epoch` once per epoch."""

    logger: MetricLogger | None = None
    detector: nn.Module
    model: nn.Module  # the detector, wrapped in DDP with several processes

    # ------------------------------------------------------------------ setup
    def _open_run(self, recipe: dict[str, Any], work_dir: str | Path, device: str | None) -> None:
        self.recipe = recipe
        self.work_dir = Path(work_dir)
        self.rank, local_rank = dist.init_from_env()
        self.world = dist.world_size()
        if device is None:
            device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.seed = int((recipe.get("train") or {}).get("seed", 0))
        seed_everything(self.seed + self.rank)
        self.epoch = 0
        self.step = 0

    def _build_model(self, batch: int, resume: str | Path | None, find_unused: bool = False) -> None:
        """Batch plan (``batch`` is the default of ``train.batch``), the model and its pretrained weights."""
        recipe, tcfg = self.recipe, self.recipe.get("train") or {}
        self.total_batch = int(tcfg.get("batch", batch))
        self.device_batch, self.accumulate = plan_batches(self.total_batch, tcfg.get("device_batch"), self.world)
        self.effective_batch = self.device_batch * self.world * self.accumulate
        keep_for_run(recipe, self.work_dir, resume, write=dist.is_main())
        self.detector = detector_from_recipe(recipe).to(self.device)
        if recipe.get("pretrained") and resume is None:
            self._print(f"pretrained: {load_pretrained(self.detector, recipe['pretrained']).summary()}")
        self._add_lora()
        self.frozen_nodes = freeze_nodes(self.detector, tcfg.get("freeze_nodes") or [])
        self.model = self.detector
        if self.world > 1:
            self.model = DDP(self.detector, device_ids=[self.device.index] if self.device.type == "cuda" else None,
                             find_unused_parameters=find_unused)

    def _add_lora(self) -> None:
        """What the recipe's ``lora`` section asks for, after the pretrained weights are in."""
        if cfg := lora.settings(self.recipe):
            self._print(lora.apply(self.detector, cfg))

    def _build_training(self, n_train: int, schedule: dict[str, Any], epochs: int, no_aug_epochs: int,
                        ema: ModelEMA | None, eval_interval: int, save_interval: int) -> None:
        """Optimizer, learning-rate schedule, mixed precision and the loop's intervals (defaults given)."""
        tcfg = self.recipe.get("train") or {}
        self.epochs = int(schedule.get("epochs", epochs))
        self.optimizer = build_optimizer(self.detector, self.recipe.get("optim") or {}, self.effective_batch)
        self.steps_per_epoch = steps_per_epoch(n_train, self.device_batch, self.world, self.accumulate)
        self.drop_last = drops_last(n_train, self.device_batch, self.world)
        self.lr_schedule = build_lr_schedule(schedule, self.optimizer.defaults["lr"], self.epochs,
                                             self.steps_per_epoch, no_aug_epochs)
        self.amp_dtype = resolve_amp(str(tcfg.get("amp", "auto")), self.device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)
        self.ema = ema
        self.clip_grad = tcfg.get("clip_grad")
        self.eval_interval = int(tcfg.get("eval_interval", eval_interval))
        self.save_interval = int(tcfg.get("save_interval", save_interval))
        self.log_interval = int(tcfg.get("log_interval", 20))
        self.max_steps = tcfg.get("max_steps")  # cap optimizer steps (smoke tests)

    def _start(self, resume: str | Path | None, logger: MetricLogger | None) -> None:
        """Last step of the setup: resume, open the logger and record the run."""
        if resume is not None:
            self.load_checkpoint(resume)
        if dist.is_main():
            tensorboard = bool((self.recipe.get("train") or {}).get("tensorboard", True))
            self.logger = logger or build_logger(self.work_dir, tensorboard)
            self._write_run_info(resume)
        else:
            self.logger = logger

    # ------------------------------------------------------------------ utils
    def _print(self, msg: str) -> None:
        if dist.is_main():
            print(msg, flush=True)

    def _run_info(self) -> dict[str, Any]:
        """Task-specific entries of ``run_info.json``."""
        return {}

    def _write_run_info(self, resume: str | Path | None) -> None:
        """Record provenance (git commit, recipe hash, hardware, versions, seed) next to the run."""
        self.work_dir.mkdir(parents=True, exist_ok=True)
        info = provenance(self.recipe, seed=self.seed)
        info.update({"world_size": self.world, "device": str(self.device), "effective_batch": self.effective_batch,
                     "device_batch": self.device_batch, "accumulate": self.accumulate, "amp": str(self.amp_dtype),
                     "resumed_from": str(resume) if resume else None, **self._run_info()})
        name = "run_info.json" if resume is None else f"run_info_resume_{self.epoch}.json"
        (self.work_dir / name).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        (self.work_dir / "recipe.yaml").write_text(yaml.safe_dump(self.recipe, sort_keys=False, allow_unicode=True),
                                                   encoding="utf-8")

    def _describe_run(self) -> str:
        return (f"device={self.device} world={self.world} batch: effective={self.effective_batch} "
                f"(device {self.device_batch} x {self.world} proc x accumulate {self.accumulate}) "
                f"amp={self.amp_dtype} steps/epoch={self.steps_per_epoch}")

    def eval_model(self) -> nn.Module:
        return self.ema.ema if self.ema else self.detector

    # ------------------------------------------------------------------ checkpoints
    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "model": self.detector.state_dict(),
            "ema": self.ema.ema.state_dict() if self.ema else None,
            "ema_updates": self.ema.updates if self.ema else 0,
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epoch": self.epoch,
            "step": self.step,
        }

    def save_checkpoint(self, name: str) -> Path | None:
        if not dist.is_main():
            return None
        self.work_dir.mkdir(parents=True, exist_ok=True)
        path = self.work_dir / name
        tmp = path.with_suffix(".tmp")
        torch.save(self.checkpoint_state(), tmp)
        # the GUI, a queued job or a download may be reading the last best.pt; that must not end the training
        replace_file(tmp, path, timeout=60)
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        from cvlib.weights.legacy import read_checkpoint

        self._restore(read_checkpoint(path), Path(path).name)
        self._print(f"resumed from {path} at epoch {self.epoch}, step {self.step}")

    def _restore(self, ckpt: dict[str, Any], name: str) -> None:
        """Take over the state (:meth:`checkpoint_state`) of the checkpoint file ``name``."""
        self._check_lora(ckpt, name)
        self.detector.load_state_dict(ckpt["model"])
        if self.ema and ckpt.get("ema") is not None:
            self.ema.ema.load_state_dict(ckpt["ema"])
            self.ema.updates = int(ckpt.get("ema_updates", 0))
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.epoch, self.step = int(ckpt["epoch"]), int(ckpt["step"])

    def _check_lora(self, ckpt: dict[str, Any], name: str) -> None:
        with_lora = lora.has_lora(ckpt["model"])
        if with_lora != lora.has_lora(self.detector.state_dict()):
            raise ValueError(f"cannot resume: {name} was trained {'with' if with_lora else 'without'} LoRA, the recipe "
                             f"has {'no' if with_lora else 'a'} lora section")

    # ------------------------------------------------------------------ loop
    def _set_lr(self) -> float:
        lr = self.lr_schedule(self.step)
        for g in self.optimizer.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        return lr

    def _losses(self, images: torch.Tensor, targets: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """Forward pass of one micro-batch in training mode (under autocast)."""
        return self.model(images, targets)

    def _prepare(self, images: torch.Tensor, targets: list[dict[str, torch.Tensor]],
                 ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        """Batch-level changes on the device, before the forward pass."""
        return images, targets

    def _optimizer_step(self, grad_scale: float = 1.0) -> None:
        """Apply the accumulated gradients. ``grad_scale`` corrects the mean when fewer than ``accumulate``
        micro-batches were summed."""
        if grad_scale != 1.0:
            for p in self.detector.parameters():
                if p.grad is not None:
                    p.grad.mul_(grad_scale)
        if self.clip_grad:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.detector.parameters(), float(self.clip_grad))
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        if self.ema:
            self.ema.update(self.detector)
        self.step += 1

    def _after_step(self, losses: dict[str, torch.Tensor], lr: float) -> bool:
        """Log every ``log_interval`` steps; True once ``max_steps`` is reached."""
        if self.step % self.log_interval == 0 or self.step == 1:
            vals = {k: float(dist.all_reduce_mean(v.detach().float())) for k, v in losses.items()}
            vals["lr"] = lr
            if self.logger:  # epoch / progress let the GUI show how far a run is
                vals["epoch"] = self.epoch + 1
                vals["progress"] = min(self.step / max(self.epochs * self.steps_per_epoch, 1), 1.0)
                self.logger.log(self.step, vals, "train")
            self._print(f"epoch {self.epoch + 1}/{self.epochs} step {self.step} "
                        + " ".join(f"{k}={v:.4g}" for k, v in vals.items()))
        return bool(self.max_steps and self.step >= int(self.max_steps))

    def _run_epoch(self, loader: Iterable[Any]) -> bool:
        """Train on every batch of ``loader``; True when ``max_steps`` ended the run."""
        sampler = getattr(loader, "sampler", None)
        if self.world > 1 and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(self.epoch)
        self.model.train()
        micro = 0
        losses: dict[str, torch.Tensor] = {}
        lr = 0.0
        for images, targets, _ in loader:
            images = images.to(self.device, non_blocking=True)
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
            images, targets = self._prepare(images, targets)
            lr = self._set_lr()
            if hasattr(self.detector.criterion, "clock"):  # own losses may ask how far the training is
                total = max(self.epochs * self.steps_per_epoch, 1)
                self.detector.criterion.clock = {"epoch": self.epoch, "step": self.step,
                                                 "progress": min(self.step / total, 1.0)}
            with autocast(self.device, self.amp_dtype):
                losses = self._losses(images, targets)
            self.scaler.scale(losses["loss"] / self.accumulate).backward()
            micro += 1
            if micro % self.accumulate:
                continue
            self._optimizer_step()
            if self._after_step(losses, lr):
                return True
        if micro % self.accumulate:
            # micro-batches left after the last full accumulation: step on their mean (otherwise their
            # gradients would leak into the next epoch, and an epoch with fewer batches than
            # `accumulate` would never step at all)
            self._optimizer_step(self.accumulate / (micro % self.accumulate))
            return self._after_step(losses, lr)
        return False

    def _save_epoch(self) -> None:
        """``last.pt`` after every epoch, ``epoch_<n>.pt`` every ``save_interval`` epochs."""
        self.save_checkpoint("last.pt")
        if self.save_interval and self.epoch % self.save_interval == 0:
            self.save_checkpoint(f"epoch_{self.epoch}.pt")

    def _save_best(self) -> None:
        self.save_checkpoint("best.pt")
        self.save_checkpoint("last.pt")  # written before this evaluation: resume needs the new best

"""Trainer: AMP, EMA, gradient accumulation, checkpoint / resume, DDP.

The recipe sets an *effective* batch size (``train.batch``). The per-device
batch (``train.device_batch``) and the number of accumulation steps are derived
from it and the number of processes, so the same recipe gives comparable
results on one small GPU and on a multi-GPU machine.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from cvlib.api import detector_from_recipe, load_pretrained
from cvlib.data.coco import COCODetection
from cvlib.data.loader import build_loader
from cvlib.data.transforms import (
    AugmentConfig,
    DETRAugmentConfig,
    DETRTrainTransform,
    MosaicDataset,
    RTMDetAugmentConfig,
    RTMDetTrainDataset,
    SegAugmentConfig,
    SegTrainTransform,
    TrainTransform,
    ValTransform,
)
from cvlib.detectors.base import InputSpec
from cvlib.engine import dist
from cvlib.engine.ema import ModelEMA
from cvlib.engine.evaluator import COCOEvaluator
from cvlib.engine.logger import MetricLogger, build_logger
from cvlib.engine.precision import autocast, resolve_amp
from cvlib.engine.schedule import WarmupConstant, WarmupCosine, WarmupFlatCosine, WarmupMultiStep
from cvlib.tasks import MaskStats, check_recipe, mask_messages, recipe_task


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_param_groups(model: nn.Module, weight_decay: float,
                       lr_mult: dict[int, float] | None = None) -> list[dict[str, Any]]:
    """No weight decay on normalisation layers and biases.

    ``lr_mult`` maps ``id(param)`` to a learning-rate multiplier; each group
    carries ``lr_mult`` (default 1.0), which the trainer applies on every step.
    """
    lr_mult = lr_mult or {}
    groups: dict[tuple[bool, float], list[nn.Parameter]] = {}
    for module in model.modules():
        for name, p in module.named_parameters(recurse=False):
            if not p.requires_grad:
                continue
            no_decay = isinstance(module, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)) or name == "bias"
            groups.setdefault((no_decay, lr_mult.get(id(p), 1.0)), []).append(p)
    return [{"params": ps, "weight_decay": 0.0 if nd else weight_decay, "lr_mult": m}
            for (nd, m), ps in sorted(groups.items())]


def node_group_lr_mult(detector: nn.Module, group_mult: dict[str, float]) -> dict[int, float]:
    """Learning-rate multipliers per graph node group (e.g. ``{"backbone": 0.1}``)."""
    if not group_mult:
        return {}
    graph = detector.model
    out: dict[int, float] = {}
    for node in graph.spec.nodes:
        if node.group in group_mult:
            for p in graph.nodes[node.id].parameters():
                out[id(p)] = float(group_mult[node.group])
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


def steps_per_epoch(n: int, device_batch: int, world: int, accumulate: int) -> int:
    """Optimizer steps in one epoch as the training loop runs it: the loader drops the last partial batch
    (when there is a full one), and the micro-batches left over after the last full accumulation still
    make a step."""
    per_rank = math.ceil(n / world)  # a DistributedSampler pads every rank to the same length
    batches = per_rank // device_batch if n >= device_batch else math.ceil(per_rank / device_batch)
    return max(1, math.ceil(batches / accumulate))


def build_optimizer(model: nn.Module, optim_cfg: dict[str, Any], effective_batch: int) -> torch.optim.Optimizer:
    """SGD or AdamW from a recipe's ``optim`` section. The learning rate scales with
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
    raise ValueError(f"unknown optimizer '{kind}'")


def build_lr_schedule(scfg: dict[str, Any], lr: float, epochs: int, steps_per_epoch: int, no_aug_epochs: int) -> Any:
    """Learning rate per optimizer step from a recipe's ``schedule`` section."""
    stype = scfg.get("type", "cosine")
    if stype == "cosine":
        return WarmupCosine(lr, epochs * steps_per_epoch, int(scfg.get("warmup_epochs", 5)) * steps_per_epoch,
                            no_aug_epochs * steps_per_epoch, float(scfg.get("min_lr_ratio", 0.05)))
    if stype == "constant":
        return WarmupConstant(lr, int(scfg.get("warmup_steps", 0)))
    if stype == "multistep":  # milestones in epochs
        return WarmupMultiStep(lr, [int(e) * steps_per_epoch for e in scfg.get("milestones", [])],
                               float(scfg.get("gamma", 0.1)), int(scfg.get("warmup_steps", 0)),
                               float(scfg.get("warmup_factor", 0.001)))
    if stype == "flat_cosine":  # flat_epochs: where the cosine decay starts
        flat = int(scfg.get("flat_epochs", epochs // 2)) * steps_per_epoch
        return WarmupFlatCosine(lr, epochs * steps_per_epoch, flat, int(scfg.get("warmup_steps", 0)),
                                float(scfg.get("warmup_factor", 1e-5)), float(scfg.get("min_lr_ratio", 0.05)))
    raise ValueError(f"unknown schedule type '{stype}' (expected 'cosine', 'constant', 'multistep' or 'flat_cosine')")


class Trainer:
    def __init__(self, recipe: dict[str, Any], work_dir: str | Path, device: str | None = None,
                 resume: str | Path | None = None, logger: MetricLogger | None = None) -> None:
        self.recipe = recipe
        self.work_dir = Path(work_dir)
        self.rank, local_rank = dist.init_from_env()
        self.world = dist.world_size()
        if device is None:
            device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        tcfg = recipe.get("train", {})
        self.seed = int(tcfg.get("seed", 0))
        seed_everything(self.seed + self.rank)

        # data
        dcfg = recipe["data"]
        self.img_size = dcfg.get("img_size", 640)
        size = (self.img_size, self.img_size) if isinstance(self.img_size, int) else tuple(self.img_size)
        acfg = dict(recipe.get("augment") or {})
        pipeline = acfg.pop("pipeline", "yolox")
        resize = (recipe.get("input") or {}).get("resize", "letterbox")
        pad = InputSpec.from_cfg(recipe.get("input")).resize_pad_value()
        self.task = recipe_task(recipe)
        errors, _ = check_recipe(recipe, "train", scan_data=False)
        if errors:
            raise ValueError("; ".join(errors))
        self.train_set = COCODetection(dcfg["train"]["ann_file"], dcfg["train"]["img_dir"],
                                       with_masks=self.task.needs_masks)
        if self.task.needs_masks:
            self._check_masks(val_cfg=dcfg.get("val"))
        if pipeline == "seg":
            self.aug = AugmentConfig(mosaic_prob=0.0, mixup_prob=0.0)
            post = SegTrainTransform(size, SegAugmentConfig.from_cfg(acfg), resize, pad)
            self.train_data = MosaicDataset(self.train_set, size, self.aug, post)
        elif pipeline == "yolox":
            self.aug = AugmentConfig.from_cfg(acfg)
            post: Any = TrainTransform(size, self.aug, resize, pad)
        elif pipeline == "detr":
            self.aug = AugmentConfig(mosaic_prob=0.0, mixup_prob=0.0)
            post = DETRTrainTransform(size, DETRAugmentConfig.from_cfg(acfg), resize)
        elif pipeline != "rtmdet":
            raise ValueError(f"unknown augment pipeline '{pipeline}' (expected 'yolox', 'detr', 'rtmdet' or 'seg')")
        if pipeline == "seg":
            pass
        elif pipeline == "rtmdet":
            raug = RTMDetAugmentConfig.from_cfg(acfg)
            self.aug = AugmentConfig(mosaic_prob=raug.mosaic_prob, mixup_prob=raug.mixup_prob)
            self.train_data: Any = RTMDetTrainDataset(self.train_set, size, raug)
        else:
            self.train_data = MosaicDataset(self.train_set, size, self.aug, post)
        self.multi_scale = [int(v) for v in tcfg.get("multi_scale") or []]
        self.multi_scale_mode = str(tcfg.get("multi_scale_mode", "nearest"))
        self.multi_scale_interval = max(1, int(tcfg.get("multi_scale_interval", 1)))  # optimizer steps per size
        self._scale_size: int | None = None
        self._scale_step = -1
        val_cfg = dcfg.get("val")
        self.val_set = (COCODetection(val_cfg["ann_file"], val_cfg["img_dir"], ValTransform(size, resize, pad))
                        if val_cfg else None)
        if recipe.get("num_classes") is None:
            recipe["num_classes"] = self.train_set.num_classes
        elif int(recipe["num_classes"]) != self.train_set.num_classes:
            raise ValueError(f"recipe num_classes={recipe['num_classes']} but the training set has "
                             f"{self.train_set.num_classes} categories; fix num_classes or the dataset")
        self.num_workers = int(dcfg.get("num_workers", 2))

        # batch plan
        self.total_batch = int(tcfg.get("batch", 16))
        self.device_batch, self.accumulate = plan_batches(self.total_batch, tcfg.get("device_batch"), self.world)
        self.effective_batch = self.device_batch * self.world * self.accumulate

        # model
        self.detector = detector_from_recipe(recipe).to(self.device)
        if recipe.get("pretrained") and resume is None:
            report = load_pretrained(self.detector, recipe["pretrained"])
            self._print(f"pretrained: {report.summary()}")
        self.frozen_nodes = freeze_nodes(self.detector, tcfg.get("freeze_nodes") or [])
        if pipeline == "seg":  # mask targets are made at the model's prototype stride
            strides = [m.proto_stride for m in self.detector.modules() if hasattr(m, "proto_stride")]
            if not strides:
                raise ValueError("augment pipeline 'seg' needs a model with a mask branch (MaskProto + YOLOXSegHead)")
            self.train_data.post.mask_stride = int(strides[0])
        self.model: nn.Module = self.detector
        if self.world > 1:
            # DETR heads skip their denoising embedding on batches without objects
            self.model = DDP(self.detector, device_ids=[self.device.index] if self.device.type == "cuda" else None,
                             find_unused_parameters=bool(tcfg.get("find_unused_parameters", False)))

        # optimisation
        self.optimizer = build_optimizer(self.detector, recipe.get("optim", {}), self.effective_batch)
        lr = self.optimizer.defaults["lr"]
        scfg = recipe.get("schedule", {})
        self.epochs = int(scfg.get("epochs", 300))
        self.no_aug_epochs = int(scfg.get("no_aug_epochs", 15))
        self.steps_per_epoch = steps_per_epoch(len(self.train_data), self.device_batch, self.world, self.accumulate)
        self.lr_schedule = build_lr_schedule(scfg, lr, self.epochs, self.steps_per_epoch, self.no_aug_epochs)

        self.amp_dtype = resolve_amp(str(tcfg.get("amp", "auto")), self.device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)
        self.ema = (ModelEMA(self.detector, float(tcfg.get("ema_decay", 0.9999)), float(tcfg.get("ema_ramp", 2000)))
                    if tcfg.get("ema", True) else None)
        # DETR-style two-stage schedule: at the first no-aug epoch, optionally restart from the best
        # checkpoint so far and switch the EMA decay (D-FINE's "stop_epoch" policy)
        self.ema_restart_decay = tcfg.get("ema_restart_decay")
        self.no_aug_reload_best = bool(tcfg.get("no_aug_reload_best", False))
        self.multi_scale_in_no_aug = bool(tcfg.get("multi_scale_in_no_aug", True))
        self.clip_grad = tcfg.get("clip_grad")
        self.eval_interval = int(tcfg.get("eval_interval", 10))
        self.save_interval = int(tcfg.get("save_interval", 10))
        self.log_interval = int(tcfg.get("log_interval", 20))
        self.max_steps = tcfg.get("max_steps")  # cap optimizer steps (smoke tests)

        self.epoch = 0
        self.step = 0
        self.best_ap = -1.0
        if resume is not None:
            self.load_checkpoint(resume)
        self.logger = logger or (build_logger(self.work_dir, bool(tcfg.get("tensorboard", True)))
                                 if dist.is_main() else None)
        if dist.is_main():
            self._write_run_info(resume)

    def _check_masks(self, val_cfg: dict[str, Any] | None) -> None:
        """Instance segmentation: refuse training data without polygons, warn about box-only instances."""
        n = sum(len(t[1]) for t in self.train_set._targets)
        with_mask = sum(sum(1 for parts in t[2] if parts) for t in self.train_set._targets)
        examples = tuple(im["file_name"] for im, t in zip(self.train_set.images, self.train_set._targets)
                         if any(not parts for parts in t[2]))[:5]
        errors, warnings = mask_messages(MaskStats(n, with_mask, examples), "train")
        if errors:
            raise ValueError("; ".join(errors))
        if val_cfg:
            warnings += check_recipe({**self.recipe, "data": {"val": val_cfg}}, "eval", scan_limit=None)[1]
        for w in warnings:
            self._print(f"WARNING: {w}")

    # ------------------------------------------------------------------ utils
    def _write_run_info(self, resume: str | Path | None) -> None:
        """Record provenance (git commit, recipe hash, hardware, versions, seed) next to the run."""
        import json

        import yaml

        from cvlib.engine.provenance import provenance

        self.work_dir.mkdir(parents=True, exist_ok=True)
        info = provenance(self.recipe, seed=self.seed)
        info.update({"world_size": self.world, "device": str(self.device), "effective_batch": self.effective_batch,
                     "device_batch": self.device_batch, "accumulate": self.accumulate,
                     "amp": str(self.amp_dtype), "resumed_from": str(resume) if resume else None})
        name = "run_info.json" if resume is None else f"run_info_resume_{self.epoch}.json"
        (self.work_dir / name).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        (self.work_dir / "recipe.yaml").write_text(yaml.safe_dump(self.recipe, sort_keys=False), encoding="utf-8")

    def _print(self, msg: str) -> None:
        if dist.is_main():
            print(msg, flush=True)

    def _train_loader(self):
        return build_loader(self.train_data, self.device_batch, shuffle=True, num_workers=self.num_workers,
                            distributed=self.world > 1, drop_last=len(self.train_data) >= self.device_batch,
                            seed=self.seed + self.epoch)

    def _set_lr(self) -> float:
        lr = self.lr_schedule(self.step)
        for g in self.optimizer.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        return lr

    def _rescale_batch(self, images: torch.Tensor,
                       targets: list[dict[str, torch.Tensor]]) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        """Batch-level multi-scale training: resize the whole batch to a random square size."""
        new_step = self.step != self._scale_step
        if self._scale_size is None or (new_step and self.step % self.multi_scale_interval == 0):
            self._scale_size = random.choice(self.multi_scale)
        self._scale_step = self.step
        size = self._scale_size
        h, w = images.shape[-2:]
        if (h, w) == (size, size):
            return images, targets
        kw = {} if self.multi_scale_mode == "nearest" else {"align_corners": False}
        images = F.interpolate(images, size=(size, size), mode=self.multi_scale_mode, **kw)
        scale = torch.tensor([size / w, size / h, size / w, size / h], device=images.device)
        return images, [{**t, "boxes": t["boxes"] * scale} for t in targets]

    def eval_model(self) -> nn.Module:
        return self.ema.ema if self.ema else self.detector

    # ------------------------------------------------------------------ checkpoint
    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "model": self.detector.state_dict(),
            "ema": self.ema.ema.state_dict() if self.ema else None,
            "ema_updates": self.ema.updates if self.ema else 0,
            "ema_decay": self.ema.decay if self.ema else None,
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epoch": self.epoch,
            "step": self.step,
            "best_ap": self.best_ap,
            "rng": {
                "torch": torch.get_rng_state(),
                "numpy": [int(x) for x in np.random.get_state()[1]],
                "python": random.getstate()[1],
            },
        }

    def save_checkpoint(self, name: str) -> Path | None:
        if not dist.is_main():
            return None
        self.work_dir.mkdir(parents=True, exist_ok=True)
        path = self.work_dir / name
        tmp = path.with_suffix(".tmp")
        torch.save(self.checkpoint_state(), tmp)
        tmp.replace(path)
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.detector.load_state_dict(ckpt["model"])
        if self.ema and ckpt.get("ema") is not None:
            self.ema.ema.load_state_dict(ckpt["ema"])
            self.ema.updates = int(ckpt.get("ema_updates", 0))
            if ckpt.get("ema_decay") is not None:
                self.ema.decay = float(ckpt["ema_decay"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.epoch = int(ckpt["epoch"])
        self.step = int(ckpt["step"])
        self.best_ap = float(ckpt.get("best_ap", -1.0))
        rng = ckpt.get("rng") or {}
        if "torch" in rng:
            torch.set_rng_state(rng["torch"])
        if "numpy" in rng:
            np.random.seed(None)
            st = np.random.get_state()
            np.random.set_state((st[0], np.asarray(rng["numpy"], dtype=np.uint32), 624, 0, 0.0))
        if "python" in rng:
            random.setstate((3, tuple(rng["python"]), None))
        self._print(f"resumed from {path} at epoch {self.epoch}, step {self.step}")

    # ------------------------------------------------------------------ loop
    def evaluate(self) -> dict[str, float]:
        if self.val_set is None:
            return {}
        loader = build_loader(self.val_set, self.device_batch, shuffle=False, num_workers=self.num_workers,
                              distributed=self.world > 1)
        self.evaluator = COCOEvaluator(self.val_set.ann_file.as_posix(), self.val_set.cat_ids, self.task.iou_types)
        return self.evaluator.evaluate(self.eval_model(), loader, self.device, self.amp_dtype)

    def _save_errors(self) -> None:
        """Error breakdown of the final evaluation, as errors.json (shown on the experiment page)."""
        from cvlib.engine.errors import format_table

        try:
            res = self.evaluator.errors()
        except Exception as exc:  # noqa: BLE001  (a report must not fail a finished training)
            self._print(f"error breakdown skipped: {exc}")
            return
        (self.work_dir / "errors.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        self._print(format_table(res))

    def _no_aug_phase(self) -> bool:
        return self.epoch >= self.epochs - self.no_aug_epochs

    def _enter_no_aug_phase(self) -> None:
        """Called once, at the start of the first no-augmentation epoch."""
        best = self.work_dir / "best.pt"
        if self.no_aug_reload_best and best.exists():
            ckpt = torch.load(best, map_location="cpu", weights_only=True)
            self.detector.load_state_dict(ckpt["model"])
            if self.ema and ckpt.get("ema") is not None:
                self.ema.ema.load_state_dict(ckpt["ema"])
            self._print(f"no-aug phase: restarted from {best} (AP {ckpt.get('best_ap', float('nan')):.4f})")
        if self.ema and self.ema_restart_decay is not None:
            self.ema.decay = float(self.ema_restart_decay)
            self._print(f"no-aug phase: EMA decay {self.ema.decay}")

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
                vals["progress"] = min(self.step / (self.epochs * self.steps_per_epoch), 1.0)
                self.logger.log(self.step, vals, "train")
            self._print(f"epoch {self.epoch + 1}/{self.epochs} step {self.step} "
                        + " ".join(f"{k}={v:.4g}" for k, v in vals.items()))
        return bool(self.max_steps and self.step >= int(self.max_steps))

    def train(self) -> dict[str, float]:
        self._print(f"device={self.device} world={self.world} batch: effective={self.effective_batch} "
                    f"(device {self.device_batch} x {self.world} proc x accumulate {self.accumulate}) "
                    f"amp={self.amp_dtype} steps/epoch={self.steps_per_epoch}")
        last_metrics: dict[str, float] = {}
        stop = False
        while self.epoch < self.epochs and not stop:
            no_aug = self._no_aug_phase()
            if no_aug and self.no_aug_epochs > 0 and self.epoch == self.epochs - self.no_aug_epochs:
                self._enter_no_aug_phase()
            self.train_data.enable_mosaic = not no_aug
            if hasattr(self.train_data.post, "strong"):  # DETR pipeline: photometric / zoom-out / IoU crop
                self.train_data.post.strong = not no_aug
            loader = self._train_loader()  # rebuilt each epoch so worker processes see the augmentation phase
            if self.world > 1 and hasattr(loader.sampler, "set_epoch"):
                loader.sampler.set_epoch(self.epoch)
            self.model.train()
            t0 = time.time()
            micro = 0
            for images, targets, _ in loader:
                images = images.to(self.device, non_blocking=True)
                targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                if self.multi_scale and (self.multi_scale_in_no_aug or not no_aug):
                    images, targets = self._rescale_batch(images, targets)
                lr = self._set_lr()
                with autocast(self.device, self.amp_dtype):
                    losses = self.model(images, targets, use_l1=no_aug)
                loss = losses["loss"] / self.accumulate
                self.scaler.scale(loss).backward()
                micro += 1
                if micro % self.accumulate != 0:
                    continue
                self._optimizer_step()
                if self._after_step(losses, lr):
                    stop = True
                    break
            if micro % self.accumulate and not stop:
                # micro-batches left after the last full accumulation: step on their mean (otherwise their
                # gradients would leak into the next epoch, and an epoch with fewer batches than
                # `accumulate` would never step at all)
                self._optimizer_step(self.accumulate / (micro % self.accumulate))
                stop = self._after_step(losses, lr)
            self.epoch += 1
            self._print(f"epoch {self.epoch} done in {time.time() - t0:.1f}s")
            self.save_checkpoint("last.pt")
            if self.save_interval and self.epoch % self.save_interval == 0:
                self.save_checkpoint(f"epoch_{self.epoch}.pt")
            if self.val_set is not None and (self.epoch % self.eval_interval == 0 or self.epoch == self.epochs or stop):
                metrics = self.evaluate()
                if dist.is_main() and metrics:
                    summary = metrics.pop("_summary", "")
                    last_metrics = metrics
                    if self.logger:
                        self.logger.log(self.step, metrics, "val")
                    line = f"val box AP={metrics['AP']:.4f} AP50={metrics['AP50']:.4f}"
                    if "mask_AP" in metrics:
                        line += f" | mask AP={metrics['mask_AP']:.4f} AP50={metrics['mask_AP50']:.4f}"
                    self._print(f"{line}\n{summary}")
                    primary = metrics[self.task.primary_metric]
                    if primary > self.best_ap:  # best.pt by the task's primary metric (mask_AP for segmentation)
                        self.best_ap = primary
                        self.save_checkpoint("best.pt")
                        self.save_checkpoint("last.pt")  # written before this evaluation: resume needs the new best
                    if self.epoch == self.epochs or stop:
                        self._save_errors()
        if self.logger:
            self.logger.close()
        return last_metrics

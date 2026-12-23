"""Detection and instance segmentation trainer: AMP, EMA, gradient accumulation, checkpoint / resume, DDP.

The recipe sets an *effective* batch size (``train.batch``). The per-device
batch (``train.device_batch``) and the number of accumulation steps are derived
from it and the number of processes, so the same recipe gives comparable
results on one small GPU and on a multi-GPU machine.
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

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
from cvlib.engine.base import BaseTrainer, seed_everything
from cvlib.engine.ema import ModelEMA
from cvlib.engine.evaluator import COCOEvaluator
from cvlib.engine.logger import MetricLogger
from cvlib.tasks import MaskStats, check_recipe, mask_messages, recipe_task


class Trainer(BaseTrainer):
    def __init__(self, recipe: dict[str, Any], work_dir: str | Path, device: str | None = None,
                 resume: str | Path | None = None, logger: MetricLogger | None = None) -> None:
        self._open_run(recipe, work_dir, device)
        tcfg = recipe.get("train") or {}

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
        self.train_data = self._augmented(pipeline, acfg, size, resize, pad)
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

        # model (DETR heads skip their denoising embedding on batches without objects: find_unused_parameters)
        self._build_model(16, resume, bool(tcfg.get("find_unused_parameters", False)))
        if pipeline == "seg":  # mask targets are made at the model's prototype stride
            strides = [m.proto_stride for m in self.detector.modules() if hasattr(m, "proto_stride")]
            if not strides:
                raise ValueError("augment pipeline 'seg' needs a model with a mask branch "
                                 "(MaskProto + YOLOXSegHead, or MaskRCNNHead)")
            self.train_data.post.mask_stride = int(strides[0])

        # optimisation
        scfg = recipe.get("schedule") or {}
        self.no_aug_epochs = int(scfg.get("no_aug_epochs", 15))
        ema = (ModelEMA(self.detector, float(tcfg.get("ema_decay", 0.9999)), float(tcfg.get("ema_ramp", 2000)))
               if tcfg.get("ema", True) else None)
        self._build_training(len(self.train_data), scfg, 300, self.no_aug_epochs, ema, eval_interval=10,
                             save_interval=10)
        # DETR-style two-stage schedule: at the first no-aug epoch, optionally restart from the best
        # checkpoint so far and switch the EMA decay (D-FINE's "stop_epoch" policy)
        self.ema_restart_decay = tcfg.get("ema_restart_decay")
        self.no_aug_reload_best = bool(tcfg.get("no_aug_reload_best", False))
        self.multi_scale_in_no_aug = bool(tcfg.get("multi_scale_in_no_aug", True))
        self.best_ap = -1.0
        self._start(resume, logger)

    def _augmented(self, pipeline: str, acfg: dict[str, Any], size: tuple[int, int], resize: str,
                   pad: Any) -> MosaicDataset:
        """The training set behind the recipe's ``augment.pipeline``."""
        if pipeline == "rtmdet":
            return RTMDetTrainDataset(self.train_set, size, RTMDetAugmentConfig.from_cfg(acfg))
        aug, post = AugmentConfig(mosaic_prob=0.0, mixup_prob=0.0), None
        if pipeline == "yolox":
            aug = AugmentConfig.from_cfg(acfg)
            post = TrainTransform(size, aug, resize, pad)
        elif pipeline == "detr":
            post = DETRTrainTransform(size, DETRAugmentConfig.from_cfg(acfg), resize)
        elif pipeline == "seg":
            post = SegTrainTransform(size, SegAugmentConfig.from_cfg(acfg), resize, pad)
        else:
            raise ValueError(f"unknown augment pipeline '{pipeline}' (expected 'yolox', 'detr', 'rtmdet' or 'seg')")
        return MosaicDataset(self.train_set, size, aug, post)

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
    def _train_loader(self):
        return build_loader(self.train_data, self.device_batch, shuffle=True, num_workers=self.num_workers,
                            distributed=self.world > 1, drop_last=self.drop_last,
                            seed=self.seed + self.epoch)

    def _prepare(self, images: torch.Tensor,
                 targets: list[dict[str, torch.Tensor]]) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        if self.multi_scale and (self.multi_scale_in_no_aug or not self._no_aug_phase()):
            return self._rescale_batch(images, targets)
        return images, targets

    def _losses(self, images: torch.Tensor, targets: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return self.model(images, targets, use_l1=self._no_aug_phase())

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

    # ------------------------------------------------------------------ checkpoint
    def checkpoint_state(self) -> dict[str, Any]:
        _, keys, pos, has_gauss, gauss = np.random.get_state()
        return {
            **super().checkpoint_state(),
            "ema_decay": self.ema.decay if self.ema else None,
            "best_ap": self.best_ap,
            "rng": {
                "torch": torch.get_rng_state(),
                "numpy": [int(x) for x in keys],
                "numpy_pos": [int(pos), int(has_gauss), float(gauss)],
                "python": random.getstate()[1],
            },
        }

    def _restore(self, ckpt: dict[str, Any], name: str) -> None:
        super()._restore(ckpt, name)
        if self.ema and ckpt.get("ema_decay") is not None:
            self.ema.decay = float(ckpt["ema_decay"])
        self.best_ap = float(ckpt.get("best_ap", -1.0))
        rng = ckpt.get("rng") or {}
        if self.rank > 0:  # the state is rank 0's: the other processes must not repeat its augmentations
            seed_everything(self.seed + self.rank + self.world * self.epoch)
            return
        if "torch" in rng:
            torch.set_rng_state(rng["torch"])
        if "numpy" in rng:  # checkpoints written before numpy_pos existed: start of the state's next block
            pos, has_gauss, gauss = rng.get("numpy_pos", (624, 0, 0.0))
            np.random.set_state(("MT19937", np.asarray(rng["numpy"], dtype=np.uint32), pos, has_gauss, gauss))
        if "python" in rng:
            random.setstate((3, tuple(rng["python"]), None))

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
        from cvlib.engine.report import write_json_atomic

        try:
            res = self.evaluator.errors()
        except Exception as exc:  # noqa: BLE001  (a report must not fail a finished training)
            self._print(f"error breakdown skipped: {exc}")
            return
        write_json_atomic(self.work_dir / "errors.json", res, indent=2)
        self._print(format_table(res))

    def _no_aug_phase(self) -> bool:
        return self.epoch >= self.epochs - self.no_aug_epochs

    def _enter_no_aug_phase(self) -> None:
        """Called once, at the start of the first no-augmentation epoch."""
        best = self.work_dir / "best.pt"
        # rank 0 decides: only it tracks best_ap, so a best.pt left by an earlier run in this folder is not
        # taken for this run's, and the exchange makes the other ranks wait until the file is written
        if self.no_aug_reload_best and dist.all_gather_objects(self.best_ap >= 0 and best.exists())[0]:
            ckpt = torch.load(best, map_location="cpu", weights_only=True)
            self.detector.load_state_dict(ckpt["model"])
            if self.ema and ckpt.get("ema") is not None:
                self.ema.ema.load_state_dict(ckpt["ema"])
            self._print(f"no-aug phase: restarted from {best} (AP {ckpt.get('best_ap', float('nan')):.4f})")
        if self.ema and self.ema_restart_decay is not None:
            self.ema.decay = float(self.ema_restart_decay)
            self._print(f"no-aug phase: EMA decay {self.ema.decay}")

    def train(self) -> dict[str, float]:
        self._print(self._describe_run())
        last_metrics: dict[str, float] = {}
        stop = False
        while self.epoch < self.epochs and not stop:
            no_aug = self._no_aug_phase()
            if no_aug and self.no_aug_epochs > 0 and self.epoch == self.epochs - self.no_aug_epochs:
                self._enter_no_aug_phase()
            self.train_data.enable_mosaic = not no_aug
            if hasattr(self.train_data.post, "strong"):  # DETR pipeline: photometric / zoom-out / IoU crop
                self.train_data.post.strong = not no_aug
            t0 = time.time()
            stop = self._run_epoch(self._train_loader())  # a new loader, so workers see the augmentation phase
            self.epoch += 1
            self._print(f"epoch {self.epoch} done in {time.time() - t0:.1f}s")
            self._save_epoch()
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
                        self._save_best()
                    if self.epoch == self.epochs or stop:
                        self._save_errors()
        if self.logger:
            self.logger.close()
        return last_metrics

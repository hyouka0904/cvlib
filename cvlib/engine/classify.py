"""Image classification: training, evaluation and the metrics report.

**Metrics** (validation): ``val_loss`` (cross-entropy without label smoothing), ``top1``, ``top5`` (more than
five classes only), ``macro_f1`` (mean F1 over the classes that occur in the ground truth or the
predictions), and per class precision, recall, F1 and support, plus the confusion matrix
(rows: true class, columns: predicted class, in model output order).

**best.pt** follows ``top1``; on a tie the lower ``val_loss`` wins.

The work directory gets the same files as a detection run (``metrics.jsonl``, ``last.pt``, ``best.pt``,
``run_info.json``, ``recipe.yaml``) plus ``classification.json``: the last evaluation's report with every
validation image's prediction, used by the experiment page's confusion matrix and misclassified list.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from cvlib.api import detector_from_recipe, load_pretrained
from cvlib.data.classification import (
    ClassMapError,
    ClsTrainTransform,
    ClsValTransform,
    build_dataset,
    build_loader,
    check_class_map,
    cls_resize,
    describe,
)
from cvlib.engine import dist
from cvlib.engine.ema import ModelEMA
from cvlib.engine.logger import MetricLogger, build_logger
from cvlib.engine.precision import autocast, resolve_amp
from cvlib.engine.report import write_json_atomic
from cvlib.engine.trainer import (
    build_lr_schedule,
    build_optimizer,
    freeze_nodes,
    plan_batches,
    seed_everything,
    steps_per_epoch,
)
from cvlib.tasks import check_recipe

REPORT_NAME = "classification.json"


# ---------------------------------------------------------------------------- metrics


def confusion_matrix(labels: np.ndarray, preds: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), np.int64)
    np.add.at(cm, (labels, preds), 1)
    return cm


def metrics_from_confusion(cm: np.ndarray) -> dict[str, Any]:
    """Top-1 accuracy, macro F1 and per-class precision / recall / F1 / support from a confusion matrix."""
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    predicted = cm.sum(0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    present = (support > 0) | (predicted > 0)
    total = cm.sum()
    return {
        "top1": float(tp.sum() / total) if total else 0.0,
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist(),
        "support": support.astype(int).tolist(), "predicted": predicted.astype(int).tolist(),
    }


def classification_report(labels: np.ndarray, probs: np.ndarray, classes: list[dict[str, Any]],
                          loss: float | None = None, samples: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Metrics and the full report of one evaluation. ``labels`` ``[N]``, ``probs`` ``[N, C]``."""
    n_cls = len(classes)
    if len(labels) == 0:
        raise ValueError("no labelled images to evaluate")
    if probs.ndim != 2 or probs.shape[1] != n_cls:
        raise ValueError(f"the model gives {probs.shape[-1]} classes but the class map has {n_cls}")
    preds = probs.argmax(1) if len(probs) else np.zeros(0, np.int64)
    cm = confusion_matrix(labels, preds, n_cls)
    m = metrics_from_confusion(cm)
    metrics = {"top1": m["top1"], "macro_f1": m["macro_f1"]}
    if n_cls > 5 and len(probs):
        top5 = np.argsort(-probs, 1)[:, :5]
        metrics["top5"] = float((top5 == labels[:, None]).any(1).mean())
    if loss is not None:
        metrics["val_loss"] = float(loss)
    per_class = [{"index": i, "id": c["id"], "name": c["name"], "support": m["support"][i],
                  "predicted": m["predicted"][i], "precision": m["precision"][i], "recall": m["recall"][i],
                  "f1": m["f1"][i]} for i, c in enumerate(classes)]
    predictions = []
    for k, (lab, p) in enumerate(zip(labels.tolist(), probs)):
        top = np.argsort(-p)[:3]
        rec = {"index": k, "true": int(lab), "pred": int(top[0]), "score": round(float(p[top[0]]), 5),
               "true_score": round(float(p[lab]), 5),
               "top": [[int(i), round(float(p[i]), 5)] for i in top]}
        if samples:
            rec.update(samples[k])
        predictions.append(rec)
    return {"task": "classify", "classes": classes, "metrics": metrics, "per_class": per_class,
            "confusion": cm.tolist(), "num_samples": int(len(labels)), "predictions": predictions,
            "best_metric": "top1"}


@torch.no_grad()
def predict_dataset(model: nn.Module, loader: Any, device: torch.device,
                    amp_dtype: torch.dtype | None = None) -> tuple[np.ndarray, np.ndarray, float, list[dict]]:
    """``(labels [N], probs [N, C], mean loss, sample info)`` over a loader, gathered from every rank."""
    model.eval()
    labels, probs, samples = [], [], []
    loss_sum, n = 0.0, 0
    for images, targets, metas in loader:
        images = images.to(device, non_blocking=True)
        with autocast(device, amp_dtype):
            logits = model(images)
        logits = logits.float()
        y = torch.cat([t["labels"] for t in targets]).to(device)
        loss_sum += float(F.cross_entropy(logits, y, reduction="sum"))
        n += len(y)
        labels.append(y.cpu())
        probs.append(F.softmax(logits, 1).cpu())
        samples += [{"image_id": m.get("image_id"), "file": m.get("file")} for m in metas]
    lab = torch.cat(labels).numpy() if labels else np.zeros(0, np.int64)
    pr = torch.cat(probs).numpy() if probs else np.zeros((0, 0), np.float32)
    if dist.world_size() > 1:
        parts = dist.all_gather_objects((lab, pr, loss_sum, n, samples))
        seen: set[Any] = set()
        keep_l, keep_p, keep_s = [], [], []
        for pl, pp, _, _, ps in parts:  # a DistributedSampler repeats images to even out the ranks
            for i, s in enumerate(ps):
                if s["image_id"] in seen:
                    continue
                seen.add(s["image_id"])
                keep_l.append(pl[i])
                keep_p.append(pp[i])
                keep_s.append(s)
        lab, pr, samples = np.asarray(keep_l, np.int64), np.asarray(keep_p, np.float32), keep_s
        loss_sum, n = sum(p[2] for p in parts), sum(p[3] for p in parts)
    return lab, pr, loss_sum / max(n, 1), samples


def evaluate_classifier(model: nn.Module, loader: Any, device: torch.device, classes: list[dict[str, Any]],
                        amp_dtype: torch.dtype | None = None) -> dict[str, Any]:
    labels, probs, loss, samples = predict_dataset(model, loader, device, amp_dtype)
    return classification_report(labels, probs, classes, loss, samples)


def format_report(report: dict[str, Any]) -> str:
    m = report["metrics"]
    lines = [f"top1={m['top1']:.4f} macro_f1={m['macro_f1']:.4f}"
             + (f" top5={m['top5']:.4f}" if "top5" in m else "")
             + (f" val_loss={m['val_loss']:.4f}" if "val_loss" in m else ""),
             f"{'class':<20}{'support':>8}{'prec':>8}{'recall':>8}{'f1':>8}"]
    for c in report["per_class"]:
        lines.append(f"{c['name'][:19]:<20}{c['support']:>8}{c['precision']:>8.3f}{c['recall']:>8.3f}{c['f1']:>8.3f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------- training


class ClassificationTrainer:
    """Single-label classification training: AMP, EMA, gradient accumulation, resume, DDP (Linux).

    Shares the recipe keys of the detection trainer (``train``, ``optim``, ``schedule``, ``data``); the
    augmentation is ``augment: {pipeline: classify, scale, ratio, hflip, vflip, hsv}``.

    Other dense / image-level tasks reuse the loop by overriding :meth:`_setup_data`, :meth:`evaluate`,
    :meth:`_format` and the class attributes (:class:`cvlib.engine.segment.SegmentationTrainer`)."""

    TASK = "classify"
    REPORT = REPORT_NAME
    BEST_METRIC = "top1"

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
        errors, _ = check_recipe(recipe, "train", scan_data=False)
        if errors:
            raise ValueError("; ".join(errors))

        self._setup_data(recipe)
        dcfg = recipe["data"]
        self.num_workers = int(dcfg.get("num_workers", 2))
        self._setup_training(recipe, tcfg, resume, logger)

    def _setup_data(self, recipe: dict[str, Any]) -> None:
        """Build ``train_set`` / ``val_set`` / ``classes`` and set ``num_classes`` / ``classes`` in the recipe."""
        dcfg = recipe["data"]
        size = dcfg.get("img_size", 224)
        resize = cls_resize(recipe)
        self.train_set = build_dataset(dcfg["train"], ClsTrainTransform.from_cfg(size, recipe.get("augment")))
        self.classes = self.train_set.classes
        self.val_set = build_dataset(dcfg["val"], ClsValTransform(size, resize)) if dcfg.get("val") else None
        if self.val_set is not None:
            check_class_map(self.classes, self.val_set.classes, "the training set", "the validation set")
        if len(self.classes) < 2:
            raise ValueError(f"a classifier needs at least two classes; the training set has {len(self.classes)} "
                             f"[{describe(self.classes)}]")
        if recipe.get("classes"):
            check_class_map(recipe["classes"], self.classes, "the recipe's classes", "the training set")
        if recipe.get("num_classes") is None:
            recipe["num_classes"] = len(self.classes)
        elif int(recipe["num_classes"]) != len(self.classes):
            raise ValueError(f"recipe num_classes={recipe['num_classes']} but the training set has {len(self.classes)} "
                             f"classes [{describe(self.classes)}]; fix num_classes or the dataset")
        recipe["classes"] = self.classes
        recipe["class_names"] = [c["name"] for c in self.classes]
        if len(self.train_set) == 0:
            raise ValueError(f"the training set has no labelled images (left out: {self.train_set.skipped})")
        if self.val_set is not None and len(self.val_set) == 0:  # found now, not after the first epoch
            raise ValueError(f"the validation set has no labelled images (left out: {self.val_set.skipped}); "
                             "give it images or remove data.val")
        for split, ds in (("train", self.train_set), ("val", self.val_set)):
            if ds is not None and any(ds.skipped.values()):
                self._print(f"WARNING: {split}: left out {ds.skipped['unlabeled']} images without a class and "
                            f"{ds.skipped['multiple']} with several classes")

    def _setup_training(self, recipe: dict[str, Any], tcfg: dict[str, Any], resume: str | Path | None,
                        logger: MetricLogger | None) -> None:
        self.total_batch = int(tcfg.get("batch", 64))
        self.device_batch, self.accumulate = plan_batches(self.total_batch, tcfg.get("device_batch"), self.world)
        self.effective_batch = self.device_batch * self.world * self.accumulate

        self.detector = detector_from_recipe(recipe).to(self.device)
        if recipe.get("pretrained") and resume is None:
            self._print(f"pretrained: {load_pretrained(self.detector, recipe['pretrained']).summary()}")
        self.frozen_nodes = freeze_nodes(self.detector, tcfg.get("freeze_nodes") or [])
        self.model: nn.Module = self.detector
        if self.world > 1:
            self.model = DDP(self.detector, device_ids=[self.device.index] if self.device.type == "cuda" else None)

        self.optimizer = build_optimizer(self.detector, recipe.get("optim", {}), self.effective_batch)
        scfg = recipe.get("schedule", {})
        self.epochs = int(scfg.get("epochs", 100))
        self.steps_per_epoch = steps_per_epoch(len(self.train_set), self.device_batch, self.world, self.accumulate)
        self.lr_schedule = build_lr_schedule({"warmup_epochs": 1, **scfg}, self.optimizer.defaults["lr"],
                                             self.epochs, self.steps_per_epoch, 0)
        self.amp_dtype = resolve_amp(str(tcfg.get("amp", "auto")), self.device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)
        self.ema = (ModelEMA(self.detector, float(tcfg.get("ema_decay", 0.9998)), float(tcfg.get("ema_ramp", 500)))
                    if tcfg.get("ema", False) else None)
        self.clip_grad = tcfg.get("clip_grad")
        self.eval_interval = int(tcfg.get("eval_interval", 1))
        self.save_interval = int(tcfg.get("save_interval", 0))
        self.log_interval = int(tcfg.get("log_interval", 20))
        self.max_steps = tcfg.get("max_steps")

        self.epoch = 0
        self.step = 0
        self.best = (-1.0, float("inf"))  # (best metric, val_loss)
        self.best_epoch: int | None = None
        if resume is not None:
            self.load_checkpoint(resume)
        self.logger = logger or (build_logger(self.work_dir, bool(tcfg.get("tensorboard", True)))
                                 if dist.is_main() else None)
        if dist.is_main():
            self._write_run_info(resume)

    def _print(self, msg: str) -> None:
        if dist.is_main():
            print(msg, flush=True)

    def _write_run_info(self, resume: str | Path | None) -> None:
        import yaml

        from cvlib.engine.provenance import provenance

        self.work_dir.mkdir(parents=True, exist_ok=True)
        info = provenance(self.recipe, seed=self.seed)
        info.update({"task": self.TASK, "classes": self.classes, "world_size": self.world,
                     "device": str(self.device), "effective_batch": self.effective_batch,
                     "device_batch": self.device_batch, "accumulate": self.accumulate, "amp": str(self.amp_dtype),
                     "resumed_from": str(resume) if resume else None,
                     "train_counts": self.train_set.counts(), "train_skipped": self.train_set.skipped,
                     "val_counts": self.val_set.counts() if self.val_set else None})
        name = "run_info.json" if resume is None else f"run_info_resume_{self.epoch}.json"
        (self.work_dir / name).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        (self.work_dir / "recipe.yaml").write_text(yaml.safe_dump(self.recipe, sort_keys=False, allow_unicode=True),
                                                   encoding="utf-8")

    def eval_model(self) -> nn.Module:
        return self.ema.ema if self.ema else self.detector

    # ------------------------------------------------------------------ checkpoints
    def checkpoint_state(self) -> dict[str, Any]:
        return {"model": self.detector.state_dict(), "ema": self.ema.ema.state_dict() if self.ema else None,
                "ema_updates": self.ema.updates if self.ema else 0, "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict(), "epoch": self.epoch, "step": self.step,
                "best_ap": self.best[0], "best_metric": self.BEST_METRIC, f"best_{self.BEST_METRIC}": self.best[0],
                "best_val_loss": self.best[1], "best_epoch": self.best_epoch, "task": self.TASK,
                "classes": self.classes}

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
        if ckpt.get("task", self.TASK) != self.TASK:
            raise ValueError(f"cannot resume: {Path(path).name} is a '{ckpt.get('task')}' checkpoint, "
                             f"not '{self.TASK}'")
        if ckpt.get("classes"):
            try:
                check_class_map(ckpt["classes"], self.classes, f"checkpoint {Path(path).name}", "the training set")
            except ClassMapError as e:
                raise ClassMapError(f"cannot resume: {e}") from None
        self.detector.load_state_dict(ckpt["model"])
        if self.ema and ckpt.get("ema") is not None:
            self.ema.ema.load_state_dict(ckpt["ema"])
            self.ema.updates = int(ckpt.get("ema_updates", 0))
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.epoch, self.step = int(ckpt["epoch"]), int(ckpt["step"])
        self.best = (float(ckpt.get(f"best_{self.BEST_METRIC}", -1.0)),
                     float(ckpt.get("best_val_loss", float("inf"))))
        self.best_epoch = ckpt.get("best_epoch")
        self._print(f"resumed from {path} at epoch {self.epoch}, step {self.step}")

    # ------------------------------------------------------------------ loop
    def evaluate(self) -> dict[str, Any]:
        loader = build_loader(self.val_set, self.device_batch, shuffle=False, num_workers=self.num_workers,
                              distributed=self.world > 1)
        return evaluate_classifier(self.eval_model(), loader, self.device, self.classes, self.amp_dtype)

    def _format(self, report: dict[str, Any]) -> str:
        return format_report(report)

    def _loader(self, dataset: Any, batch: int, **kw: Any) -> Any:
        return build_loader(dataset, batch, **kw)

    def _write_report(self, report: dict[str, Any]) -> None:
        write_json_atomic(self.work_dir / self.REPORT, report)  # the GUI reads it during training

    def _optimizer_step(self, grad_scale: float = 1.0) -> None:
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

    def _log(self, losses: dict[str, torch.Tensor], lr: float) -> None:
        if self.step % self.log_interval and self.step != 1:
            return
        vals = {k: float(dist.all_reduce_mean(v.detach().float())) for k, v in losses.items()}
        vals["lr"] = lr
        if self.logger:
            vals["epoch"] = self.epoch + 1
            vals["progress"] = min(self.step / max(self.epochs * self.steps_per_epoch, 1), 1.0)
            self.logger.log(self.step, vals, "train")
        self._print(f"epoch {self.epoch + 1}/{self.epochs} step {self.step} "
                    + " ".join(f"{k}={v:.4g}" for k, v in vals.items()))

    def train(self) -> dict[str, float]:
        self._print(f"device={self.device} world={self.world} batch: effective={self.effective_batch} "
                    f"(device {self.device_batch} x {self.world} proc x accumulate {self.accumulate}) "
                    f"amp={self.amp_dtype} steps/epoch={self.steps_per_epoch} classes: {describe(self.classes)}")
        last: dict[str, float] = {}
        stop = False
        while self.epoch < self.epochs and not stop:
            loader = self._loader(self.train_set, self.device_batch, shuffle=True, num_workers=self.num_workers,
                                  distributed=self.world > 1, drop_last=len(self.train_set) >= self.device_batch,
                                  seed=self.seed + self.epoch)
            if self.world > 1 and hasattr(loader.sampler, "set_epoch"):
                loader.sampler.set_epoch(self.epoch)
            self.model.train()
            t0, micro = time.time(), 0
            losses: dict[str, torch.Tensor] = {}
            lr = 0.0
            for images, targets, _ in loader:
                images = images.to(self.device, non_blocking=True)
                targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                lr = self.lr_schedule(self.step)
                for g in self.optimizer.param_groups:
                    g["lr"] = lr * g.get("lr_mult", 1.0)
                with autocast(self.device, self.amp_dtype):
                    losses = self.model(images, targets)
                self.scaler.scale(losses["loss"] / self.accumulate).backward()
                micro += 1
                if micro % self.accumulate:
                    continue
                self._optimizer_step()
                self._log(losses, lr)
                if self.max_steps and self.step >= int(self.max_steps):
                    stop = True
                    break
            if micro % self.accumulate and not stop:
                self._optimizer_step(self.accumulate / (micro % self.accumulate))
                self._log(losses, lr)
                stop = bool(self.max_steps and self.step >= int(self.max_steps))
            self.epoch += 1
            self._print(f"epoch {self.epoch} done in {time.time() - t0:.1f}s")
            self.save_checkpoint("last.pt")
            if self.save_interval and self.epoch % self.save_interval == 0:
                self.save_checkpoint(f"epoch_{self.epoch}.pt")
            final = self.epoch == self.epochs or stop
            if self.val_set is not None and (self.epoch % self.eval_interval == 0 or final):
                report = self.evaluate()
                if dist.is_main():
                    last = dict(report["metrics"])
                    if self.logger:
                        self.logger.log(self.step, last, "val")
                    self._print(self._format(report))
                    key = (last[self.BEST_METRIC], -last.get("val_loss", 0.0))
                    if key > (self.best[0], -self.best[1]):
                        self.best = (last[self.BEST_METRIC], last.get("val_loss", float("inf")))
                        self.best_epoch = self.epoch
                        self.save_checkpoint("best.pt")
                        self.save_checkpoint("last.pt")  # written before this evaluation: resume needs the new best
                    report.update({"epoch": self.epoch, "best_epoch": self.best_epoch, "split": "val",
                                   "val_counts": self.val_set.counts(), "train_counts": self.train_set.counts()})
                    self._write_report(report)
        if self.val_set is None and dist.is_main():  # nothing to choose by: the last epoch is the best
            self.save_checkpoint("best.pt")
        if self.logger:
            self.logger.close()
        return last

"""Training, evaluation and prediction shared by every :class:`~cvlib.kits.base.Kit`."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from cvlib.api import detector_from_recipe, load_pretrained
from cvlib.data.loader import build_loader
from cvlib.engine import dist, scores
from cvlib.engine.base import BaseTrainer
from cvlib.engine.ema import ModelEMA
from cvlib.engine.logger import MetricLogger
from cvlib.engine.own_metrics import OwnMetrics
from cvlib.engine.precision import resolve_amp
from cvlib.engine.report import save_record, write_json_atomic
from cvlib.kits import kit_class
from cvlib.kits.base import REPORT_NAME, VIDEO_SUFFIXES, Kit, Prediction
from cvlib.tasks import check_recipe, recipe_task
from cvlib.weights.convert import LoadReport


def kit_of(recipe: dict[str, Any]) -> Kit:
    task = recipe_task(recipe)
    if not task.kit:
        raise ValueError(f"{task.label} is not a kit task")
    return kit_class(task.kit)(recipe)


def format_report(report: dict[str, Any]) -> str:
    return " ".join(f"{k}={v:.4f}" for k, v in report["metrics"].items()) + f" ({report['num_samples']} samples)"


def checkpoint_dict(path: str | Path | None) -> dict[str, Any]:
    """A cvlib checkpoint as saved by training, or ``{}`` for any other weights."""
    from cvlib.weights.convert import checkpoint_contents

    ckpt = checkpoint_contents(path or "")
    return ckpt if "task" in ckpt else {}


# ---------------------------------------------------------------------------- training


class KitTrainer(BaseTrainer):
    """AMP, EMA, gradient accumulation, resume and DDP (Linux) for any kit; the validation set is evaluated by the
    main process. A kit without gradient training (:attr:`Kit.trains` false) is fitted by its ``fit`` method."""

    def __init__(self, recipe: dict[str, Any], work_dir: str | Path, device: str | None = None,
                 resume: str | Path | None = None, logger: MetricLogger | None = None) -> None:
        self._open_run(recipe, work_dir, device)
        errors, _ = check_recipe(recipe, "train", scan_data=False)
        if errors:
            raise ValueError("; ".join(errors))
        self.kit = kit_of(recipe)
        dcfg = recipe["data"]
        self.train_set = self.kit.dataset(dcfg["train"], True)
        self.val_set = self.kit.dataset(dcfg["val"], False) if dcfg.get("val") else None
        for what, ds in (("training", self.train_set), ("validation", self.val_set)):
            if ds is not None and len(ds) == 0:
                raise ValueError(f"the {what} set is empty")
        self.kit.adopt(self.train_set, self.val_set)
        self.num_workers = int(dcfg.get("num_workers", 2))
        tcfg = recipe.get("train") or {}
        self._build_model(16, resume)
        ema = (ModelEMA(self.detector, float(tcfg.get("ema_decay", 0.9998)), float(tcfg.get("ema_ramp", 500)))
               if tcfg.get("ema", False) else None)
        self._build_training(len(self.train_set), {"warmup_epochs": 1, **(recipe.get("schedule") or {})}, 100, 0, ema,
                             eval_interval=1, save_interval=0)
        self.sign = -1.0 if self.kit.metric_info[self.kit.best].better == "lower" else 1.0
        self.best: float | None = None
        self.best_epoch: int | None = None
        self._start(resume, logger)

    def _run_info(self) -> dict[str, Any]:
        return {"task": self.kit.task, **self.kit.state(), "train_samples": len(self.train_set),
                "val_samples": len(self.val_set) if self.val_set else None}

    def checkpoint_state(self) -> dict[str, Any]:
        return {**super().checkpoint_state(), **self.kit.state(), "task": self.kit.task,
                "best_metric": self.kit.best, "best_value": self.best, "best_epoch": self.best_epoch}

    def _restore(self, ckpt: dict[str, Any], name: str) -> None:
        if ckpt.get("task") != self.kit.task:
            raise ValueError(f"cannot resume: {name} is a '{ckpt.get('task')}' checkpoint, not '{self.kit.task}'")
        try:
            self.kit.load_state(ckpt)
        except ValueError as e:
            raise ValueError(f"cannot resume: {e}") from None
        super()._restore(ckpt, name)
        self.best, self.best_epoch = ckpt.get("best_value"), ckpt.get("best_epoch")

    def _train_loader(self) -> Any:
        return build_loader(self.train_set, self.device_batch, shuffle=self.kit.trains, num_workers=self.num_workers,
                            distributed=self.world > 1, drop_last=self.drop_last and self.kit.trains,
                            seed=self.seed + self.epoch, collate_fn=self.kit.collate)

    def evaluate(self) -> dict[str, Any]:
        loader = build_loader(self.val_set, self.device_batch, shuffle=False, num_workers=self.num_workers,
                              collate_fn=self.kit.collate)
        model = self.eval_model().eval()
        own = OwnMetrics(self.recipe, model)
        with torch.no_grad():
            return own.add_to_report(self.kit.evaluate(model, own.watch(loader), self.device, self.amp_dtype,
                                                       self.work_dir))

    def _validate(self) -> dict[str, float]:
        report = self.evaluate()
        samples = scores.take(report)
        metrics = dict(report["metrics"])
        if self.logger:
            self.logger.log(self.step, metrics, "val")
        self._print(format_report(report))
        value = metrics[self.kit.best]
        if self.best is None or self.sign * value > self.sign * self.best:
            self.best, self.best_epoch = value, self.epoch
            self._save_best()
            scores.save(samples, self.work_dir)
        report.update({"epoch": self.epoch, "best_epoch": self.best_epoch, "split": "val"})
        write_json_atomic(self.work_dir / REPORT_NAME, report)
        return metrics

    def train(self) -> dict[str, float]:
        self._print(f"{self._describe_run()} samples: {len(self.train_set)}")
        last: dict[str, float] = {}
        stop = False
        if not self.kit.trains:
            self.epochs = max(self.epoch, 1)
        while self.epoch < self.epochs and not stop:
            t0 = time.time()
            loader = self._train_loader()
            if self.kit.trains:
                stop = self._run_epoch(loader)
            else:
                self.kit.fit(self.detector, loader, self.device, self._print)  # type: ignore[attr-defined]
            self.epoch += 1
            self._print(f"epoch {self.epoch} done in {time.time() - t0:.1f}s")
            self._save_epoch()
            final = self.epoch == self.epochs or stop
            if self.val_set is not None and (self.epoch % self.eval_interval == 0 or final):
                if dist.is_main():
                    last = self._validate()
                dist.all_gather_objects(None)  # the other processes wait for the evaluation
        if self.val_set is None:  # nothing to choose by: the last epoch is the best
            self.save_checkpoint("best.pt")
        if self.logger:
            self.logger.close()
        return last


# ---------------------------------------------------------------------------- a trained model


class KitModel:
    """A kit's model with weights, ready to evaluate or predict."""

    def __init__(self, recipe: dict[str, Any], weights: str | None, device: str | None = None,
                 conf: float = 0.3) -> None:
        from cvlib.engine.predictor import check_whole_load, model_signature, pick_device, weights_spec

        self.kit = kit_of(recipe)
        self.kit.conf = conf
        self.recipe = recipe
        self.device = pick_device(device)
        spec = weights_spec(weights) if weights else {}
        ckpt = checkpoint_dict(spec.get("path")) if not spec.get("converter") else {}
        if ckpt and ckpt["task"] != self.kit.task:
            raise ValueError(f"{weights} is a '{ckpt['task']}' checkpoint, not a '{self.kit.task}' one")
        self.kit.load_state(ckpt)
        self.det: nn.Module = detector_from_recipe(recipe, with_criterion=False)
        self.report = LoadReport()
        self.signature = model_signature(recipe)
        self.summary = "random initialisation"
        if weights:
            if spec.get("path") and not Path(spec["path"]).is_file():
                raise ValueError(f"no weights file {spec['path']}")
            self.report = load_pretrained(self.det, spec)
            check_whole_load(self.report, Path(str(recipe.get("_recipe_path", "the recipe"))).name, "model")
            self.summary = self.report.summary()
        self.det.to(self.device).eval()

    @torch.no_grad()
    def predict(self, source: Any) -> Prediction:
        return self.kit.predict(self.det, source, self.device)


def kit_model(recipe: dict[str, Any], weights: str | None, device: str | None = None, conf: float = 0.3) -> Any:
    """The :class:`KitModel` of a recipe; an own experiment has one of its own."""
    if recipe.get("experiment"):
        from cvlib.kits.own import OwnModel

        return OwnModel(recipe, weights, device, conf)
    return KitModel(recipe, weights, device, conf)


def evaluate_command(args: argparse.Namespace, recipe: dict[str, Any]) -> int:
    if recipe.get("experiment"):
        from cvlib.kits import own

        return own.evaluate_command(args, recipe)
    from torch.utils.data import Subset

    m = KitModel(recipe, args.weights, args.device)
    print(f"weights: {m.summary}")
    dataset = m.kit.dataset(recipe["data"]["val"], False)
    if len(dataset) == 0:
        print("error: the evaluation set is empty", file=sys.stderr)
        return 2
    m.kit.adopt(dataset, None)
    n = len(dataset)
    if args.limit and args.limit < n:
        dataset, n = Subset(dataset, [i * n // args.limit for i in range(args.limit)]), args.limit
    loader = build_loader(dataset, args.batch, shuffle=False, num_workers=args.workers, collate_fn=m.kit.collate)
    out = Path(args.save).parent if args.save else None
    own = OwnMetrics(recipe, m.det)
    with torch.no_grad():
        report = own.add_to_report(m.kit.evaluate(m.det, own.watch(loader), m.device, resolve_amp(args.amp, m.device),
                                                  out))
    print(format_report(report))
    print(json.dumps(report["metrics"], indent=2))
    samples = scores.take(report)
    if args.save:
        from cvlib.engine.bench import count_params
        from cvlib.engine.provenance import provenance

        val = recipe["data"]["val"]
        source = next((str(val[k]) for k in ("ann_file", "root") if val.get(k)), "")
        write_json_atomic(Path(args.save).with_name(REPORT_NAME), {**report, "split": "val"})
        record = {"kind": "eval", "name": args.name or Path(args.recipe).stem, "recipe": str(args.recipe),
                  "weights": args.weights, "dataset": Path(source).stem, "images": n, "task": m.kit.task,
                  "metrics": report["metrics"], "size": {"params": count_params(m.det.model)},
                  "provenance": provenance(recipe, args.recipe), **own.record()}
        print(f"saved {save_record(args.save, record, samples)}", file=sys.stderr)
    return 0


def predict_command(args: argparse.Namespace, recipe: dict[str, Any]) -> int:
    """``cvlib predict`` for a kit: an image, a pair of images (``--second``) or a video."""
    from cvlib.imageio import imwrite
    from cvlib.kits.base import load_image
    from cvlib.viz import video_writer

    src = Path(args.source)
    if not src.exists():
        raise ValueError(f"no file {src}")
    if not args.weights:
        print("warning: no --weights given, the model is randomly initialised", file=sys.stderr)
    m = kit_model(recipe, args.weights, args.device, args.conf)
    print(f"weights: {m.summary}", file=sys.stderr)
    out = Path(args.output) if args.output else None
    if m.kit.inputs == "poses":
        raise ValueError("this model runs on the pose tracks of a video: use the recognize-actions pipeline")
    video = src.suffix.lower() in VIDEO_SUFFIXES
    if m.kit.inputs in ("video", "video_mask") and not video:
        raise ValueError(f"this model reads a video, not {src.name}")
    results: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    whole: Prediction | None = None
    if video:
        writer, frames, t0 = None, 0, time.time()
        fps = _video_fps(src)
        options = {"mask": args.mask, "second": args.second}
        with torch.no_grad():
            for i, t, p in m.kit.predict_video(m.det, src, m.device, options):
                rec = {"frame": i, "time": round(t, 3), **p.data}
                results.append(rec)
                if not args.save:
                    print(json.dumps(rec))
                if out and p.image is not None:
                    if writer is None:
                        writer = video_writer(out, fps, (p.image.shape[1], p.image.shape[0]))
                    writer.write(p.image)
                frames += 1
                if frames % 50 == 0:
                    print(f"frame {frames} ({frames / (time.time() - t0):.1f} fps)", file=sys.stderr, flush=True)
        if writer:
            writer.release()
        whole = m.kit.summary()
        if whole:
            print(json.dumps({"video": src.name, **whole.data}))
    else:
        image: Any = load_image(src)
        if m.kit.inputs == "pair":
            if not args.second:
                raise ValueError("this model compares two images: give the second one with --second (or use a video)")
            image = [image, load_image(args.second)]
        p = m.predict(image)
        results.append(p.data)
        arrays = p.arrays
        print(json.dumps(p.data, indent=2))
        if out and p.image is not None and not imwrite(str(out), p.image):
            raise ValueError(f"cannot write {out}")
    if args.save:
        save = Path(args.save)
        save.parent.mkdir(parents=True, exist_ok=True)
        save.write_text(json.dumps({"source": str(src), "task": m.kit.task, "class_names": m.kit.names() or None,
                                    **({"summary": whole.data, "tables": whole.tables} if whole else {}),
                                    "results": results}), encoding="utf-8")
        if arrays:
            np.savez_compressed(save.with_suffix(".npz"), **arrays)
        print(f"saved {save}", file=sys.stderr)
    return 0


def _video_fps(path: Path) -> float:
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps

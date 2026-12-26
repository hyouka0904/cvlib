"""Skeleton action recognition: training, evaluation and the metrics report.

**Unit.** One prediction is one *window* of one track (:mod:`cvlib.data.action`), so ``top1``, ``macro_f1``,
``val_loss``, the confusion matrix and the class counts all count windows. A long segment gives more windows than
a short one, therefore the report also has ``segment_top1``: each labelled segment counts once, with the mean of its
windows' probabilities.

**best.pt** follows ``macro_f1`` over the validation windows (every class weighs the same, however many windows it
has); on a tie the lower ``val_loss`` wins.

The work directory gets the files of a classification run. ``classification.json`` has the same layout; its
predictions carry the source video, pose-tracking job, sequence, track ID and frame range of each window, which the
experiment page uses to open a misclassified window in its video.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import nn

from cvlib.data.action import ActionDataset, ActionTransform, SequenceConfig, check_sequence, collate
from cvlib.data.classification import check_class_map, describe
from cvlib.data.keypoints import Skeleton, check_skeleton
from cvlib.engine.classify import (
    REPORT_NAME,
    ClassificationTrainer,
    classification_report,
    predict_dataset,
)
from cvlib.engine.classify import format_report as format_classes

BEST_METRIC = "macro_f1"


def segment_top1(predictions: list[dict[str, Any]], probs: np.ndarray) -> tuple[float, int]:
    """``(share of segments whose mean window probabilities pick the right class, segments)``."""
    by_segment: dict[Any, list[int]] = {}
    for n, p in enumerate(predictions):
        by_segment.setdefault(p["segment"], []).append(n)
    right = sum(int(probs[rows].mean(0).argmax()) == predictions[rows[0]]["true"] for rows in by_segment.values())
    return right / len(by_segment), len(by_segment)


def evaluate_actions(model: nn.Module, loader: Any, device: torch.device, classes: list[dict[str, Any]],
                     amp_dtype: torch.dtype | None = None) -> dict[str, Any]:
    labels, probs, loss, samples = predict_dataset(model, loader, device, amp_dtype)
    data = getattr(loader.dataset, "dataset", loader.dataset)  # --limit wraps the data set
    metas = data.metas  # every window's source, by window index (``image_id``)
    report = classification_report(labels, probs, classes, loss, [metas[s["image_id"]] for s in samples])
    report["metrics"]["segment_top1"], report["num_segments"] = segment_top1(report["predictions"], probs)
    report.update(task="action", unit="window", best_metric=BEST_METRIC)
    return report


def add_data_counts(report: dict[str, Any], val: ActionDataset, train: ActionDataset | None = None) -> dict[str, Any]:
    """Windows and segments per class, source videos and left-out segments of each side, and the preprocessing."""
    for name, ds in (("val", val), ("train", train)):
        if ds is not None:
            report[f"{name}_counts"] = ds.counts()
            report[f"{name}_segments"] = ds.segment_counts()
            report[f"{name}_skipped"] = ds.skipped
            report[f"{name}_groups"] = len(ds.groups)
    report["sequence"] = val.cfg.to_dict()
    report["skeleton"] = val.skeleton.to_dict()
    return report


def format_report(report: dict[str, Any]) -> str:
    return (f"unit: window ({report['num_samples']} windows of {report['num_segments']} segments; "
            f"segment_top1={report['metrics']['segment_top1']:.4f})\n{format_classes(report)}")


def skipped_text(ds: ActionDataset) -> str:
    return (f"left out {ds.skipped['no_keypoints']} segments without keypoints, {ds.skipped['too_little_data']} "
            f"with less than {ds.cfg.min_valid:.0%} valid points in every window ({ds.cfg.window} samples at "
            f"{ds.cfg.fps:g} per second); segments of {ds.cfg.window / ds.cfg.fps:g} s or more, with the whole "
            "body in view, give the most")


def check_model(what: str, actual_what: str, skeletons: tuple[Any, Any], sequences: tuple[Any, Any] | None,
                log: Callable[[str], Any]) -> None:
    """Refuse a skeleton (names, order, flip pairs) or preprocessing that differs, naming the difference."""
    for w in check_skeleton(skeletons[0], skeletons[1], what, actual_what):
        log(f"WARNING: {w}")
    if sequences is not None:
        check_sequence(sequences[0], sequences[1], what, actual_what)


class ActionTrainer(ClassificationTrainer):
    """Single-label classification of skeleton windows. The recipe adds ``sequence`` (see
    :class:`cvlib.data.action.SequenceConfig`); augmentation is ``augment: {pipeline: action, scale, noise, drop,
    hflip}``. The checkpoint stores the class map, the skeleton and the sequence settings."""

    TASK = "action"
    REPORT = REPORT_NAME
    BEST_METRIC = BEST_METRIC
    COLLATE = staticmethod(collate)

    def _setup_data(self, recipe: dict[str, Any]) -> None:
        dcfg = recipe["data"]
        self.seq = SequenceConfig.from_recipe(recipe)
        self.train_set = ActionDataset(dcfg["train"]["ann_file"], self.seq)
        self.classes, self.skeleton = self.train_set.classes, self.train_set.skeleton
        self.train_set.transform = ActionTransform.from_cfg(self.skeleton, recipe.get("augment"))
        self.val_set = (ActionDataset(dcfg["val"]["ann_file"], self.seq)  # type: ignore[assignment]
                        if dcfg.get("val") else None)
        if self.val_set is not None:
            check_class_map(self.classes, self.val_set.classes, "the training set", "the validation set")
            check_model("the training set", "the validation set", (self.skeleton, self.val_set.skeleton), None,
                        self._print)
            shared = sorted(set(self.train_set.groups) & set(self.val_set.groups))
            if shared:
                raise ValueError(f"the training and validation sets share {len(shared)} source video(s): every track "
                                 "and window of a video belongs to one side")
        if recipe.get("skeleton"):
            check_model("the recipe", "the training set", (recipe["skeleton"], self.skeleton), None, self._print)
        if recipe.get("classes"):
            check_class_map(recipe["classes"], self.classes, "the recipe's classes", "the training set")
        if len(self.classes) < 2:
            raise ValueError(f"an action classifier needs at least two classes; the training set has "
                             f"{len(self.classes)} [{describe(self.classes)}]")
        for key, n in (("num_classes", len(self.classes)), ("num_keypoints", self.skeleton.num_keypoints)):
            if recipe.get(key) is not None and int(recipe[key]) != n:
                raise ValueError(f"recipe {key}={recipe[key]} but the training set has {n}")
            recipe[key] = n
        recipe["classes"] = self.classes
        recipe["class_names"] = [c["name"] for c in self.classes]
        recipe["skeleton"] = self.skeleton.to_dict()
        recipe["sequence"] = self.seq.to_dict()
        for split, ds in (("training", self.train_set), ("validation", self.val_set)):
            if ds is None:
                continue
            if len(ds) == 0:
                raise ValueError(f"the {split} set gives no window: {skipped_text(ds)}")
            if any(ds.skipped.values()):
                self._print(f"WARNING: {split}: {skipped_text(ds)}")
            self._print(f"{split}: {len(ds)} windows of {sum(ds.segment_counts())} segments from "
                        f"{len(ds.groups)} source video(s)")

    def _run_info(self) -> dict[str, Any]:
        return {**super()._run_info(), "sequence": self.seq.to_dict(), "skeleton": self.skeleton.to_dict(),
                "train_segments": self.train_set.segment_counts(),
                "val_segments": self.val_set.segment_counts() if self.val_set else None}

    def checkpoint_state(self) -> dict[str, Any]:
        return {**super().checkpoint_state(), "skeleton": self.skeleton.to_dict(), "sequence": self.seq.to_dict()}

    def _restore(self, ckpt: dict[str, Any], name: str) -> None:
        if ckpt.get("task") == self.TASK:
            check_model(f"checkpoint {name}", "this run", (Skeleton.from_dict(ckpt["skeleton"]), self.skeleton),
                        (ckpt["sequence"], self.seq), self._print)
        super()._restore(ckpt, name)

    def evaluate(self) -> dict[str, Any]:
        return evaluate_actions(self.eval_model(), self._val_loader(), self.device, self.classes, self.amp_dtype)

    def _format(self, report: dict[str, Any]) -> str:
        return format_report(report)

    def _write_report(self, report: dict[str, Any]) -> None:
        super()._write_report(add_data_counts(report, self.val_set, self.train_set))  # type: ignore[arg-type]

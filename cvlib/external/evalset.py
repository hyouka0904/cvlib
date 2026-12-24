"""The evaluation data of an external model, and the scores: the same functions that score cvlib's own models."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from cvlib.core.files import read_json
from cvlib.external.spec import ExternalError, ExternalSpec


def listing(names: Any, limit: int = 5) -> str:
    names = list(names)
    text = ", ".join(str(n) for n in names[:limit])
    return text + (f" and {len(names) - limit} more" if len(names) > limit else "")


class ImageIndex:
    """Finds an image by the id or the file name a result gives."""

    def __init__(self, images: list[tuple[Any, str]]) -> None:
        self.ids = {i for i, _ in images}
        self.by_name: dict[str, Any] = {}
        short: dict[str, set[Any]] = {}
        for i, name in images:
            p = Path(name.replace("\\", "/"))
            self.by_name[p.as_posix()] = i
            for key in {p.name, p.stem, p.with_suffix("").as_posix()}:
                short.setdefault(key, set()).add(i)
        self.short = {k: next(iter(v)) for k, v in short.items() if len(v) == 1}

    def find(self, image_id: Any = None, file: Any = None) -> Any:
        """The image's id, or ``None``."""
        if isinstance(image_id, float) and image_id.is_integer():
            image_id = int(image_id)
        if image_id is not None and not isinstance(image_id, bool | list | dict) and image_id in self.ids:
            return image_id
        name = file if file is not None else image_id
        if not isinstance(name, str):
            return None
        if file is None and name.isdigit() and int(name) in self.ids:
            return int(name)
        name = name.replace("\\", "/").removeprefix("./")
        if name in self.by_name:
            return self.by_name[name]
        if name in self.short:
            return self.short[name]
        # a longer path (/data/val/cat/1.jpg) ends in the data set's own (cat/1.jpg)
        parts = name.split("/")
        for k in range(1, len(parts)):
            if (tail := "/".join(parts[k:])) in self.by_name:
                return self.by_name[tail]
        return self.short.get(parts[-1]) if len(parts) > 1 else None


def class_order(names: list[str | None], classes: list[dict[str, Any]]) -> np.ndarray:
    """For each class of the model its position in the data's class list, -1 for ``null``. Every class of the data
    must be there: a class nobody predicts would only look like a bad model."""
    pos = {c["name"]: i for i, c in enumerate(classes)}
    unknown = [n for n in names if n is not None and n not in pos]
    if unknown:
        raise ExternalError(f"the data has no class {listing(unknown)}; it has {listing(pos, 10)}. Write null for a "
                            "class of the model that the data does not have")
    missing = [n for n in pos if n not in names]
    if missing:
        raise ExternalError(f"the model does not know the class {listing(missing)} of the data")
    return np.array([-1 if n is None else pos[n] for n in names], np.int64)


class EvalSet:
    """``images``: ``[(id, file name, path)]``; ``classes``: ``[{id, name}]`` in the order of ascending ids."""

    report_name: str | None = None

    def __init__(self, spec: ExternalSpec) -> None:
        self.spec = spec
        d = spec.data
        if spec.task in ("detect", "instance_seg", "keypoint") and not d.ann_file:
            raise ExternalError(f"{spec.task} needs data.ann_file, a COCO file")
        for name in ("ann_file", "img_dir", "mask_dir", "root", "boxes"):
            if (p := getattr(d, name)) and not Path(p).exists():
                raise ExternalError(f"data.{name}: {p} does not exist")
        try:
            self._load()
        except ExternalError:
            raise
        except (ValueError, KeyError, TypeError, OSError) as e:
            raise ExternalError(f"the evaluation data cannot be read: {e}") from None
        if not self.images:
            raise ExternalError("the evaluation data has no labelled image")
        self.index = ImageIndex([(i, n) for i, n, _ in self.known])
        self.used = {i for i, _, _ in self.images}

    def _load(self) -> None:
        spec, d = self.spec, self.spec.data
        self.dataset: Any = None
        if spec.task == "classify":
            from cvlib.data.classification import build_dataset

            self.dataset = ds = build_dataset(d.model_dump(exclude_none=True))
            self.classes = ds.classes
            self.images = [(im["id"], im["file_name"], p) for im, p in zip(ds.images, ds.paths)]
            self.report_name = "classification.json"
        elif spec.task == "semantic_seg":
            from cvlib.data.segmentation import build_dataset

            self.dataset = ds = build_dataset(d.model_dump(exclude_none=True, exclude={"boxes"}))
            self.classes = ds.classes
            self.images = [(it["id"], it["file_name"], Path(it["image"])) for it in ds.items]
            self.report_name = "segmentation.json"
        else:
            data = self.data = read_json(d.ann_file or "")
            folder = Path(d.img_dir) if d.img_dir else Path(d.ann_file or "").parent
            images = sorted(data["images"], key=lambda im: im["id"])
            self.images = [(im["id"], im["file_name"], folder / im["file_name"]) for im in images]
            self.sizes = {im["id"]: (int(im.get("height") or 0), int(im.get("width") or 0)) for im in images}
            cats = sorted(data.get("categories") or [], key=lambda c: c["id"])
            self.classes = [{"id": c["id"], "name": str(c["name"])} for c in cats]
            if not self.classes:
                raise ExternalError("the annotation file has no categories")
            if spec.task == "keypoint":
                from cvlib.data.keypoints import KeypointDataset, keypoint_category

                self.dataset = ds = KeypointDataset(d.ann_file or "", folder, use_occluded=spec.use_occluded)
                self.skeleton, self.category = ds.skeleton, int(keypoint_category(data)["id"])
                self.classes = ds.classes
                self.instances = {it["ann_id"]: it for it in ds.items}
                if not self.instances:
                    raise ExternalError("the evaluation data has no person with a labelled keypoint")
            elif spec.task == "instance_seg" and not any(a.get("segmentation") for a in data.get("annotations") or []):
                raise ExternalError("the annotation file has no masks; use task detect")
        self.known = list(self.images)
        if spec.task == "classify" and d.ann_file:  # images without a usable label may have a prediction too
            have = {i for i, _, _ in self.images}
            self.known += [(im["id"], im["file_name"], Path()) for im in read_json(d.ann_file).get("images", [])
                           if im["id"] not in have]

    def limit(self, n: int | None) -> None:
        """Keep ``n`` images, spread over the set, for a trial."""
        if n is None or n >= len(self.images):
            return
        self.images = [self.images[k * len(self.images) // n] for k in range(n)]
        self.used = {i for i, _, _ in self.images}
        if self.spec.task == "keypoint":
            self.instances = {k: it for k, it in self.instances.items() if it["image_id"] in self.used}
            if not self.instances:
                raise ExternalError("none of the images of this trial has a person with a labelled keypoint")

    def order(self, names: list[str | None] | None, count: int | None = None) -> np.ndarray:
        """Position in the data's classes for each class of the model (``count``: how many it gives)."""
        names = names if names is not None else self.spec.classes
        if names is None:
            if count is not None and count != len(self.classes):
                raise ExternalError(f"the model gives {count} classes but the data has {len(self.classes)} "
                                    f"({listing([c['name'] for c in self.classes])}); list the model's classes under "
                                    "'classes', with null for each one the data does not have")
            return np.arange(len(self.classes))
        if count is not None and count != len(names):
            raise ExternalError(f"the model gives {count} classes but 'classes' lists {len(names)}")
        return class_order(names, self.classes)

    # ------------------------------------------------------------------------ scores
    def score_detections(self, results: list[dict[str, Any]]) -> tuple[
            dict[str, float], str, dict[str, Any], dict[str, Any] | None]:
        from cvlib.engine.evaluator import COCOEvaluator

        types = ("bbox", "segm") if self.spec.task == "instance_seg" else ("bbox",)
        ev = COCOEvaluator(str(self.spec.data.ann_file), [c["id"] for c in self.classes], types)
        ids = sorted(self.used) if len(self.used) < len(self.data["images"]) else None
        metrics: dict[str, Any] = ev.score(results, ids)
        ev.last_results, ev.image_ids = results, ids
        return metrics, str(metrics.pop("_summary", "")), ev.errors(), ev.sample_scores

    def score_classes(self, probs: np.ndarray, ranked: bool = True) -> dict[str, Any]:
        """``probs`` ``[N, C]`` in the order of ``images``. ``ranked``: they order all classes, so top-5 counts."""
        from cvlib.engine.classify import classification_report

        label = {im["id"]: lab for im, lab in zip(self.dataset.images, self.dataset.labels)}
        samples = [{"image_id": i, "file": str(p)} for i, _, p in self.images]
        report = classification_report(np.array([label[i] for i, _, _ in self.images], np.int64), probs, self.classes,
                                       samples=samples)
        if not ranked:
            report["metrics"].pop("top5", None)
        return report

    def score_masks(self, predict: Callable[[int, tuple[int, int]], np.ndarray], out: Path | None = None,
                    save_all: Path | None = None) -> dict[str, Any]:
        """``predict(k, (h, w))`` gives the class positions of image ``k`` at its size."""
        from cvlib.data.segmentation import IGNORE_INDEX, index_to_id, read_mask, write_mask
        from cvlib.engine.segment import PRED_DIR, confusion, image_scores, segmentation_report

        n, to_id = len(self.classes), index_to_id(self.classes)
        items = {it["id"]: it for it in self.dataset.items}
        cm, samples = np.zeros((n, n), np.int64), []
        for k, (i, name, path) in enumerate(self.images):
            gt = self.dataset.lut[read_mask(items[i]["mask"])]
            pred = predict(k, gt.shape)
            if (bad := (pred >= n) & (gt != IGNORE_INDEX)).any():
                raise ExternalError(f"{name}: {int(bad.sum())} labelled pixels have no predicted class")
            pred = np.where(gt == IGNORE_INDEX, np.minimum(pred, n - 1), pred).astype(np.uint8)
            cm += confusion(gt, pred, n)
            rec = {"index": k, "image_id": i, "file": str(path), "mask_file": str(items[i]["mask"]),
                   "width": int(gt.shape[1]), "height": int(gt.shape[0]), **image_scores(gt, pred, n)}
            if out is not None and k < 200:
                write_mask(out / PRED_DIR / f"{i}.png", to_id[pred])
                rec["pred_file"] = f"{PRED_DIR}/{i}.png"
            samples.append(rec)
        return segmentation_report(cm, self.classes, None, samples)

    def score_instances(self, points: dict[Any, np.ndarray | None]) -> dict[str, Any]:
        """Keypoints given for each ground-truth instance (``None``: not found)."""
        from cvlib.engine.keypoint import keypoint_report

        rows = []
        for ann_id, it in self.instances.items():
            h, w = self.sizes[it["image_id"]]
            rows.append({"image_id": it["image_id"], "file": str(self.dataset.image_path(it["image"])), "width": w,
                         "height": h, "ann_id": ann_id, "bbox": it["bbox"], "crop_box": it["bbox"],
                         "gt": np.asarray(it["keypoints"], np.float64), "pred": points[ann_id]})
        return keypoint_report(rows, self.skeleton, self.spec.pck_thr, self.spec.use_occluded)

    def score_people(self, results: list[dict[str, Any]]) -> dict[str, float]:
        """COCO keypoint AP of persons that were found without the ground-truth boxes."""
        from cvlib.engine.keypoint import coco_keypoint_ap

        if not self.skeleton.sigmas:
            raise ExternalError("COCO keypoint AP needs the skeleton's sigmas; give the results an ann_id to "
                                "measure PCK")
        return coco_keypoint_ap(self.data, results, self.category, self.skeleton.sigmas, sorted(self.used))


def read_results(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ExternalError(f"{path} does not exist") from None
    except (OSError, ValueError, RecursionError) as e:
        raise ExternalError(f"{path.name} is not readable JSON: {e}") from None

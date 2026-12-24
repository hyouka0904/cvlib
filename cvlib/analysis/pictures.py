"""The same samples as several models see them: the input, the ground truth and what each model makes of it.

``pictures.json``: ``{"models": [{"name", "task", "metric", "value", "scored_by", "better"}], "rows": [{"key", "input",
"truth", "models": [...]}]}`` where each of ``input``, ``truth`` and ``models`` is ``{"image": file or null, "text",
"score"}``; the files are beside it. :mod:`cvlib.analysis.figure` lays them out for a paper.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cvlib.analysis import AnalysisError, samples
from cvlib.analysis.evaluating import Evaluation, Model, Settings, evaluate, scratch
from cvlib.core.config import load_recipe
from cvlib.engine import scores
from cvlib.engine.probe import Probe
from cvlib.engine.report import write_json_atomic
from cvlib.imageio import imread, imwrite
from cvlib.tasks import recipe_task

FILE = "pictures.json"
MAX_SAMPLES = 60
LONGEST = 1600  # pixels; larger pictures are made smaller

Cell = dict[str, Any]
Panels = dict[str, tuple[Any, Any, Any]]  # key -> input, truth, prediction: a picture, a text or both


class _Chosen(Probe):
    """Evaluates and draws the samples ``keys`` only. ``every``: the keys of the whole data, in its order, for a data
    set that does not name its samples."""

    def __init__(self, keys: list[str], every: list[str] | None = None) -> None:
        self.keys, self.every = set(keys), every
        self.plain = {k.rsplit("#", 1)[0] for k in keys}  # "name#2" is the second sample of that name
        self.count: dict[str, int] = {}
        self.taken: dict[str, Any] = {}  # the samples of a kit

    def choose(self, dataset: Any) -> list[int] | None:
        names = dataset_keys(dataset)
        if names is None and self.every and len(self.every) == len(dataset) and self.plain <= self.keys:
            names = self.every
        if names is None:
            return None
        found = [i for i, k in enumerate(names) if k in self.keys]
        return found or None

    def wants(self, key: str) -> bool:
        n = self.count[key] = self.count.get(key, 0) + 1
        return (f"{key}#{n}" if n > 1 else key) in self.keys

    def takes(self, samples: list[Any]) -> bool:
        self.taken = _by_key(samples)
        return True


class _Drawn(Probe):
    """Notes which samples an experiment draws: only those can be shown."""

    def __init__(self) -> None:
        self.taken: dict[str, Any] = {}

    def takes(self, samples: list[Any]) -> bool:
        self.taken = _by_key(samples)
        return True

    def among(self, s: dict[str, Any] | None) -> dict[str, Any] | None:
        if not s:
            return s
        drawn = {*self.taken, *map(str, range(len(self.taken)))}
        rows = [(k, v) for k, v in zip(s["keys"], s["values"]) if k in drawn]
        return {**s, "keys": [k for k, _ in rows], "values": [v for _, v in rows]} if rows else s


def _by_key(rows: list[Any]) -> dict[str, Any]:
    count: dict[str, int] = {}
    out = {}
    for s in rows:
        k = s.key or s.name
        n = count[k] = count.get(k, 0) + 1
        out[f"{k}#{n}" if n > 1 else k] = s
    return out


def dataset_keys(dataset: Any) -> list[str] | None:
    """The keys of the samples of a built-in task's data set, as its scores name them."""
    from cvlib.data.classification import ClassificationDataset
    from cvlib.data.coco import COCODetection
    from cvlib.data.keypoints import KeypointDataset
    from cvlib.data.segmentation import SegmentationDataset

    if isinstance(dataset, COCODetection):
        return [scores.key(im["id"], im["file_name"]) for im in dataset.images]
    if isinstance(dataset, ClassificationDataset):
        return [scores.key(im["id"], p) for im, p in zip(dataset.images, dataset.paths)]
    if isinstance(dataset, SegmentationDataset):
        return [scores.key(it["id"], it["image"]) for it in dataset.items]
    if isinstance(dataset, KeypointDataset):
        return [scores.key(it["image"]["id"], dataset.image_path(it["image"])) for it in dataset.items]
    return None


# ---------------------------------------------------------------------------- the built-in tasks, from their reports
def _json(folder: Path, name: str) -> dict[str, Any]:
    return json.loads((folder / name).read_text(encoding="utf-8"))


def _read(path: Any) -> np.ndarray:
    img = imread(str(path or ""))
    if img is None:
        raise AnalysisError(f"cannot read image {path}")
    return img


def _classes(folder: Path, keys: set[str], recipe: dict[str, Any]) -> Panels:
    r = _json(folder, "classification.json")
    names = [c["name"] for c in r["classes"]]
    windows = _windows(recipe, r) if r["task"] == "action" else None
    out: Panels = {}
    for p in r["predictions"]:
        k = scores._key(p)
        if k in keys:
            out[k] = (windows(p) if windows else _read(p["file"]), names[p["true"]],
                      f"{names[p['pred']]} {p['score']:.2f}")
    return out


def _windows(recipe: dict[str, Any], report: dict[str, Any]) -> Callable[[dict[str, Any]], np.ndarray]:
    from cvlib.data.action import ActionDataset, SequenceConfig
    from cvlib.kits.interaction import draw_pair

    data = ActionDataset(recipe["data"]["val"]["ann_file"], SequenceConfig.from_dict(report["sequence"]))

    def draw(p: dict[str, Any]) -> np.ndarray:
        x = np.asarray(data.x[p["image_id"]])
        return draw_pair(np.concatenate([x, np.zeros_like(x)], 2), data.skeleton.edges)
    return draw


def _segments(folder: Path, keys: set[str], recipe: dict[str, Any]) -> Panels:
    from cvlib.data.segmentation import overlay, read_mask

    r = _json(folder, "segmentation.json")
    ids = [int(c["id"]) for c in r["classes"]]
    out: Panels = {}
    for s in r["samples"]:
        k = scores._key(s)
        if k in keys:
            image = _read(s["file"])
            gt = read_mask(s["mask_file"], image.shape[:2])
            gt = np.where(np.isin(gt, ids), gt, 0).astype(np.uint8)
            pred = read_mask(folder / s["pred_file"], image.shape[:2])
            out[k] = (image, overlay(image, gt, r["classes"], 0.5),
                      (overlay(image, pred, r["classes"], 0.5), f"mIoU {s['mIoU']:.3f}"))
    return out


def _keypoints(folder: Path, keys: set[str], recipe: dict[str, Any]) -> Panels:
    from cvlib.viz import draw_keypoints

    r = _json(folder, "keypoints.json")
    edges = r["skeleton"].get("edges") or []
    out: Panels = {}
    for s in r["samples"]:
        k = scores._key(s)
        if k in keys:
            image = _read(s["file"])
            gt = [{"keypoints": [[x, y, 1.0 if v else 0.0] for x, y, v in i["gt"]]} for i in s["instances"]]
            pred = [{"keypoints": i["pred"]} for i in s["instances"] if i["pred"]]
            text = "" if s["pck"] is None else f"PCK {s['pck']:.3f}"
            out[k] = (image, draw_keypoints(image, gt, edges, 0.5), (draw_keypoints(image, pred, edges), text))
    return out


def draw_objects(image: np.ndarray, objects: list[dict[str, Any]], names: dict[int, str]) -> np.ndarray:
    """COCO annotations or results: boxes with their class, and the masks when they have them."""
    from pycocotools import mask as rle

    from cvlib.viz import _color, _corners, _label

    out, (h, w) = image.copy(), image.shape[:2]
    index = {c: i for i, c in enumerate(sorted(names))}
    width = max(1, round(max(h, w) / 500))
    for o in objects:
        seg, c = o.get("segmentation"), _color(index.get(o["category_id"], 0))
        if seg:
            if isinstance(seg, list):
                seg = rle.merge(rle.frPyObjects(seg, h, w))
            elif isinstance(seg.get("counts"), list):
                seg = rle.frPyObjects(seg, h, w)
            m = rle.decode(seg).astype(bool)
            if m.shape == (h, w):
                out[m] = (out[m] * 0.55 + np.float32(c) * 0.45).astype(np.uint8)
    for o in objects:
        if not o.get("bbox"):
            continue
        x, y, bw, bh = o["bbox"]
        c = _color(index.get(o["category_id"], 0))
        x1, y1, x2, y2 = _corners([x, y, x + bw, y + bh], out.shape)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, width)
        text = names.get(o["category_id"], str(o["category_id"]))
        _label(out, f"{text} {o['score']:.2f}" if "score" in o else text, x1, y1 - 2, c, max(0.4, 0.35 * width))
    return out


def _objects(folder: Path, keys: set[str], recipe: dict[str, Any], conf: float, masks: bool
             ) -> Panels:
    from cvlib.data.coco import COCODetection

    val = recipe["data"]["val"]
    data = COCODetection(val["ann_file"], val["img_dir"], None)
    raw = json.loads(Path(val["ann_file"]).read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in raw["categories"]}
    wanted = {im["id"]: (k, im) for im in data.images if (k := scores.key(im["id"], im["file_name"])) in keys}
    truth: dict[Any, list[Any]] = {i: [] for i in wanted}
    found: dict[Any, list[Any]] = {i: [] for i in wanted}
    for a in raw["annotations"]:
        if a["image_id"] in wanted and not a.get("iscrowd"):
            truth[a["image_id"]].append(a)
    for r in _json(folder, "predictions.json")["results"]:
        if r["image_id"] in wanted and r["score"] >= conf:
            found[r["image_id"]].append(r)
    out: Panels = {}
    for i, (k, im) in wanted.items():
        image = _read(data.img_dir / im["file_name"])
        gt = truth[i] if masks else [{**a, "segmentation": None} for a in truth[i]]
        out[k] = (image, draw_objects(image, gt, names), draw_objects(image, found[i], names))
    return out


# ---------------------------------------------------------------------------- every task
def _of_model(m: Model, keys: list[str], every: list[str] | None, settings: Settings, conf: float
              ) -> tuple[Evaluation, Panels]:
    recipe = load_recipe(m.recipe, m.overrides, m.weights)
    task = recipe_task(recipe).name
    probe = _Chosen(keys, every)
    with scratch() as tmp:
        try:
            e = evaluate(m, settings, tmp / "eval", probe, predictions=task in ("detect", "instance_seg"))
        except ValueError:
            if not probe.every:
                raise
            # a few samples may not be enough for the metric of the task: take them all
            probe = _Chosen(keys)
            e = evaluate(m, settings, tmp / "eval", probe, predictions=task in ("detect", "instance_seg"))
        kept = probe.taken
        folder, want = tmp / "eval", set(keys)
        if e.task in ("detect", "instance_seg"):
            return e, _objects(folder, want, recipe, conf, e.task == "instance_seg")
        built_in = {"classify": _classes, "action": _classes, "semantic_seg": _segments, "keypoint": _keypoints}
        if e.task in built_in:
            return e, built_in[e.task](folder, want, recipe)
        out: Panels = {}
        if e.task == "own":  # its pictures have names or numbers; its scores too
            by_number = {str(i): s for i, s in enumerate(kept.values())}
            for k in keys:
                s = kept.get(k) or by_number.get(k)
                if s is not None:
                    out[k] = (*(s.panels() if s.panels else (None, None)), (s.draw(), s.note))[:3]
            if not kept:
                raise AnalysisError(f"{m.name}: evaluate of the experiment returns no images, so there is nothing to "
                                    "show")
            return e, out
        for k, s in kept.items():
            if k in want:
                out[k] = s.panels() if s.panels else (None, None, (s.draw(), s.note))
        return e, out


def _cell(value: Any, out: Path, name: str, score: float | None = None) -> Cell | None:
    if value is None:
        return None
    image, text = value if isinstance(value, tuple) else (None, value) if isinstance(value, str) else (value, "")
    file = None
    if image is not None:
        f = LONGEST / max(image.shape[:2])
        if f < 1:
            image = cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        file = f"pictures/{name}.png"
        (out / "pictures").mkdir(parents=True, exist_ok=True)
        if not imwrite(out / file, image):
            raise OSError(f"cannot write {out / file}")
    return {"image": file, "text": text, "score": score}


def run(models: list[Model], out: Path, settings: Settings | None = None, keys: list[str] | None = None,
        count: int = 12, conf: float = 0.3, known: list[dict[str, Any] | None] | None = None,
        progress: Callable[[float, str], None] | None = None) -> dict[str, Any]:
    """``keys``: the samples; else ``count`` that tell the models apart (:func:`cvlib.analysis.samples.choose`), or of
    experiments without scores the first that they draw.
    ``known``: the scores of the models when they were measured before."""
    settings = settings or Settings()
    say = progress or (lambda f, t: None)
    if keys and len(set(keys)) > MAX_SAMPLES or count > MAX_SAMPLES:
        raise AnalysisError(f"at most {MAX_SAMPLES} samples")
    keys = list(dict.fromkeys(keys or []))
    known = list(known or [None] * len(models))
    steps, at = len(models) * (1 if keys else 2), 0
    if not keys:
        chosen_from, all_draw = list(known), None
        for i, m in enumerate(models):
            own_task = recipe_task(load_recipe(m.recipe, m.overrides, m.weights)).name == "own"
            if known[i] is None or own_task:
                drawn = _Drawn()
                with scratch() as tmp:
                    known[i] = evaluate(m, settings, tmp / "eval", drawn).scores
                chosen_from[i] = drawn.among(known[i]) if own_task else known[i]
                if own_task:
                    all_draw = [k for k in (drawn.taken if all_draw is None else all_draw) if k in drawn.taken]
            at += 1
            say(at / (steps + 1), f"{m.name}: scored")
        if all_draw and not (chosen_from[0] and chosen_from[-1]):  # an experiment need not score its samples
            keys = all_draw[:count]
        else:
            keys = samples.choose(chosen_from, [m.name for m in models], count)
    rows: list[dict[str, Any]] = [{"key": k, "input": None, "truth": None, "models": []} for k in keys]
    heads, empty = [], []
    for i, m in enumerate(models):
        every = known[i]["keys"] if known[i] else None
        e, panels = _of_model(m, keys, every, settings, conf)
        missing = [k for k in keys if k not in panels]
        if missing:
            empty.append(f"{m.name} has no sample {missing[0]}" + (f" (and {len(missing) - 1} more)" if missing[1:]
                                                                   else ""))
        own = e.scores or known[i]
        values = dict(zip(own["keys"], own["values"])) if own else {}
        if known[i]:
            values = {**values, **dict(zip(known[i]["keys"], known[i]["values"]))}
        for n, (k, row) in enumerate(zip(keys, rows)):
            given, truth, pred = panels.get(k, (None, None, None))
            row["input"] = row["input"] or _cell(given, out, f"{n:03d}-input")
            row["truth"] = row["truth"] or _cell(truth, out, f"{n:03d}-truth")
            row["models"].append(_cell(pred, out, f"{n:03d}-model{i}", values.get(k)))
        heads.append({"name": m.name, "task": e.task, "scored_by": own["name"] if own else None,
                      "better": own["better"] if own else e.better})
        at += 1
        say(at / (steps + 1), f"{m.name}: drawn")
    shown = [r for r in rows if any(r["models"])]
    if not shown:
        raise AnalysisError("; ".join(empty) or "there is nothing to show")
    data = {"models": heads, "rows": shown, "left_out": empty, "conf": conf}
    write_json_atomic(out / FILE, data)
    say(1.0, "done")
    return data

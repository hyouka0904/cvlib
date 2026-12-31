"""Single-image inference from a recipe and weights, plus content hashes used to identify inputs.

Used by pipeline model nodes and by tracking. Weights are identified by content: a local checkpoint
by the SHA-256 of its file, an official source by its registered hash. Hashes of large files are
remembered (keyed by path, size and modification time) in ``$CVLIB_HOME/cache/hashes.json``.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from cvlib.core.files import replace_file
from cvlib.weights.convert import checkpoint_contents

_HASH_LOCK = threading.Lock()


def _hash_index() -> Path:
    from cvlib.home import cvlib_home

    return cvlib_home() / "cache" / "hashes.json"


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's content, remembered by (path, size, mtime) so a large video is read once."""
    from cvlib.weights.download import sha256sum

    p = Path(path).resolve()
    st = p.stat()
    key = f"{p}|{st.st_size}|{st.st_mtime_ns}"
    index = _hash_index()
    with _HASH_LOCK:
        try:
            known = json.loads(index.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            known = {}
        if key in known:
            return known[key]
    digest = sha256sum(p)
    with _HASH_LOCK:
        try:
            known = json.loads(index.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            known = {}
        known = {k: v for k, v in known.items() if not k.startswith(f"{p}|")}
        known[key] = digest
        tmp = index.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        try:  # only a shortcut: another process may be reading it (Windows), the disk may be full
            index.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(known), encoding="utf-8")
            replace_file(tmp, index)
        except OSError:
            tmp.unlink(missing_ok=True)
    return digest


def weights_spec(value: str) -> dict[str, Any]:
    """``--weights`` value -> :func:`cvlib.api.load_pretrained` config: an official source name, a
    ``path:converter`` pair, or a cvlib checkpoint path."""
    from cvlib.weights.convert import CONVERTERS
    from cvlib.weights.download import SOURCES

    if value in SOURCES:
        return {"source": value}
    # path:converter, but only for a known converter: a Windows path ("C:\\w\\x.pt") has a colon too
    path, _, converter = value.rpartition(":")
    if path and converter in CONVERTERS and not Path(value).exists():
        return {"path": path, "converter": converter}
    return {"path": value}


def check_weights(value: str) -> dict[str, Any]:
    """:func:`weights_spec` of weights that exist, else an error that says what was meant."""
    from cvlib.weights.download import SOURCES

    spec = weights_spec(value)
    if "path" in spec and not Path(spec["path"]).exists():
        close = difflib.get_close_matches(value, SOURCES, n=3)
        raise ValueError(f"no weights '{value}': neither a file nor a published name (cvlib weights list)"
                         + (f"; did you mean {' or '.join(close)}?" if close else ""))
    return spec


def weights_identity(value: str) -> dict[str, Any]:
    """What the weights are, by content: ``{"weights", "kind", "sha256"}``."""
    from cvlib.weights.download import SOURCES

    spec = weights_spec(value)
    if "source" in spec:
        return {"weights": value, "kind": "official", "sha256": SOURCES[value].sha256}
    p = Path(spec["path"])
    return {"weights": value, "kind": "file", "path": str(p.resolve()),
            "sha256": file_sha256(p) if p.is_file() else None}


def model_signature(recipe: dict[str, Any]) -> str:
    """Hash of what decides a model's predictions besides its weights: graph (without the editor's layout),
    classes, scale, input size, resize mode, normalisation, crop and postprocess settings."""
    from cvlib.api import graph_spec_from_recipe
    from cvlib.custom.snapshot import code_identity, own_types

    spec = graph_spec_from_recipe(recipe).model_copy(update={"layout": {}})
    keys = ("num_classes", "scale", "head_node", "graph_overrides", "input", "keypoints", "postprocess")
    data = recipe.get("data") or {}
    blob = {"graph": repr(spec), "recipe": {k: recipe.get(k) for k in keys} |
            ({"sequence": recipe["sequence"]} if recipe.get("sequence") else {}),
            "img_size": data.get("img_size"), "input_size": data.get("input_size")}
    if own := own_types(spec):
        blob["code"] = code_identity(own, spec.code)
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()


def pick_device(device: str | None) -> Any:
    """``torch.device`` of a name; ``None`` or ``"auto"`` means the GPU when there is one."""
    import torch

    return torch.device(device if device and device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))


def input_size(recipe: dict[str, Any], default: int = 640) -> tuple[int, int]:
    """The recipe's ``data.img_size`` as ``(height, width)``."""
    size = (recipe.get("data") or {}).get("img_size", default)
    return (size, size) if isinstance(size, int) else tuple(size)


def _load(recipe: dict[str, Any], weights: str | None, device: Any) -> tuple[Any, Any]:
    """``(detector in eval mode on device, load report)``; random without weights."""
    from cvlib.api import detector_from_recipe, load_pretrained
    from cvlib.weights.convert import LoadReport

    det = detector_from_recipe(recipe, with_criterion=False)
    report = load_pretrained(det, weights_spec(weights)) if weights else LoadReport()
    return det.to(device).eval(), report


class Predictor:
    """A detector or instance-segmentation model loaded for inference on single BGR images. ``conf`` decides what is
    kept, not the threshold of the recipe, which is made for evaluations."""

    def __init__(self, recipe_path: str | Path, weights: str | None, overrides: list[str] | None = None,
                 device: str | None = None, conf: float = 0.05, num_classes: int | None = None) -> None:

        from cvlib.core.config import load_recipe
        from cvlib.data.names import fill_num_classes, recipe_class_names
        from cvlib.tasks import recipe_task

        recipe = load_recipe(recipe_path, overrides, weights)
        if num_classes is not None:
            recipe["num_classes"] = num_classes
        fill_num_classes(recipe)
        recipe["postprocess"] = {**(recipe.get("postprocess") or {}), "score_thr": float(conf)}
        self.recipe = recipe
        self.task = recipe_task(recipe).name
        self.device = pick_device(device)
        self.det, self.report = _load(recipe, weights, self.device)
        if weights:
            check_whole_load(self.report, Path(recipe_path).name, "detector")
        self.summary = self.report.summary() if weights else "random initialisation"
        self.size = input_size(recipe)
        self.names = recipe_class_names(recipe)
        self.num_classes = int(recipe["num_classes"])
        self.signature = model_signature(recipe)

    def __call__(self, image: np.ndarray, conf: float | None = None
                 ) -> tuple[Any, list[list[float] | None] | None]:
        """``(Detections in original pixels on the CPU, mask polygons or None)``. ``conf`` replaces the confidence
        the model was loaded with, from now on."""
        import torch

        from cvlib.data.transforms import resize_image
        from cvlib.engine.inference import detection_polygons

        if conf is not None:
            self.det.postprocess.score_thr = float(conf)
        with torch.inference_mode():
            img, r = resize_image(image, self.size, self.det.input_spec.resize,
                                  self.det.input_spec.resize_pad_value())
            x = torch.from_numpy(img).permute(2, 0, 1).float()[None].to(self.device)
            d = self.det.predict(x)[0].to("cpu").unresize(r)
        if conf is not None:  # the postprocess of an own module may know no threshold
            d = d.pick(d.scores >= conf)
        return d, detection_polygons(d, r, image.shape[:2])


def resolve_classes(recipe: dict[str, Any], weights: str | None) -> list[dict[str, Any]] | None:
    """A classifier's class map: the checkpoint's (written by training) checked against the recipe's
    ``classes``; sets ``num_classes`` and ``class_names`` in ``recipe``. ``None`` if neither has one."""
    from cvlib.data.classification import check_class_map, checkpoint_classes

    ckpt = checkpoint_classes(weights_spec(weights).get("path", "")) if weights else None
    rec = recipe.get("classes")
    if ckpt and rec:
        check_class_map(ckpt, rec, "the checkpoint", "the recipe")
    classes = ckpt or rec
    if classes:
        if recipe.get("num_classes") not in (None, len(classes)):
            raise ValueError(f"recipe num_classes={recipe['num_classes']} but the class map has {len(classes)} classes")
        recipe["num_classes"] = len(classes)
        recipe["classes"] = classes
        recipe["class_names"] = [c["name"] for c in classes]
    return classes


def check_whole_load(report: Any, recipe_name: str, noun: str) -> None:
    """Refuse a checkpoint that leaves part of the model random: it would give confident nonsense."""
    if report.missing or report.shape_mismatch or not report.loaded:
        raise ValueError(f"the weights do not fit the {noun} built from {recipe_name} ({report.summary()}); "
                         "use the checkpoint trained with this recipe")


class ClassifierPredictor:
    """An image classifier loaded for inference on BGR images (whole images or crops)."""

    task = "classify"

    def __init__(self, recipe_path: str | Path, weights: str, overrides: list[str] | None = None,
                 device: str | None = None, expected_classes: list[dict[str, Any]] | None = None,
                 batch: int = 32) -> None:

        from cvlib.core.config import load_recipe
        from cvlib.data.classification import check_class_map
        from cvlib.data.names import recipe_class_names
        from cvlib.tasks import recipe_task

        recipe = load_recipe(recipe_path, overrides, weights)
        if recipe_task(recipe).name != "classify":
            raise ValueError(f"{recipe_path} is a {recipe_task(recipe).label.lower()} recipe, not a classifier")
        self.classes = resolve_classes(recipe, weights)
        if expected_classes is not None:
            check_class_map(self.classes, expected_classes, "the classifier", "the project's classes")
        if recipe.get("num_classes") is None:
            raise ValueError("the classifier's classes are unknown: use a checkpoint from cvlib training or set "
                             "classes / num_classes in the recipe")
        self.recipe = recipe
        self.device = pick_device(device)
        self.det, self.report = _load(recipe, weights, self.device)
        check_whole_load(self.report, Path(recipe_path).name, "classifier")
        self.size = input_size(recipe, 224)
        self.names = recipe_class_names(recipe)
        self.num_classes = int(recipe["num_classes"])
        self.batch = max(1, int(batch))
        self.signature = model_signature(recipe)

    def classify(self, images: list[np.ndarray]) -> list[Any]:
        """``ClassScores`` (on the CPU) for each BGR image, in order."""
        import torch

        from cvlib.data.classification import cls_crop, prepare

        out: list[Any] = []
        with torch.inference_mode():
            for i in range(0, len(images), self.batch):
                x = torch.cat([prepare(im, self.size, self.det.input_spec.resize, cls_crop(self.recipe))
                               for im in images[i:i + self.batch]]).to(self.device)
                out += [s.to("cpu") for s in self.det.predict(x)]
        return out

    def describe(self, scores: Any, k: int = 3) -> dict[str, Any]:
        """JSON record of one result: ``label`` (output index), ``id``, ``name``, ``score`` and the top ``k``."""
        top = scores.topk(min(k, self.num_classes))
        rec = {"label": scores.label, "score": round(scores.score, 5),
               "top": [{"label": i, "name": self.name(i), "score": round(s, 5)} for i, s in top]}
        rec["name"] = self.name(scores.label)
        if self.classes:
            rec["class_id"] = self.classes[scores.label]["id"]
        return rec

    def name(self, label: int) -> str:
        return self.names[label] if 0 <= label < len(self.names) else str(label)


class SegmentationPredictor:
    """A semantic segmenter loaded for inference on BGR images. Results are on the original image size."""

    task = "semantic_seg"

    def __init__(self, recipe_path: str | Path, weights: str, overrides: list[str] | None = None,
                 device: str | None = None, expected_classes: list[dict[str, Any]] | None = None) -> None:

        from cvlib.core.config import load_recipe
        from cvlib.data.classification import check_class_map
        from cvlib.data.segmentation import seg_class_map, seg_resize
        from cvlib.tasks import recipe_task

        recipe = load_recipe(recipe_path, overrides, weights)
        if recipe_task(recipe).name != "semantic_seg":
            raise ValueError(f"{recipe_path} is a {recipe_task(recipe).label.lower()} recipe, not a semantic segmenter")
        classes = resolve_classes(recipe, weights)
        if not classes:
            raise ValueError("the segmenter's classes are unknown: use a checkpoint from cvlib training or set "
                             "classes in the recipe")
        self.classes = seg_class_map(classes)
        if expected_classes is not None:
            check_class_map(self.classes, expected_classes, "the segmenter", "the project's classes")
        self.recipe = recipe
        self.device = pick_device(device)
        self.det, self.report = _load(recipe, weights, self.device)
        check_whole_load(self.report, Path(recipe_path).name, "segmenter")
        self.size = input_size(recipe, 512)
        self.resize = seg_resize(recipe)
        self.num_classes = len(self.classes)
        self.names = [c["name"] for c in self.classes]
        self.signature = model_signature(recipe)

    def segment(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(index [H, W] uint8, confidence [H, W] float32)`` on the original image size."""
        import torch

        from cvlib.data.segmentation import prepare, unresize_probs

        x, ratio = prepare(image, self.size, self.resize)
        with torch.inference_mode():
            probs = self.det.predict(x.to(self.device))[0].probs
            full = unresize_probs(probs, image.shape[:2], ratio, self.resize)
            conf, idx = full.max(0)
        return idx.byte().cpu().numpy(), conf.float().cpu().numpy()

    def to_ids(self, index: np.ndarray, confidence: np.ndarray | None = None, threshold: float = 0.0) -> np.ndarray:
        """Model indices → raw class ids (``uint8``); pixels below ``threshold`` confidence become 0 (unlabelled)."""
        from cvlib.data.segmentation import IGNORE_VALUE, index_to_id

        ids = index_to_id(self.classes)[index]
        if confidence is not None and threshold > 0:
            ids = np.where(confidence >= threshold, ids, IGNORE_VALUE).astype(np.uint8)
        return ids

    def describe(self, ids: np.ndarray) -> dict[str, Any]:
        """Pixel share of each class in a raw-id mask."""
        hist = np.bincount(ids.ravel(), minlength=256)
        total = int(ids.size)
        return {"classes": [{"id": c["id"], "name": c["name"], "color": c["color"], "pixels": int(hist[c["id"]]),
                             "share": round(int(hist[c["id"]]) / total, 5) if total else 0.0} for c in self.classes],
                "unlabelled": int(hist[0])}


class KeypointPredictor:
    """A top-down keypoint model loaded for inference: keypoints of given boxes on BGR images, in original
    image pixels (continuous coordinates, see :mod:`cvlib.data.keypoints`). The skeleton and the crop settings
    come from the checkpoint (or the recipe)."""

    task = "keypoint"

    def __init__(self, recipe_path: str | Path, weights: str, overrides: list[str] | None = None,
                 device: str | None = None, expected_skeleton: Any = None) -> None:

        from cvlib.core.config import load_recipe
        from cvlib.data.keypoints import KptConfig, Skeleton, check_skeleton
        from cvlib.engine.keypoint import heatmap_size
        from cvlib.tasks import recipe_task

        recipe = load_recipe(recipe_path, overrides, weights)
        if recipe_task(recipe).name != "keypoint":
            raise ValueError(f"{recipe_path} is a {recipe_task(recipe).label.lower()} recipe, not a keypoint model")
        ckpt = checkpoint_contents(weights_spec(str(weights)).get("path", ""))
        sk = ckpt.get("skeleton") or recipe.get("skeleton")
        if not sk:
            raise ValueError("the keypoint model's skeleton is unknown: use a checkpoint from cvlib training or set "
                             "skeleton in the recipe")
        self.skeleton = Skeleton.from_dict(sk)
        self.warnings: list[str] = []
        if expected_skeleton is not None:
            self.warnings = check_skeleton(self.skeleton, expected_skeleton, "the keypoint model", "the project")
        kc = ckpt.get("keypoint_config") or {}
        if kc:  # crop settings the model was trained with win over the recipe's
            data = recipe.setdefault("data", {})
            data["input_size"] = kc.get("input_size", data.get("input_size"))
            recipe.setdefault("keypoints", {}).update({k: kc[k] for k in ("padding", "sigma", "use_occluded")
                                                       if k in kc})
            recipe["postprocess"] = {"type": "KeypointPostprocess", **(recipe.get("postprocess") or {}),
                                     "shift": float(kc.get("shift", 0.0))}
        recipe["num_keypoints"] = self.skeleton.num_keypoints
        self.cfg = KptConfig.from_recipe(recipe)
        self.recipe = recipe
        self.device = pick_device(device)
        self.det, self.report = _load(recipe, weights, self.device)
        check_whole_load(self.report, Path(recipe_path).name, "keypoint model")
        self.heat_size = heatmap_size(self.det, self.cfg)
        self.fill = self.det.input_spec.pad_pixel() or (124.0, 116.0, 104.0)
        self.names = list(self.skeleton.keypoints)
        self.signature = model_signature(recipe)

    def predict(self, image: np.ndarray, boxes: Any, batch: int = 32, flip: bool = False) -> list[np.ndarray]:
        """``[K, 3]`` (x, y, confidence) per box ``[x, y, w, h]`` (original pixels; boxes may reach outside).
        ``flip``: average with the mirrored crop."""
        import torch

        from cvlib.data.keypoints import crop_matrix, crop_region, warp_crop
        from cvlib.engine.keypoint import predict_crops, to_image

        boxes = [list(map(float, b)) for b in boxes]
        out: list[np.ndarray] = []
        for i in range(0, len(boxes), batch):
            mats, crops = [], []
            for b in boxes[i:i + batch]:
                m = crop_matrix(crop_region(b, self.cfg.aspect, self.cfg.padding), self.cfg.input_size)
                mats.append(m)
                crops.append(warp_crop(image, m, self.cfg.input_size, self.fill).transpose(2, 0, 1))
            x = torch.from_numpy(np.ascontiguousarray(np.stack(crops), dtype=np.float32))
            _, pts, conf = predict_crops(self.det, x, self.device,
                                          flip_pairs=list(self.skeleton.flip_pairs) if flip else None)
            out += [to_image(pts[k], conf[k], mats[k]) for k in range(len(mats))]
        return out

    def describe(self, kps: np.ndarray) -> dict[str, Any]:
        return {"keypoints": [{"name": n, "x": round(float(p[0]), 2), "y": round(float(p[1]), 2),
                               "score": round(float(p[2]), 4)} for n, p in zip(self.names, kps)],
                "score": round(float(np.mean(kps[:, 2])), 4) if len(kps) else 0.0}


def read_checkpoint(weights: str) -> dict[str, Any]:
    """The contents of a cvlib checkpoint; ``{}`` for anything else (the weights loader reports what is wrong)."""

    return checkpoint_contents(weights_spec(str(weights)).get("path", ""))


def resolve_action_model(recipe: dict[str, Any], weights: str, name: str = "the recipe") -> tuple[Any, Any]:
    """``(skeleton, sequence settings)`` of an action checkpoint. Fills ``num_keypoints``, ``num_classes`` and the
    class map in ``recipe``. Raises a ``ValueError`` that names what differs when the recipe asks for another
    skeleton, class map or preprocessing than the checkpoint was trained with."""
    from cvlib.data.action import SequenceConfig, check_sequence
    from cvlib.data.keypoints import Skeleton, check_skeleton

    ckpt = read_checkpoint(weights)
    if ckpt.get("task") != "action" or not ckpt.get("skeleton") or not ckpt.get("sequence"):
        raise ValueError(f"{Path(str(weights)).name} is not an action checkpoint (it holds no skeleton and sequence "
                         "settings); use a checkpoint from cvlib action training")
    skeleton, seq = Skeleton.from_dict(ckpt["skeleton"]), SequenceConfig.from_dict(ckpt["sequence"])
    if recipe.get("skeleton"):
        check_skeleton(skeleton, recipe["skeleton"], "the checkpoint", name)
    if recipe.get("sequence"):
        check_sequence(seq, recipe["sequence"], "the checkpoint", name)
    if not resolve_classes(recipe, weights):
        raise ValueError("the checkpoint has no class map; use a checkpoint from cvlib action training")
    recipe["num_keypoints"] = skeleton.num_keypoints
    recipe["sequence"] = seq.to_dict()
    return skeleton, seq


class ActionPredictor:
    """A skeleton action model loaded for inference on windows of one track (:mod:`cvlib.data.action`). The
    skeleton, the class map and the preprocessing come from the checkpoint; a recipe that disagrees is refused."""

    task = "action"

    def __init__(self, recipe_path: str | Path, weights: str, overrides: list[str] | None = None,
                 device: str | None = None) -> None:
        from cvlib.core.config import load_recipe
        from cvlib.tasks import recipe_task

        recipe = load_recipe(recipe_path, overrides, weights)
        if recipe_task(recipe).name != "action":
            raise ValueError(f"{recipe_path} is a {recipe_task(recipe).label.lower()} recipe, not an action model")
        self.skeleton, self.sequence = resolve_action_model(recipe, weights)
        self.classes = recipe["classes"]
        self.recipe = recipe
        self.device = pick_device(device)
        self.det, self.report = _load(recipe, weights, self.device)
        check_whole_load(self.report, Path(recipe_path).name, "action model")
        self.names = [c["name"] for c in self.classes]
        self.signature = model_signature(recipe)

    def classify(self, windows: list[np.ndarray], batch: int = 64) -> np.ndarray:
        """Class probabilities ``[N, C]`` of the windows' input tensors ``[3, T, K]``."""
        import torch

        out = [np.zeros((0, len(self.names)))]
        with torch.inference_mode():
            for i in range(0, len(windows), batch):
                x = torch.from_numpy(np.stack(windows[i:i + batch])).to(self.device)
                out.append(np.stack([s.probs.cpu().numpy() for s in self.det.predict(x)]).astype(np.float64))
        return np.concatenate(out)

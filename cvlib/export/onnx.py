"""ONNX export of every task.

Image models take ``images``: float32 ``[B, 3, H, W]``, BGR, 0-255 (the same input as the PyTorch model;
normalisation is inside the graph). Action models take ``skeletons``: float32 ``[B, 3, T, K]`` from
:func:`cvlib.data.action.window_input`. The outputs are the postprocess's ``deploy`` outputs, listed with their
meaning in ``docs/en/features/inference-export-weights.md``.

Everything around the graph (resize rule, class names, thresholds, skeleton) is written into the file's metadata
under the key ``cvlib`` as JSON (:func:`describe`); :mod:`cvlib.export.runtime` runs a file from that alone.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

FIXED_SIZE = {"FCOSHead": "anchors", "RTDETRDecoder": "anchors", "DFINEDecoder": "anchors",
              "ViTEmbed": "positions"}  # what is traced for one input size
DYNAMIC = ("none", "batch", "size")  # "size" means batch, height and width


class ExportWrapper(nn.Module):
    def __init__(self, detector: nn.Module) -> None:
        super().__init__()
        if not getattr(detector.postprocess, "deploy_outputs", None):
            raise TypeError(f"{type(detector.postprocess).__name__} does not support ONNX export")
        self.detector = detector

    def forward(self, images: torch.Tensor) -> Any:
        return self.detector.postprocess.deploy(self.detector.model(self.detector.normalize(images)))


def output_names(detector: nn.Module) -> list[str]:
    return list(getattr(detector.postprocess, "deploy_outputs", ["output"]))


def _task(detector: nn.Module) -> str:
    return getattr(detector.model.spec, "task", "detect")


def example_input(detector: nn.Module, size: int | tuple[int, int], batch: int = 1, seed: int = 0) -> torch.Tensor:
    """Noise of the model's input shape. For an action model ``size`` is ``(samples, keypoints)``."""
    h, w = (size, size) if isinstance(size, int) else size
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(batch, 3, h, w, generator=g)
    if _task(detector) == "action":
        x[:, :2] -= 0.5
        x[:, 2] = (x[:, 2] > 0.1).float()  # the third channel says whether the point is known
        return x
    return x * 255


def describe(detector: nn.Module, recipe: dict[str, Any], size: int | tuple[int, int]) -> dict[str, Any]:
    """What a program needs to run the exported file: input, preprocessing, classes and decoding."""
    from cvlib.data.names import recipe_class_names

    h, w = (size, size) if isinstance(size, int) else size
    task, post, spec = _task(detector), detector.postprocess, detector.input_spec
    out: dict[str, Any] = {"format": 1, "task": task, "outputs": output_names(detector),
                           "decode": type(post).__name__.removesuffix("Postprocess").lower()}
    if recipe.get("classes"):
        out["classes"] = [{"id": c["id"], "name": c["name"]} for c in recipe["classes"]]
    elif recipe_class_names(recipe):
        out["classes"] = [{"id": i, "name": n} for i, n in enumerate(recipe_class_names(recipe) or [])]
    if task == "action":
        out["input"] = {"name": "skeletons", "window": h, "keypoints": w}
        out["sequence"] = recipe.get("sequence")
    else:
        pad = spec.pad_pixel() if spec.resize == "keep_ratio" or task == "keypoint" else None
        out["input"] = {"name": "images", "height": h, "width": w, "color": "bgr", "range": [0, 255],
                        "resize": "crop" if task == "keypoint" else spec.resize,
                        "pad": list(pad or ((124.0, 116.0, 104.0) if task == "keypoint" else (114.0, 114.0, 114.0)))}
        if spec.resize == "center_crop":
            out["input"] |= {"crop_ratio": spec.crop_ratio, "interpolation": spec.interpolation}
    if task == "keypoint":
        from cvlib.data.keypoints import KptConfig

        out["input"]["padding"] = KptConfig.from_recipe(recipe).padding
        out["shift"] = getattr(post, "shift", 0.0)
    if recipe.get("skeleton") and task in ("keypoint", "action"):
        from cvlib.data.keypoints import Skeleton

        out["skeleton"] = Skeleton.from_any(recipe["skeleton"]).to_dict()
    for key in ("nms_iou", "max_det", "class_agnostic"):
        if hasattr(post, key):
            out[key] = getattr(post, key)
    if hasattr(post, "score_thr"):  # what an evaluation keeps; a picture needs a higher one
        out["score_thr"] = float(post.score_thr)
    return out


def export_onnx(detector: nn.Module, path: str | Path, size: int | tuple[int, int] = 640, batch: int = 1,
                opset: int = 18, dynamic: str = "none", meta: dict[str, Any] | None = None) -> Path:
    """Export ``detector`` (eval mode, CPU). ``dynamic``: which input dimensions stay free, ``none``, ``batch`` or
    ``size`` (batch, height and width). ``meta``: :func:`describe`, stored in the file."""
    if dynamic not in DYNAMIC:
        raise ValueError(f"dynamic must be one of {', '.join(DYNAMIC)}, got '{dynamic}'")
    detector = detector.eval().cpu()
    wrapper = ExportWrapper(detector).eval()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {}
    if dynamic != "none":
        batch = max(batch, 2)  # torch.export takes a dimension of 1 for a constant
        dims: dict[int, Any] = {0: "batch"}
        if dynamic == "size":
            if _task(detector) == "action":
                raise ValueError("an action model's window and keypoints are part of the model; use dynamic batch")
            fixed = next((n.type for n in detector.model.spec.nodes if n.type in FIXED_SIZE), None)
            if fixed:
                raise ValueError(f"{fixed} builds its {FIXED_SIZE[fixed]} for one input size; use dynamic batch")
            dims |= {2: "height", 3: "width"}
        kwargs["dynamic_shapes"] = ({k: torch.export.Dim.DYNAMIC for k in dims},)
    x = example_input(detector, size, batch)
    name = "skeletons" if _task(detector) == "action" else "images"
    with torch.no_grad():
        program = torch.onnx.export(wrapper, (x,), input_names=[name], output_names=output_names(detector),
                                    opset_version=opset, dynamo=True, verbose=False, **kwargs)
    if meta is not None:
        meta = {**meta, "input": {**meta["input"], "dynamic": dynamic}}
        program.model.metadata_props["cvlib"] = json.dumps(meta, ensure_ascii=False)
    program.save(str(path), external_data=False)
    return path


def check_onnx(detector: nn.Module, path: str | Path, size: int | tuple[int, int] = 640,
               seed: int = 0, image: str | Path | None = None, batch: int = 1) -> dict[str, float]:
    """Run the ONNX file with onnxruntime and return the max abs difference per output.

    Without ``image`` the input is uniform noise. Noise is fine for dense outputs
    but makes a top-k detector's scores nearly tied, so positions can swap; pass a
    real image to compare top-k outputs element by element.
    """
    import numpy as np
    import onnxruntime as ort

    h, w = (size, size) if isinstance(size, int) else size
    if image is not None:
        from cvlib.data.transforms import resize_image
        from cvlib.imageio import imread

        resize = getattr(getattr(detector, "input_spec", None), "resize", "letterbox")
        if resize == "keep_ratio":  # the export has a fixed input size
            resize = "letterbox"
        img, _ = resize_image(imread(str(image)), (h, w), resize)
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()[None]
    else:
        x = example_input(detector, (h, w), batch, seed)
    with torch.no_grad():
        ref = ExportWrapper(detector.eval().cpu())(x)
    ref = ref if isinstance(ref, (tuple, list)) else (ref,)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    outs = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})
    for name, o, r in zip(output_names(detector), outs, ref):
        if tuple(o.shape) != tuple(r.shape):
            raise RuntimeError(f"output '{name}' is {tuple(o.shape)} in ONNX Runtime but {tuple(r.shape)} in PyTorch")
    return {name: float(np.abs(o.astype(np.float64) - r.double().numpy()).max())
            for name, o, r in zip(output_names(detector), outs, ref)}


def load_for_export(recipe_path: str | Path, weights: str | None, overrides: list[str] | None = None
                    ) -> tuple[Any, dict[str, Any], tuple[int, int], str]:
    """``(detector, resolved recipe, input size, load summary)``. The class map, skeleton and preprocessing come
    from the checkpoint as they do for prediction, so what is exported is what was trained."""
    from cvlib.api import detector_from_recipe, load_pretrained
    from cvlib.core.config import load_recipe
    from cvlib.data.names import fill_num_classes
    from cvlib.engine import predictor as P
    from cvlib.tasks import recipe_task

    recipe = load_recipe(recipe_path, overrides, weights)
    task = recipe_task(recipe).name
    cls = {"classify": P.ClassifierPredictor, "semantic_seg": P.SegmentationPredictor,
           "keypoint": P.KeypointPredictor, "action": P.ActionPredictor}.get(task) if weights else None
    if cls:
        p = cls(recipe_path, weights, overrides, device="cpu")
        det, recipe, summary = p.det, p.recipe, p.report.summary()
        if getattr(p, "skeleton", None) is not None:
            recipe["skeleton"] = p.skeleton.to_dict()
    else:
        recipe.pop("pretrained", None)
        if weights:
            P.resolve_classes(recipe, weights)
        fill_num_classes(recipe)
        det = detector_from_recipe(recipe, with_criterion=False)
        summary = ""
        if weights:
            report = load_pretrained(det, P.weights_spec(weights))
            P.check_whole_load(report, Path(recipe_path).name, f"model with {recipe['num_classes']} classes")
            summary = report.summary()
    if task == "action":
        from cvlib.data.action import SequenceConfig

        embed = next(n for n in det.model.spec.nodes if n.type == "SkeletonEmbed")
        size = (SequenceConfig.from_dict(recipe.get("sequence")).window, int(embed.args.get("num_keypoints", 17)))
    elif task == "keypoint":
        from cvlib.data.keypoints import KptConfig

        w, h = KptConfig.from_recipe(recipe).input_size
        size = (h, w)
    else:
        size = P.input_size(recipe, {"classify": 224, "semantic_seg": 512}.get(task, 640))
    return det.eval(), recipe, size, summary

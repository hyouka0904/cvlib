"""Detector: a graph model plus its criterion and postprocess."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import nn

from cvlib.core.registry import POSTPROCESS
from cvlib.detectors.losses import CombinedLoss, build_criterion
from cvlib.graph.model import GraphModel, build_graph_model
from cvlib.graph.spec import GraphSpec
from cvlib.kits import kit_class
from cvlib.tasks import TASKS


@dataclass
class Detections:
    """Unified detector output for one image.

    ``boxes`` are ``xyxy`` in pixel coordinates of the image they refer to.

    Instance-segmentation models also fill ``masks``: per-detection mask probabilities ``[N, Hm, Wm]``
    in *network* coordinates at ``mask_stride`` (they do not follow :meth:`unresize`; use
    :meth:`image_masks` to map them onto the original image).
    """

    boxes: torch.Tensor  # [N, 4]
    scores: torch.Tensor  # [N]
    labels: torch.Tensor  # [N] contiguous class index
    masks: torch.Tensor | None = None  # [N, Hm, Wm] probabilities, network coordinates
    mask_stride: int = 4
    roi_masks: bool = False  # masks are [N, m, m] probabilities inside each box (two-stage models), not image maps

    def _with(self, boxes: torch.Tensor) -> Detections:
        return replace(self, boxes=boxes)

    def pick(self, index: Any) -> Detections:
        """A subset (slice, index or boolean tensor), masks included."""
        return replace(self, boxes=self.boxes[index], scores=self.scores[index], labels=self.labels[index],
                       masks=None if self.masks is None else self.masks[index])

    def to(self, device: torch.device | str) -> Detections:
        masks = self.masks.to(device) if self.masks is not None else None
        return replace(self, boxes=self.boxes.to(device), scores=self.scores.to(device),
                       labels=self.labels.to(device), masks=masks)

    def image_masks(self, ratio: float | tuple[float, float], orig_size: tuple[int, int],
                    threshold: float = 0.5) -> torch.Tensor:
        """Binary masks ``bool [N, H, W]`` on the original image (``orig_size`` = (H, W)).

        Call after :meth:`unresize`: ``boxes`` must already be in original pixels; each mask is cleared
        outside its box."""
        from cvlib.ops.masks import paste_masks, paste_roi_masks

        if self.masks is None:
            raise ValueError("these detections have no masks (not an instance segmentation model)")
        if self.roi_masks:
            return paste_roi_masks(self.masks, self.boxes, orig_size, threshold)
        return paste_masks(self.masks, self.mask_stride, ratio, orig_size, self.boxes, threshold)

    def scale_boxes(self, factor: float | tuple[float, float]) -> Detections:
        """Multiply box coordinates by ``factor`` (a scalar or ``(fx, fy)``)."""
        if isinstance(factor, (tuple, list)):
            fx, fy = factor
            factor_t = torch.tensor([fx, fy, fx, fy], dtype=self.boxes.dtype, device=self.boxes.device)
            return self._with(self.boxes * factor_t)
        return self._with(self.boxes * factor)

    def unresize(self, ratio: float | tuple[float, float]) -> Detections:
        """Map boxes from network coordinates back to the original image (``ratio`` from the transform)."""
        if isinstance(ratio, (tuple, list)):
            return self.scale_boxes((1.0 / ratio[0], 1.0 / ratio[1]))
        return self.scale_boxes(1.0 / ratio)

    def __len__(self) -> int:
        return int(self.boxes.shape[0])


@dataclass
class InputSpec:
    """How images are fed to the network."""

    color: str = "bgr"  # channel order the network expects: "bgr" | "rgb"
    scale: float = 1.0  # multiply pixel values (0-255) by this
    mean: tuple[float, float, float] | None = None  # applied after scale
    std: tuple[float, float, float] | None = None
    resize: str = "letterbox"  # "letterbox" (keep aspect, pad) | "stretch" (DETR-style) | "keep_ratio" (FCOS-style)
    # | "center_crop" (classification evaluation)
    crop_ratio: float = 0.875  # center_crop: crop size / resized short side
    interpolation: str = "linear"  # center_crop: "linear" (OpenCV) | "bilinear" | "bicubic" (Pillow, antialiased)

    def __post_init__(self) -> None:
        if self.interpolation not in ("linear", "bilinear", "bicubic"):
            raise ValueError(f"input.interpolation '{self.interpolation}' is not one of linear, bilinear, bicubic")
        if not 0 < self.crop_ratio <= 1:
            raise ValueError(f"input.crop_ratio must be in (0, 1], got {self.crop_ratio}")

    @staticmethod
    def from_cfg(cfg: dict[str, Any] | None) -> InputSpec:
        cfg = dict(cfg or {})
        for k in ("mean", "std"):
            if cfg.get(k) is not None:
                cfg[k] = tuple(cfg[k])
        return InputSpec(**cfg)

    def pad_pixel(self) -> tuple[float, float, float] | None:
        """BGR 0-255 pixel that normalises to zero (the mean colour); ``None`` without a mean.

        Padding with it matches frameworks that pad after normalisation (torchvision detection models)."""
        if self.mean is None:
            return None
        rgb_or_bgr = [m / self.scale for m in self.mean]
        bgr = rgb_or_bgr[::-1] if self.color == "rgb" else rgb_or_bgr
        return (float(bgr[0]), float(bgr[1]), float(bgr[2]))

    def resize_pad_value(self) -> tuple[float, float, float] | None:
        """Fill for ``keep_ratio`` resizing (mean colour); ``None`` (default fill) for other modes."""
        return self.pad_pixel() if self.resize == "keep_ratio" else None


class Detector(nn.Module):
    def __init__(self, graph: GraphModel, criterion: nn.Module | None, postprocess: Any,
                 input_spec: InputSpec | None = None) -> None:
        super().__init__()
        self.model = graph
        self.criterion = criterion
        self.postprocess = postprocess
        self.input_spec = input_spec or InputSpec()
        mean = self.input_spec.mean or (0.0, 0.0, 0.0)
        std = self.input_spec.std or (1.0, 1.0, 1.0)
        self.register_buffer("_mean", torch.tensor(mean).view(1, -1, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor(std).view(1, -1, 1, 1), persistent=False)

    def normalize(self, images: torch.Tensor) -> torch.Tensor:
        """``images``: float tensor [B,3,H,W] (or clips [B,3,T,H,W]), BGR, values 0-255 (as produced by the data
        pipeline)."""
        if self.input_spec.color == "rgb":
            images = images.flip(1)
        images = images * self.input_spec.scale
        if self.input_spec.mean is not None or self.input_spec.std is not None:
            shape = (1, -1, *([1] * (images.dim() - 2)))
            images = (images - self._mean.view(shape)) / self._std.view(shape)
        return images

    def forward(self, images: torch.Tensor, targets: list[dict[str, torch.Tensor]] | None = None,
                **criterion_kwargs: Any) -> Any:
        out = self.model(self.normalize(images), targets=targets if self.training else None)
        if targets is None:
            return out
        return self.loss(out, targets, images, **criterion_kwargs)

    def loss(self, out: Any, targets: list[dict[str, torch.Tensor]], images: torch.Tensor | None = None,
             **criterion_kwargs: Any) -> dict[str, torch.Tensor]:
        """The criterion on the output ``out`` that the model has just given for ``images``."""
        if self.criterion is None:
            raise RuntimeError("detector was built without a criterion")
        if isinstance(self.criterion, CombinedLoss):  # own losses may look at more than the output
            criterion_kwargs.update(images=images, nodes=self.model.kept, model=self.model)
        try:
            return self.criterion(out, targets, **criterion_kwargs)
        finally:
            self.model.kept = {}  # they hold the whole backward graph

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> list[Detections]:
        """Run inference; boxes are in the input tensor's pixel coordinates."""
        return self.postprocess(self.model(self.normalize(images)))


def build_detector(graph_spec: GraphSpec, recipe: dict[str, Any], with_criterion: bool = True) -> Detector:
    kit = graph_spec.task in TASKS and TASKS[graph_spec.task].kit  # a kit decodes the model's output itself
    graph = build_graph_model(graph_spec)
    if kit:
        kit_class(kit)  # registers the task's criterion
    criterion = build_criterion(recipe) if with_criterion else None
    post = POSTPROCESS.build(recipe.get("postprocess") or {"type": "YOLOXPostprocess"}) if not kit else None
    if isinstance(criterion, CombinedLoss):
        graph.keep = criterion.nodes
    spec = InputSpec.from_cfg(recipe.get("input"))
    if graph_spec.task == "classify" and "resize" not in (recipe.get("input") or {}):
        spec.resize = "center_crop"  # the classification default, as in training and evaluation (cls_resize)
    return Detector(graph, criterion, post, spec)

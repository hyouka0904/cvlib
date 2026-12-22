"""Pipeline nodes for semantic segmentation: a class mask per image (``segmentation_model``) and its files
(``mask_output``: raw class-id PNGs, colour overlays and the class map).

Masks are at the original image size: the model's letterbox is undone before the per-pixel argmax, so a
mask pixel lines up with the image pixel it describes. Values are the class ids of the checkpoint's class
map (1..254); 0 means no class (under the node's confidence floor).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import Field

from cvlib.core.schema import Args
from cvlib.pipeline.nodes import ModelParams, Node, Port, RunContext, _safe_name, register, resolve_model
from cvlib.pipeline.spec import CheckContext, Issue
from cvlib.pipeline.types import Frame, SegmentationResult, SequenceInfo


class SegmenterParams(Args):
    recipe: str = ModelParams.model_fields["recipe"]
    weights: str = Field("", description="a segmenter checkpoint from cvlib training (it holds the class map)")
    job: int | None = ModelParams.model_fields["job"]
    checkpoint: str = ModelParams.model_fields["checkpoint"]
    overrides: list[str] = Field(default_factory=list, description="recipe overrides (key=value)")
    conf: float = Field(0.0, ge=0.0, le=1.0, description="pixels whose class probability is under this get no "
                                                         "class (0)")
    device: str = ModelParams.model_fields["device"]


@register
class SegmentationModel(Node):
    type, category, label = "segmentation_model", "model", "Segmentation Model"
    description = ("Semantic segmentation: a class for every pixel, as a mask the size of the input image "
                   "(class ids of the checkpoint's class map).")
    Params = SegmenterParams
    inputs = {"image": Port("Image", description="the image to segment")}
    outputs = {"mask": "SegMask"}
    timing = "segmenter"

    @classmethod
    def check(cls, node_id: str, p: SegmenterParams, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        from cvlib.pipeline.classify_nodes import check_trained_model  # (classify_nodes imports nodes, nodes us)

        return check_trained_model(node_id, p, ctx, "semantic_seg", "a semantic segmentation model")

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self.recipe_path, self.weights, self.overrides = resolve_model(self.p)  # type: ignore[arg-type]
        self._pred = None
        self.images = 0
        self.pixels: dict[int, int] = {}

    def _predictor(self):
        if self._pred is None:
            from cvlib.engine.predictor import SegmentationPredictor

            p: SegmenterParams = self.p  # type: ignore[assignment]
            device = p.device if p.device != "auto" else self.run.device
            self._pred = SegmentationPredictor(self.recipe_path, self.weights, self.overrides, device)
            self.run.log(f"[{self.id}] {self.recipe_path.stem} on {self._pred.device}: "
                         f"weights {self._pred.report.summary()}; classes {', '.join(self._pred.names)}")
        return self._pred

    def process(self, frame: Frame, inputs: dict[str, Any]) -> dict[str, Any]:
        import numpy as np

        pred = self._predictor()
        img = inputs["image"]
        img = img.image if isinstance(img, Frame) else img
        idx, conf = pred.segment(img)
        ids = pred.to_ids(idx, conf, self.p.conf)  # type: ignore[attr-defined]
        hist = np.bincount(ids.ravel(), minlength=256)
        for v in np.flatnonzero(hist):
            self.pixels[int(v)] = self.pixels.get(int(v), 0) + int(hist[v])
        self.images += 1
        return {"mask": SegmentationResult(ids, pred.classes)}

    def close(self) -> dict[str, Any]:
        names = {c["id"]: c["name"] for c in (self._pred.classes if self._pred else [])}
        return {"images": self.images,
                "pixels": {names.get(k, "unlabelled" if k == 0 else str(k)): v for k, v in sorted(self.pixels.items())}}

    def provenance(self) -> dict[str, Any]:
        from cvlib.engine.predictor import weights_identity
        from cvlib.engine.provenance import file_hash

        out = {"recipe": str(self.recipe_path), "recipe_sha256": file_hash(self.recipe_path),
               "overrides": self.overrides, "weights": weights_identity(self.weights), "task": "semantic_seg",
               "job": self.p.job, "conf": self.p.conf}  # type: ignore[attr-defined]
        if self._pred is not None:
            out.update(load_report=self._pred.report.summary(), model_signature=self._pred.signature,
                       device=str(self._pred.device), classes=self._pred.classes)
        return out


class MaskOutputParams(Args):
    folder: str = Field("masks", description="folder in the run folder for the class-id masks (PNG)")
    overlay_folder: str = Field("overlay", description="folder for the colour overlays (needs the image input)")
    color_folder: str = Field("", description="folder for colour masks without the image (empty: none)")
    alpha: float = Field(0.5, ge=0.0, le=1.0, description="overlay opacity of the class colours")


@register
class MaskOutput(Node):
    type, category, label = "mask_output", "output", "Mask Output"
    description = ("Saves each class mask as an 8-bit PNG of class ids at the image's size, a colour overlay "
                   "on the image, and classes.json (id, name, colour; 0 = no class).")
    Params = MaskOutputParams
    inputs = {"mask": Port("SegMask", description="the class mask"),
              "image": Port("Image", required=False, description="the image, for the colour overlay")}
    timing = "output"

    @classmethod
    def check(cls, node_id: str, p: MaskOutputParams, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        issues = _safe_name(p.folder + "/x.png", node_id, "folder", None)
        for fld in ("overlay_folder", "color_folder"):
            v = getattr(p, fld)
            if v:
                issues += _safe_name(v + "/x.png", node_id, fld, None)
        folders = [f for f in (p.folder, p.overlay_folder, p.color_folder) if f]
        if len(set(folders)) != len(folders):
            from cvlib.pipeline.nodes import _err

            issues.append(_err(node_id, "masks, overlays and colour masks need different folders", "overlay_folder"))
        return issues

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self.files: list[str] = []
        self.overlays: list[str] = []
        self.colors: list[str] = []
        self._used: set[str] = set()
        self._classes: list[dict[str, Any]] | None = None

    def start_sequence(self, seq: SequenceInfo) -> None:
        self._video = seq.name if seq.is_video else None

    def process(self, frame: Frame, inputs: dict[str, Any]) -> dict[str, Any]:
        from cvlib.data.segmentation import colorize, overlay
        from cvlib.imageio import imwrite

        p: MaskOutputParams = self.p  # type: ignore[assignment]
        res: SegmentationResult = inputs["mask"]
        self._classes = res.classes
        stem = f"{self._video}-{frame.index:06d}" if self._video else Path(frame.source).stem
        name, n = stem, 1
        while name in self._used:
            n += 1
            name = f"{stem}-{n}"
        self._used.add(name)
        rel = f"{p.folder}/{name}.png"
        if not imwrite(str(self.run.path(rel)), res.mask):
            raise OSError(f"cannot write {rel}")
        self.files.append(rel)
        img = inputs.get("image")
        img = img.image if isinstance(img, Frame) else img
        if img is not None and p.overlay_folder:
            if img.shape[:2] != res.mask.shape:
                raise ValueError(f"the mask is {res.mask.shape[1]}x{res.mask.shape[0]} but the image "
                                 f"{img.shape[1]}x{img.shape[0]}: connect the image the mask was made from")
            orel = f"{p.overlay_folder}/{name}.jpg"
            if not imwrite(str(self.run.path(orel)), overlay(img, res.mask, res.classes, p.alpha)):
                raise OSError(f"cannot write {orel}")
            self.overlays.append(orel)
        if p.color_folder:
            crel = f"{p.color_folder}/{name}.png"
            if not imwrite(str(self.run.path(crel)), colorize(res.mask, res.classes)):
                raise OSError(f"cannot write {crel}")
            self.colors.append(crel)
        return {}

    def close(self) -> dict[str, Any]:
        p: MaskOutputParams = self.p  # type: ignore[assignment]
        out: dict[str, Any] = {"folder": p.folder, "files": self.files}
        if self._classes is not None:
            rel = f"{p.folder}/classes.json"
            self.run.path(rel).write_text(json.dumps({"classes": self._classes, "ignore_value": 0}, indent=2),
                                          encoding="utf-8")
            out["classes"] = rel
        if self.overlays:
            out["overlays"] = self.overlays
        if self.colors:
            out["colors"] = self.colors
        return out

"""Pipeline node for keypoint estimation: the keypoints of each detection (``keypoint_model``).

It takes the crops of a Crop Detections node (so detections skipped there, being invalid, outside the image,
empty, too small or over the limit, are skipped here too, with the same reason) and the original image, and
estimates each detection's keypoints from its *unclipped* box with the keypoint model's own crop settings
(padding, aspect ratio): points map back exactly to the original image, also for boxes over the border.
Every result keeps its detection's index, box, class and score.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from cvlib.core.schema import Args
from cvlib.pipeline.nodes import ModelParams, Node, Port, RunContext, register, resolve_model
from cvlib.pipeline.spec import CheckContext, Issue
from cvlib.pipeline.types import CropResult, Frame, KeypointResult


class KeypointParams(Args):
    recipe: str = ModelParams.model_fields["recipe"]
    weights: str = Field("", description="a keypoint checkpoint from cvlib training (it holds the skeleton)")
    job: int | None = ModelParams.model_fields["job"]
    checkpoint: str = ModelParams.model_fields["checkpoint"]
    overrides: list[str] = Field(default_factory=list, description="recipe overrides (key=value)")
    min_score: float = Field(0.0, ge=0.0, le=1.0, description="drop keypoints below this confidence from the "
                                                              "drawing (they stay in the JSON with their score)")
    batch: int = Field(32, ge=1, le=1024, description="instances per forward pass")
    device: str = ModelParams.model_fields["device"]


@register
class KeypointModel(Node):
    type, category, label = "keypoint_model", "model", "Keypoint Model"
    description = ("Estimates the keypoints of each detection (from a Crop Detections node) on the original "
                   "image; every skeleton keeps its detection's index, box and class.")
    Params = KeypointParams
    inputs = {"image": Port("Image", description="the original image (points are in its pixels)"),
              "crops": Port("Crops", description="the detections to estimate, from Crop Detections")}
    outputs = {"keypoints": "Keypoints"}
    timing = "keypoints"

    @classmethod
    def check(cls, node_id: str, p: KeypointParams, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        from cvlib.pipeline.classify_nodes import check_trained_model

        return check_trained_model(node_id, p, ctx, "keypoint", "a keypoint model")

    def __init__(self, node_id: str, params: Args, run: RunContext) -> None:
        super().__init__(node_id, params, run)
        self.recipe_path, self.weights, self.overrides = resolve_model(self.p)  # type: ignore[arg-type]
        self._pred = None
        self.instances = self.frames = 0

    def _predictor(self):
        if self._pred is None:
            from cvlib.engine.predictor import KeypointPredictor

            p: KeypointParams = self.p  # type: ignore[assignment]
            device = p.device if p.device != "auto" else self.run.device
            self._pred = KeypointPredictor(self.recipe_path, self.weights, self.overrides, device)
            self.run.log(f"[{self.id}] {self.recipe_path.stem} on {self._pred.device}: weights "
                         f"{self._pred.report.summary()}; skeleton {', '.join(self._pred.names)}")
        return self._pred

    def process(self, frame: Frame, inputs: dict[str, Any]) -> dict[str, Any]:
        pred = self._predictor()
        img = inputs["image"]
        img = img.image if isinstance(img, Frame) else img
        crops: CropResult = inputs["crops"]
        boxes = crops.source.dets.boxes
        xywh = []
        for c in crops.crops:
            x1, y1, x2, y2 = (float(v) for v in boxes[c.index])  # the detection's box, not the clipped crop
            xywh.append([x1, y1, x2 - x1, y2 - y1])
        kps = pred.predict(img, xywh, self.p.batch) if xywh else []  # type: ignore[attr-defined]
        items = [{"index": c.index, "box": [round(v, 2) for v in b], **pred.describe(k)}
                 for c, b, k in zip(crops.crops, xywh, kps)]
        self.instances += len(items)
        self.frames += 1
        return {"keypoints": KeypointResult(items, pred.skeleton.to_dict(), crops.source, list(crops.skipped))}

    def close(self) -> dict[str, Any]:
        return {"frames": self.frames, "instances": self.instances}

    def provenance(self) -> dict[str, Any]:
        from cvlib.engine.predictor import weights_identity
        from cvlib.engine.provenance import file_hash

        out = {"recipe": str(self.recipe_path), "recipe_sha256": file_hash(self.recipe_path),
               "overrides": self.overrides, "weights": weights_identity(self.weights), "task": "keypoint",
               "job": self.p.job}  # type: ignore[attr-defined]
        if self._pred is not None:
            out.update(load_report=self._pred.report.summary(), model_signature=self._pred.signature,
                       device=str(self._pred.device), skeleton=self._pred.skeleton.to_dict(),
                       keypoint_config=self._pred.cfg.to_dict())
        return out

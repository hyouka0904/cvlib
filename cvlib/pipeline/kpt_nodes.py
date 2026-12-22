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
    min_score: float = Field(0.0, ge=0.0, le=1.0, description="draw only keypoints with at least this "
                                                              "confidence (all points stay in the JSON with their "
                                                              "score)")
    batch: int = Field(32, ge=1, le=1024, description="instances per forward pass")
    device: str = ModelParams.model_fields["device"]


def keypoint_track_source(ctx: CheckContext, kp_id: str) -> str | None:
    """The tracker whose tracks a keypoint node's crops come from (``None``: crops of detections)."""
    crop = ctx.upstream(kp_id, "crops")
    if crop is None or crop.type != "crop":
        return None
    tr = ctx.upstream(crop.id, "tracks")
    return tr.id if tr is not None else None


def check_keypoint_sources(node_id: str, p: KeypointParams, ctx: CheckContext, deep_ok: bool) -> list[Issue]:
    """Warn when the detector finds several classes but every box would get this skeleton."""
    issues: list[Issue] = []
    crop = ctx.upstream(node_id, "crops")
    if crop is None or crop.type != "crop":
        return issues
    tracker = ctx.upstream(crop.id, "tracks")
    det = ctx.upstream(tracker.id, "detections") if tracker is not None else ctx.upstream(crop.id, "detections")
    crop_p = ctx.params.get(crop.id)
    det_p = ctx.params.get(det.id) if det is not None else None
    if not (ctx.deep and deep_ok and det_p is not None and crop_p is not None and getattr(crop_p, "classes", 1) is None
            and getattr(det_p, "classes", 1) is None and hasattr(det_p, "recipe")):
        return issues
    try:
        from cvlib.core.config import load_recipe
        from cvlib.data.keypoints import checkpoint_skeleton
        from cvlib.data.names import recipe_class_names
        from cvlib.engine.predictor import weights_spec

        rpath, _, overrides = resolve_model(det_p)
        names = recipe_class_names(load_recipe(rpath, overrides)) or []
        _, kw, _ = resolve_model(p)
        sk = checkpoint_skeleton(weights_spec(kw).get("path", ""))
    except Exception:  # noqa: BLE001  (the model nodes report their own problems)
        return issues
    if len(names) > 1:
        cat = (sk.name if sk is not None else "") or ""
        hint = (f"; '{cat}' is class {names.index(cat)}: set the Crop node's classes to [{names.index(cat)}]"
                if cat in names else "; set the Crop node's classes to the detector classes this skeleton is for")
        issues.append(Issue("warning", f"'{det.id}' finds {len(names)} classes ({', '.join(names[:6])}"
                                       f"{', ...' if len(names) > 6 else ''}) and every box gets this skeleton"
                                       f"{hint}", crop.id, "classes"))
    return issues


@register
class KeypointModel(Node):
    type, category, label = "keypoint_model", "model", "Keypoint Model"
    description = ("Estimates the keypoints of each crop (detections, or tracks matched on this frame, from a Crop "
                   "node) on the original image; every skeleton keeps its detection's index, box and class, or its "
                   "track ID.")
    Params = KeypointParams
    inputs = {"image": Port("Image", description="the original image (points are in its pixels)"),
              "crops": Port("Crops", description="the detections or tracks to estimate, from a Crop node")}
    outputs = {"keypoints": "Keypoints"}
    timing = "keypoints"

    @classmethod
    def check(cls, node_id: str, p: KeypointParams, ctx: CheckContext) -> list[Issue]:  # type: ignore[override]
        from cvlib.pipeline.classify_nodes import check_trained_model

        issues = check_trained_model(node_id, p, ctx, "keypoint", "a keypoint model")
        return issues + check_keypoint_sources(node_id, p, ctx, deep_ok=not issues)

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
        return {"keypoints": KeypointResult(items, pred.skeleton.to_dict(), crops.source, list(crops.skipped),
                                            crops.tracks, self.p.min_score)}  # type: ignore[attr-defined]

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

"""Pipeline nodes for keypoints: the keypoints of each detection (``keypoint_model``) and their smoothing over time
(``keypoint_smoothing``).

The model node takes the crops of a Crop Detections node (so detections skipped there, being invalid, outside the image,
empty, too small or over the limit, are skipped here too, with the same reason) and the original image, and
estimates each detection's keypoints from its *unclipped* box with the keypoint model's own crop settings
(padding, aspect ratio): points map back exactly to the original image, also for boxes over the border.
Every result keeps its detection's index, box, class and score.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import Field

from cvlib.core.registry import PIPELINE_NODES
from cvlib.core.schema import Args
from cvlib.pipeline.nodes import ModelParams, Node, Port, RecipeNode, RunContext, register, resolve_model
from cvlib.pipeline.spec import CheckContext, Issue
from cvlib.pipeline.types import CropResult, Frame, KeypointResult, SequenceInfo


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


def keypoint_track_source(ctx: CheckContext, kp_id: str, seen: tuple[str, ...] = ()) -> str | None:
    """The tracker whose tracks a keypoint node's crops come from, or the pose tracker that
    assigned the keypoints (``None``: keypoints of detections)."""
    node = ctx.spec.nodes[kp_id]
    if "keypoints" in node.inputs:  # a pose tracker, or a node that passes keypoints on (smoothing)
        if node.type in PIPELINE_NODES and PIPELINE_NODES.get(node.type).category == "tracker":
            return kp_id
        up = ctx.upstream(kp_id, "keypoints")
        return keypoint_track_source(ctx, up.id, (*seen, kp_id)) if up is not None and up.id not in seen else None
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
        from cvlib.data.keypoints import model_skeleton
        from cvlib.data.names import recipe_class_names
        from cvlib.engine.predictor import weights_spec

        rpath, _, overrides = resolve_model(det_p)
        names = recipe_class_names(load_recipe(rpath, overrides)) or []
        kpath, kw, koverrides = resolve_model(p)
        sk = model_skeleton(load_recipe(kpath, koverrides), weights_spec(kw).get("path"))
    except Exception:  # noqa: BLE001  (the model nodes report their own problems)
        return issues
    if len(names) > 1:
        cat = (sk.name if sk is not None else "") or ""
        hint = (f"; '{cat}' is class {names.index(cat)}: set the Crop node's classes to [{names.index(cat)}]"
                if cat in names else "; set the Crop node's classes to the detector classes this skeleton is for")
        issues.append(Issue("warning", f"'{det.id}' finds {len(names)} classes ({', '.join(names[:6])}"
                                       f"{', ...' if len(names) > 6 else ''}) and every box gets this skeleton"
                                       f"{hint}"
                                       + ("; or the detector's, so that nothing else is tracked"
                                          if tracker is not None else ""), crop.id, "classes"))
    return issues


@register
class KeypointModel(RecipeNode):
    type, label, task = "keypoint_model", "Keypoint Model", "keypoint"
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
        self.instances = self.frames = 0

    def _load(self, device: str | None) -> Any:
        from cvlib.engine.predictor import KeypointPredictor

        return KeypointPredictor(self.recipe_path, self.weights, self.overrides, device)

    def _about(self) -> dict[str, Any]:
        return {"skeleton": self._pred.skeleton.to_dict(), "keypoint_config": self._pred.cfg.to_dict()}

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


class SmoothingParams(Args):
    min_cutoff: float = Field(1.0, gt=0.0, description="cutoff frequency at rest in Hz: lower removes more jitter")
    beta: float = Field(5.0, ge=0.0, description="how much the cutoff rises with speed (Hz per object size a second): "
                                                 "higher follows fast motion with less lag")
    d_cutoff: float = Field(1.0, gt=0.0, description="cutoff frequency of the speed estimate, in Hz")
    min_score: float = Field(0.1, ge=0.0, le=1.0, description="points below this confidence are passed on as they are")
    max_gap: float = Field(0.5, ge=0.0, description="start again after this many seconds without the point")


class OneEuro:
    """The One Euro filter (Casiez et al., "1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in
    Interactive Systems", CHI 2012) for one 2-D point. ``size`` makes the speed relative to the object's size, so the
    same parameters suit near and far objects."""

    def __init__(self, p: SmoothingParams) -> None:
        self.p = p
        self.t: float | None = None
        self.x = (0.0, 0.0)
        self.dx = (0.0, 0.0)

    def __call__(self, t: float, x: tuple[float, float], size: float) -> tuple[float, float]:
        dt = t - self.t if self.t is not None else 0.0
        if self.t is None or dt <= 0 or dt > self.p.max_gap:
            self.t, self.x, self.dx = t, x, (0.0, 0.0)
            return x

        def alpha(cutoff: float) -> float:
            r = 2 * math.pi * cutoff * dt
            return r / (r + 1)

        a = alpha(self.p.d_cutoff)
        d = tuple((v - o) / dt for v, o in zip(x, self.x))
        self.dx = tuple(a * v + (1 - a) * o for v, o in zip(d, self.dx))  # type: ignore[assignment]
        b = alpha(self.p.min_cutoff + self.p.beta * math.hypot(*self.dx) / max(size, 1e-6))
        self.x = tuple(b * v + (1 - b) * o for v, o in zip(x, self.x))  # type: ignore[assignment]
        self.t = t
        return self.x


@register
class KeypointSmoothing(Node):
    type, category, label = "keypoint_smoothing", "transform", "Keypoint Smoothing"
    description = ("Smooths each track's keypoints over time with the One Euro filter. The estimated points are kept "
                   "beside the smoothed ones, and frames without keypoints stay empty.")
    Params = SmoothingParams
    inputs = {"keypoints": Port("Keypoints", description="keypoints of tracks")}
    outputs = {"keypoints": "Keypoints"}
    needs_video = True
    timing = "keypoints"

    @classmethod
    def check(cls, node_id: str, p: Args, ctx: CheckContext) -> list[Issue]:
        kp = ctx.upstream(node_id, "keypoints")
        if kp is not None and keypoint_track_source(ctx, kp.id) is None:
            return [Issue("error", f"'{kp.id}' gives keypoints of detections; smoothing needs track IDs, so feed its "
                                   "Crop node with a tracker's tracks", node_id, "keypoints")]
        return []

    def start_sequence(self, seq: SequenceInfo) -> None:
        self.filters: dict[tuple[int, int], OneEuro] = {}  # (track ID, point)

    def process(self, frame: Frame, inputs: dict[str, Any]) -> dict[str, Any]:
        kp: KeypointResult = inputs["keypoints"]
        if kp.tracks is None:
            raise ValueError(f"'{self.id}' needs keypoints of tracks")
        p: SmoothingParams = self.p  # type: ignore[assignment]
        items = []
        for it in kp.items:
            tid = int(kp.tracks.tracks.ids[it["index"]])
            size = math.sqrt(max(it["box"][2] * it["box"][3], 1.0))
            pts = []
            for j, q in enumerate(it["keypoints"]):
                if q["score"] >= p.min_score:
                    f = self.filters.setdefault((tid, j), OneEuro(p))
                    x, y = f(frame.time, (q["x"], q["y"]), size)
                    q = {**q, "x": round(x, 2), "y": round(y, 2)}
                pts.append(q)
            items.append({**it, "keypoints": pts, "keypoints_raw": it.get("keypoints_raw", it["keypoints"])})
        return {"keypoints": KeypointResult(items, kp.skeleton, kp.source, kp.skipped, kp.tracks, kp.min_score)}

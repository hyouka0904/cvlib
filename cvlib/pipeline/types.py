"""Port types of pipeline nodes and the values that flow between them.

Values are passed by reference from node to node, one frame at a time: an image is decoded once and
every node that reads it gets the same array (nodes must not modify their inputs). Nothing holds
more than the current frame, so videos of any length run in bounded memory.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

PORT_TYPES: dict[str, str] = {
    "Image": "a still image (BGR)",
    "VideoFrame": "a frame of a video, with its index and time",
    "Detections": "boxes, scores and classes of one image or frame",
    "InstanceMasks": "detections with an instance mask (outline) each",
    "Tracks": "tracks with IDs and states on one frame",
    "RenderedFrame": "an image with drawings on it",
    "Crops": "image regions cut out at detection boxes, each linked to its detection",
    "Classifications": "the class of the whole image, or of each detection's crop",
    "SegMask": "a class id for every pixel of the image (semantic segmentation)",
    "Keypoints": "the keypoints of each detection (skeleton order, original pixels, per-point confidence)",
    "PoseTrack": "the keypoints of one track over a whole video (from a finished pose-tracking run)",
    "Actions": "the action windows and time segments of one track",
}

# a port of type K accepts values of these types (InstanceMasks are Detections with masks)
ACCEPTS: dict[str, tuple[str, ...]] = {
    "Image": ("Image", "VideoFrame"),
    "VideoFrame": ("VideoFrame",),
    "Detections": ("Detections", "InstanceMasks"),
    "InstanceMasks": ("InstanceMasks",),
    "Tracks": ("Tracks",),
    "RenderedFrame": ("RenderedFrame", "Image", "VideoFrame"),
    "Crops": ("Crops",),
    "Classifications": ("Classifications",),
    "SegMask": ("SegMask",),
    "Keypoints": ("Keypoints",),
    "PoseTrack": ("PoseTrack",),
    "Actions": ("Actions",),
}


def compatible(port_type: str, value_type: str) -> bool:
    return value_type in ACCEPTS.get(port_type, (port_type,))


@dataclass
class Frame:
    """An image or video frame. ``index`` counts frames of the source video (0-based, after ``start``)."""

    image: np.ndarray
    index: int
    time: float
    source: str  # file it came from


@dataclass
class SequenceInfo:
    """One input sequence: a video, or the set of still images of an image input."""

    name: str
    path: str
    fps: float
    frames: int  # frames that will be read (after start / end / stride); 0 if unknown
    width: int
    height: int
    is_video: bool
    start: int = 0
    stride: int = 1
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectionResult:
    """Detections of one frame (original pixels); ``polygons`` is set for instance segmentation."""

    dets: Any  # cvlib.tracking.FrameDetections
    names: list[str] | None
    polygons: list[list[float] | None] | None = None

    @property
    def port_type(self) -> str:
        return "InstanceMasks" if self.polygons is not None else "Detections"


@dataclass
class TrackResult:
    """Tracks of one frame; ``polygons[i]`` is the mask of track ``i`` on this frame (via the matched detection)."""

    tracks: Any  # cvlib.tracking.TrackOutput
    names: list[str] | None
    polygons: list[list[float] | None] | None = None
    source: DetectionResult | None = None  # the detections of this frame (``tracks.det_index`` points into them)


@dataclass
class Crop:
    """One region cut out of the frame. ``index`` is the detection's position in the detections it came
    from; ``box`` is the region in original image pixels after clipping to the image (and padding)."""

    index: int
    box: tuple[float, float, float, float]
    image: np.ndarray


@dataclass
class CropResult:
    """The crops of one frame, the detections they were cut from, and the detections that were skipped
    (``[{"index", "reason"}]``: ``outside`` the image, ``empty`` (zero area after clipping), ``small``,
    ``limit``)."""

    crops: list[Crop]
    source: DetectionResult
    skipped: list[dict[str, Any]] = field(default_factory=list)
    tracks: TrackResult | None = None  # crops of tracks: row ``i`` of ``source`` is track row ``i``


@dataclass
class ClassificationResult:
    """Classes of one frame. Whole-image classification: one entry with ``index`` None. Per detection: one
    entry per crop, with ``index`` pointing into ``source`` (the detections); ``skipped`` carries over the
    detections that had no crop. Each entry: ``index``, ``label`` (model output index), ``name``,
    ``class_id``, ``score``, ``top`` and, per detection, ``box`` (original pixels)."""

    items: list[dict[str, Any]]
    names: list[str]
    source: DetectionResult | None = None
    skipped: list[dict[str, Any]] = field(default_factory=list)

    def objects(self) -> list[dict[str, Any]]:
        """Every detection with its class (or why it has none), in detection order."""
        if self.source is None:
            return []
        d = self.source
        by_index = {it["index"]: it for it in self.items}
        why = {s["index"]: s["reason"] for s in self.skipped}
        out = []
        for k, (b, sc, lab) in enumerate(zip(d.dets.boxes, d.dets.scores, d.dets.labels.tolist())):
            box = [round(float(v), 1) for v in b]
            # a box that is not finite (NaN / inf) has no position: null keeps the JSON valid for browsers
            rec: dict[str, Any] = {"index": k, "box": box if all(math.isfinite(v) for v in box) else None,
                                   "det_label": int(lab),
                                   "det_score": round(float(sc), 4)}
            if d.names and 0 <= lab < len(d.names):
                rec["det_name"] = d.names[lab]
            it = by_index.get(k)
            if it is not None:
                rec.update({"cls_label": it["label"], "cls_name": it["name"], "cls_score": it["score"],
                            "cls_top": it["top"], "crop_box": it["box"],
                            **({"class_id": it["class_id"]} if "class_id" in it else {})})
            else:
                rec["skip_reason"] = why.get(k, "not classified")
            out.append(rec)
        return out


@dataclass
class SegmentationResult:
    """A semantic segmentation mask: ``mask`` [H, W] ``uint8`` raw class ids at the image's size (0: no class)
    and the class map (``id``, ``name``, ``color``) of the model."""

    mask: np.ndarray
    classes: list[dict[str, Any]]


@dataclass
class KeypointResult:
    """Keypoints of one frame, one entry per detection that had a crop: ``index`` (into ``source``), ``box``
    ``[x, y, w, h]`` the keypoints were estimated in (the detection's, unclipped), ``keypoints`` ``[{name, x, y,
    score}]`` in skeleton order (original continuous pixels) and ``score`` (mean point confidence).
    ``skipped`` carries over the detections without a crop (and why).

    With ``tracks`` (keypoints of tracks, from a Crop node fed by a tracker) row ``i`` of ``source`` is track row
    ``i`` of the frame, and every object also carries ``track_id``, ``state`` (``tracked`` / ``lost``) and the
    tracker's ``track_box``. ``min_score`` is the drawing threshold of the keypoint node (points below it stay in
    the JSON with their score)."""

    items: list[dict[str, Any]]
    skeleton: dict[str, Any]
    source: DetectionResult | None = None
    skipped: list[dict[str, Any]] = field(default_factory=list)
    tracks: TrackResult | None = None
    min_score: float = 0.0

    def objects(self) -> list[dict[str, Any]]:
        """Every detection with its keypoints (or why it has none), in detection order."""
        by_index = {it["index"]: it for it in self.items}
        if self.source is None:
            return [dict(it) for it in self.items]
        d = self.source
        why = {s["index"]: s["reason"] for s in self.skipped}
        out = []
        for k, (b, sc, lab) in enumerate(zip(d.dets.boxes, d.dets.scores, d.dets.labels.tolist())):
            box = [round(float(v), 2) for v in b]
            rec: dict[str, Any] = {"index": k, "det_box": box if all(math.isfinite(v) for v in box) else None,
                                   "det_label": int(lab), "det_score": round(float(sc), 4)}
            if d.names and 0 <= lab < len(d.names):
                rec["det_name"] = d.names[lab]
            if self.tracks is not None:
                t = self.tracks.tracks
                tb = [round(float(v), 2) for v in t.boxes[k]]
                rec = {"track_id": int(t.ids[k]), "state": t.states[k].value, "class": int(lab),
                       **({"name": d.names[lab]} if d.names and 0 <= lab < len(d.names) else {}),
                       "track_box": tb if all(math.isfinite(v) for v in tb) else None,
                       "det_index": int(t.det_index[k]), **rec}
                if rec["det_index"] < 0:  # no detection on this frame: nothing was cropped
                    rec["det_box"] = None
            it = by_index.get(k)
            if it is not None:
                rec.update(box=it["box"], keypoints=it["keypoints"], score=it["score"])
                if "keypoints_raw" in it:  # smoothed: the estimated points
                    rec["keypoints_raw"] = it["keypoints_raw"]
            else:
                if self.tracks is not None:  # a track without keypoints on this frame: explicit nulls
                    rec.update(box=None, keypoints=None, score=None)
                rec["skip_reason"] = why.get(k, "no keypoints")
            out.append(rec)
        return out


@dataclass
class PoseTrack:
    """One track of a finished pose-tracking run: the item a ``pose_input`` pipeline streams (instead of frames)."""

    video: str  # the source video file
    sequence: str
    track_id: int
    series: dict[str, Any]  # an entry of cvlib.pipeline.pose.read_pose_series
    skeleton: dict[str, Any]
    fps: float
    step: int = 1  # the pose run read every step-th frame
    group: dict[int, dict[str, Any]] = field(default_factory=dict)  # the series of all tracks of the sequence


@dataclass
class ActionResult:
    """Windows and segments of one track (dicts as in ``actions.jsonl``; see :mod:`cvlib.pipeline.action_nodes`)."""

    track: PoseTrack
    windows: list[dict[str, Any]]
    segments: list[dict[str, Any]]

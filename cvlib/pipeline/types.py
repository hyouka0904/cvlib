"""Port types of pipeline nodes and the values that flow between them.

Values are passed by reference from node to node, one frame at a time: an image is decoded once and
every node that reads it gets the same array (nodes must not modify their inputs). Nothing holds
more than the current frame, so videos of any length run in bounded memory.
"""

from __future__ import annotations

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
}

# a port of type K accepts values of these types (InstanceMasks are Detections with masks)
ACCEPTS: dict[str, tuple[str, ...]] = {
    "Image": ("Image", "VideoFrame"),
    "VideoFrame": ("VideoFrame",),
    "Detections": ("Detections", "InstanceMasks"),
    "InstanceMasks": ("InstanceMasks",),
    "Tracks": ("Tracks",),
    "RenderedFrame": ("RenderedFrame", "Image", "VideoFrame"),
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

"""Multi-object tracking: tracking-by-detection trackers, MOTChallenge files, metrics, synthetic videos.

Trackers register in :data:`cvlib.core.registry.TRACKERS`; ByteTrack is the default."""

from cvlib.tracking import bytetrack, bytetrack_pose, sort  # noqa: F401  (register the trackers)
from cvlib.tracking.base import FrameDetections, Tracker, TrackOutput, TrackState, build_tracker, tracker_schema

DEFAULT_TRACKER = "bytetrack"

__all__ = ["DEFAULT_TRACKER", "FrameDetections", "TrackOutput", "TrackState", "Tracker", "build_tracker",
           "tracker_schema"]

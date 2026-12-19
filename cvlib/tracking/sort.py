"""SORT: Simple Online and Realtime Tracking (Bewley et al., ICIP 2016).

Written from the paper (the official code is GPL-3.0 and was not used). Each frame: every track's
Kalman filter (centre, area, aspect ratio, constant velocity) predicts its box; detections above
``det_thresh`` are matched to the predictions by IoU with the Hungarian algorithm, and pairs below
``iou_thresh`` are rejected. Unmatched detections start tracks; a track is confirmed after
``min_hits`` consecutive matches (tracks seen on the first frames of a video are confirmed at once,
as in the paper's evaluation) and removed after ``max_age`` frames without a match.

``max_age`` is given in frames at 30 fps and scaled to the video's frame rate. Different classes are
never matched unless ``class_aware`` is off.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from cvlib.core.registry import TRACKERS
from cvlib.core.schema import Args
from cvlib.tracking.base import FrameDetections, Track, Tracker, TrackOutput, TrackState
from cvlib.tracking.kalman import KalmanBoxFilter
from cvlib.tracking.matching import gate_classes, iou_matrix, linear_assignment


class SORTParams(Args):
    det_thresh: float = Field(0.5, ge=0.0, le=1.0, description="detections below this score are ignored")
    iou_thresh: float = Field(0.3, gt=0.0, le=1.0, description="minimum IoU between a prediction and a detection")
    min_hits: int = Field(3, ge=1, description="consecutive matches before a track is confirmed")
    max_age: int = Field(1, ge=1, description="frames (at 30 fps) a track survives without a match")
    class_aware: bool = Field(True, description="never match detections of a different class")


@TRACKERS.register("sort", category="kalman", paper="Bewley et al., Simple Online and Realtime Tracking, ICIP 2016")
class SORT(Tracker):
    name = "sort"
    Params = SORTParams

    @classmethod
    def min_score(cls, params: Args) -> float:
        return float(params.det_thresh)  # type: ignore[attr-defined]

    def reset(self, frame_rate: float = 30.0) -> None:
        super().reset(frame_rate)
        self._updates = 0

    def update(self, dets: FrameDetections, frame: int) -> TrackOutput:
        p: SORTParams = self.params  # type: ignore[assignment]
        steps = self._steps(frame)
        self._updates += 1
        for t in self.tracks:
            t.kf.predict(steps)
            t.det = -1
        idx = np.flatnonzero(dets.scores >= p.det_thresh)
        boxes = dets.boxes[idx]
        alive = self.tracks
        cost = 1.0 - iou_matrix(np.array([t.box() for t in alive]).reshape(-1, 4), boxes)
        if p.class_aware:
            cost = gate_classes(cost, np.array([t.label for t in alive]), dets.labels[idx])
        matches, un_t, un_d = linear_assignment(cost, 1.0 - p.iou_thresh)
        for ti, di in matches:
            t, d = alive[ti], int(idx[di])
            t.kf.update(dets.boxes[d])
            t.score, t.det, t.last_frame = float(dets.scores[d]), d, int(frame)
            t.hits += 1
            t.hit_streak += 1
            t.state = TrackState.TRACKED if t.id else TrackState.TENTATIVE
        for ti in un_t:
            t = alive[ti]
            t.hit_streak = 0
            if t.id:
                t.state = TrackState.LOST
        for di in un_d:
            d = int(idx[di])
            self.tracks.append(Track(KalmanBoxFilter(dets.boxes[d], "xysr"), int(dets.labels[d]),
                                     float(dets.scores[d]), int(frame), d))
        max_age = self.frames(p.max_age)
        for t in self.tracks:
            if t.det >= 0 and t.id == 0 and (t.hit_streak >= p.min_hits or self._updates <= p.min_hits):
                t.id, t.state = self._new_id(), TrackState.TRACKED
            if int(frame) - t.last_frame > max_age:
                t.state = TrackState.REMOVED
            elif t.id == 0 and t.det < 0:
                t.state = TrackState.REMOVED  # a tentative track must match on every frame
        out = self._output(int(frame))
        self.tracks = [t for t in self.tracks if t.state != TrackState.REMOVED]
        return out

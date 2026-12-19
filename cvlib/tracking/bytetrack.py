"""ByteTrack (Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box",
ECCV 2022).

Follows the paper's Algorithm 1 and the association steps of the official implementation
(https://github.com/ifzhang/ByteTrack, MIT licence; see NOTICE). Each frame:

1. detections are split into high (``score >= track_thresh``) and low
   (``track_low_thresh < score < track_thresh``) ones;
2. confirmed and lost tracks are predicted by a Kalman filter (centre, aspect, height) and matched
   to the high detections by IoU (optionally fused with the detection score), cost ``<= match_thresh``;
3. tracks still unmatched that were tracked on the previous frame are matched to the *low*
   detections (cost ``<= second_match_thresh``): occluded objects often only get low scores, and
   this is what keeps their IDs; tracks unmatched after that become lost;
4. tentative tracks (seen once) are matched to the remaining high detections
   (``unconfirmed_match_thresh``); unmatched ones are dropped;
5. remaining high detections with ``score >= new_track_thresh`` start tentative tracks;
6. lost tracks older than ``track_buffer`` frames (at 30 fps, scaled to the frame rate) are removed,
   and a lost track that overlaps a tracked one (IoU > 0.85) is removed as a duplicate.

The detector's own confidence threshold must stay below ``track_low_thresh``, or the low detections
never reach step 3. Differences from the official code: different classes are never matched
(``class_aware``); a track gets its public ID when it is confirmed, so dropped tentative tracks leave
no gaps in the IDs; skipped frames advance the Kalman filter by the number of frames skipped.

Output boxes are the Kalman filter's state, as in the paper. Its aspect ratio has very little process
noise, so it follows a changing aspect slowly: boxes of objects entering through the image border
(clipped, then widening) lag behind for a few frames.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field, model_validator

from cvlib.core.registry import TRACKERS
from cvlib.core.schema import Args
from cvlib.tracking.base import FrameDetections, Track, Tracker, TrackOutput, TrackState
from cvlib.tracking.kalman import KalmanBoxFilter
from cvlib.tracking.matching import gate_classes, iou_matrix, linear_assignment


class ByteTrackParams(Args):
    track_thresh: float = Field(0.5, ge=0.0, le=1.0, description="high-score detections (first association)")
    track_low_thresh: float = Field(0.1, ge=0.0, le=1.0,
                                    description="low-score detections above this join the second association")
    new_track_thresh: float = Field(0.6, ge=0.0, le=1.0, description="minimum score to start a new track")
    match_thresh: float = Field(0.8, gt=0.0, le=1.0, description="maximum cost (1 - IoU) in the first association")
    second_match_thresh: float = Field(0.5, gt=0.0, le=1.0,
                                       description="maximum cost (1 - IoU) for low-score detections")
    unconfirmed_match_thresh: float = Field(0.7, gt=0.0, le=1.0,
                                            description="maximum cost for tracks seen on one frame only")
    track_buffer: int = Field(30, ge=1, description="frames (at 30 fps) a lost track is kept")
    fuse_score: bool = Field(True, description="multiply IoU by the detection score in the first association")
    class_aware: bool = Field(True, description="never match detections of a different class")

    @model_validator(mode="after")
    def _order(self) -> ByteTrackParams:
        if self.track_low_thresh > self.track_thresh:
            raise ValueError("track_low_thresh must not be above track_thresh")
        return self


@TRACKERS.register("bytetrack", category="kalman", default=True,
                   paper="Zhang et al., ByteTrack: Multi-Object Tracking by Associating Every Detection Box, ECCV 2022")
class ByteTrack(Tracker):
    name = "bytetrack"
    Params = ByteTrackParams

    @classmethod
    def min_score(cls, params: Args) -> float:
        return float(params.track_low_thresh)  # type: ignore[attr-defined]

    def reset(self, frame_rate: float = 30.0) -> None:
        super().reset(frame_rate)
        self._first = True

    def _cost(self, tracks: list[Track], dets: FrameDetections, idx: np.ndarray, fuse: bool) -> np.ndarray:
        iou = iou_matrix(np.array([t.box() for t in tracks]).reshape(-1, 4), dets.boxes[idx])
        if fuse and iou.size:
            iou = iou * dets.scores[idx][None, :]
        cost = 1.0 - iou
        if self.params.class_aware:  # type: ignore[attr-defined]
            cost = gate_classes(cost, np.array([t.label for t in tracks]), dets.labels[idx])
        return cost

    def _match(self, t: Track, dets: FrameDetections, d: int, frame: int) -> None:
        t.kf.update(dets.boxes[d])
        t.score, t.det, t.last_frame = float(dets.scores[d]), d, frame
        t.hits += 1
        if t.state == TrackState.TENTATIVE:
            t.state = TrackState.TRACKED
            t.id = self._new_id()
        else:
            t.state = TrackState.TRACKED

    def update(self, dets: FrameDetections, frame: int) -> TrackOutput:
        p: ByteTrackParams = self.params  # type: ignore[assignment]
        frame = int(frame)
        steps = self._steps(frame)
        for t in self.tracks:
            t.kf.predict(steps)
            t.det = -1
        high = np.flatnonzero(dets.scores >= p.track_thresh)
        low = np.flatnonzero((dets.scores > p.track_low_thresh) & (dets.scores < p.track_thresh))

        pool = [t for t in self.tracks if t.state in (TrackState.TRACKED, TrackState.LOST)]
        unconfirmed = [t for t in self.tracks if t.state == TrackState.TENTATIVE]

        # first association: confirmed + lost tracks with high-score detections
        matches, un_t, un_d = linear_assignment(self._cost(pool, dets, high, p.fuse_score), p.match_thresh)
        for ti, di in matches:
            self._match(pool[ti], dets, int(high[di]), frame)
        high_left = high[un_d]

        # second association: tracks that were tracked until now, with the low-score detections
        rest = [pool[i] for i in un_t if pool[i].state == TrackState.TRACKED]
        matches, un_t2, _ = linear_assignment(self._cost(rest, dets, low, False), p.second_match_thresh)
        for ti, di in matches:
            self._match(rest[ti], dets, int(low[di]), frame)
        for i in un_t2:
            rest[i].state = TrackState.LOST

        # tentative tracks with the high-score detections left over
        matches, un_u, un_d = linear_assignment(self._cost(unconfirmed, dets, high_left, p.fuse_score),
                                                p.unconfirmed_match_thresh)
        for ti, di in matches:
            self._match(unconfirmed[ti], dets, int(high_left[di]), frame)
        for i in un_u:
            unconfirmed[i].state = TrackState.REMOVED

        # new tracks
        for di in un_d:
            d = int(high_left[di])
            if dets.scores[d] < p.new_track_thresh:
                continue
            t = Track(KalmanBoxFilter(dets.boxes[d], "xyah"), int(dets.labels[d]), float(dets.scores[d]), frame, d)
            if self._first:  # objects on the first frame of a video are confirmed at once
                t.state, t.id = TrackState.TRACKED, self._new_id()
            self.tracks.append(t)
        self._first = False

        buffer = self.frames(p.track_buffer)
        for t in self.tracks:
            if t.state == TrackState.LOST and frame - t.last_frame > buffer:
                t.state = TrackState.REMOVED
        self._remove_duplicates()
        out = self._output(frame)
        self.tracks = [t for t in self.tracks if t.state != TrackState.REMOVED]
        return out

    def _remove_duplicates(self) -> None:
        """A lost track sitting on a tracked one (IoU > 0.85) is a duplicate: keep the longer-lived one."""
        tracked = [t for t in self.tracks if t.state == TrackState.TRACKED]
        lost = [t for t in self.tracks if t.state == TrackState.LOST]
        if not tracked or not lost:
            return
        iou = iou_matrix(np.array([t.box() for t in tracked]), np.array([t.box() for t in lost]))
        for i, j in zip(*np.nonzero(iou > 0.85)):
            a, b = tracked[i], lost[j]
            if a.label != b.label and self.params.class_aware:  # type: ignore[attr-defined]
                continue
            if a.last_frame - a.start_frame > b.last_frame - b.start_frame:
                b.state = TrackState.REMOVED
            else:
                a.state = TrackState.REMOVED

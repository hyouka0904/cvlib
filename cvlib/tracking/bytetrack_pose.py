"""ByteTrack with skeleton-assisted association: boxes that overlap are told apart by their keypoints.

The tracker is :mod:`cvlib.tracking.bytetrack` with one change, the similarity of a track and a detection::

    similarity = (1 - pose_weight) * IoU + pose_weight * OKS

OKS (object keypoint similarity, the COCO keypoint metric) between poses as a tracking similarity is from Xiao et al.,
"Simple Baselines for Human Pose Estimation and Tracking", ECCV 2018, section 3. There the pose of the last frame is
moved by optical flow; here it is moved and scaled with the track's Kalman box. Written from the paper.

A pair without enough confident keypoints in common uses the IoU alone, so a detection without keypoints is still
tracked by its box. Everything else (two association steps, buffer, IDs) is ByteTrack's.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field

from cvlib.core.registry import TRACKERS
from cvlib.tracking.base import FrameDetections, Track, TrackOutput
from cvlib.tracking.bytetrack import ByteTrack, ByteTrackParams
from cvlib.tracking.matching import gate_classes, iou_matrix


class ByteTrackPoseParams(ByteTrackParams):
    pose_weight: float = Field(0.5, ge=0.0, le=1.0, description="share of the keypoint similarity (OKS) in the "
                                                                "association; 0 is ByteTrack, 1 uses keypoints only")
    keypoint_thresh: float = Field(0.3, ge=0.0, le=1.0, description="compare keypoints with at least this confidence")
    min_keypoints: int = Field(3, ge=1, description="with fewer confident keypoints in common, use the box alone")


def _centre_size(box: np.ndarray) -> tuple[np.ndarray, float]:
    return (box[:2] + box[2:]) / 2, max(float(box[3] - box[1]), 1e-6)


@TRACKERS.register("bytetrack_pose", category="kalman",
                   paper="Zhang et al., ByteTrack, ECCV 2022; Xiao et al., Simple Baselines for Human Pose Estimation "
                         "and Tracking, ECCV 2018")
class ByteTrackPose(ByteTrack):
    name = "bytetrack_pose"
    Params = ByteTrackPoseParams
    uses_keypoints = True

    def reset(self, frame_rate: float = 30.0) -> None:
        super().reset(frame_rate)
        self._poses: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # id(track) -> (keypoints, box when seen)

    def _moved(self, t: Track) -> np.ndarray | None:
        """The track's last pose, moved and scaled from its box then to its predicted box now."""
        seen = self._poses.get(id(t))
        if seen is None:
            return None
        k, box = seen
        (c0, h0), (c1, h1) = _centre_size(box), _centre_size(t.box())
        out = k.copy()
        out[:, :2] = (k[:, :2] - c0) * (h1 / h0) + c1
        return out

    def _cost(self, tracks: list[Track], dets: FrameDetections, idx: np.ndarray, fuse: bool) -> np.ndarray:
        p: ByteTrackPoseParams = self.params  # type: ignore[assignment]
        if dets.keypoints is None or p.pose_weight == 0:
            return super()._cost(tracks, dets, idx, fuse)
        boxes = np.array([t.box() for t in tracks]).reshape(-1, 4)
        sim = iou_matrix(boxes, dets.boxes[idx])
        kd = dets.keypoints[idx]
        sigmas = dets.sigmas if dets.sigmas is not None else np.full(kd.shape[1], 0.1)
        var = (2 * np.asarray(sigmas, np.float64)) ** 2
        area = np.prod(np.clip(dets.boxes[idx][:, 2:] - dets.boxes[idx][:, :2], 1e-3, None), axis=1)
        for i, t in enumerate(tracks):
            k = self._moved(t)
            if k is None or not len(kd):
                continue
            both = (k[None, :, 2] >= p.keypoint_thresh) & (kd[:, :, 2] >= p.keypoint_thresh)  # NaN: False
            d2 = np.nan_to_num(((kd[:, :, :2] - k[None, :, :2]) ** 2).sum(2))
            n = both.sum(1)
            oks = (np.exp(-d2 / var / area[:, None] / 2) * both).sum(1) / np.maximum(n, 1)
            sim[i] = np.where(n >= p.min_keypoints, (1 - p.pose_weight) * sim[i] + p.pose_weight * oks, sim[i])
        if fuse and sim.size:
            sim = sim * dets.scores[idx][None, :]
        cost = 1.0 - sim
        if p.class_aware:
            cost = gate_classes(cost, np.array([t.label for t in tracks]), dets.labels[idx])
        return cost

    def update(self, dets: FrameDetections, frame: int) -> TrackOutput:
        out = super().update(dets, frame)
        alive = {id(t): t for t in self.tracks}
        self._poses = {k: v for k, v in self._poses.items() if k in alive}
        if dets.keypoints is not None:
            for key, t in alive.items():
                if t.det >= 0 and np.isfinite(dets.keypoints[t.det]).any():
                    self._poses[key] = (dets.keypoints[t.det], t.box())
        return out

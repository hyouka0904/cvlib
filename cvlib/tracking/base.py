"""The tracker interface shared by every multi-object tracker.

A tracker turns per-frame detections into tracks with stable IDs. It holds the state of one video:
:meth:`Tracker.reset` starts a new one (IDs restart at 1, nothing carries over), and
:meth:`Tracker.update` takes the detections of one frame together with that frame's index. Frame
indices must increase; a gap means skipped frames, and the motion model advances over it. A frame
with no detections is an ordinary update with an empty :class:`FrameDetections`.

Track lifecycle (:class:`TrackState`): a new track is ``tentative`` until it is confirmed, then
``tracked`` while it is matched, ``lost`` while it is kept without a match, and ``removed`` when it
is given up. Only confirmed tracks get a public ID, so IDs have no gaps from tracks that never
became real.

Trackers are inference components: they have parameters but no weights, loss or training step.
New trackers (DeepSORT, BoT-SORT, OC-SORT, ReID-based ones) subclass :class:`Tracker`, declare a
``Params`` schema and register in :data:`cvlib.core.registry.TRACKERS`; the CLI, the pipeline and
the GUI pick them up from there. A tracker that needs appearance features reads them from
``FrameDetections.features``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

import numpy as np

from cvlib.core.schema import Args


class TrackState(str, Enum):
    TENTATIVE = "tentative"
    TRACKED = "tracked"
    LOST = "lost"
    REMOVED = "removed"


@dataclass
class FrameDetections:
    """Detections of one frame, in original image pixels. ``boxes`` are xyxy."""

    boxes: np.ndarray  # [N, 4] float
    scores: np.ndarray  # [N]
    labels: np.ndarray  # [N] int
    features: np.ndarray | None = None  # [N, D] appearance embeddings, for trackers that use them
    keypoints: np.ndarray | None = None  # [N, K, 3] x, y, confidence (NaN: none), for trackers that use them
    sigmas: list[float] | None = None  # [K] OKS sigmas of the skeleton

    def __post_init__(self) -> None:
        self.boxes = np.asarray(self.boxes, np.float64).reshape(-1, 4)
        self.scores = np.asarray(self.scores, np.float64).reshape(-1)
        self.labels = np.asarray(self.labels, np.int64).reshape(-1)
        if not (len(self.boxes) == len(self.scores) == len(self.labels)):
            raise ValueError("boxes, scores and labels must have the same length")

    def __len__(self) -> int:
        return len(self.boxes)

    @classmethod
    def empty(cls) -> FrameDetections:
        return cls(np.zeros((0, 4)), np.zeros(0), np.zeros(0, np.int64))

    @classmethod
    def from_detections(cls, d: Any) -> FrameDetections:
        """From a :class:`cvlib.detectors.base.Detections` (already in original pixels)."""
        return cls(d.boxes.detach().cpu().numpy(), d.scores.detach().cpu().numpy(),
                   d.labels.detach().cpu().numpy())


@dataclass
class TrackOutput:
    """The tracks of one frame: every confirmed track that is not removed.

    ``det_index`` is the index of the detection a track was matched to on this frame (into the
    :class:`FrameDetections` given to :meth:`Tracker.update`), or -1 when it was not matched (a
    ``lost`` track, whose box is the motion model's prediction). Instance masks follow their track
    through this index."""

    frame: int
    ids: np.ndarray  # [M] int, from 1
    boxes: np.ndarray  # [M, 4] xyxy
    scores: np.ndarray  # [M] score of the matched detection (lost tracks: the last one)
    labels: np.ndarray  # [M]
    states: list[TrackState] = field(default_factory=list)
    det_index: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))

    def __len__(self) -> int:
        return len(self.ids)

    def active(self) -> TrackOutput:
        """Only the tracks matched on this frame (what MOTChallenge files hold)."""
        keep = np.array([s == TrackState.TRACKED for s in self.states], bool)
        return TrackOutput(self.frame, self.ids[keep], self.boxes[keep], self.scores[keep], self.labels[keep],
                           [s for s, k in zip(self.states, keep) if k], self.det_index[keep])

    def to_list(self) -> list[dict[str, Any]]:
        return [{"id": int(i), "box": [round(float(v), 2) for v in b], "score": round(float(s), 4),
                 "label": int(lab), "state": st.value, "det": int(di)}
                for i, b, s, lab, st, di in zip(self.ids, self.boxes, self.scores, self.labels, self.states,
                                                self.det_index)]


class Track:
    """Internal state of one track (shared by the Kalman-filter trackers)."""

    def __init__(self, kf: Any, label: int, score: float, frame: int, det: int) -> None:
        self.kf = kf
        self.label = int(label)
        self.score = float(score)
        self.state = TrackState.TENTATIVE
        self.id = 0  # public id, set when confirmed
        self.start_frame = self.last_frame = frame
        self.hits = 1  # matched frames
        self.hit_streak = 1  # consecutive matched updates
        self.det = det  # detection matched on the current frame, -1 if none

    def box(self) -> np.ndarray:
        return self.kf.box()


class Tracker(ABC):
    """Base class: see the module docstring for the contract."""

    name: ClassVar[str] = ""
    Params: ClassVar[type[Args]] = Args

    def __init__(self, params: Args | dict[str, Any] | None = None, **kwargs: Any) -> None:
        if isinstance(params, Args):
            params = params.model_dump()
        self.params = self.Params(**{**(params or {}), **kwargs})
        self.reset()

    @classmethod
    def min_score(cls, params: Args) -> float:
        """The lowest detection score the tracker uses: detections below it may be filtered out
        before tracking without changing the result."""
        return 0.0

    def reset(self, frame_rate: float = 30.0) -> None:
        """Start a new video: no tracks, IDs from 1."""
        if frame_rate <= 0:
            raise ValueError("frame_rate must be positive")
        self.frame_rate = float(frame_rate)
        self.tracks: list[Track] = []
        self._next_id = 1
        self._last_frame: int | None = None

    def _new_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    def _steps(self, frame: int) -> int:
        """Frames since the last update (1 for consecutive frames); rejects going backwards."""
        frame = int(frame)
        if self._last_frame is not None and frame <= self._last_frame:
            raise ValueError(f"frame {frame} is not after the last frame {self._last_frame}; "
                             "call reset() for a new video")
        steps = 1 if self._last_frame is None else frame - self._last_frame
        self._last_frame = frame
        return steps

    def frames(self, n: float) -> int:
        """A duration given in frames at 30 fps, converted to this video's frame rate."""
        return max(1, int(round(n * self.frame_rate / 30.0)))

    @abstractmethod
    def update(self, dets: FrameDetections, frame: int) -> TrackOutput:
        """Track one frame."""

    def _output(self, frame: int) -> TrackOutput:
        shown = [t for t in self.tracks if t.id > 0 and t.state in (TrackState.TRACKED, TrackState.LOST)]
        shown.sort(key=lambda t: t.id)
        boxes = np.array([t.box() for t in shown]).reshape(-1, 4)
        return TrackOutput(frame, np.array([t.id for t in shown], np.int64), boxes,
                           np.array([t.score for t in shown]), np.array([t.label for t in shown], np.int64),
                           [t.state for t in shown], np.array([t.det for t in shown], np.int64))


def build_tracker(name: str, params: dict[str, Any] | None = None) -> Tracker:
    import cvlib.tracking  # noqa: F401  (registers the built-in trackers)
    from cvlib.core.registry import TRACKERS

    return TRACKERS.get(name)(params or {})


def tracker_schema(name: str) -> dict[str, Any]:
    import cvlib.tracking  # noqa: F401
    from cvlib.core.registry import TRACKERS

    return TRACKERS.get(name).Params.model_json_schema()

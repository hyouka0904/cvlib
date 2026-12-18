"""Constant-velocity Kalman filters for box tracking.

Two measurement spaces are used by the trackers:

* ``"xysr"`` (SORT, Bewley et al. 2016): centre, area and aspect ratio; the aspect ratio is constant,
  so the state is ``[cx, cy, s, r, vx, vy, vs]``.
* ``"xyah"`` (ByteTrack, Zhang et al. 2022): centre, aspect ratio and height with a velocity for each,
  ``[cx, cy, a, h, vx, vy, va, vh]``; the noise scales with the box height.

Written from the equations; the ``xyah`` noise weights (1/20 for positions, 1/160 for velocities) are
the values ByteTrack's MIT-licensed code uses. ``predict(steps)`` advances several frames at once, so
skipped frames and frames without detections keep the motion model consistent.
"""

from __future__ import annotations

import numpy as np


def xyxy_to_z(box: np.ndarray, space: str) -> np.ndarray:
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
    cx, cy = x1 + w / 2, y1 + h / 2
    if space == "xysr":
        return np.array([cx, cy, w * h, w / h])
    return np.array([cx, cy, w / h, h])


def z_to_xyxy(z: np.ndarray, space: str) -> np.ndarray:
    cx, cy = z[0], z[1]
    if space == "xysr":
        s, r = max(z[2], 1e-6), max(z[3], 1e-6)
        w = np.sqrt(s * r)
        h = s / w
    else:
        h = max(z[3], 1e-6)
        w = z[2] * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class KalmanBoxFilter:
    """One track's filter. ``mean`` and ``cov`` are the state estimate and its covariance."""

    def __init__(self, box: np.ndarray, space: str = "xyah") -> None:
        if space not in ("xysr", "xyah"):
            raise ValueError(f"unknown measurement space '{space}'")
        self.space = space
        z = xyxy_to_z(box, space)
        self.dim = 7 if space == "xysr" else 8
        self.mean = np.zeros(self.dim)
        self.mean[:4] = z
        if space == "xysr":
            self.cov = np.diag([10.0, 10.0, 10.0, 10.0, 1e4, 1e4, 1e4])
        else:
            h = z[3]
            std = [2 * h / 20, 2 * h / 20, 1e-2, 2 * h / 20, 10 * h / 160, 10 * h / 160, 1e-5, 10 * h / 160]
            self.cov = np.diag(np.square(std))
        self.H = np.eye(4, self.dim)

    def _F(self, steps: float) -> np.ndarray:
        F = np.eye(self.dim)
        for i in range(self.dim - 4):
            F[i, 4 + i] = steps
        return F

    def _Q(self, steps: float) -> np.ndarray:
        if self.space == "xysr":
            q = np.diag([1.0, 1.0, 1.0, 1e-4, 1e-2, 1e-2, 1e-4])
        else:
            h = self.mean[3]
            std = [h / 20, h / 20, 1e-2, h / 20, h / 160, h / 160, 1e-5, h / 160]
            q = np.diag(np.square(std))
        return q * steps

    def predict(self, steps: float = 1.0) -> None:
        if steps <= 0:
            return
        if self.space == "xysr" and self.mean[2] + self.mean[6] * steps <= 0:
            self.mean[6] = 0.0  # the area would turn negative
        F = self._F(steps)
        self.mean = F @ self.mean
        self.cov = F @ self.cov @ F.T + self._Q(steps)

    def _R(self) -> np.ndarray:
        if self.space == "xysr":
            return np.diag([1.0, 1.0, 10.0, 1e-2])
        h = self.mean[3]
        return np.diag(np.square([h / 20, h / 20, 1e-1, h / 20]))

    def update(self, box: np.ndarray) -> None:
        z = xyxy_to_z(box, self.space)
        S = self.H @ self.cov @ self.H.T + self._R()
        K = np.linalg.solve(S, self.H @ self.cov).T
        self.mean = self.mean + K @ (z - self.H @ self.mean)
        self.cov = (np.eye(self.dim) - K @ self.H) @ self.cov

    def box(self) -> np.ndarray:
        return z_to_xyxy(self.mean[:4], self.space)

"""Cameras, in one convention for all of cvlib.

A view maps world to camera, ``x_cam = R @ x_world + t``; in the camera x points right, y down and z into the scene
(COLMAP, OpenCV). The centre of the first pixel is at (0.5, 0.5). What other formats do differently is converted where
they are read and written.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from cvlib.scene import SceneError

GL = np.diag([1.0, -1.0, -1.0])  # camera axes of OpenGL / Blender / NeRF (y up, z backwards) and back


@dataclass(frozen=True)
class Camera:
    """``k``: k1, k2, p1, p2, k3, k4, k5, k6 as in OpenCV; for a fisheye k1..k4 of its own model."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k: tuple[float, ...] = ()
    fisheye: bool = False

    def __post_init__(self) -> None:
        values = np.array([self.fx, self.fy, self.cx, self.cy, *self.k], float)
        if self.width < 1 or self.height < 1:
            raise SceneError(f"a camera has the size {self.width}x{self.height}")
        if not np.isfinite(values).all() or self.fx <= 0 or self.fy <= 0:
            raise SceneError(f"a camera has the focal length {self.fx:g}, {self.fy:g}: it must be a positive number")

    @property
    def distorted(self) -> bool:
        return self.fisheye or any(self.k)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def resized(self, width: int, height: int) -> Camera:
        """The same camera for pictures of another size."""
        a, b = width / self.width, height / self.height
        return replace(self, width=width, height=height, fx=self.fx * a, fy=self.fy * b, cx=self.cx * a, cy=self.cy * b)

    def pinhole(self) -> Camera:
        return replace(self, k=(), fisheye=False)

    def _distort(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = [*self.k, *([0.0] * 8)][:8]
        r2 = x * x + y * y
        if self.fisheye:
            r = np.sqrt(r2)
            a = np.arctan(r)
            d = a * (1 + a**2 * (k[0] + a**2 * (k[1] + a**2 * (k[2] + a**2 * k[3]))))
            s = np.where(r > 1e-9, d / np.maximum(r, 1e-9), 1.0)
            return x * s, y * s
        s = (1 + r2 * (k[0] + r2 * (k[1] + r2 * k[4]))) / (1 + r2 * (k[5] + r2 * (k[6] + r2 * k[7])))
        return (x * s + 2 * k[2] * x * y + k[3] * (r2 + 2 * x * x),
                y * s + k[2] * (r2 + 2 * y * y) + 2 * k[3] * x * y)

    def project(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points in the camera ``[N, 3]`` to pixels ``[N, 2]`` and their depth; pixels of points behind it are NaN."""
        z = p[:, 2]
        front = z > 1e-9
        with np.errstate(all="ignore"):
            safe = np.where(front, z, np.nan)
            x, y = p[:, 0] / safe, p[:, 1] / safe
            if self.distorted:
                x, y = self._distort(x, y)
        return np.stack([x * self.fx + self.cx, y * self.fy + self.cy], 1), z

    def unproject(self, uv: np.ndarray) -> np.ndarray:
        """Pixels ``[N, 2]`` to the plane at depth 1 ``[N, 2]``."""
        u = (np.asarray(uv, float) - [self.cx, self.cy]) / [self.fx, self.fy]
        if not self.distorted:
            return u
        if self.fisheye:  # the angle first: Newton in one number
            r = np.linalg.norm(u, axis=1)
            k = [*self.k, *([0.0] * 4)][:4]
            a = np.minimum(r, 1.5)
            for _ in range(20):
                a2 = a * a
                f = a * (1 + a2 * (k[0] + a2 * (k[1] + a2 * (k[2] + a2 * k[3])))) - r
                g = 1 + a2 * (3 * k[0] + a2 * (5 * k[1] + a2 * (7 * k[2] + a2 * 9 * k[3])))
                a = np.clip(a - f / np.where(np.abs(g) > 1e-6, g, 1e-6), 0, 1.57)
            return u * np.where(r > 1e-9, np.tan(a) / np.maximum(r, 1e-9), 1.0)[:, None]
        out = u.copy()
        eps = 1e-6
        for _ in range(20):  # Newton in two numbers, with a numeric derivative
            x, y = out[:, 0], out[:, 1]
            fx, fy = self._distort(x, y)
            ax, ay = self._distort(x + eps, y)
            bx, by = self._distort(x, y + eps)
            j11, j21, j12, j22 = (ax - fx) / eps, (ay - fy) / eps, (bx - fx) / eps, (by - fy) / eps
            det = j11 * j22 - j12 * j21
            det = np.where(np.abs(det) > 1e-9, det, 1e-9)
            ex, ey = fx - u[:, 0], fy - u[:, 1]
            step = np.stack([(j22 * ex - j12 * ey) / det, (j11 * ey - j21 * ex) / det], 1)
            out -= np.clip(step, -0.5, 0.5)
            if np.abs(step).max(initial=0) < 1e-12:
                break
        return out


@dataclass
class View:
    """A photo and where it was taken. ``split``: ``train``, ``test``, or ``unused``."""

    name: str
    file: str
    camera: int
    R: np.ndarray
    t: np.ndarray
    split: str = "train"
    xy: np.ndarray | None = None  # features found in the photo, with ``point``: the number of the scene's point
    point: np.ndarray | None = None
    sha256: str | None = field(default=None, repr=False)

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    @property
    def forward(self) -> np.ndarray:
        return self.R[2]

    def to_camera(self, p: np.ndarray) -> np.ndarray:
        return p @ self.R.T + self.t


def nearest_rotation(m: np.ndarray, what: str) -> np.ndarray:
    """``m`` without its rounding errors; an error if it is no rotation."""
    if not np.isfinite(m).all():
        raise SceneError(f"{what}: the pose has values that are no numbers")
    u, s, v = np.linalg.svd(m)
    if s[2] <= 0 or np.abs(s - 1).max() > 0.01:
        if s[2] > 0 and s[0] / s[2] < 1.02:
            raise SceneError(f"{what}: the pose holds a scale of {s.mean():.4g}; a camera pose may only turn and move")
        raise SceneError(f"{what}: the pose is no rotation")
    r = u @ v
    if np.linalg.det(r) < 0:
        raise SceneError(f"{what}: the pose mirrors the scene; a left-handed coordinate system has to be converted "
                         f"first")
    return r


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """``w, x, y, z``."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rot_to_quat(r: np.ndarray) -> np.ndarray:
    m = np.array([[r[0, 0] - r[1, 1] - r[2, 2], 0, 0, 0], [r[0, 1] + r[1, 0], r[1, 1] - r[0, 0] - r[2, 2], 0, 0],
                  [r[0, 2] + r[2, 0], r[1, 2] + r[2, 1], r[2, 2] - r[0, 0] - r[1, 1], 0],
                  [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], r[0, 0] + r[1, 1] + r[2, 2]]]) / 3
    _, v = np.linalg.eigh(m)  # reads the lower triangle
    q = v[[3, 0, 1, 2], -1]
    return -q if q[0] < 0 else q

"""A made-up scene with exact cameras: a patterned ground with boxes, photographed from a ring. For practice and
tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from cvlib.imageio import imwrite
from cvlib.scene.cameras import Camera, View
from cvlib.scene.scene import Scene
from cvlib.scene.shapes import Shape, sample

GROUND = 2.2  # half the side of the ground
BOXES = (((-0.55, -0.35, 0.0), (0.35, 0.45, 0.7)), ((0.6, 0.35, 0.0), (1.2, 1.0, 1.1)),
         ((-1.3, 0.6, 0.0), (-0.7, 1.3, 0.45)))


def _texture(seed: int, size: int = 512) -> np.ndarray:
    """Blobs of all sizes in few colours, so that there is something to recognise near and far."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size, 3), np.float32)
    for cells, weight in ((8, 0.45), (24, 0.35), (72, 0.3)):
        out += weight * cv2.resize(rng.random((cells, cells, 3)).astype(np.float32), (size, size),
                                   interpolation=cv2.INTER_CUBIC)
    out = (out - out.min()) / np.ptp(out)
    return np.clip((out - 0.5) * 1.6 + 0.5, 0.03, 0.97)


def mesh() -> Shape:
    """The surface that the photos show."""
    g = GROUND
    v, f = [[(-g, -g, 0), (g, -g, 0), (g, g, 0), (-g, g, 0)]], [np.array([[0, 1, 2], [0, 2, 3]])]
    for (x0, y0, z0), (x1, y1, z1) in BOXES:
        n = 4 + 8 * (len(v) - 1)
        v.append([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1),
                  (x0, y1, z1)])
        f.append(n + np.array([[4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6],
                               [3, 0, 4], [3, 4, 7]]))
    return Shape(np.array([p for part in v for p in part], float), np.concatenate(f))


def _color(p: np.ndarray, n: np.ndarray, textures: list[np.ndarray], which: np.ndarray) -> np.ndarray:
    """Colour of surface points: the texture of the face, seen along its normal."""
    a = np.abs(n).argmax(1)
    u = np.where(a == 0, p[:, 1], p[:, 0])
    v = np.where(a == 2, p[:, 1], p[:, 2])
    out = np.zeros((len(p), 3), np.float32)
    for k, tex in enumerate(textures):
        m = which == k
        if m.any():
            s = tex.shape[0] / (2 * GROUND)
            x = ((u[m] + 0.37 * a[m] + GROUND) * s).astype(np.float32) % (tex.shape[0] - 1)
            y = ((v[m] + GROUND) * s).astype(np.float32) % (tex.shape[0] - 1)
            i, j = x.astype(int), y.astype(int)
            fx, fy = (x - i)[:, None], (y - j)[:, None]
            out[m] = ((tex[j, i] * (1 - fx) + tex[j, i + 1] * fx) * (1 - fy)
                      + (tex[j + 1, i] * (1 - fx) + tex[j + 1, i + 1] * fx) * fy)
    shade = np.array([0.8, 0.9, 1.0])[a]
    return out * shade[:, None]


def trace(o: np.ndarray, d: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Colour (0 to 1, a pale sky where nothing is hit) and distance (inf) along rays."""
    textures = [_texture(seed + k) for k in range(1 + len(BOXES))]
    best = np.full(len(o), np.inf)
    normal = np.tile([0.0, 0, 1], (len(o), 1))
    which = np.zeros(len(o), int)
    with np.errstate(all="ignore"):
        t = -o[:, 2] / d[:, 2]
        p = o + t[:, None] * d
        hit = (t > 1e-6) & (np.abs(p[:, 0]) <= GROUND) & (np.abs(p[:, 1]) <= GROUND)
        best[hit] = t[hit]
        for k, (lo, hi) in enumerate(BOXES, 1):
            a, b = (np.array(lo) - o) / d, (np.array(hi) - o) / d
            near, far = np.minimum(a, b), np.maximum(a, b)
            t0, axis = np.nanmax(near, 1), np.nanargmax(np.nan_to_num(near, nan=-np.inf), 1)
            hit = (t0 <= np.nanmin(far, 1)) & (t0 > 1e-6) & (t0 < best)
            best[hit], which[hit] = t0[hit], k
            normal[hit] = np.eye(3)[axis[hit]]
    color = np.tile(np.array([0.86, 0.91, 0.96], np.float32), (len(o), 1))
    ok = np.isfinite(best)
    color[ok] = _color(o[ok] + best[ok, None] * d[ok], normal[ok], textures, which[ok])
    return color, best


def look_at(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    r = np.stack([x, np.cross(z, x), z])
    return r, -r @ eye


def make(folder: Path, views: int = 24, width: int = 200, height: int = 150, seed: int = 0, smooth: int = 2,
         k: tuple[float, ...] = ()) -> Scene:
    """Render the photos into ``folder/images`` and return the scene (not saved). ``smooth``: rays per pixel and
    side."""
    cam = Camera(width, height, width * 1.05, width * 1.05, width / 2, height / 2, k)
    big = cam.resized(width * smooth, height * smooth)
    out, colors, _ = sample(mesh(), 3000, seed)
    points = out
    (folder / "images").mkdir(parents=True, exist_ok=True)
    scene = Scene("practice", [cam], [], points, source="made by cvlib", unit="")
    for n in range(views):
        a = 2 * np.pi * n / views
        eye = np.array([3.6 * np.cos(a), 3.6 * np.sin(a), 1.7 + 0.6 * np.sin(3 * a)])
        r, t = look_at(eye, np.array([0, 0.15, 0.3]))
        file = folder / "images" / f"view_{n:03d}.png"
        v = View(file.name, str(file), 0, r, t)
        tmp = Scene("", [big], [v])
        c, _ = trace(*tmp.rays(v), seed)
        img = cv2.resize(c.reshape(big.height, big.width, 3), (width, height), interpolation=cv2.INTER_AREA)
        imwrite(file, cv2.cvtColor((img * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
        scene.views.append(v)
    down = np.tile([0.0, 0, -1], (len(points), 1))
    c, _ = trace(points + [0, 0, 1e-4], down, seed)  # the colour seen from above is good enough for the point cloud
    scene.colors = (c * 255 + 0.5).astype(np.uint8)
    return scene

"""Do the cameras belong to the photos? Two independent looks, and what is probably wrong if they do not.

1. The scene's points: they must lie in front of the cameras that saw them, and be drawn where they were found.
2. The photos themselves: the same detail in two photos has to lie on one line given by the two cameras. The share of
matches that do is compared with the best share any pair of cameras could reach, so that wrong matches do not count.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import cv2
import numpy as np

from cvlib.scene.cameras import GL, View
from cvlib.scene.scene import Scene

PAIRS = 12
SIDE = 1000  # photos are looked at no larger than this
FEW = 15  # matches of a pair that tell nothing


def _wrong() -> dict[str, tuple[str, Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]]]:
    def flip(r: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return GL @ r, GL @ t

    def back(r: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return r.T, -r.T @ t

    return {
        "axes": ("the camera axes look like those of the other convention (OpenGL: y up, z backwards; OpenCV: y down, "
                 "z forwards)", flip),
        "inverse": ("the poses look inverted (world to camera instead of camera to world, or the other way round)",
                    back),
        "inverse_axes": ("the poses look inverted, and the camera axes like those of the other convention (OpenGL, "
                         "OpenCV)",
                         lambda r, t: flip(*back(r, t))),
        "axes_inverse": ("the poses look inverted, and the camera axes like those of the other convention (OpenGL, "
                         "OpenCV)",
                         lambda r, t: back(*flip(r, t))),
    }


SCALES = (0.25, 0.5, 2.0, 4.0)


def _pairs(views: list[View], n: int) -> list[tuple[int, int]]:
    """Neighbours that look the same way from different places, spread over the scene. Judged by the order of the
    photos and by the poses, since the poses may be the thing that is wrong."""
    m = len(views)
    if m < 2:
        return []
    out = []
    c, f = np.array([v.center for v in views]), np.array([v.forward for v in views])
    step = np.median(np.linalg.norm(np.diff(c, axis=0), axis=1)) if m > 1 else 0
    for i in np.unique(np.linspace(0, m - 1, max(2, n * 2 // 3)).astype(int)):
        far = np.linalg.norm(c - c[i], axis=1)
        cos = f @ f[i]
        cost = np.where((cos > 0.8) & (far > 0.3 * step) & (np.arange(m) != i), far + step * (1 - cos) * 5, np.inf)
        if np.isfinite(cost).any():
            out.append(tuple(sorted((int(i), int(cost.argmin())))))
    for i in np.unique(np.linspace(0, m - 2, max(1, n // 2)).astype(int)):
        out.append((int(i), int(i) + 1))
    return list(dict.fromkeys(out))[:n]


def _sampson(x1: np.ndarray, x2: np.ndarray, r: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Distance of matches from their line, on the plane at depth 1. ``r, t``: from camera 1 to camera 2."""
    n = np.linalg.norm(t)
    if n < 1e-12:
        return np.full(len(x1), np.nan)
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) / n
    e = tx @ r
    a, b = np.c_[x1, np.ones(len(x1))], np.c_[x2, np.ones(len(x2))]
    l2, l1 = a @ e.T, b @ e
    d = (b * l2).sum(1)
    return np.abs(d) / np.sqrt(np.maximum(l1[:, 0] ** 2 + l1[:, 1] ** 2 + l2[:, 0] ** 2 + l2[:, 1] ** 2, 1e-30))


def _relative(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    r = b[0] @ a[0].T
    return r, b[1] - r @ a[1]


class _Matches:
    """SIFT matches of a few pairs, in pixels of the photos."""

    def __init__(self, scene: Scene, n: int, progress: Callable[[float], None]) -> None:
        self.scene, self.found = scene, []
        sift, seen = cv2.SIFT_create(3000), {}
        pairs = _pairs(scene.views, n)
        for k, (i, j) in enumerate(pairs):
            for x in (i, j):
                if x not in seen:
                    img = cv2.cvtColor(scene.image(scene.views[x]), cv2.COLOR_RGB2GRAY)
                    s = min(1.0, SIDE / max(img.shape))
                    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
                    pts, des = sift.detectAndCompute(small, None)
                    size = np.array(img.shape[1::-1]) / small.shape[1::-1]
                    seen[x] = ((np.array([p.pt for p in pts]).reshape(-1, 2) + 0.5) * size, des)
            (p, d), (q, e) = seen[i], seen[j]
            progress((k + 1) / len(pairs))
            if d is None or e is None or len(d) < 8 or len(e) < 8:
                continue
            good = [m[0] for m in cv2.BFMatcher().knnMatch(d, e, k=2) if len(m) == 2 and m[0].distance < 0.75
                    * m[1].distance]
            if len(good) < FEW:
                continue
            a, b = p[[m.queryIdx for m in good]], q[[m.trainIdx for m in good]]
            self.found.append((i, j, a, b))
        self.pairs = len(pairs)

    def limit(self, i: int) -> float:
        """What counts as on the line, in pixels: 2 of a photo 1000 pixels wide, but not less than 1."""
        c = self.scene.camera(self.scene.views[i])
        return max(1.0, 2 * max(c.width, c.height) / SIDE)

    def share(self, change: Callable[..., Any] | None = None, scale: float = 1.0) -> float:
        """Share of the possible matches that fit the cameras, after ``change`` of the poses and with ``scale`` times
        the focal length; median of the pairs."""
        out = []
        for i, j, a, b in self.found:
            v, w = self.scene.views[i], self.scene.views[j]
            cams = [self.scene.camera(x) for x in (v, w)]
            if scale != 1:
                cams = [replace(c, fx=c.fx * scale, fy=c.fy * scale, cx=c.cx * scale, cy=c.cy * scale) for c in cams]
            x1, x2 = cams[0].unproject(a), cams[1].unproject(b)
            poses = [change(x.R, x.t) if change else (x.R, x.t) for x in (v, w)]
            err = _sampson(x1, x2, *_relative(*poses)) * (cams[0].fx + cams[1].fx) / 2
            if np.isnan(err).all():
                continue
            # what the best two-camera geometry reaches with these matches
            best = _best(x1, x2, self.limit(i) / ((cams[0].fx + cams[1].fx) / 2))
            if best >= FEW:
                out.append(min(1.0, float((err < self.limit(i)).sum() / best)))
        return float(np.median(out)) if out else float("nan")


def _best(x1: np.ndarray, x2: np.ndarray, limit: float) -> int:
    f = 1000.0  # OpenCV wants numbers of the size of pixels
    try:
        _, mask = cv2.findFundamentalMat(x1 * f, x2 * f, cv2.USAC_MAGSAC, limit * f, 0.999, 5000)
    except cv2.error:
        return 0
    return 0 if mask is None else int(mask.sum())


def _points(scene: Scene) -> dict[str, Any]:
    """The first look."""
    out: dict[str, Any] = {"points": len(scene.points)}
    errors, front, inside, n = [], 0, 0, 0
    for v in scene.views:
        if v.xy is None or v.point is None or not len(v.xy):
            continue
        uv, z = scene.camera(v).project(v.to_camera(scene.points[v.point]))
        d = np.linalg.norm(uv - v.xy, axis=1)
        errors.append(d)
        front += int((z > 0).sum())
        n += len(z)
    if n:
        d = np.concatenate(errors)
        out |= {"seen": n, "front": front / n, "error": float(np.nanmedian(d)) if np.isfinite(d).any() else None}
    if len(scene.points):
        take = scene.points[:: max(1, len(scene.points) // 5000)]
        shares = []
        for v in scene.views[:: max(1, len(scene.views) // 100)]:
            c = scene.camera(v)
            uv, z = c.project(v.to_camera(take))
            with np.errstate(invalid="ignore"):
                ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < c.width) & (uv[:, 1] >= 0) & (uv[:, 1] < c.height)
            shares.append(ok.mean())
            inside += bool(ok.any())
        out |= {"in_view": float(np.median(shares)), "blind": len(shares) - inside}
    return out


def check(scene: Scene, pairs: int = PAIRS, progress: Callable[[float], None] | None = None) -> dict[str, Any]:
    """``{"verdict": "ok" | "bad" | "unsure", "text", "advice": [...], "points": {...}, "photos": {...}}``"""
    say = progress or (lambda f: None)
    pts = _points(scene)
    advice: list[str] = []
    bad = good = False
    if "seen" in pts:
        c = scene.camera(scene.views[0])
        limit = max(2.0, 4 * max(c.width, c.height) / SIDE)
        if pts["front"] < 0.9 or pts["error"] is None or pts["error"] > limit:
            bad = True
        else:
            good = True
    m = _Matches(scene, pairs, say)
    share = m.share() if m.found else float("nan")
    photos: dict[str, Any] = {"pairs": m.pairs, "used": len(m.found), "matches": sum(len(f[2]) for f in m.found),
                              "share": None if np.isnan(share) else share}
    if not np.isnan(share):
        if share < 0.5:
            bad = True
            tries = {k: m.share(change) for k, (_, change) in _wrong().items()}
            tries |= {f"scale {s:g}": m.share(None, s) for s in SCALES}
            tries = {k: 0.0 if np.isnan(v) else v for k, v in tries.items()}
            k = max(tries, key=lambda k: tries[k])
            photos["tried"] = tries
            if tries[k] > max(0.7, 1.5 * share):
                photos["better"] = k
                if k.startswith("scale"):
                    advice.append(f"the cameras fit photos of {float(k.split()[1]):g} times the size: the focal "
                                  "length was given for another resolution")
                else:
                    advice.append(_wrong()[k][0])
            else:
                advice.append("the cameras do not fit the photos: wrong order of the photos, another scene, or a "
                              "wrong focal length")
        elif share >= 0.7:
            good = True
    if pts.get("in_view") is not None and "seen" not in pts and pts["in_view"] < 0.02:
        bad = True
        advice.append("hardly any point of the scene lies in the photos: the points and the cameras have different "
                      "coordinate systems, or the camera axes are wrong")
    elif "seen" in pts and bad and not advice:
        advice.append("the points are not drawn where they were found: the cameras, the size of the photos or the "
                      "points were changed after COLMAP")
    for v in {v.camera: v for v in scene.views}.values():
        c = scene.camera(v)
        angle = 2 * np.degrees(np.arctan(c.width / 2 / c.fx))
        if not c.fisheye and not 5 < angle < 140:
            advice.append(f"a camera has an angle of view of {angle:.0f} degrees: is its focal length for this size "
                          f"of photo?")
            break
    verdict = "bad" if bad else "ok" if good else "unsure"
    text = {"ok": "the cameras fit the photos", "bad": "the cameras do not fit the photos",
            "unsure": "there is too little to tell: the photos show hardly any detail that can be found again"}[verdict]
    return {"verdict": verdict, "text": text, "advice": list(dict.fromkeys(advice)), "points": pts, "photos": photos}


def overlay(scene: Scene, view: View, limit: int = 4000) -> np.ndarray:
    """The photo (RGB) with the scene's points drawn on it: coloured by distance, near ones yellow, far ones blue."""
    img = scene.image(view).copy()
    c = scene.camera(view)
    p = scene.points if view.point is None else scene.points[np.unique(view.point)]
    p = p[:: max(1, len(p) // limit)]
    if not len(p):
        return img
    uv, z = c.project(view.to_camera(p))
    with np.errstate(invalid="ignore"):
        ok = (z > 0) & (uv > -1).all(1) & (uv[:, 0] < c.width + 1) & (uv[:, 1] < c.height + 1)
    uv, z = uv[ok], z[ok]
    if not len(z):
        return img
    a, b = np.percentile(z, [2, 98])
    s = np.clip((b - z) / max(b - a, 1e-9), 0, 1)
    colors = cv2.applyColorMap((s * 255).astype(np.uint8)[:, None], cv2.COLORMAP_PARULA)[:, 0, ::-1]
    r = max(1, round(max(c.width, c.height) / 400))
    for i in np.argsort(-z):
        cv2.circle(img, (int(uv[i, 0]), int(uv[i, 1])), r, colors[i].tolist(), -1, cv2.LINE_AA)
    return img

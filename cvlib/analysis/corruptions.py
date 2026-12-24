"""Disturbed pictures: noise, blur, weather and digital losses in five strengths, and the user's own.

``cvlib.imageio.as_input`` sends every picture that goes into a model through :func:`disturb`, which does nothing until
:func:`active` names a corruption. The choice travels in the environment, because the workers of a data loader are
processes of their own. The random numbers of a picture come from its name, so they depend neither on the order nor on
the number of workers, and two models see the same pictures.

The corruptions leave every pixel where it is: boxes, masks and depth stay right. They follow the idea of ImageNet-C
(Hendrycks and Dietterich, 2019) with an implementation and strengths of their own: the numbers are not comparable with
published ones. Sizes (of a blur, a drop, a grain) grow with the picture, so a strength means the same for a large one.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cvlib.analysis import AnalysisError

STRENGTHS = (1, 2, 3, 4, 5)
ENV = "CVLIB_CORRUPTION"
REFERENCE = 480  # shorter side at which the sizes below count in pixels

Fn = Callable[[np.ndarray, int, np.random.Generator], np.ndarray]


def _scale(image: np.ndarray) -> float:
    return min(image.shape[:2]) / REFERENCE


def _grain(image: np.ndarray, make: Callable[[tuple[int, int, int]], np.ndarray]) -> np.ndarray:
    """Noise with grains that stay visible when a large picture is made small for the model."""
    h, w = image.shape[:2]
    k = max(1.0, _scale(image))
    if k <= 1:
        return make((h, w, 3))
    field = make((max(1, round(h / k)), max(1, round(w / k)), 3))
    return cv2.resize(field, (w, h), interpolation=cv2.INTER_NEAREST)


def gaussian_noise(image: np.ndarray, strength: int, rng: np.random.Generator) -> np.ndarray:
    sigma = (15, 25, 40, 60, 85)[strength - 1]
    return image + _grain(image, lambda s: rng.normal(0, sigma, s).astype(np.float32))


def shot_noise(image: np.ndarray, strength: int, rng: np.random.Generator) -> np.ndarray:
    """Few photons: the noise grows with the root of the brightness."""
    photons = (60, 25, 12, 5, 3)[strength - 1]
    noise = _grain(image, lambda s: rng.normal(0, 1, s).astype(np.float32))
    return image + noise * np.sqrt(image / 255 / photons) * 255


def impulse_noise(image: np.ndarray, strength: int, rng: np.random.Generator) -> np.ndarray:
    share = (0.02, 0.05, 0.09, 0.17, 0.27)[strength - 1]
    u = _grain(image, lambda s: rng.random((s[0], s[1], 1), np.float32).repeat(3, 2))
    return np.where(u < share / 2, 0, np.where(u > 1 - share / 2, 255, image))


def defocus_blur(image: np.ndarray, strength: int, rng: np.random.Generator) -> np.ndarray:
    r = max(0.6, (1.5, 2.5, 4, 6, 9)[strength - 1] * _scale(image))
    n = int(np.ceil(r))
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    disk = np.clip(r + 0.5 - np.hypot(x, y), 0, 1).astype(np.float32)
    return cv2.filter2D(image, -1, disk / disk.sum(), borderType=cv2.BORDER_REFLECT)


def motion_blur(image: np.ndarray, strength: int, rng: np.random.Generator) -> np.ndarray:
    length = max(1.5, (5, 9, 14, 21, 30)[strength - 1] * _scale(image))
    n, angle = int(np.ceil(length / 2)), rng.uniform(0, np.pi)
    y, x = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32)
    along, across = x * np.cos(angle) + y * np.sin(angle), y * np.cos(angle) - x * np.sin(angle)
    line = np.clip(length / 2 + 0.5 - np.abs(along), 0, 1) * np.clip(1 - np.abs(across), 0, 1)
    return cv2.filter2D(image, -1, line / line.sum(), borderType=cv2.BORDER_REFLECT)


def _clouds(shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Smooth random field from 0 to 1 with details of several sizes."""
    h, w = shape[:2]
    out = np.zeros((h, w), np.float32)
    for k in range(1, 6):
        n = 2 ** k + 1
        out += cv2.resize(rng.random((n, n), np.float32), (w, h), interpolation=cv2.INTER_CUBIC) / 1.6 ** k
    lo, hi = float(out.min()), float(out.max())
    return (out - lo) / max(hi - lo, 1e-6)


def fog(image: np.ndarray, strength: int, rng: np.random.Generator) -> np.ndarray:
    thick = (0.3, 0.42, 0.54, 0.66, 0.78)[strength - 1]
    t = (thick * (0.6 + 0.4 * _clouds(image.shape, rng)))[..., None]
    return image * (1 - t) + 225 * t


def _streaks(image: np.ndarray, rng: np.random.Generator, share: float, length: float, width: float, angle: float
             ) -> np.ndarray:
    """Falling drops or flakes: ``share`` of them per 1000 square units, as a mask from 0 to 1."""
    k, (h, w) = _scale(image), image.shape[:2]
    mask = np.zeros((h, w), np.float32)
    d = np.array([np.sin(angle), np.cos(angle)]) * length * k
    n = max(1, int(h * w / max(k, 1e-3) ** 2 / 1000 * share))
    starts, bright = rng.random((n, 2)) * (w, h) - d / 2, rng.uniform(0.5, 1, n)
    thick = max(1, round(width * k))
    for p, b in zip(starts, bright):
        cv2.line(mask, tuple(np.round(p).astype(int).tolist()), tuple(np.round(p + d).astype(int).tolist()), float(b),
                 thick, cv2.LINE_AA)
    return cv2.GaussianBlur(mask, (0, 0), max(0.4, 0.4 * k))


def rain(image: np.ndarray, strength: int, rng: np.random.Generator) -> np.ndarray:
    share, length = (0.6, 1.1, 1.8, 2.7, 4.0)[strength - 1], (12, 15, 19, 24, 30)[strength - 1]
    m = _streaks(image, rng, share, length, 1, rng.uniform(-0.35, 0.35))[..., None] * 0.75
    dim = (0.95, 0.9, 0.84, 0.77, 0.7)[strength - 1]
    return image * dim * (1 - m) + 215 * m


def snow(image: np.ndarray, strength: int, rng: np.random.Generator) -> np.ndarray:
    share, size = (0.5, 1.0, 1.6, 2.4, 3.4)[strength - 1], (2.0, 2.4, 2.8, 3.3, 3.8)[strength - 1]
    m = _streaks(image, rng, share, 3, size, rng.uniform(-0.8, 0.8))[..., None]
    white = (0.08, 0.13, 0.18, 0.24, 0.3)[strength - 1]
    return (image * (1 - white) + 255 * white) * (1 - m) + 250 * m


def darkness(image: np.ndarray, strength: int, rng: np.random.Generator) -> np.ndarray:
    """A short exposure: less light, and the noise of the sensor shows."""
    light, noise = (0.6, 0.45, 0.32, 0.22, 0.14)[strength - 1], (2, 3, 4, 5, 6)[strength - 1]
    return image * light + _grain(image, lambda s: rng.normal(0, noise, s).astype(np.float32))


def brightness(image: np.ndarray, strength: int, rng: np.random.Generator) -> np.ndarray:
    return image + (30, 55, 80, 105, 130)[strength - 1]


def contrast(image: np.ndarray, strength: int, rng: np.random.Generator) -> np.ndarray:
    mean = image.mean((0, 1), keepdims=True)
    return (image - mean) * (0.6, 0.45, 0.32, 0.2, 0.12)[strength - 1] + mean


def jpeg(image: np.ndarray, strength: int, rng: np.random.Generator) -> np.ndarray:
    quality = (30, 20, 13, 8, 5)[strength - 1]
    _, data = cv2.imencode(".jpg", _bytes(image), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def low_resolution(image: np.ndarray, strength: int, rng: np.random.Generator) -> np.ndarray:
    h, w = image.shape[:2]
    f = min(1.0, (0.6, 0.45, 0.33, 0.24, 0.16)[strength - 1] / max(1.0, _scale(image)))
    small = cv2.resize(image, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


CORRUPTIONS: dict[str, tuple[str, Fn]] = {
    "gaussian_noise": ("noise", gaussian_noise), "shot_noise": ("noise", shot_noise),
    "impulse_noise": ("noise", impulse_noise),
    "defocus_blur": ("blur", defocus_blur), "motion_blur": ("blur", motion_blur),
    "fog": ("weather", fog), "rain": ("weather", rain), "snow": ("weather", snow),
    "darkness": ("weather", darkness), "brightness": ("weather", brightness),
    "contrast": ("digital", contrast), "jpeg": ("digital", jpeg), "low_resolution": ("digital", low_resolution),
}
OWN = "own"


def group(name: str) -> str:
    return CORRUPTIONS[name][0] if name in CORRUPTIONS else OWN


def _bytes(image: np.ndarray) -> np.ndarray:
    return np.nan_to_num(image).clip(0, 255).round().astype(np.uint8)


_own: dict[str, Fn] = {}


def function(name: str) -> Fn:
    """A built-in corruption, or the user's ``<file>.<name>`` with the arguments ``image, strength`` and, if it wants
    random numbers, ``rng``."""
    from cvlib.custom.loader import own_object
    from cvlib.custom.sources import is_own

    if name in CORRUPTIONS:
        return CORRUPTIONS[name][1]
    if not is_own(name):
        raise AnalysisError(f"unknown corruption '{name}' (there are {', '.join(CORRUPTIONS)}; one of your own is "
                            "written <file>.<function>)")
    if name not in _own:
        fn, _ = own_object(name)
        try:
            n = 3 if len(inspect.signature(fn).parameters) >= 3 else 2
            inspect.signature(fn).bind(*range(n))
        except (TypeError, ValueError):
            raise AnalysisError(f"{name} must take a picture and a strength from 1 to 5 (and a random generator): "
                                "def f(image, strength, rng)") from None
        _own[name] = fn if n == 3 else lambda image, strength, rng: fn(image, strength)
    return _own[name]


def available() -> list[str]:
    """The built-in ones, then the functions of the user's files whose arguments are named ``image`` and
    ``strength``."""
    from cvlib.custom.errors import CustomError
    from cvlib.custom.listing import own_functions
    from cvlib.custom.sources import enabled, sources

    own = []
    for source in sources() if enabled() else ():
        with contextlib.suppress(CustomError, OSError):
            own += [f["name"] for f in own_functions(source) if f["args"][:2] == ["image", "strength"]]
    return [*CORRUPTIONS, *own]


def sheet(image: np.ndarray, names: list[str], width: int = 240) -> np.ndarray:
    """One row for each corruption: its name and the five strengths."""
    h = max(1, round(width * image.shape[0] / image.shape[1]))
    rows = []
    for n in names:
        title = np.full((h, width, 3), 255, np.uint8)
        scale = min(0.6, 0.6 * (width - 10) / max(1, cv2.getTextSize(n, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]))
        cv2.putText(title, n, (5, h // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
        cells = [cv2.resize(corrupt(image, n, s), (width, h), interpolation=cv2.INTER_AREA) for s in STRENGTHS]
        rows.append(np.concatenate([title, *(cv2.cvtColor(c, cv2.COLOR_GRAY2BGR) if c.ndim == 2 else c
                                             for c in cells)], 1))
    return np.concatenate(rows)


def generator(name: str, strength: int, seed: int, key: str) -> np.random.Generator:
    """The same numbers for the same picture; those of two strengths do not depend on each other."""
    digest = hashlib.sha256(json.dumps([name, strength, seed, key]).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


def corrupt(image: np.ndarray, name: str, strength: int, seed: int = 0, key: str = "") -> np.ndarray:
    """``image`` (bytes, ``[H, W]`` or ``[H, W, 1 or 3]``) disturbed, in the same form."""
    if strength not in STRENGTHS:
        raise AnalysisError(f"the strength of a corruption is 1 to 5, not {strength}")
    fn = function(name)
    gray = image.ndim == 2 or image.shape[2] == 1
    three = np.repeat(image.reshape(*image.shape[:2], 1), 3, 2) if gray else image
    own = name not in CORRUPTIONS
    out = fn(three.copy() if own else three.astype(np.float32), strength, generator(name, strength, seed, key))
    if own and (not isinstance(out, np.ndarray) or out.shape != three.shape):
        got = f"an array {list(out.shape)}" if isinstance(out, np.ndarray) else type(out).__name__
        raise AnalysisError(f"{name} must return a picture of the size it got, {list(three.shape)}, not {got}: the "
                            "labels would no longer fit")
    out = _bytes(np.asarray(out, np.float32))
    return cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).reshape(image.shape) if gray else out


# ---------------------------------------------------------------------------- while an evaluation runs
@contextlib.contextmanager
def active(name: str | None, strength: int, seed: int, folder: Path) -> Iterator[Callable[[], bool]]:
    """Disturbs what the models read, in the workers of a data loader too. Gives a function that says whether any
    picture came by; ``name=None`` leaves the pictures as they are and only notices them."""
    mark = folder / ".seen"
    mark.unlink(missing_ok=True)
    before = os.environ.get(ENV)
    os.environ[ENV] = json.dumps({"name": name, "strength": strength, "seed": seed, "mark": str(mark)})
    try:
        yield mark.exists
    finally:
        os.environ.pop(ENV, None) if before is None else os.environ.__setitem__(ENV, before)
        mark.unlink(missing_ok=True)


_parsed: tuple[str, dict[str, Any]] = ("", {})


def disturb(image: np.ndarray, key: str) -> np.ndarray:
    """``image`` as the active corruption leaves it."""
    global _parsed
    text = os.environ.get(ENV)
    if not text:
        return image
    if _parsed[0] != text:
        _parsed = (text, json.loads(text))
        Path(_parsed[1]["mark"]).touch()
    how = _parsed[1]
    if how["name"] is None:
        return image
    if image.dtype != np.uint8:
        raise AnalysisError(f"as_input takes pictures of bytes (uint8), not {image.dtype}")
    return corrupt(image, how["name"], how["strength"], how["seed"], key)

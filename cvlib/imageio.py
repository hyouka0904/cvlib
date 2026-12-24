"""Image files read and written through bytes, so paths with any characters work on every platform.

``cv2.imread`` / ``cv2.imwrite`` take the path as a narrow (ANSI) string on Windows and fail, returning ``None``
or ``False``, for names outside the system code page (a user folder such as ``C:\\Users\\王小明``). These
functions open the file with Python and hand the bytes to OpenCV's codecs; results equal ``cv2.imread`` /
``cv2.imwrite`` (same flags, EXIF orientation applied the same way) and failures are reported the same way.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Like ``cv2.imread``: the decoded image, or ``None`` when the file is missing or not an image."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def as_input(image: np.ndarray, name: str | Path) -> np.ndarray:
    """A picture on its way into a model. Every data set sends its pictures through here, and gets them back as they
    are, except in a robustness test (:mod:`cvlib.analysis.corruptions`). ``name`` tells the pictures apart: the file's
    name, or the number of a frame."""
    if "CVLIB_CORRUPTION" not in os.environ:
        return image
    from cvlib.analysis.corruptions import disturb

    return disturb(image, str(name).replace("\\", "/").rsplit("/", 1)[-1])


def imwrite(path: str | Path, image: np.ndarray, params: Sequence[int] | None = None) -> bool:
    """Like ``cv2.imwrite``: the format follows the suffix; ``False`` when encoding or writing fails."""
    ext = Path(str(path)).suffix or ".png"
    try:
        ok, buf = cv2.imencode(ext, image, list(params or []))
    except cv2.error:
        return False
    if not ok:
        return False
    try:
        buf.tofile(str(path))
    except OSError:
        return False
    return True


def imwrite_atomic(path: str | Path, image: np.ndarray, params: Sequence[int] | None = None) -> bool:
    """:func:`imwrite` to a temporary file of its own, then replace ``path``: readers never see a partial file,
    and two writers of the same cache file (two requests for one thumbnail) do not collide. ``False`` when the
    image cannot be written; if another writer's file is in place and the replace is refused (Windows), that
    file stands."""
    import uuid

    path = Path(path)
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex[:12]}.tmp{path.suffix}")
    try:
        if not imwrite(tmp, image, params):
            return False
        try:
            os.replace(tmp, path)
        except PermissionError:
            return path.is_file()
        return True
    finally:
        tmp.unlink(missing_ok=True)

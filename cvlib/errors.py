"""Telling a wrong input from a defect, for every interface."""

from __future__ import annotations

import traceback
from pathlib import Path


def is_wrong_input(e: Exception) -> bool:
    """Whether cvlib raised the error on purpose, or a file cannot be used. Anything else is a defect and keeps its
    traceback."""
    if isinstance(e, OSError):
        return True
    last = traceback.extract_tb(e.__traceback__)[-1]
    return Path(last.filename).is_relative_to(Path(__file__).parent) and (last.line or "").startswith("raise ")

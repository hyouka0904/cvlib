"""What a job left in its folder, for every interface that shows it or goes on from it.

The folder may be of a run that is still going, was stopped, or was made by another version: a file that is missing or
half written counts as not there.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RECORD = "result.json"  # what an evaluation, a measurement or a pipeline found
CHECKPOINTS = ("best.pt", "last.pt")


def checkpoint(folder: str | Path) -> Path | None:
    """The weights to use of a training: the best ones, or the last ones when no evaluation chose any."""
    return next((f for n in CHECKPOINTS if (f := Path(folder) / n).is_file()), None)


def read(folder: str | Path, name: str = RECORD) -> dict[str, Any]:
    """A JSON file of the folder; empty when there is none that can be read."""
    try:
        data = json.loads((Path(folder) / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}

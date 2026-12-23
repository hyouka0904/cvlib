"""What is wrong with own code, and where."""

from __future__ import annotations

import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Problem:
    message: str
    file: str = ""
    line: int | None = None
    component: str = ""

    def __str__(self) -> str:
        where = f"{Path(self.file).name}, line {self.line}: " if self.file and self.line else \
            f"{Path(self.file).name}: " if self.file else ""
        return where + self.message

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CustomError(ValueError):
    """An own module that cannot be found, loaded or run. ``problem`` says where."""

    def __init__(self, problem: Problem | str) -> None:
        self.problem = problem if isinstance(problem, Problem) else Problem(problem)
        super().__init__(str(self.problem))


def problem_of(e: BaseException, root: Path, component: str = "") -> Problem:
    """The error with the last line of the user's own code (below ``root``) that took part in it."""
    if isinstance(e, SyntaxError):  # including IndentationError
        return Problem(f"{type(e).__name__}: {e.msg}", str(e.filename or ""), e.lineno, component)
    file, line = "", None
    for frame in traceback.extract_tb(e.__traceback__):
        try:
            if Path(frame.filename).resolve().is_relative_to(root):
                file, line = frame.filename, frame.lineno
        except (OSError, ValueError):
            continue
    if isinstance(e, ModuleNotFoundError) and e.name:
        message = f"the package '{e.name.split('.')[0]}' is not installed here"
    else:
        text = str(e).strip()
        message = f"{type(e).__name__}: {text[:600]}" if text else type(e).__name__
    return Problem(message, file, line, component)

"""The files and folders with own modules: which there are, and which files belong to each.

Nothing here runs the user's code: files are only read and parsed.
"""

from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from cvlib.custom.errors import CustomError, Problem
from cvlib.home import cvlib_home

SKIP_DIRS = {"__pycache__", "node_modules", "site-packages", "venv", "env", "build", "dist"}
MAX_FILES, MAX_BYTES = 2000, 30_000_000
OFF = "CVLIB_OWN_MODULES_OFF"  # tells a process started by a server without own modules
_enabled = not os.environ.get(OFF)


def enabled() -> bool:
    return _enabled


def set_enabled(on: bool) -> None:
    """``False``: this process neither lists, adds nor runs own modules (a server that other machines can reach)."""
    global _enabled
    _enabled = on


def check_enabled() -> None:
    if not _enabled:
        raise CustomError("own modules are switched off on this server, because other machines can reach it "
                          "(`cvlib serve --own-modules` allows them)")


def is_own(kind: str) -> bool:
    """Whether the type of a graph node names an own module (built-in names have no dot)."""
    return "." in kind


@dataclass(frozen=True)
class Source:
    name: str
    path: Path

    @property
    def is_file(self) -> bool:
        return self.path.suffix == ".py"

    @property
    def root(self) -> Path:
        """The folder that Python looks in for the source's imports."""
        if self.is_file or (self.path / "__init__.py").is_file():
            return self.path.parent
        return self.path

    def file_of(self, kind: str) -> Path:
        """The file in which the component ``<source>[.<file in the folder>].<Class>`` is, whether it exists or not."""
        if self.is_file:
            return self.path
        path = self.path.joinpath(*kind.split(".")[1:-1])
        return path / "__init__.py" if path.is_dir() else path.with_name(f"{path.name}.py")

    def files(self) -> list[Path]:
        """Every Python file of the source: a folder's, or a file and the files next to it that it imports."""
        if self.is_file:
            return _closure(self.path)
        out, total = [], 0
        for folder, dirs, names in os.walk(self.path):
            dirs[:] = sorted(d for d in dirs if "." not in d and d not in SKIP_DIRS  # (a dot: Python cannot import it)
                             and not (Path(folder) / d / "pyvenv.cfg").exists())
            for n in sorted(names):
                if n.endswith(".py") and n.count(".") == 1:
                    p = Path(folder) / n
                    out.append(p)
                    total += p.stat().st_size
            if len(out) > MAX_FILES or total > MAX_BYTES:
                raise CustomError(f"{self.path} holds too many Python files; choose the folder with the modules")
        return out


def parse(path: Path) -> ast.Module:
    try:
        return ast.parse(path.read_bytes(), str(path))
    except SyntaxError as e:
        raise CustomError(Problem(f"{type(e).__name__}: {e.msg}", str(path), e.lineno)) from None
    except (ValueError, RecursionError) as e:  # null bytes; absurdly nested code
        raise CustomError(Problem(str(e), str(path))) from None


def _imported(tree: ast.Module) -> list[tuple[int, str]]:
    """``(level, dotted name)`` of every import, also inside functions; ``from a import b`` gives ``a`` and ``a.b``."""
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(0, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            out.append((node.level, base))
            out += [(node.level, f"{base}.{a.name}" if base else a.name) for a in node.names]
    return out


def _closure(entry: Path) -> list[Path]:
    root, seen, todo = entry.parent, {}, [entry]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen[path] = None
        try:
            imports = _imported(parse(path))
        except (CustomError, OSError):  # said when it is loaded
            continue
        for level, name in imports:
            base = root
            if level:
                base = path.parent
                for _ in range(level - 1):
                    base = base.parent
                if not base.is_relative_to(root):
                    continue
            at = base
            for part in [p for p in name.split(".") if p]:
                if (at / f"{part}.py").is_file():
                    todo.append(at / f"{part}.py")
                at = at / part
                if (at / "__init__.py").is_file():
                    todo.append(at / "__init__.py")
                elif not at.is_dir():
                    break
        if len(seen) > MAX_FILES:
            raise CustomError(f"{entry} imports too many files")
    return [entry, *sorted(p for p in seen if p != entry)]


# ---------------------------------------------------------------------------- the list of the user
def _registry() -> Path:
    return cvlib_home() / "modules.json"


def sources() -> list[Source]:
    """The files and folders the user added, in that order."""
    try:
        data = json.loads(_registry().read_text(encoding="utf-8"))
        return [Source(str(s["name"]), Path(s["path"])) for s in data["sources"]]
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise CustomError(f"{_registry()} cannot be read ({e}); delete it and add your modules again") from None


def files_stamp() -> tuple[tuple[str, int, int], ...]:
    """Changes when a file of the user's modules does; nothing to look at for whom has none."""
    if not _enabled:
        return ()
    out = []
    for f in [f for s in sources() if s.path.exists() for f in s.files()]:
        try:
            st = f.stat()
        except OSError:
            continue
        out.append((str(f), st.st_mtime_ns, st.st_size))
    return tuple(out)


def _save(items: list[Source]) -> None:
    from cvlib.engine.report import write_json_atomic

    write_json_atomic(_registry(), {"sources": [{"name": s.name, "path": str(s.path)} for s in items]})


NAME_RE = re.compile(r"[^\s./\\:]{1,60}")


def add_source(path: str | Path, name: str | None = None) -> Source:
    """Remember a file or folder. The name (by default the file's) is the first part of its components' names."""
    check_enabled()
    p = Path(path).expanduser()
    if not p.exists():
        raise CustomError(f"{p} does not exist")
    p = p.resolve()
    if not p.is_dir() and p.suffix != ".py":
        raise CustomError(f"{p.name} is neither a Python file (.py) nor a folder")
    items = sources()
    same = next((s for s in items if s.path == p), None)
    if name is not None and not NAME_RE.fullmatch(name):
        raise CustomError("a name has no spaces, dots, colons or slashes (at most 60 characters)")
    if same and name in (None, same.name):
        return same
    given = name or re.sub(r"[\s./\\:]+", "_", p.stem if p.suffix == ".py" else p.name)[:50] or "modules"
    taken = {s.name.lower() for s in items if s is not same}
    if given.lower() in taken:
        if name:
            raise CustomError(f"there is a source named {name} already: {next(s.path for s in items if s.name == name)}"
                              if any(s.name == name for s in items) else f"there is a source named {name} already")
        given = next(f"{given}_{i}" for i in range(2, 10_000) if f"{given}_{i}".lower() not in taken)
    source = Source(given, p)
    if not source.files():
        raise CustomError(f"{p} holds no Python file")
    _save([source if s is same else s for s in items] if same else [*items, source])
    return source


def remove_source(name: str) -> None:
    """Forget a source; its files stay where they are."""
    items = sources()
    if all(s.name != name for s in items):
        raise CustomError(f"there is no source named {name}")
    _save([s for s in items if s.name != name])

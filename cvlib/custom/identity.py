"""Which code a number comes from: a hash of a function and of everything of the user's that it uses.

Two results named alike are only comparable when the functions behind them are the same. Hashing the whole file would
make every change of the model beside it another metric, so only what the function reaches counts; comments, formatting
and docstrings do not.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

from cvlib.custom.errors import CustomError
from cvlib.custom.loader import _source_of
from cvlib.custom.sources import parse

LENGTH = 12


def code_hash(kind: str, code: str | Path | None = None, args: dict[str, Any] | None = None,
              method: str | None = None) -> str | None:
    """Hash of the class or function ``kind`` with its settings; ``method``: only that method of the class and what it
    calls, and of ``args`` those that it reads from ``self``. ``None`` when the file cannot be read."""
    try:
        source, _ = _source_of(kind, code)
        file = source.file_of(kind)
        walk = _Walk(source.root)
        walk.add(file, kind.rsplit(".", 1)[-1], method)
    except (CustomError, OSError):
        return None
    if not walk.parts:
        return None
    used = {k: v for k, v in (args or {}).items() if method is None or k in walk.attributes}
    text = json.dumps([sorted(walk.parts.values()), used], sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:LENGTH]


class _Walk:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.parts: dict[tuple[str, str], str] = {}
        self.attributes: set[str] = set()  # read from ``self``
        self._trees: dict[Path, dict[str, ast.stmt]] = {}

    def names(self, file: Path) -> dict[str, ast.stmt]:
        """What a file defines or imports at its top level."""
        if file not in self._trees:
            out: dict[str, ast.stmt] = {}
            for n in parse(file).body:
                if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    out[n.name] = n
                elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                    for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                        for name in ast.walk(t):
                            if isinstance(name, ast.Name):
                                out[name.id] = n
                elif isinstance(n, (ast.Import, ast.ImportFrom)):
                    for a in n.names:
                        out[a.asname or a.name.split(".")[0]] = n
            self._trees[file] = out
        return self._trees[file]

    def add(self, file: Path, name: str, method: str | None = None) -> None:
        key = (str(file), f"{name}.{method}" if method else name)
        node = self.names(file).get(name)
        if key in self.parts or node is None:
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            self._follow(file, node, name)
            return
        self.parts[key] = ""  # a function that calls itself
        if method and isinstance(node, ast.ClassDef):
            found = next((m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                          and m.name == method), None)
            if found is None:
                del self.parts[key]
                for base in node.bases:  # inherited
                    if isinstance(base, ast.Name):
                        self.add(file, base.id, method)
                return
            for n in ast.walk(found):
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self":
                    self.attributes.add(n.attr)
                    self.add(file, name, n.attr)
            node = found
        self.parts[key] = _plain(node)
        for n in ast.walk(node):
            if isinstance(n, ast.Name):
                self.add(file, n.id)

    def _follow(self, file: Path, node: ast.Import | ast.ImportFrom, name: str) -> None:
        """Into a file of the user's; a package only counts by its name."""
        self.parts[(str(file), f"import {name}")] = ast.dump(node)
        for a in node.names:
            if (a.asname or a.name.split(".")[0]) != name:
                continue
            base = self.root
            if isinstance(node, ast.ImportFrom) and node.level:
                base = file.parent
                for _ in range(node.level - 1):
                    base = base.parent
            dotted = (getattr(node, "module", None) or "").split(".") if isinstance(node, ast.ImportFrom) \
                else a.name.split(".")
            at = base.joinpath(*[p for p in dotted if p])
            whole = [at.with_name(f"{at.name}.py"), at / "__init__.py"]
            if isinstance(node, ast.ImportFrom):
                target = next((p for p in whole if p.is_file()), None)
                if target and a.name in self.names(target):
                    self.add(target, a.name)
                    return
                whole = [at / f"{a.name}.py", at / a.name / "__init__.py"]
            for p in whole:  # ``import helpers``: which of its functions are used is not looked into
                if p.is_file():
                    self.parts[(str(p), "*")] = "".join(_plain(n) for n in parse(p).body)


def _plain(node: ast.stmt) -> str:
    """The statement without its docstrings, position or formatting."""
    node = ast.parse(ast.unparse(node)).body[0]
    for n in ast.walk(node):
        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and len(n.body) > 1 \
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) \
                and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:]
    return ast.unparse(node)

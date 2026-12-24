"""The code of a run: a copy of the own modules it uses, in ``<run>/code``.

A changed file must not change what an old checkpoint is evaluated with. The copy is run like any code, so it is only
used when this user's cvlib made it (its digest is remembered in ``$CVLIB_HOME``) or the user said so: weights that come
from somebody else with a ``code`` folder beside them do not start anything.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from cvlib.core.files import remove_dir, replace_file
from cvlib.custom.errors import CustomError
from cvlib.custom.sources import Source, check_enabled, is_own, parse, sources
from cvlib.home import cvlib_home

FOLDER, MANIFEST = "code", "modules.json"


def own_types(spec: Any) -> list[str]:
    """The own components of a graph."""
    return sorted({n.type for n in spec.nodes if is_own(n.type)})


def recipe_kinds(recipe: dict[str, Any]) -> list[str]:
    """Everything of the user's own that a recipe names: components of its graph, losses, metrics, an experiment."""
    from cvlib.graph.spec import load_graph_spec

    kinds = set(own_types(load_graph_spec(recipe["model"]))) if recipe.get("model") else set()
    if isinstance(recipe.get("experiment"), str):
        kinds.add(recipe["experiment"])
    for section in ("losses", "metrics"):
        for e in recipe.get(section) or []:
            kind = e.get("type") if isinstance(e, dict) else e
            if isinstance(kind, str) and is_own(kind):
                kinds.add(kind)
    return sorted(kinds)


def _digest(folder: Path) -> str:
    h = hashlib.sha256()
    files = sorted((p.relative_to(folder).as_posix(), p) for p in folder.rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts)
    for rel, p in files:
        data = p.read_bytes()
        h.update(f"{rel}\0{len(data)}\0".encode())
        h.update(data)
    return h.hexdigest()


def _mark(digest: str) -> Path:
    return cvlib_home() / "trusted_code" / digest


def trust(folder: str | Path) -> None:
    """Allow the code in ``folder`` (a run or its ``code`` folder) to run."""
    folder = _code_folder(Path(folder))
    if not (folder / MANIFEST).is_file():
        raise CustomError(f"{folder} holds no code of a training")
    mark = _mark(_digest(folder))
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.touch()


def _code_folder(folder: Path) -> Path:
    return folder / FOLDER if (folder / FOLDER / MANIFEST).is_file() else folder


def write_snapshot(kinds: list[str], dest: Path, code: str | None = None) -> str | None:
    """Copy the sources of ``kinds`` to ``dest`` (from ``code`` when the run continues another one). ``None`` when
    there is nothing to keep."""
    names = {k.split(".", 1)[0] for k in kinds}
    if not names:
        return None
    check_enabled()
    known = {s.name: s for s in (read_snapshot(code) if code else sources())}
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    entries = []
    for name in sorted(names):
        if name not in known:
            raise CustomError(f"unknown component '{next(k for k in kinds if k.split('.')[0] == name)}': no source "
                              f"named '{name}' (add its file: `cvlib modules add <file.py>`)")
        s = known[name]
        if not s.path.exists():
            raise CustomError(f"{s.path} is gone")
        for f in s.files():
            to = tmp / name / f.relative_to(s.root)
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, to)
        entries.append({"name": name, "path": s.path.relative_to(s.root).as_posix(), "from": str(s.path)})
    (tmp / MANIFEST).write_text(json.dumps({"sources": entries}, indent=1), encoding="utf-8")
    remove_dir(dest)
    replace_file(tmp, dest)
    trust(dest)
    return str(dest)


def read_snapshot(folder: str | Path) -> list[Source]:
    folder = Path(folder)
    try:
        entries = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))["sources"]
        out = []
        for e in entries:
            root = (folder / str(e["name"])).resolve()
            path = (root / str(e["path"])).resolve()
            if not root.is_relative_to(folder.resolve()) or not path.is_relative_to(root):
                raise ValueError("a path leaves the folder")
            out.append(Source(str(e["name"]), path))
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise CustomError(f"the code kept in {folder} cannot be read: {e}") from None
    if not _mark(_digest(folder)).exists():
        raise CustomError(f"the code in {folder} was not made by your cvlib, or has been changed. Look at it; to let "
                          f"it run on this machine: `cvlib modules trust \"{folder}\"`")
    return out


def code_beside(weights: str | Path | None) -> str | None:
    """The code of the run that a checkpoint belongs to."""
    if not weights:
        return None
    file = Path(str(weights)).expanduser()
    if not file.is_file():  # the name of official weights
        return None
    folder = file.resolve().parent / FOLDER
    return str(folder) if (folder / MANIFEST).is_file() else None


def code_identity(kinds: list[str], code: str | None = None) -> str | None:
    """Hash of the code behind ``kinds``: a cached prediction of a changed model is not its prediction."""
    names = {k.split(".", 1)[0] for k in kinds}
    if not names:
        return None
    h = hashlib.sha256()
    for s in sorted((read_snapshot(code) if code else sources()), key=lambda s: s.name):
        if s.name in names and s.path.exists():
            for f in s.files():
                h.update(f"{s.name}/{f.relative_to(s.root).as_posix()}\0".encode())
                h.update(f.read_bytes())
    return h.hexdigest()


def _defined(tree: ast.Module, functions: bool) -> set[str]:
    """Names of the classes of a file; with ``functions`` also what is defined, assigned or imported there."""
    names = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
    if functions:
        for n in tree.body:
            if isinstance(n, ast.FunctionDef):
                names.add(n.name)
            elif isinstance(n, ast.Assign):
                names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
            elif isinstance(n, ast.ImportFrom):
                names |= {a.asname or a.name for a in n.names}
    return names


def check_kinds(kinds: list[str], code: str | None = None, functions: bool = False) -> list[str]:
    """What is wrong with the own components of a graph (``functions``: with own losses, metrics or experiments) as far
    as their files tell, without running them."""
    if not kinds:
        return []
    errors = []
    try:
        check_enabled()
        known = {s.name: s for s in (read_snapshot(code) if code else sources())}
        for kind in kinds:
            name, cls = kind.split(".")[0], kind.split(".")[-1]
            if name not in known:
                errors.append(f"unknown component '{kind}': no source named '{name}' (add its file: "
                              "`cvlib modules add <file.py>`)")
                continue
            path = known[name].file_of(kind)
            if not path.is_file():
                errors.append(f"unknown component '{kind}': {path} is gone")
            elif cls not in _defined(parse(path), functions):
                errors.append(f"unknown component '{kind}': {path} has no class {'or function ' if functions else ''}"
                              f"{cls}")
    except CustomError as e:
        errors.append(str(e))
    return errors


def keep_for_run(recipe: dict[str, Any], work_dir: Path, resume: str | Path | None = None, write: bool = True) -> None:
    """At the start of a training: choose the code (that of the run it continues, else the one kept when the job was
    queued, else today's files) and leave a copy in the run's folder."""
    kinds = recipe_kinds(recipe)
    if not kinds:
        return
    code = recipe.get("_code") or code_beside(resume)
    if code:
        recipe["_code"] = code
    dest = work_dir / FOLDER
    if write and (code is None or Path(code).resolve() != dest.resolve()):
        work_dir.mkdir(parents=True, exist_ok=True)
        write_snapshot(kinds, dest, code)

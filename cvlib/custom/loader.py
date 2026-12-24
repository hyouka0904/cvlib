"""Import the user's files and find the components in them.

Files are imported under their own names with their folder first on the path, so ``import utils`` and ``from .blocks
import X`` mean what they mean in the user's project. Afterwards those names are taken out of ``sys.modules`` again: two
sources may both have a ``utils.py``, and a changed file is read anew.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from torch import nn

from cvlib.custom.adapt import OwnComponent
from cvlib.custom.errors import CustomError, Problem, problem_of
from cvlib.custom.sources import Source, check_enabled, parse, sources

_lock = threading.RLock()


@dataclass
class Loaded:
    source: Source
    components: dict[str, OwnComponent] = field(default_factory=dict)
    problems: list[Problem] = field(default_factory=list)
    experiments: dict[str, tuple[type, int]] = field(default_factory=dict)  # classes with a training_step, their line
    stamp: dict[str, tuple[int, int]] = field(default_factory=dict)
    modules: dict[Path, Any] = field(default_factory=dict)  # the files that were run


_cache: dict[tuple[str, str], Loaded] = {}


def _stamp(files: list[Path]) -> dict[str, tuple[int, int]]:
    out = {}
    for f in files:
        try:
            st = f.stat()
            out[str(f)] = (st.st_mtime_ns, st.st_size)
        except OSError:
            out[str(f)] = (0, 0)
    return out


def load_source(source: Source, also: Path | None = None) -> Loaded:
    """The components of a source; read again when one of its files has changed. Problems are in the result.
    ``also``: a file of a folder that is wanted for something else than a component (a loss, a metric)."""
    check_enabled()
    key = (source.name, str(source.path))
    with _lock:
        old = _cache.get(key)
        # a folder can have new files; the imports of a file only change with one of the known files
        if old and old.stamp == _stamp([Path(f) for f in old.stamp] if source.is_file else _files(source)):
            if also is not None and also not in old.modules and all(p.file != str(also) for p in old.problems):
                _import_all(source, _files(source), old, [also])
            return old
        files = _files(source)
        loaded = Loaded(source, stamp=_stamp(files))
        if not files:
            loaded.problems.append(Problem("the file or folder is gone", str(source.path)))
        else:
            _import_all(source, files, loaded)
            if also is not None and also not in loaded.modules:
                _import_all(source, files, loaded, [also])
        _cache[key] = loaded
        return loaded


def _files(source: Source) -> list[Path]:
    if not source.path.exists():
        return []
    return source.files()


def _module_name(source: Source, path: Path) -> str:
    rel = path.relative_to(source.root).with_suffix("")
    if source.is_file:
        return path.stem.replace(".", "_")
    parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
    return ".".join(parts)


def _defines_modules(trees: dict[Path, ast.Module]) -> set[Path]:
    """Files with a class that looks like an ``nn.Module``. Only these are run: a folder may hold scripts too."""
    bases: dict[Path, list[tuple[str, list[str]]]] = {}
    for path, tree in trees.items():
        bases[path] = [(n.name, [ast.unparse(b) for b in n.bases]) for n in ast.walk(tree)
                       if isinstance(n, ast.ClassDef)]
    known: set[str] = set()
    while True:
        new = {name for classes in bases.values() for name, of in classes if name not in known and any(
            b.split(".")[-1].endswith(("Module", "Experiment")) or b.startswith(("nn.", "torch.nn."))
            or b.split(".")[-1] in known for b in of)}
        if not new:
            break
        known |= new
    return {p for p, classes in bases.items() if any(name in known for name, _ in classes)}


def _import_all(source: Source, files: list[Path], loaded: Loaded, only: list[Path] | None = None) -> None:
    trees: dict[Path, ast.Module] = {}
    for f in only if only is not None else files[:1] if source.is_file else files:
        try:
            trees[f] = parse(f)
        except CustomError as e:
            loaded.problems.append(e.problem)
        except OSError as e:
            loaded.problems.append(Problem(str(e), str(f)))
    wanted = list(trees) if source.is_file or only is not None else sorted(_defines_modules(trees))
    with _importing(source.root):
        for path in wanted:
            name = _module_name(source, path)
            try:
                module = _import(name, path)
            except KeyboardInterrupt:
                raise
            except BaseException as e:  # noqa: BLE001  (sys.exit() in a script is its business, not the end of cvlib)
                loaded.problems.append(problem_of(e, source.root))
                continue
            loaded.modules[path] = module
            lines = {n.name: n.lineno for n in trees[path].body if isinstance(n, ast.ClassDef)}
            for cls_name, cls in vars(module).items():
                if not (inspect.isclass(cls) and issubclass(cls, nn.Module) and cls_name in lines
                        and cls.__module__ == name and not cls_name.startswith("_")):
                    continue
                kind = f"{source.name}.{cls_name}" if source.is_file else f"{_folder_kind(source, name)}.{cls_name}"
                if callable(getattr(cls, "training_step", None)):
                    loaded.experiments[kind] = (cls, lines[cls_name])
                    continue
                try:
                    loaded.components[kind] = OwnComponent(kind, cls, source.root, lines[cls_name])
                except Exception as e:  # noqa: BLE001
                    loaded.problems.append(Problem(f"{cls_name}: {type(e).__name__}: {e}", str(path), lines[cls_name],
                                                   kind))


def _folder_kind(source: Source, module: str) -> str:
    """``<source>.<file inside the folder>``, whatever the folder itself is called."""
    if source.root == source.path:
        return f"{source.name}.{module}"
    inside = module.split(".", 1)
    return f"{source.name}.{inside[1]}" if len(inside) > 1 else source.name


def _import(name: str, path: Path) -> Any:
    known = sys.modules.get(name)
    if known is not None and Path(getattr(known, "__file__", None) or "").resolve() == path.resolve():
        return known
    if "." in name:
        importlib.import_module(name.rsplit(".", 1)[0])
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)] if path.name == "__init__.py" else None)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot read {path}")
    module = importlib.util.module_from_spec(spec)
    before = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if before is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = before
        raise
    return module


@contextmanager
def _importing(root: Path) -> Iterator[None]:
    """The user's folder first on the path; names of theirs hide equal names of other packages for as long."""
    local = {p.stem if p.suffix == ".py" else p.name for p in root.iterdir()
             if p.suffix == ".py" or (p.is_dir() and (p / "__init__.py").is_file())}
    keep = set(sys.stdlib_module_names) | {"torch", "numpy", "cvlib", "pydantic", "__main__"}
    hidden = {n: m for n, m in list(sys.modules.items()) if n.split(".")[0] in local - keep}
    for n in hidden:
        del sys.modules[n]
    present = set(sys.modules)
    path, no_cache = str(root), sys.dont_write_bytecode
    # a compiled copy is trusted when time (in seconds) and size are the same: an edit within a second went unseen
    sys.dont_write_bytecode = True
    sys.path.insert(0, path)
    importlib.invalidate_caches()
    try:
        yield
    finally:
        sys.dont_write_bytecode = no_cache
        if path in sys.path:
            sys.path.remove(path)
        for n, m in list(sys.modules.items()):
            file = getattr(m, "__file__", None)
            if n not in present and n.split(".")[0] not in keep and file and _below(file, root) \
                    and "site-packages" not in Path(file).parts:
                del sys.modules[n]
        sys.modules.update(hidden)
        if path not in sys.path:
            sys.path.append(path)  # for an import inside a function, which runs later


def _below(file: str, root: Path) -> bool:
    try:
        return Path(file).resolve().is_relative_to(root)
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------------------- lookup
def component(kind: str, code: str | Path | None = None) -> OwnComponent:
    """The component ``<source>.<Class>``, from the user's files or from ``code``, the copy a training keeps."""
    source, _ = _source_of(kind, code)
    loaded = load_source(source)
    if kind in loaded.components:
        return loaded.components[kind]
    if kind in loaded.experiments:
        raise CustomError(f"{kind} is an experiment (it has a training_step), not a part of a model")
    file = source.file_of(kind)
    for p in loaded.problems:
        if source.is_file or p.component == kind or p.file in (str(file), str(source.path)):
            raise CustomError(p)
    known = ", ".join(sorted(loaded.components)) or "no nn.Module class"
    raise CustomError(f"unknown component '{kind}': {source.path.name} has {known}")


def own_object(kind: str, code: str | Path | None = None) -> tuple[Any, Path]:
    """The class or function ``<source>.<name>`` (``<source>.<file>.<name>`` in a folder) and the folder of its
    source."""
    source, where = _source_of(kind, code)
    file, name = source.file_of(kind), kind.rsplit(".", 1)[-1]
    loaded = load_source(source, None if source.is_file else file)
    if file in loaded.modules:
        found = getattr(loaded.modules[file], name, None)
        if callable(found):
            return found, source.root
        raise CustomError(f"unknown '{kind}': {file} has no class or function {name}")
    for p in loaded.problems:
        if p.file == str(file) or source.is_file:
            raise CustomError(p)
    raise CustomError(f"unknown '{kind}': {file} is not among {where}")


def _source_of(kind: str, code: str | Path | None) -> tuple[Source, str]:
    check_enabled()
    name = kind.split(".", 1)[0]
    if code is not None:
        from cvlib.custom.snapshot import read_snapshot

        found = {s.name: s for s in read_snapshot(code)}
        where = f"the code kept in {code}"
    else:
        found = {s.name: s for s in sources()}
        where = "the list of your modules"
    if name not in found:
        raise CustomError(f"unknown component '{kind}': {where} has no '{name}'"
                          + ("" if code else " (add its file: `cvlib modules add <file.py>`)"))
    return found[name], where

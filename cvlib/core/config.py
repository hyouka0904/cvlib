"""Recipe loading.

A recipe holds everything outside the model structure: data, augmentation,
criterion, postprocess, optimizer, schedule. Relative paths inside it are
resolved against the recipe file; ``${VAR}`` is expanded from the environment
(``${CVLIB_HOME}`` defaults to ``~/.cvlib``).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from cvlib.weights.download import cvlib_home

PATH_KEYS = {"model", "ann_file", "img_dir", "mask_dir", "depth_dir", "ann_dir", "list", "root", "path", "recipe"}


class _Loader(yaml.SafeLoader):
    """Safe YAML that also reads ``1e-4`` as a number: YAML 1.1 wants a dot (``1.0e-4``), and a learning rate
    without one would silently become a string."""


_Loader.add_implicit_resolver("tag:yaml.org,2002:float", re.compile(r"^[-+]?[0-9]+(?:\.[0-9]*)?[eE][-+]?[0-9]+$"),
                              list("-+0123456789"))


def load_yaml(stream: Any) -> Any:
    """``yaml.safe_load`` for recipes and overrides, with exponent numbers like ``1e-4`` read as floats."""
    return yaml.load(stream, Loader=_Loader)  # noqa: S506  (a SafeLoader)


def expand_vars(value: str) -> str:
    """``${VAR}`` from the environment (``CVLIB_HOME`` has a default) and ``~``."""
    env = dict(os.environ)
    env.setdefault("CVLIB_HOME", str(cvlib_home()))
    out = value
    for k, v in env.items():
        out = out.replace("${" + k + "}", v)
    return os.path.expanduser(out)


def _resolve_paths(node: Any, base: Path) -> Any:
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k in PATH_KEYS and isinstance(v, str):
                p = Path(expand_vars(v))
                out[k] = str(p if p.is_absolute() else (base / p).resolve())
            else:
                out[k] = _resolve_paths(v, base)
        return out
    if isinstance(node, list):
        return [_resolve_paths(v, base) for v in node]
    return node


def set_by_path(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = cfg
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
        if not isinstance(cur, dict):
            raise KeyError(f"cannot set '{dotted}': '{k}' is not a mapping")
    cur[keys[-1]] = value


def parse_overrides(items: list[str] | None) -> list[tuple[str, Any]]:
    out = []
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"override must look like key.path=value, got '{item}'")
        k, v = item.split("=", 1)
        out.append((k.strip(), load_yaml(v)))
    return out


def load_recipe(path: str | Path, overrides: list[str] | None = None, weights: str | Path | None = None
                ) -> dict[str, Any]:
    """``weights``: the checkpoint the recipe is used with. Own modules then come from the copy its run keeps
    (:mod:`cvlib.custom.snapshot`) instead of today's files."""
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as f:
        cfg = load_yaml(f) or {}
    for k, v in parse_overrides(overrides):
        set_by_path(cfg, k, v)
    cfg = _resolve_paths(cfg, path.parent)
    cfg["_recipe_path"] = str(path)
    cfg.pop("_code", None)  # never from a file: it names code to run
    if weights:
        from cvlib.custom.snapshot import code_beside

        if code := code_beside(weights):
            cfg["_code"] = code
    return cfg

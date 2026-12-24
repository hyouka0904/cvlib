"""``cvlib modules``: the user's own modules as text (also ``/modules`` in the terminal interface)."""

from __future__ import annotations

import argparse
from typing import Any

from cvlib.custom.errors import CustomError, Problem
from cvlib.custom.helper import ask_about, own_components
from cvlib.custom.sources import add_source, remove_source, sources


def signature(c: dict[str, Any]) -> str:
    schema = c["args_schema"]
    required = set(schema.get("required") or [])
    parts = []
    for name, p in (schema.get("properties") or {}).items():
        if name in required:
            parts.append(name)
        elif name == c.get("auto"):
            parts.append(f"[{name}]")
        else:
            parts.append(f"{name}={p.get('default')}")
    return f"{c['name']}({', '.join(parts)})"


def listing(entry: dict[str, Any]) -> list[str]:
    lines = [f"{entry['name']}  {entry['path']}"]
    for c in entry["components"]:
        lines.append(f"  {signature(c)}" + (f"  - not usable: {c['unusable']}" if c["unusable"] else ""))
    lines += [f"  experiment {e['name']}({', '.join(k if v is None else f'{k}={v}' for k, v in e['args'].items())})"
              for e in entry["experiments"]]
    shown = {c["name"] for c in entry["components"]}
    lines += [f"  loss or metric {f['name']}({', '.join(f['args'])})" for f in entry["functions"]
              if f["likely"] and f["name"] not in shown]
    lines += [f"  error: {Problem(**p)}" for p in entry["problems"]]
    if len(lines) == 1:
        lines.append("  no nn.Module class and no function for a loss or a metric")
    return lines


def add_arguments(p: argparse.ArgumentParser) -> None:
    sub = p.add_subparsers(dest="action")
    sub.add_parser("ls", help="your modules and their arguments ([in brackets]: taken from the input)")
    a = sub.add_parser("add", help="use the nn.Module classes of a Python file or folder; this runs the file")
    a.add_argument("path")
    a.add_argument("--name", help="first part of the components' names (default: the name of the file)")
    r = sub.add_parser("rm", help="forget a file or folder; it stays on the disk")
    r.add_argument("name")
    c = sub.add_parser("check", help="try a component out and print its output shapes")
    c.add_argument("component", help="for example attention.MyBlock")
    c.add_argument("--in", dest="inputs", nargs="+", default=["64/8"], metavar="CHANNELS/STRIDE",
                   help="its inputs (default 64/8: 64 channels at an eighth of the image size)")
    c.add_argument("--set", nargs="+", default=[], metavar="key=value", help="its arguments")
    m = sub.add_parser("recipe", help="write a recipe for an experiment of yours (user/recipes)")
    m.add_argument("experiment", help="for example my_file.MyExperiment")
    m.add_argument("--name", help="name of the recipe (default: that of the class)")
    m.add_argument("--overwrite", action="store_true")
    t = sub.add_parser("trust", help="let the code that is kept with a run from elsewhere run on this machine")
    t.add_argument("folder")


def run(args: argparse.Namespace) -> tuple[list[str], int]:
    """``(lines, exit code)``. ``CustomError`` for what the user can put right."""
    action = args.action or "ls"
    if action == "add":
        source = add_source(args.path, args.name)
        entry = next((s for s in own_components()["sources"] if s["name"] == source.name), None)
        if entry is None:
            raise CustomError(f"{source.name} was removed again by another program")
        return listing(entry), 1 if entry["problems"] and not entry["components"] and not entry["experiments"] else 0
    if action == "rm":
        remove_source(args.name)
        return [f"{args.name} is no longer used; its files are untouched"], 0
    if action == "check":
        from cvlib.core.config import parse_overrides

        inputs = []
        for text in args.inputs:
            channels, _, stride = text.partition("/")
            if not channels.isdigit() or int(channels) < 1:
                raise CustomError(f"an input is CHANNELS/STRIDE, for example 256/16, not '{text}'")
            inputs.append([int(channels), stride or "1"])
        shapes = ask_about([args.component], "check", kind=args.component, inputs=inputs,
                           args=dict(parse_overrides(args.set)))
        return [f"output {i}: {s['text']}" for i, s in enumerate(shapes)], 0
    if action == "recipe":
        from cvlib.catalog import experiment_recipe

        r = experiment_recipe(args.experiment, args.name, args.overwrite)
        return [f"{r['id']}  (try it: cvlib try {r['path']})"], 0
    if action == "trust":
        from cvlib.custom.snapshot import trust

        trust(args.folder)
        return ["this code may run on this machine now"], 0
    if not sources():
        return ["no modules yet: `cvlib modules add <file.py or folder>`"], 0
    entries = own_components()["sources"]
    return [line for e in entries for line in listing(e)], 0

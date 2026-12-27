"""Benchmark result records and tables.

A result record is one JSON file written by ``cvlib eval --save`` or
``cvlib bench --save``::

    {"kind": "eval" | "bench", "name": "yolox_s", "recipe": "...", "weights": "...",
     "metrics": {...}, "size": {...}, "speed": {...}, "provenance": {...}}

A record with ``external`` comes from a model outside cvlib (:mod:`cvlib.external`) and is marked in the tables.

``build_tables`` merges records by name: accuracy and model size go into one
table, speed goes into one table per device (speed numbers from different
hardware are never compared in the same table).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from cvlib.core.files import replace_file


def write_json_atomic(path: str | Path, obj: Any, **dumps_kw: Any) -> None:
    """Write JSON so a reader never sees half a file: a temporary file in the same folder, then ``os.replace``.
    The GUI polls training reports while they are rewritten after each evaluation. On Windows the replace fails
    while a reader has the file open; it is retried briefly, then the file is written in place."""
    text = json.dumps(obj, **dumps_kw)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        replace_file(tmp, path)
    except PermissionError:
        tmp.unlink(missing_ok=True)
        path.write_text(text, encoding="utf-8")


ACC_COLS = [("AP", "AP"), ("AP50", "AP50"), ("AP75", "AP75"), ("APs", "APs"), ("APm", "APm"), ("APl", "APl")]


def save_record(path: str | Path, record: dict[str, Any], scores: dict[str, Any] | None = None) -> Path:
    """``scores``: of every sample (:mod:`cvlib.engine.scores`), saved beside the record."""
    from cvlib.engine.scores import save

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, record, indent=2)  # a queued job saves result.json, which the GUI may be reading
    save(scores, path.parent)
    return path


def load_records(paths: list[str | Path]) -> list[dict[str, Any]]:
    files: list[Path] = []
    for p in map(Path, paths):
        files.extend(sorted(p.rglob("*.json")) if p.is_dir() else [p])
    out = []
    for f in files:
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except ValueError as e:
            raise ValueError(f"{f} is no JSON result: {e}") from None
        if isinstance(rec, dict) and rec.get("kind") in ("eval", "bench"):
            rec["_file"] = str(f)
            out.append(rec)
    return out


def _fmt(v: Any, scale: float = 1.0, digits: int = 1) -> str:
    if v is None:
        return "-"
    return f"{float(v) * scale:.{digits}f}"


def _commit(rec: dict[str, Any]) -> str:
    c = ((rec.get("provenance") or {}).get("env") or {}).get("git", {}).get("commit")
    return c[:8] if c else "-"


def _input(size: Any) -> str:
    return "x".join(str(v) for v in size) if isinstance(size, (list, tuple)) else str(size)


def build_tables(records: list[dict[str, Any]]) -> str:
    by_name: dict[str, dict[str, Any]] = {}
    speed: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        name = rec["name"] + (" (external)" if rec.get("external") else "")
        row = by_name.setdefault(name, {"name": name})
        if _commit(rec) != "-" and (rec["kind"] == "eval" or "commit" not in row):
            row["commit"] = _commit(rec)
        if rec.get("size"):
            row["size"] = rec["size"]
        if rec["kind"] == "eval" and rec.get("metrics"):
            row["metrics"] = rec["metrics"]
            n = rec.get("images")  # the same file name can hold a subset
            row["dataset"] = rec.get("dataset", "-") + (f" ({n} images)" if n is not None else "")
        if rec["kind"] == "bench" and rec.get("speed"):
            dev = f"{rec['speed']['device']} / {rec['speed']['dtype']}"
            speed.setdefault(dev, []).append({"name": rec["name"], **rec["speed"]})

    lines = ["## Accuracy and size", "",
             "| Model | Dataset | " + " | ".join(c for c, _ in ACC_COLS) + " | Input | Params (M) | GFLOPs | Commit |",
             "|---" * (len(ACC_COLS) + 6) + "|"]
    for name in sorted(by_name):
        row = by_name[name]
        m = row.get("metrics") or {}
        size = row.get("size") or {}
        accs = " | ".join(_fmt(m.get(k), 100) for _, k in ACC_COLS)
        params, gflops = _fmt(size.get("params"), 1e-6, 2), _fmt(size.get("gflops"), 1, 2)
        lines.append(f"| {name} | {row.get('dataset', '-')} | {accs} | {_input(size.get('input', '-'))} | "
                     f"{params} | {gflops} | {row.get('commit', '-')} |")
    for dev in sorted(speed):
        lines += ["", f"## Speed: {dev}", "",
                  "| Model | Input | Latency (ms) | p50 | p90 | Network only (ms) | FPS |", "|---" * 7 + "|"]
        for s in sorted(speed[dev], key=lambda r: r["latency_ms"]):
            lines.append(f"| {s['name']} | {_input(s['size'])} | {s['latency_ms']:.2f} | {s['latency_p50_ms']:.2f} | "
                         f"{s['latency_p90_ms']:.2f} | {s['model_ms']:.2f} | {s['fps']:.1f} |")
    lines += ["", "Latency covers the network and the postprocess (NMS included), batch 1."]
    return "\n".join(lines) + "\n"

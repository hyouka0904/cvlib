"""How much of its score a model keeps when the pictures get worse: one evaluation for each corruption and strength.

``robustness.json``: ``{"models": [{"name", "task", "metric", "better", "percent", "images", "clean", "results":
[{"name", "group", "values": [5 numbers or null], "mean", "kept"}], "mean", "kept"}], "strengths", "seed", "done",
"total"}``. ``mean`` is the average over the strengths (and corruptions); ``kept`` is its share of the clean score, or
for an error ``clean / mean``: 1 means nothing was lost.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from cvlib.analysis import AnalysisError, corruptions
from cvlib.analysis.evaluating import Model, Settings, evaluate, scratch
from cvlib.engine.report import write_json_atomic

FILE = "robustness.json"
NO_PICTURE = "the task works on poses, not on pictures: there is nothing to disturb"
OWN_READS = ("its data set reads the pictures itself, so nothing was disturbed; pass every picture through "
             "cvlib.imageio.as_input(image, name) there")


def _identity(models: list[Model], names: list[str], strengths: list[int], settings: Settings, seed: int) -> str:
    """The same for a run that would measure the same; an interrupted one goes on where it stopped."""
    from cvlib.custom.sources import files_stamp

    def stamp(p: str | None) -> Any:
        f = Path(p or "")
        return [str(p), f.stat().st_mtime_ns, f.stat().st_size] if p and f.is_file() else p

    what = [[stamp(m.recipe), stamp(m.weights), m.overrides, m.name] for m in models]
    text = json.dumps([what, names, strengths, settings.limit, seed, files_stamp()], default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def kept(mean: float | None, clean: float, better: str) -> float | None:
    a, b = (clean, mean) if better == "lower" else (mean, clean)
    return a / b if a is not None and b else None


def _summarise(row: dict[str, Any]) -> None:
    for r in row["results"]:
        v = [x for x in r["values"] if x is not None]
        r["mean"] = float(np.mean(v)) if len(v) == len(r["values"]) else None
        r["kept"] = kept(r["mean"], row["clean"], row["better"])
    means = [r["mean"] for r in row["results"]]
    row["mean"] = float(np.mean(means)) if means and None not in means else None
    row["kept"] = kept(row["mean"], row["clean"], row["better"])


def run(models: list[Model], out: Path, settings: Settings | None = None, names: list[str] | None = None,
        strengths: list[int] | None = None, seed: int = 0, progress: Callable[[float, str], None] | None = None
        ) -> dict[str, Any]:
    settings = settings or Settings()
    names, strengths = list(names or corruptions.CORRUPTIONS), sorted(set(strengths or corruptions.STRENGTHS))
    for n in names:
        corruptions.function(n)  # a wrong name before the long work
    if len(set(names)) < len(names):
        raise AnalysisError("a corruption is named twice")
    if not set(strengths) <= set(corruptions.STRENGTHS):
        raise AnalysisError("strengths are 1 to 5")
    out.mkdir(parents=True, exist_ok=True)
    identity = _identity(models, names, strengths, settings, seed)
    total = len(models) * (1 + len(names) * len(strengths))
    data: dict[str, Any] = {"identity": identity, "strengths": strengths, "seed": seed, "limit": settings.limit,
                            "done": 0, "total": total, "models": []}
    if (out / FILE).is_file():
        try:
            old = json.loads((out / FILE).read_text(encoding="utf-8"))
            data = old if old["identity"] == identity else data
        except (ValueError, KeyError, TypeError):
            pass

    def note(text: str) -> None:
        write_json_atomic(out / FILE, data)
        if progress:
            progress(data["done"] / total, text)

    for i, m in enumerate(models):
        if i == len(data["models"]):
            with scratch() as tmp, corruptions.active(None, 1, seed, tmp) as seen:
                e = evaluate(m, settings, tmp / "eval")
                if not seen():
                    raise AnalysisError(f"{m.name}: {OWN_READS if e.task == 'own' else NO_PICTURE}")
            data["models"].append({
                "name": m.name, "task": e.task, "metric": e.metric, "better": e.better, "percent": e.percent,
                "images": e.samples, "clean": e.value, "results": [
                    {"name": n, "group": corruptions.group(n), "values": [None] * len(strengths)} for n in names]})
            data["done"] += 1
            note(f"{m.name}: {e.metric} {e.value:.4f} on the pictures as they are")
        row = data["models"][i]
        for r in row["results"]:
            for k, s in enumerate(strengths):
                if r["values"][k] is not None:
                    continue
                with scratch() as tmp, corruptions.active(r["name"], s, seed, tmp):
                    r["values"][k] = evaluate(m, settings, tmp / "eval").value
                data["done"] += 1
                note(f"{m.name}: {row['metric']} {r['values'][k]:.4f} with {r['name']} {s}")
        _summarise(row)
    note("done")
    return data


def table(data: dict[str, Any]) -> list[str]:
    """The results as lines of text."""
    out = []
    for m in data["models"]:
        f = 100 if m["percent"] else 1
        out += [f"{m['name']}: {m['metric']} {m['clean'] * f:.2f} on {m['images']} pictures as they are"]
        head = ["corruption", *(str(s) for s in data["strengths"]), "mean", "kept"]
        rows = [head, *([r["name"], *(_num(v, f) for v in r["values"]), _num(r.get("mean"), f),
                         _num(r.get("kept"), 100)] for r in m["results"])]
        rows.append(["all", *[""] * len(data["strengths"]), _num(m.get("mean"), f), _num(m.get("kept"), 100)])
        width = [max(len(r[i]) for r in rows) for i in range(len(head))]
        out += ["  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, width))) for r in rows]
        out.append("")
    return [*out, "kept: the share of the clean score that is left, in percent (for an error: clean / disturbed)"]


def _num(v: float | None, f: float) -> str:
    return "-" if v is None else f"{v * f:.2f}"

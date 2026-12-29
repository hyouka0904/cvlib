"""One evaluation as ``cvlib eval`` does it, for an analysis to watch: the same checks, data and metrics."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cvlib.analysis import AnalysisError
from cvlib.engine import probe as probes
from cvlib.engine import scores
from cvlib.tasks import TASKS

# where an analysis looks at another number than the main one of the task: the samples are scored as right or wrong
METRIC = {"action": "top1"}


@dataclass
class Model:
    recipe: str
    weights: str | None = None
    overrides: list[str] = field(default_factory=list)
    name: str = ""

    def __post_init__(self) -> None:
        self.name = self.name or Path(self.recipe).stem


@dataclass
class Settings:
    limit: int | None = None
    batch: int | None = None
    workers: int | None = None
    device: str | None = None


@dataclass
class Evaluation:
    task: str
    metric: str  # the main one
    better: str
    percent: bool
    metrics: dict[str, float]
    samples: int
    scores: dict[str, Any] | None  # cvlib.engine.scores

    @property
    def value(self) -> float:
        return float(self.metrics[self.metric])


def model_of(text: str) -> Model:
    """A model as it is written on a command line: the folder of a training, or ``recipe.yaml=weights.pt``."""
    recipe, _, weights = text.partition("=")
    p = Path(recipe)
    if p.is_dir():
        found = next((f for n in ("best.pt", "last.pt") if (f := p / n).is_file()), None)
        if not (p / "recipe.yaml").is_file() or not (found or weights):
            raise AnalysisError(f"{p} is no folder of a training (it needs recipe.yaml and best.pt)")
        return Model(str((p / "recipe.yaml").resolve()), weights or str(found.resolve()), [], p.resolve().name)
    if not p.is_file():
        raise AnalysisError(f"there is no {p}: name the folder of a training, or a recipe and its weights as "
                            "recipe.yaml=weights.pt")
    if not weights:
        raise AnalysisError(f"which weights? Write {p}=weights.pt")
    return Model(str(p.resolve()), str(Path(weights).resolve()) if Path(weights).exists() else weights)


def arguments(model: Model, settings: Settings, save: Path, predictions: Path | None = None) -> list[str]:
    out = ["eval", model.recipe, "--save", str(save), "--name", model.name]
    if not model.weights:
        raise AnalysisError(f"{model.name} has no weights: only a trained model can be analysed")
    out += ["--weights", model.weights]
    for k in ("limit", "batch", "workers", "device"):
        v = getattr(settings, k)
        if v is not None:
            out += [f"--{k}", str(v)]
    if predictions:
        out += ["--predictions", str(predictions)]
    return [*out, *(["--set", *model.overrides] if model.overrides else [])]


def evaluate(model: Model, settings: Settings, folder: Path, probe: probes.Probe | None = None,
             predictions: bool = False) -> Evaluation:
    """Evaluates into ``folder``: ``result.json``, the task's report and, on request, ``predictions.json``."""
    from cvlib.evaluation import eval_arguments, evaluate_command

    folder.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    eval_arguments(parser)
    args = parser.parse_args(arguments(model, settings, folder / "result.json",
                                       folder / "predictions.json" if predictions else None)[1:])
    said = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(said), \
            probes.active(probe or probes.Probe()):
        code = evaluate_command(args)
    if code:
        errors = [s for s in said.getvalue().splitlines() if s.startswith("error:")]
        raise AnalysisError(f"{model.name}: {errors[-1][6:].strip() if errors else 'the evaluation failed'}")
    return read(folder)


@contextlib.contextmanager
def scratch() -> Iterator[Path]:
    """A folder for what nobody needs after the analysis."""
    with tempfile.TemporaryDirectory(prefix="cvlib-analysis-") as d:
        yield Path(d)


def read(folder: Path) -> Evaluation:
    record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    report = {}
    with contextlib.suppress(OSError, ValueError):
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    masks = TASKS["instance_seg"].primary_metric in record["metrics"]
    task = record.get("task") or ("instance_seg" if masks else "detect")
    metric = report.get("best_metric") or METRIC.get(task, TASKS[task].primary_metric)
    info = (report.get("metric_info") or {}).get(metric) or {}
    return Evaluation(task, metric, info.get("better", "higher"), bool(info.get("percent", True)),
                      {k: v for k, v in record["metrics"].items() if isinstance(v, (int, float))},
                      int(record.get("images") or 0), scores.load(folder))


def improvement(value: float, reference: float, better: str) -> float:
    """How much better ``value`` is (positive: better)."""
    return reference - value if better == "lower" else value - reference

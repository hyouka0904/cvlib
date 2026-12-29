"""One evaluation for an analysis to watch: :mod:`cvlib.evaluation` with a probe, its result in a few numbers."""

from __future__ import annotations

import contextlib
import io
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cvlib.analysis import AnalysisError
from cvlib.engine import probe as probes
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


def evaluate(model: Model, settings: Settings, folder: Path, probe: probes.Probe | None = None,
             predictions: bool = False) -> Evaluation:
    """Evaluates; ``folder`` gets the task's report, its pictures and, on request, ``predictions.json``."""
    from cvlib import evaluation

    if not model.weights:
        raise AnalysisError(f"{model.name} has no weights: only a trained model can be analysed")
    given = {k: v for k, v in vars(settings).items() if v is not None}
    options = evaluation.Options(model.recipe, model.weights, model.overrides, name=model.name,
                                 save=folder / "result.json", predictions=folder / "predictions.json" if predictions
                                 else None, **given)
    folder.mkdir(parents=True, exist_ok=True)
    quiet = io.StringIO()  # what own code and libraries print
    with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet), probes.active(probe or probes.Probe()):
        try:
            done = evaluation.evaluate(options)
        except evaluation.EvaluationError as e:
            raise AnalysisError(f"{model.name}: {e}") from None
        done.save_report()
    report = done.report or {}
    metric = METRIC.get(done.task) or report.get("best_metric") or TASKS[done.task].primary_metric
    info = (report.get("metric_info") or {}).get(metric) or {}
    return Evaluation(done.task, metric, info.get("better", "higher"), bool(info.get("percent", True)),
                      {k: v for k, v in done.metrics.items() if isinstance(v, (int, float))}, done.samples, done.scores)


@contextlib.contextmanager
def scratch() -> Iterator[Path]:
    """A folder for what nobody needs after the analysis."""
    with tempfile.TemporaryDirectory(prefix="cvlib-analysis-") as d:
        yield Path(d)


def improvement(value: float, reference: float, better: str) -> float:
    """How much better ``value`` is (positive: better)."""
    return reference - value if better == "lower" else value - reference

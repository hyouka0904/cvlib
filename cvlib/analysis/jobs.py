"""An analysis as a description that can be kept, queued and run: which one, of which models, on how much data."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cvlib.analysis import AnalysisError, corruptions, explore, features, pictures, profile, robust
from cvlib.analysis.evaluating import Model, Settings, model_of
from cvlib.analysis.explore import ExploreSpec, ModelIn
from cvlib.analysis.profile import ProfileSpec

KINDS = ("robust", "features", "pictures")  # of models; the others are about data and trainings
FILES = {"robust": robust.FILE, "features": features.FILE, "pictures": pictures.FILE, "explore": explore.FILE,
         "profile": profile.FILE}
MAX_MODELS = 6  # as many as a chart can tell apart


class Spec(BaseModel):
    """``corruptions``, ``strengths`` and ``seed`` are for ``robust``; ``node`` for ``features``; ``samples``,
    ``count`` and ``conf`` for ``pictures``."""

    model_config = ConfigDict(extra="forbid")
    analysis: Literal["robust", "features", "pictures"]
    models: list[ModelIn]
    name: str = ""
    limit: int | None = Field(None, ge=1)
    batch: int | None = Field(None, ge=1)
    workers: int | None = Field(None, ge=0)
    corruptions: list[str] = Field(default_factory=list)
    strengths: list[int] = Field(default_factory=list)
    seed: int = 0
    node: str | None = None
    samples: list[str] = Field(default_factory=list)
    count: int = Field(12, ge=1, le=pictures.MAX_SAMPLES)
    conf: float = Field(0.3, ge=0, le=1)

    def title(self) -> str:
        first = self.models[0].name or Path(self.models[0].recipe).stem
        more = f" +{len(self.models) - 1}" if len(self.models) > 1 else ""
        return self.name or f"{first}{more}-{self.analysis}"


AnySpec = Spec | ExploreSpec | ProfileSpec
OTHER = {"explore": ExploreSpec, "profile": ProfileSpec}


def parse(data: Any) -> Any:
    kind = data.get("analysis") if isinstance(data, dict) else None
    try:
        spec = OTHER.get(kind if isinstance(kind, str) else "", Spec).model_validate(data)
    except ValidationError as e:
        first = e.errors()[0]
        raise AnalysisError(f"{'.'.join(map(str, first['loc'])) or 'the description'}: {first['msg']}") from None
    if not isinstance(spec, Spec):
        return spec
    if not 1 <= len(spec.models) <= MAX_MODELS:
        raise AnalysisError(f"an analysis takes 1 to {MAX_MODELS} models")
    names: set[str] = set()
    for m in spec.models:  # two models of one name could not be told apart in a figure
        base = name = m.name or Path(m.recipe).stem
        n = 2
        while name in names:
            name, n = f"{base} ({n})", n + 1
        m.name = name
        names.add(name)
    return spec


def load(path: str | Path) -> Any:
    try:
        return parse(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError) as e:
        raise AnalysisError(f"cannot read {path}: {e}") from None
    except yaml.YAMLError as e:
        raise AnalysisError(f"{path} is no YAML: {e}") from None


def model_in(m: Model) -> ModelIn:
    if not m.weights:
        raise AnalysisError(f"{m.name} has no weights: only a trained model can be analysed")
    return ModelIn(recipe=m.recipe, weights=m.weights, set=m.overrides, name=m.name)


def models_of(texts: list[str], sch: Any = None) -> list[Model]:
    """Folders of trainings, ``recipe.yaml=weights.pt``, or the numbers of jobs."""
    return [model_of_job(_job(int(t), sch)) if t.isdigit() and not Path(t).exists() else model_of(t) for t in texts]


def _job(number: int, sch: Any) -> Any:
    if sch is None:
        from cvlib.scheduler import Scheduler

        sch = Scheduler()
    try:
        return sch.get(number)
    except KeyError:
        raise AnalysisError(f"there is no job {number}") from None


def model_of_job(job: Any) -> Model:
    """The model that a finished training or evaluation is about."""
    from cvlib.scheduler.scheduler import _weights

    if job.kind == "train":
        m = model_of(job.work_dir)
        m.name = job.name
        return m
    if job.kind != "eval":
        raise AnalysisError(f"job {job.id} ({job.kind}) has no model that can run here; choose a training or an "
                            "evaluation of a cvlib model")
    weights = _weights(list(job.extra_args or []))
    if not weights:
        raise AnalysisError(f"job {job.id} names no weights")
    path = Path(weights)
    return Model(job.recipe, str(path.resolve()) if path.exists() else weights, list(job.overrides or []), job.name)


def check_model(m: ModelIn) -> tuple[list[str], str]:
    """``(warnings, task)`` of a model."""
    from cvlib.core.config import load_recipe
    from cvlib.tasks import check_recipe_file, recipe_task

    name = m.name or Path(m.recipe).stem
    if not Path(m.recipe).is_file():
        raise AnalysisError(f"{name}: there is no recipe {m.recipe}")
    errors, found = check_recipe_file(m.recipe, m.set, "eval", m.weights)
    if errors:
        raise AnalysisError(f"{name}: {'; '.join(errors)}")
    try:
        return [f"{name}: {w}" for w in found], recipe_task(load_recipe(m.recipe, m.set, m.weights)).name
    except (KeyError, TypeError, ValueError, OSError) as e:
        raise AnalysisError(f"{name}: {e}") from None


def check(spec: AnySpec) -> list[str]:
    """Warnings; :class:`AnalysisError` for what would fail after a long wait."""
    if isinstance(spec, ExploreSpec):
        return explore.check(spec)
    if isinstance(spec, ProfileSpec):
        return profile.check(spec)
    warnings: list[str] = []
    tasks = []
    for m in spec.models:
        found, task = check_model(m)
        warnings += found
        tasks.append(task)
    if spec.analysis == "robust":
        for n in spec.corruptions:
            corruptions.function(n)
        if not set(spec.strengths) <= set(corruptions.STRENGTHS):
            raise AnalysisError("strengths are 1 to 5")
        if poses := [m.name for m, t in zip(spec.models, tasks) if t in ("action", "interaction", "pose3d")]:
            raise AnalysisError(f"{poses[0]}: {robust.NO_PICTURE}")
    elif len({"detect" if t == "instance_seg" else t for t in tasks}) > 1:
        raise AnalysisError(f"the models have different tasks ({', '.join(tasks)}); compare models of one task")
    return warnings


def queue(sch: Any, spec: AnySpec, gpus: int | None = None, priority: int | None = None) -> Any:
    """Keep the description under ``$CVLIB_HOME/analysis`` and queue it."""
    from cvlib.home import cvlib_home

    if isinstance(spec, ExploreSpec) and spec.dataset is not None:
        spec.db = sch.Session.kw["bind"].url.render_as_string(hide_password=False)
    folder = cvlib_home() / "analysis"
    folder.mkdir(parents=True, exist_ok=True)
    base = re.sub(r"[^\w.-]+", "-", spec.title()).strip("-.")[:60] or spec.analysis
    text = yaml.safe_dump(spec.model_dump(exclude_defaults=True), sort_keys=False, allow_unicode=True)
    n = 1
    while True:
        path = folder / (f"{base}.yaml" if n == 1 else f"{base}-{n}.yaml")
        try:
            with path.open("x", encoding="utf-8") as f:
                f.write(text)
            break
        except FileExistsError:
            n += 1
    try:
        return sch.add(path, kind="analyze", name=spec.title(), gpus=gpus, priority=priority)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def run(spec: AnySpec, out: Path, device: str | None = None, progress: Callable[[float, str], None] | None = None
        ) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    say = _writer(out, progress)
    if isinstance(spec, ExploreSpec):
        return explore.run(spec, out, device, say)
    if isinstance(spec, ProfileSpec):
        return profile.run(spec, out, device, say)
    models = [Model(m.recipe, m.weights, m.set, m.name) for m in spec.models]
    settings = Settings(spec.limit, spec.batch, spec.workers, device)
    if spec.analysis == "robust":
        return robust.run(models, out, settings, spec.corruptions or None, spec.strengths or None, spec.seed, say)
    if spec.analysis == "features":
        return features.run(models, out, settings, spec.node, say)
    return pictures.run(models, out, settings, spec.samples or None, spec.count, spec.conf, progress=say)


def _writer(out: Path, also: Callable[[float, str], None] | None) -> Callable[[float, str], None]:
    """Progress for the scheduler and the pages."""
    def say(share: float, text: str) -> None:
        with (out / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.time(), "step": round(share * 1000), "phase": "analyze",
                                "progress": round(share, 4)}) + "\n")
        if also:
            also(share, text)
    return say

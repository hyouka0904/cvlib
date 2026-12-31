"""What the queue can run, one :class:`Kind` each: what it checks before a job is queued, the command that runs it, its
place in the queue. The scheduler asks the kind and knows none by name.

Light on purpose: a command line reads it at its start, so everything heavy is imported when it is used."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cvlib.scheduler.db import Job

Findings = tuple[list[str], list[str]]  # errors, warnings


@dataclass
class Order:
    """A job somebody asks for. The check of its kind may settle ``gpus`` (``None``: not said) and ``extra_args``."""

    recipe: str  # absolute
    overrides: list[str] = field(default_factory=list)
    extra_args: list[str] = field(default_factory=list)
    gpus: int | None = None
    has_gpus: bool = False  # whether this machine offers any


@dataclass(frozen=True)
class Kind:
    name: str
    check: Callable[[Order], Findings]
    command: Callable[[Job, Path, str], list[str]]  # job, its folder, the database -> arguments of ``cvlib``
    priority: int = 10
    model: bool = False  # its recipe is a recipe with a model, not another description
    trains: bool = False  # goes on from its last checkpoint, can use several GPUs, keeps a copy of the user's modules


def argument(args: list[str], name: str) -> str | None:
    """The value of an option such as ``--weights`` among a job's arguments."""
    for a, b in zip(args, [*args[1:], None]):
        if a == name:
            return b
        if a.startswith(f"{name}="):
            return a.split("=", 1)[1]
    return None


def _with_options(job: Job, *args: str, device: bool = True) -> list[str]:
    return [*args, *(["--device", "cpu"] if device and job.gpus == 0 else []), *(job.extra_args or []),
            *(["--set", *job.overrides] if job.overrides else [])]


# ---------------------------------------------------------------------------- kinds with a recipe and its model
def _weights(value: str, may_follow: bool) -> Findings:
    """Weights that do not exist. With ``may_follow`` a missing *file* is only a warning: the queue may hold the
    training that writes it."""
    from cvlib.engine.predictor import check_weights

    try:
        check_weights(value)
    except ValueError as e:
        a_file = Path(value).suffix or Path(value).name != value
        return ([], [str(e)]) if may_follow and a_file else ([str(e)], [])
    return [], []


def _check_model(kind: str) -> Callable[[Order], Findings]:
    def check(order: Order) -> Findings:
        if not Path(order.recipe).is_file():
            raise ValueError(f"no recipe file '{order.recipe}'")
        from cvlib.tasks import check_recipe_file

        weights, trains = argument(order.extra_args, "--weights"), kind == "train"
        # of a training they are where it starts, and say nothing about its recipe
        errors, warnings = check_recipe_file(order.recipe, order.overrides, kind, None if trains else weights)
        more = _weights(weights, may_follow=not trains) if weights else ([], [])
        return more[0] + errors, more[1] + warnings

    return check


def _train(job: Job, wd: Path, db: str) -> list[str]:
    last = wd / "last.pt"
    return _with_options(job, "train", job.recipe, "--work-dir", str(wd),
                         *(["--resume", str(last)] if job.resume and last.exists() else []))


def _eval(job: Job, wd: Path, db: str) -> list[str]:
    return _with_options(job, "eval", job.recipe, "--save", str(wd / "result.json"),
                         *([] if "--errors" in (job.extra_args or []) else ["--errors"]))


def _bench(job: Job, wd: Path, db: str) -> list[str]:
    return _with_options(job, "bench", job.recipe, "--save", str(wd / "result.json"))


def _export(job: Job, wd: Path, db: str) -> list[str]:
    return _with_options(job, "export", job.recipe, "--output", str(wd / "model.onnx"), "--check", "--save",
                         str(wd / "result.json"), device=False)


def _first_positional(args: list[str]) -> str:
    """The first argument that is neither an option nor an option's value (every predict option takes one)."""
    it = iter(args)
    for a in it:
        if a == "--set":
            return ""  # the rest are overrides
        if a.startswith("-"):
            if "=" not in a:
                next(it, None)
            continue
        return a
    return ""


def _predict(job: Job, wd: Path, db: str) -> list[str]:
    out: list[str] = []
    if "--output" not in (job.extra_args or []):
        source = Path(_first_positional(job.extra_args or []))
        suffix = source.suffix.lower()
        if source.is_dir() or (wd / "output").is_dir():  # written by this job; its source may be gone since
            name = "output"
        elif suffix in (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"):
            name = "output.mp4"
        else:
            name = f"output{suffix or '.jpg'}"
        out = ["--output", str(wd / name), "--save", str(wd / "detections.json")]
    return _with_options(job, "predict", job.recipe, *out)


def _prelabel(job: Job, wd: Path, db: str) -> list[str]:
    return _with_options(job, "prelabel", job.recipe, "--db", db, "--progress", str(wd / "metrics.jsonl"), "--save",
                         str(wd / "result.json"))


# ---------------------------------------------------------------------------- kinds with another description
def _check_pipeline(order: Order) -> Findings:
    """A pipeline is checked as a whole (wiring, files, checkpoints)."""
    from cvlib.pipeline.spec import PipelineSpec, check_pipeline_file

    errors, warnings = check_pipeline_file(order.recipe, order.overrides)
    if order.gpus is None:
        uses_model = not errors and any(
            n.type.endswith("_model") for n in PipelineSpec.load(order.recipe, order.overrides).nodes.values())
        order.gpus = 1 if order.has_gpus and uses_model else 0
    return errors, warnings


def _pipeline(job: Job, wd: Path, db: str) -> list[str]:
    # not resumable: a restarted job runs again from the first frame (the runner clears old outputs)
    return _with_options(job, "pipeline", "run", job.recipe, "--out", str(wd), "--progress", str(wd / "metrics.jsonl"))


def _check_track_eval(order: Order) -> Findings:
    """The "recipe" is the ground truth, the first argument the predictions."""
    if order.extra_args:  # the worker may start elsewhere: the predictions get an absolute path like the ground truth
        order.extra_args = [str(Path(order.extra_args[0]).resolve()), *order.extra_args[1:]]
    errors = [f"'{p}' does not exist" for p in (order.recipe, *order.extra_args[:1]) if not Path(p).exists()]
    if not order.extra_args:
        errors.append("a tracking evaluation needs the predictions after the ground truth")
    order.gpus = 0
    return errors, []


def _track_eval(job: Job, wd: Path, db: str) -> list[str]:
    return ["track", "eval", job.recipe, *(job.extra_args or []), "--save", str(wd / "result.json")]


def _check_external(order: Order) -> Findings:
    from cvlib.external.jobs import check_job, gpu_possible

    spec = check_job(order.recipe, order.overrides, order.extra_args)
    if spec.predictions:
        order.gpus = 0
    elif order.gpus is None:
        order.gpus = 1 if order.has_gpus and gpu_possible() else 0
    return [], []


def _external(job: Job, wd: Path, db: str) -> list[str]:
    return _with_options(job, "external", "run", job.recipe, "--save", str(wd / "result.json"), "--errors")


def _check_analyze(order: Order) -> Findings:
    from cvlib.analysis.jobs import check, load

    if order.overrides or order.extra_args:
        raise ValueError("an analysis is described by its file alone")
    spec = load(order.recipe)
    warnings = check(spec)
    if spec.analysis == "explore" and spec.model is None and spec.features == "pixels":
        order.gpus = order.gpus or 0  # it only reads files
    return [], warnings


def _analyze(job: Job, wd: Path, db: str) -> list[str]:
    return _with_options(job, "analyze", "run", job.recipe, "--out", str(wd))


def _check_cameras(order: Order) -> Findings:
    from cvlib.scene.estimate import check, load_spec

    if order.overrides or order.extra_args:
        raise ValueError("an estimate of cameras is described by its file alone")
    check(load_spec(order.recipe))
    order.gpus = order.gpus or 0  # COLMAP is mostly installed without CUDA
    return [], []


def _cameras(job: Job, wd: Path, db: str) -> list[str]:
    return _with_options(job, "scene", "run-estimate", job.recipe, "--out", str(wd),
                         *(["--device", "cuda"] if job.gpus else []))


KINDS: dict[str, Kind] = {k.name: k for k in (
    Kind("train", _check_model("train"), _train, priority=0, model=True, trains=True),
    Kind("eval", _check_model("eval"), _eval, model=True),
    Kind("bench", _check_model("bench"), _bench, model=True),
    Kind("predict", _check_model("predict"), _predict, model=True),
    Kind("export", _check_model("export"), _export, model=True),
    Kind("prelabel", _check_model("prelabel"), _prelabel, model=True),
    Kind("pipeline", _check_pipeline, _pipeline),
    Kind("track_eval", _check_track_eval, _track_eval),
    Kind("external", _check_external, _external),
    Kind("analyze", _check_analyze, _analyze),
    Kind("cameras", _check_cameras, _cameras),
)}
JOB_KINDS = tuple(KINDS)
MODEL_KINDS = tuple(k.name for k in KINDS.values() if k.model)

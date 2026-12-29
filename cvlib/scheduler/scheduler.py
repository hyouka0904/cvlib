"""Job queue: priorities, GPU allocation, subprocess launch, pause / resume / cancel, recovery after a
restart, metric ingestion and hyper-parameter sweeps."""

from __future__ import annotations

import contextlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from cvlib.scheduler.db import Job, Metric, Sweep, open_db
from cvlib.scheduler.gpu import gpu_status, may_have_gpu, query_gpus, taken_by_others
from cvlib.scheduler.proc import EXIT_NAME, is_locked, popen_kwargs, terminate_tree

JOB_KINDS = ("train", "eval", "bench", "predict", "export", "prelabel", "pipeline", "track_eval",
             "external", "analyze", "cameras")
DEFAULT_PRIORITY = {"train": 0, "eval": 10, "bench": 10, "predict": 10, "export": 10, "prelabel": 10, "pipeline": 10,
                    "track_eval": 10, "external": 10, "analyze": 10, "cameras": 10}
# jobs whose "recipe" is something else: a pipeline file; the ground truth of a tracking evaluation; the description
# of an external model; the description of an analysis or of an
# estimate of cameras
PIPELINE_KINDS = ("pipeline",)
NO_GPU_KINDS = ("track_eval",)  # never need a GPU
KILLED = "killed by the system, most often for lack of memory: try a smaller train.batch or fewer data.num_workers"
STOPPED_WINDOWS = 0xC000013A  # exit code of a program ended by Ctrl+Break, a logout or a shutdown
ACTIVE = ("running", "pausing", "cancelling")
FINAL = ("done", "failed", "cancelled")


def expand_grid(grid: dict[str, list[Any]]) -> list[list[str]]:
    """``{"optim.lr": [0.01, 0.02], "train.batch": [16]}`` -> one ``--set`` list per combination."""
    def text(v: Any) -> str:  # what `--set` reads back as the same value (None is `null`, not the string "None")
        return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)

    keys = list(grid)
    return [[f"{k}={text(v)}" for k, v in zip(keys, combo)] for combo in itertools.product(*(grid[k] for k in keys))]


def detect_gpus() -> list[int]:
    """GPU indices the scheduler may hand out: ``CVLIB_GPUS`` (comma list, may be empty) or all CUDA devices."""
    env = os.environ.get("CVLIB_GPUS")
    if env is not None:
        return [int(x) for x in env.split(",") if x.strip()]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:  # the jobs get numbers of the whole machine, not positions in this list
        out, by_uuid = [], {}
        for x in (v.strip() for v in visible.split(",")):
            if not x.isdigit() and x.startswith("GPU-"):
                by_uuid = by_uuid or {g["uuid"]: g["index"] for g in query_gpus()}
                x = str(next((i for u, i in by_uuid.items() if u.startswith(x)), ""))
            if not x.isdigit():  # CUDA stops at the first entry it does not know (-1, "NoDevFiles")
                break
            out.append(int(x))
        return out
    if gpus := query_gpus():
        return [g["index"] for g in gpus]
    if not may_have_gpu():
        return []
    try:
        import torch

        return list(range(torch.cuda.device_count()))
    except Exception:  # pragma: no cover - torch always present in practice
        return []


@dataclass
class SchedulerConfig:
    gpus: list[int] = field(default_factory=detect_gpus)
    reserved_gpus: list[int] = field(default_factory=list)  # kept free, e.g. for GUI inference / pre-labelling
    shared_gpu_mb: float | None = 1000.0  # a GPU where others hold more memory gets no job; None: ignore them
    max_cpu_jobs: int = 1  # concurrent jobs that ask for no GPU
    max_restarts: int = 3  # automatic resumes of a job whose process died unexpectedly
    kill_grace: float = 30.0  # seconds between SIGTERM and SIGKILL
    runs_dir: Path | None = None  # default $CVLIB_HOME/runs
    python: str = sys.executable


def _locked(fn):
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)
    wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
    return wrapper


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


def _weights(args: list[str]) -> str | None:
    """The value of ``--weights`` among a job's arguments."""
    for a, b in zip(args, [*args[1:], None]):
        if a == "--weights":
            return b
        if a.startswith("--weights="):
            return a.split("=", 1)[1]
    return None


def _keep_code(job: Job) -> None:
    """Copy the own modules of the model beside the run now: they may be edited before the job starts."""
    from cvlib.core.config import load_recipe
    from cvlib.custom.snapshot import keep_for_run

    try:
        recipe = load_recipe(job.recipe, job.overrides)
        if not recipe.get("experiment"):
            recipe["model"]  # noqa: B018
    except Exception:  # noqa: BLE001  (the job reports its own error)
        return
    keep_for_run(recipe, Path(job.work_dir))


def _last_error(log: Path) -> str:
    """What a failed command said last: cvlib's ``error: ...`` or the last line of a traceback; empty when neither."""
    try:
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 16384))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    for line in reversed(lines):
        if m := re.match(r"error: (.+)|((?:\w+\.)*\w*(?:Error|Exception|Interrupt)(?::.*)?)$", line):
            return (m[1] or m[2]).strip()[:500]
    return ""


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-")[:60] or "job"


class Scheduler:
    def __init__(self, db: sessionmaker | str | Path | None = None, config: SchedulerConfig | None = None,
                 launcher: Callable[[list[str], Path, dict[str, str]], subprocess.Popen] | None = None) -> None:
        self.Session = db if isinstance(db, sessionmaker) else open_db(db)
        self.cfg = config or SchedulerConfig()
        if self.cfg.runs_dir is None:
            from cvlib.home import cvlib_home

            self.cfg.runs_dir = cvlib_home() / "runs"
        self._launch = launcher or self._default_launch
        self._procs: dict[int, subprocess.Popen] = {}
        self._stopped: set[int] = set()  # pids this scheduler has asked to end
        # serialises queue edits and scheduling rounds when a server calls in from other threads
        self._lock = threading.RLock()

    @contextlib.contextmanager
    def _writing(self) -> Iterator[Session]:
        """A transaction that holds the database's write lock from its first read on: another process (the terminal
        interface, ``cvlib queue``) cannot change a job between the time it is read and the time it is written."""
        with self.Session.begin() as s:
            s.execute(text("UPDATE jobs SET id = id WHERE 1 = 0"))
            yield s

    # ------------------------------------------------------------------ queue edits
    @_locked
    def add(self, recipe: str | Path, kind: str = "train", name: str | None = None, gpus: int | None = None,
            priority: int | None = None, overrides: list[str] | None = None, extra_args: list[str] | None = None,
            work_dir: str | Path | None = None) -> Job:
        """Validate and queue one job; ``ValueError`` (and nothing queued) when it could not run."""
        job = self._checked_job(recipe, kind, name, gpus, priority, overrides, extra_args)
        with self.Session.begin() as s:
            self._insert(s, job, work_dir)
        return job

    def _insert(self, s: Session, job: Job, work_dir: str | Path | None = None) -> None:
        s.add(job)
        s.flush()
        job.work_dir = str(Path(work_dir) if work_dir else self.cfg.runs_dir / f"{job.id:05d}-{_slug(job.name)}")
        if job.kind == "train":
            _keep_code(job)

    def _checked_job(self, recipe: str | Path, kind: str = "train", name: str | None = None, gpus: int | None = None,
                     priority: int | None = None, overrides: list[str] | None = None,
                     extra_args: list[str] | None = None) -> Job:
        """The validated job, not yet in the database."""
        if kind not in JOB_KINDS:
            raise ValueError(f"unknown job kind '{kind}' (expected one of {', '.join(JOB_KINDS)})")
        recipe = str(Path(recipe).resolve())
        if kind in PIPELINE_KINDS:
            # a pipeline is validated as a whole (wiring, files, checkpoints) before it is queued
            from cvlib.pipeline.spec import PipelineSpec, check_pipeline_file

            errors, warnings = check_pipeline_file(recipe, overrides)
            if gpus is None:
                uses_model = not errors and any(
                    n.type.endswith("_model") for n in PipelineSpec.load(recipe, overrides).nodes.values())
                gpus = 1 if self.cfg.gpus and uses_model else 0
        elif kind == "track_eval":
            errors, warnings = [], []
            if extra_args:  # the worker may start elsewhere: the predictions get an absolute path like the gt
                extra_args = [str(Path(extra_args[0]).resolve()), *extra_args[1:]]
            for path in (recipe, *(extra_args or [])[:1]):
                if not Path(path).exists():
                    errors.append(f"'{path}' does not exist")
            if not extra_args:
                errors.append("a tracking evaluation needs the predictions after the ground truth")
            gpus = 0
        elif kind == "external":
            from cvlib.external.jobs import check_job, gpu_possible

            spec = check_job(recipe, overrides, extra_args)
            errors, warnings = [], []
            if spec.predictions:
                gpus = 0
            elif gpus is None:
                gpus = 1 if self.cfg.gpus and gpu_possible() else 0
        elif kind == "analyze":
            from cvlib.analysis.jobs import check, load

            if overrides or extra_args:
                raise ValueError("an analysis is described by its file alone")
            spec = load(recipe)
            errors, warnings = [], check(spec)
            if spec.analysis == "explore" and spec.model is None and spec.features == "pixels":
                gpus = gpus or 0  # it only reads files
        elif kind == "cameras":
            from cvlib.scene.estimate import check as check_photos
            from cvlib.scene.estimate import load_spec

            if overrides or extra_args:
                raise ValueError("an estimate of cameras is described by its file alone")
            check_photos(load_spec(recipe))
            errors, warnings = [], []
            gpus = gpus or 0  # COLMAP is mostly installed without CUDA
        else:
            if not Path(recipe).is_file():
                raise ValueError(f"no recipe file '{recipe}'")
            # model graph / recipe / annotation compatibility (task checks), before anything is queued
            from cvlib.tasks import check_recipe_file

            errors, warnings = check_recipe_file(recipe, overrides, kind,
                                                 None if kind == "train" else _weights(extra_args or []))
        if gpus is None:
            gpus = 1 if self.cfg.gpus else 0
        if gpus < 0:
            raise ValueError(f"gpus must be 0 or more, got {gpus}")
        if gpus > 1 and sys.platform == "win32":
            raise ValueError("multi-GPU jobs (DDP) are supported on Linux only")
        if gpus > 1 and kind != "train":
            raise ValueError(f"{kind} jobs use at most one GPU")
        if errors:
            raise ValueError("; ".join(errors))
        job = Job(name=name or f"{Path(recipe).stem}-{kind}", kind=kind, gpus=int(gpus),
                  priority=DEFAULT_PRIORITY[kind] if priority is None else int(priority), recipe=recipe,
                  overrides=list(overrides or []), extra_args=list(extra_args or []))
        job.warnings = warnings  # not stored: returned to whoever queued the job (the run prints them again)
        return job

    @_locked
    def add_sweep(self, recipe: str | Path, grid: dict[str, list[Any]], name: str | None = None,
                  **job_kwargs: Any) -> tuple[Sweep, list[Job]]:
        """Queue one job per combination of ``grid``: all of them, or none when one could not run."""
        combos = expand_grid(grid)
        if not combos or not grid:
            raise ValueError("a sweep needs at least one parameter with at least one value")
        name = name or f"{Path(recipe).stem}-sweep"
        base = list(job_kwargs.pop("overrides", None) or [])
        jobs = []
        for i, combo in enumerate(combos):
            label = ",".join(c.split("=", 1)[0].split(".")[-1] + "=" + c.split("=", 1)[1] for c in combo)
            jobs.append(self._checked_job(recipe, name=f"{name}-{i:03d}-{label}", overrides=base + combo,
                                          **job_kwargs))
        with self.Session.begin() as s:
            sweep = Sweep(name=name, recipe=str(Path(recipe).resolve()), grid=grid)
            s.add(sweep)
            s.flush()
            for job in jobs:
                job.sweep_id = sweep.id
                self._insert(s, job)
        return sweep, jobs

    @_locked
    def add_study(self, plan: Any, gpus: int | None = None, priority: int | None = None) -> tuple[Sweep, list[Job]]:
        """Queue the trainings of a checked :class:`cvlib.study.Plan`: one seed of every variant, then the next."""
        firsts, copies = [], []
        for v in plan.variants:
            job = self._checked_job(v.recipe, name=f"{plan.name} {v.name}"[:200], gpus=gpus, priority=priority,
                                    overrides=v.overrides)
            firsts.append(job)
        for seed in plan.seeds:
            for v, one in zip(plan.variants, firsts, strict=True):  # the seed changes nothing that was checked
                copies.append(Job(name=f"{plan.name} {v.name} s{seed}"[:200], kind=one.kind, gpus=one.gpus,
                                  priority=one.priority, recipe=one.recipe, extra_args=[],
                                  overrides=[*v.overrides, f"train.seed={seed}"], variant=v.name, seed=seed))
        with self.Session.begin() as s:
            sweep = Sweep(name=plan.name, recipe=plan.recipe, grid={}, plan=plan.to_dict())
            s.add(sweep)
            s.flush()
            for job in copies:
                job.sweep_id = sweep.id
                self._insert(s, job)
        return sweep, copies

    def sweep(self, sweep_id: int) -> Sweep:
        with self.Session() as s:
            row = s.get(Sweep, sweep_id)
            if row is None:
                raise KeyError(f"no study {sweep_id}")
            return row

    def sweeps(self, limit: int = 200) -> list[tuple[Sweep, dict[str, int]]]:
        """Newest first, each with the number of its jobs per status."""
        with self.Session() as s:
            rows = list(s.scalars(select(Sweep).order_by(Sweep.id.desc()).limit(limit)))
            counts: dict[int, dict[str, int]] = {}
            for i, status, n in s.execute(select(Job.sweep_id, Job.status, func.count()).where(
                    Job.sweep_id.in_([r.id for r in rows])).group_by(Job.sweep_id, Job.status)):
                counts.setdefault(i, {})[status] = n
            return [(r, counts.get(r.id, {})) for r in rows]

    def get(self, job_id: int) -> Job:
        with self.Session() as s:
            job = s.get(Job, job_id)
            if job is None:
                raise KeyError(f"no job {job_id}")
            return job

    def list(self, statuses: tuple[str, ...] | None = None, limit: int = 200, before: int | None = None,
             sweep_id: int | None = None, kind: str | None = None) -> list[Job]:
        """Newest first; ``before`` is a job id cursor for the next page."""
        with self.Session() as s:
            q = select(Job).order_by(Job.id.desc()).limit(limit)
            if statuses:
                q = q.where(Job.status.in_(statuses))
            if before is not None:
                q = q.where(Job.id < before)
            if sweep_id is not None:
                q = q.where(Job.sweep_id == sweep_id)
            if kind is not None:
                q = q.where(Job.kind == kind)
            return list(s.scalars(q))

    def metrics(self, job_id: int, name: str | None = None, after_id: int = 0,
                limit: int | None = None) -> list[Metric]:
        """Metrics of a job in the order they were logged; ``after_id`` (the id of the last row seen)
        returns only rows added since. Ordering by id keeps that cursor valid when a page is cut short
        by ``limit`` or a resumed run logs lower steps again; readers sort by step."""
        with self.Session() as s:
            q = select(Metric).where(Metric.job_id == job_id, Metric.id > after_id).order_by(Metric.id)
            if name:
                q = q.where(Metric.name == name)
            if limit:
                q = q.limit(limit)
            return list(s.scalars(q))

    def latest(self, job_ids: list[int], names: tuple[str, ...] = ("epoch", "progress")) -> dict[int, dict[str, float]]:
        """Newest value of each metric in ``names`` for each job."""
        out: dict[int, dict[str, float]] = {}
        with self.Session() as s:
            for jid in job_ids:
                for name in names:
                    q = select(Metric.value).where(Metric.job_id == jid, Metric.name == name)
                    v = s.scalars(q.order_by(Metric.id.desc()).limit(1)).first()
                    if v is not None:
                        out.setdefault(jid, {})[name] = v
        return out

    def metric_names(self, job_id: int) -> list[str]:
        with self.Session() as s:
            return sorted(s.scalars(select(Metric.name).where(Metric.job_id == job_id).distinct()))

    def cancel(self, job_id: int) -> Job:
        return self._stop(job_id, "cancelled", "cancelling")

    def pause(self, job_id: int) -> Job:
        return self._stop(job_id, "paused", "pausing")

    @_locked
    def resume(self, job_id: int) -> Job:
        with self._writing() as s:
            job = s.get(Job, job_id)
            if job is None:
                raise KeyError(f"no job {job_id}")
            if job.status not in ("paused", "failed", "cancelled"):
                raise ValueError(f"job {job_id} is {job.status}; only paused, failed or cancelled jobs resume")
            job.status, job.error, job.exit_code, job.finished_at = "queued", "", None, None
            job.resume, job.restarts = job.kind == "train", 0  # a fresh allowance of automatic restarts
            if job.stop_reason:
                job.stop_reason, job.stop_exempt = "", True
            return job

    @_locked
    def set_priority(self, job_id: int, priority: int) -> Job:
        """Higher runs first; only a job that waits (or is paused) can change its place."""
        if not -10**6 <= priority <= 10**6:
            raise ValueError("a priority is a number between -1000000 and 1000000")
        with self._writing() as s:
            job = s.get(Job, job_id)
            if job is None:
                raise KeyError(f"no job {job_id}")
            if job.status not in ("queued", "paused"):
                raise ValueError(f"job {job_id} is {job.status}; only a waiting job has a place in the queue")
            job.priority = priority
            return job

    def counts(self) -> dict[str, int]:
        """Number of jobs per status."""
        with self.Session() as s:
            return {k: n for k, n in s.execute(select(Job.status, func.count()).group_by(Job.status))}

    @_locked
    def _stop(self, job_id: int, final: str, stopping: str) -> Job:
        with self._writing() as s:
            job = s.get(Job, job_id)
            if job is None:
                raise KeyError(f"no job {job_id}")
            if job.status in ("queued", "paused"):
                job.status = final
                if final != "paused":
                    job.finished_at = time.time()
            elif job.status == "running":
                job.status = stopping
                job.stop_requested_at = time.time()
                # the number may belong to another program by now (the machine was restarted): only while the worker
                # shows that it lives. One that is just starting is stopped by the scheduler's next round.
                if job.pid and (job.id in self._procs or is_locked(Path(job.work_dir))):
                    self._stopped.add(job.pid)
                    terminate_tree(job.pid)
            elif job.status == "pausing" and final == "cancelled":  # already stopping: end as cancelled
                job.status = stopping
            elif job.status in FINAL and final == "paused":
                raise ValueError(f"job {job_id} already finished ({job.status})")
            return job

    # ------------------------------------------------------------------ scheduling
    @_locked
    def tick(self) -> None:
        """One scheduling round: reap finished jobs, escalate stuck stops, ingest metrics, start jobs."""
        others = self._others_gpus()  # asks nvidia-smi: not while the database is locked
        with self._writing() as s:
            for job in s.scalars(select(Job).where(Job.status.in_(ACTIVE))):
                self._reap(job)
                # after the reap: a job that just ended has written its last lines by now
                if self._ingest(s, job) and job.status == "running" and job.variant and not job.stop_exempt:
                    self._stop_if_worse(s, job)
            self._start_jobs(s, others)

    def run_forever(self, interval: float = 5.0, stop: Callable[[], bool] | None = None) -> None:
        while not (stop and stop()):
            self.tick()
            time.sleep(interval)

    def _alive(self, job: Job) -> tuple[bool, int | None]:
        """(still running, exit code if known)."""
        proc = self._procs.get(job.id)
        if proc is not None:
            code = proc.poll()
            if code is None:
                return True, None
            self._procs.pop(job.id, None)
            if code >= 0 and code != STOPPED_WINDOWS and not (Path(job.work_dir) / EXIT_NAME).exists():
                return False, code  # the worker's own exit code (e.g. it could not take the lock)
        elif is_locked(Path(job.work_dir)):  # adopted after a scheduler restart
            return True, None
        exit_file = Path(job.work_dir) / EXIT_NAME
        if exit_file.exists():
            try:
                return False, int(exit_file.read_text().strip())
            except ValueError:
                return False, None
        return False, None

    def _reap(self, job: Job) -> None:
        alive, code = self._alive(job)
        if alive:
            if job.status in ("pausing", "cancelling") and job.pid and job.pid not in self._stopped:
                # asked from another program, which on Windows cannot reach the job's process group, or which came
                # before the worker held its lock
                self._stopped.add(job.pid)
                terminate_tree(job.pid)
            if job.status in ("pausing", "cancelling") and job.pid and job.stop_requested_at \
                    and time.time() - job.stop_requested_at > self.cfg.kill_grace:
                terminate_tree(job.pid, force=True)
            return
        self._stopped.discard(job.pid or 0)
        job.pid, job.gpu_ids = None, []
        if code == 0:  # also when it finished while it was being stopped
            job.status, job.exit_code, job.finished_at, job.stop_reason = "done", 0, time.time(), ""
            return
        if job.status == "pausing":
            job.status, job.resume = "paused", job.kind == "train"
            return
        if job.status == "cancelling":
            job.status, job.finished_at = "cancelled", time.time()
            return
        if code is not None:
            job.status, job.exit_code, job.finished_at = "failed", code, time.time()
            log = Path(job.work_dir) / "job.log"
            why = _last_error(log) or (KILLED if code in (-9, 137) else "")
            job.error = f"{why} (exit code {code}; see {log})" if why else f"exit code {code}; see {log}"
        elif job.restarts < self.cfg.max_restarts:  # the process vanished (crash, reboot): resume it
            job.status, job.resume, job.restarts = "queued", job.kind == "train", job.restarts + 1
        else:
            job.status, job.finished_at = "failed", time.time()
            job.error = f"interrupted {job.restarts + 1} times without an exit code"

    def _others_gpus(self) -> set[int]:
        """GPUs that processes outside cvlib are using; looked up only when a job waits for a GPU."""
        if self.cfg.shared_gpu_mb is None or not self.cfg.gpus:
            return set()
        with self.Session() as s:
            if s.scalars(select(Job.id).where(Job.status == "queued", Job.gpus > 0).limit(1)).first() is None:
                return set()
        return {g["index"] for g in gpu_status() if taken_by_others(g, self.cfg.shared_gpu_mb)}

    def _free_gpus(self, s: Session, others: set[int]) -> list[int]:
        used = {g for j in s.scalars(select(Job).where(Job.status.in_(ACTIVE))) for g in (j.gpu_ids or [])}
        return [g for g in self.cfg.gpus if g not in used and g not in self.cfg.reserved_gpus and g not in others]

    def _start_jobs(self, s: Session, others: set[int]) -> None:
        free = self._free_gpus(s, others)
        usable = len([g for g in self.cfg.gpus if g not in self.cfg.reserved_gpus])
        cpu_running = len([j for j in s.scalars(select(Job).where(Job.status.in_(ACTIVE))) if j.gpus == 0])
        queued = s.scalars(select(Job).where(Job.status == "queued").order_by(Job.priority.desc(), Job.id))
        for job in queued:
            if job.gpus > usable:
                job.status, job.finished_at = "failed", time.time()
                job.error = f"needs {job.gpus} GPU(s); this machine offers {usable}"
                continue
            if job.gpus == 0:
                if cpu_running >= self.cfg.max_cpu_jobs:
                    continue
                cpu_running += 1
                ids: list[int] = []
            else:
                if len(free) < job.gpus:
                    continue  # later, smaller jobs may still fit (backfilling)
                ids, free = free[: job.gpus], free[job.gpus:]
            self._start(job, ids)

    def command(self, job: Job) -> list[str]:
        wd = Path(job.work_dir)
        prog = [self.cfg.python, "-m", "cvlib"]
        if job.kind == "train" and job.gpus > 1:
            prog = [self.cfg.python, "-m", "torch.distributed.run", "--standalone",
                    f"--nproc_per_node={job.gpus}", "-m", "cvlib"]
        args = [job.kind, job.recipe]
        if job.kind == "pipeline":
            # not resumable: a restarted job runs again from the first frame (the runner clears old outputs)
            args = ["pipeline", "run", job.recipe, "--out", str(wd), "--progress", str(wd / "metrics.jsonl")]
        elif job.kind == "external":
            args = ["external", "run", job.recipe, "--save", str(wd / "result.json"), "--errors"]
        elif job.kind == "analyze":
            args = ["analyze", "run", job.recipe, "--out", str(wd)]
        elif job.kind == "cameras":
            args = ["scene", "run-estimate", job.recipe, "--out", str(wd), *(["--device", "cuda"] if job.gpus else [])]
        elif job.kind == "track_eval":
            args = ["track", "eval", job.recipe, *(job.extra_args or []), "--save", str(wd / "result.json")]
            return prog + args
        if job.kind == "train":
            args += ["--work-dir", str(wd)]
            last = wd / "last.pt"
            if job.resume and last.exists():
                args += ["--resume", str(last)]
        elif job.kind in ("eval", "bench"):
            args += ["--save", str(wd / "result.json")]
            if job.kind == "eval" and "--errors" not in (job.extra_args or []):
                args += ["--errors"]
        elif job.kind == "export":
            args += ["--output", str(wd / "model.onnx"), "--check", "--save", str(wd / "result.json")]
        elif job.kind == "predict" and "--output" not in (job.extra_args or []):
            source = _first_positional(job.extra_args or [])
            suffix = Path(source).suffix.lower()
            video = suffix in (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
            args += ["--output", str(wd / ("output.mp4" if video else f"output{suffix or '.jpg'}")),
                     "--save", str(wd / "detections.json")]
        elif job.kind == "prelabel":
            url = self.Session.kw["bind"].url.render_as_string(hide_password=False)
            args += ["--db", url, "--progress", str(wd / "metrics.jsonl"), "--save", str(wd / "result.json")]
        if job.gpus == 0 and job.kind != "export":
            args += ["--device", "cpu"]
        args += list(job.extra_args or [])
        if job.overrides:
            args += ["--set", *job.overrides]
        return prog + args

    def _start(self, job: Job, gpu_ids: list[int]) -> None:
        wd = Path(job.work_dir)
        wd.mkdir(parents=True, exist_ok=True)
        (wd / EXIT_NAME).unlink(missing_ok=True)
        if job.kind != "train":  # starts over, so its progress file does too (training appends to it)
            (wd / "metrics.jsonl").unlink(missing_ok=True)
            job.metrics_offset = 0
        env = dict(os.environ)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # the numbers of nvidia-smi, which CUDA orders by speed otherwise
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
        env["CVLIB_JOB_ID"] = str(job.id)
        env.pop("CVLIB_CODE", None)
        if job.kind == "train" and (wd / "code").is_dir():  # own modules as they were when the job was queued
            env["CVLIB_CODE"] = str(wd / "code")
        if not gpu_ids and self.cfg.max_cpu_jobs > 1:  # jobs that each use every core slow each other down many times
            env.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 1) // self.cfg.max_cpu_jobs)))
        cmd = [self.cfg.python, "-m", "cvlib.scheduler.worker", str(wd), "--", *self.command(job)]
        (wd / "job.json").write_text(json.dumps({"id": job.id, "name": job.name, "command": cmd[5:]}, indent=2))
        try:
            proc = self._launch(cmd, wd, env)
        except OSError as e:
            job.status, job.error, job.finished_at = "failed", f"could not start: {e}", time.time()
            return
        self._procs[job.id] = proc
        job.status, job.pid, job.gpu_ids = "running", proc.pid, gpu_ids
        job.started_at, job.stop_requested_at, job.exit_code = time.time(), None, None

    @staticmethod
    def _default_launch(cmd: list[str], wd: Path, env: dict[str, str]) -> subprocess.Popen:
        log = (wd / "job.log").open("ab")
        try:
            return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                    **popen_kwargs())
        finally:
            log.close()

    # ------------------------------------------------------------------ metrics
    def _stop_if_worse(self, s: Session, job: Job) -> None:
        """Ends a training of a study that is clearly worse than the others at the same progress."""
        from cvlib.scheduler.stopping import verdict

        s.flush()  # what was just read counts
        reason = verdict(s, job)
        if reason:
            job.stop_reason = reason
            job.status, job.stop_requested_at = "cancelling", time.time()  # ended by the next round's _reap

    def _ingest(self, s: Session, job: Job) -> bool:
        """Read new complete lines of ``metrics.jsonl`` into the metrics table; whether an evaluation was among them.
        Damaged lines and values that
        are not finite (a diverged loss) are left out: one job's file must not stop the others' round."""
        try:
            with (Path(job.work_dir) / "metrics.jsonl").open("rb") as f:
                f.seek(job.metrics_offset or 0)
                data = f.read()
        except OSError:  # not written yet, or not readable right now
            return False
        end, evaluated = data.rfind(b"\n") + 1, False
        for line in data[:end].splitlines():
            try:
                rec = json.loads(line)
                step, phase, t = int(rec.pop("step", 0)), str(rec.pop("phase", "train")), float(rec.pop("time", 0.0))
            except (ValueError, TypeError, AttributeError, OverflowError):
                continue
            evaluated = evaluated or phase == "val"
            for k, v in rec.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                    s.add(Metric(job_id=job.id, step=step, phase=phase, name=k, value=float(v), time=t))
        job.metrics_offset = (job.metrics_offset or 0) + end
        return evaluated

    @_locked
    def ingest_all(self) -> None:
        """Ingest metrics of every job (also finished ones, to pick up their last lines)."""
        with self._writing() as s:
            for job in s.scalars(select(Job)):
                self._ingest(s, job)

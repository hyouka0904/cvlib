"""What the terminal interface shows: the queue, the measurements of a job and the state of the machine."""

from __future__ import annotations

import contextlib
import os
import re
import threading
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil

from cvlib import catalog
from cvlib.compare import Results
from cvlib.scheduler import Job, Metric, Scheduler, service
from cvlib.scheduler.gpu import gpu_status, is_server, process_info, taken_by_others
from cvlib.scheduler.scheduler import ACTIVE, FINAL, SchedulerConfig, detect_gpus
from cvlib.weights.download import cvlib_home

FILTERS = {"all": None, "active": (*ACTIVE, "queued", "paused"), "done": ("done",), "failed": ("failed", "cancelled")}
HISTORY = 400  # samples of a load history
MAX_POINTS = 4000  # of one curve kept in memory; older ones are thinned out
_ESCAPES = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


@dataclass
class JobRow:
    id: int
    name: str
    kind: str
    status: str
    priority: int
    gpus: int
    gpu_ids: list[int]
    progress: float | None
    metric: str  # name of the task's main metric
    value: float | None  # its best value so far


@dataclass
class GpuRow:
    index: int
    name: str
    util: float | None  # 0..1
    memory: tuple[float, float] | None  # bytes used, total
    temperature: float | None
    owner: str  # "job", "others", "reserved" or "free"
    who: str
    history: deque[float]


@dataclass
class System:
    cpu: float
    cores: int
    memory: tuple[float, float]
    disk: tuple[float, float] | None
    history: deque[float]


@dataclass
class Snapshot:
    service: dict[str, Any] | None
    jobs: list[JobRow]
    counts: dict[str, int]
    gpus: list[GpuRow]
    system: System


@dataclass
class RunView:
    """One job: its curves as ``(step, value)``, and the end of its log."""

    job: JobRow
    error: str = ""
    epoch: int | None = None
    epochs: int | None = None
    lr: float | None = None
    loss: list[tuple[float, float]] = field(default_factory=list)
    values: list[tuple[float, float]] = field(default_factory=list)
    best: float | None = None
    paper: float | None = None
    left: float | None = None  # seconds
    log: list[str] = field(default_factory=list)
    others: dict[str, list[tuple[float, float]]] = field(default_factory=dict)  # every other curve


def tail(path: Path, lines: int, size: int = 1 << 16) -> list[str]:
    """Last lines of a log without its escape codes; of a progress bar only the newest state."""
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            start = max(0, f.tell() - size)
            f.seek(start)
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    rows = [_ESCAPES.sub("", r.rstrip("\r").rsplit("\r", 1)[-1]).rstrip() for r in text.split("\n")]
    if start and len(rows) > 1:
        rows = rows[1:]  # it begins somewhere inside a line
    while rows and not rows[-1]:
        rows.pop()
    return rows[-lines:]


class _Curves:
    """Measurements of a job, read from the database piece by piece."""

    def __init__(self) -> None:
        self.after = 0
        self.points: dict[tuple[str, str], dict[int, float]] = {}
        self.marks: deque[tuple[float, float]] = deque(maxlen=60)  # (time, progress), for the remaining time
        self.epoch: float | None = None
        self.lr: float | None = None

    def add(self, rows: Iterable[Metric]) -> None:
        for m in rows:
            self.after = m.id
            if m.name == "epoch":
                self.epoch = m.value
            elif m.name == "progress":
                if self.marks and m.value < self.marks[-1][1]:
                    self.marks.clear()  # resumed from an older checkpoint
                self.marks.append((m.time, m.value))
            else:
                if m.name == "lr":
                    self.lr = m.value
                pts = self.points.setdefault((m.phase, m.name), {})
                pts[m.step] = m.value  # a resumed run logs some steps again: the last value counts
                if len(pts) > MAX_POINTS:
                    for k in sorted(pts)[1:-1:2]:
                        del pts[k]

    def series(self, phase: str, name: str) -> list[tuple[float, float]]:
        return sorted(self.points.get((phase, name), {}).items())

    def left(self, started: float | None) -> float | None:
        marks = [m for m in self.marks if started is None or m[0] >= started]
        if len(marks) < 2 or marks[-1][1] >= 1:
            return None
        dt, dp = marks[-1][0] - marks[0][0], marks[-1][1] - marks[0][1]
        return max(0.0, dt / dp * (1 - marks[-1][1])) if dp > 0 and dt > 0 else None


class Backend:
    def __init__(self, db: str | None = None) -> None:
        self.db = db
        self.sch = Scheduler(db, SchedulerConfig(gpus=[]))
        self.filter = "all"
        self.results = Results(self.sch)
        self._final: dict[Any, tuple[float | None, float | None]] = {}
        self._jobs: list[JobRow] = []
        self._counts: dict[str, int] = {}
        self._running: list[Job] = []
        self._seen: Any = None
        self._shown = ""
        self._watch: Any = None
        self._own_gpus: list[int] | None = None
        self._view: tuple[Any, RunView | None] | None = None
        self._lock = threading.Lock()
        self._curves: dict[int, _Curves] = {}
        self._gpu_history: dict[int, deque[float]] = {}
        self._cpu: deque[float] = deque(maxlen=HISTORY)
        psutil.cpu_percent(None)  # the first call has nothing to compare with

    # ------------------------------------------------------------------ catalogue
    def recipes(self) -> dict[str, Path]:
        """Recipe files by the short name to type; a user's recipe hides a built-in one of that name."""
        out = {}
        for rid, path in catalog._files("recipes"):
            out[rid.split("/recipes/", 1)[1].removesuffix(".yaml")] = path
        return out

    def recipe_path(self, name: str) -> Path | None:
        path = Path(name).expanduser()
        if path.suffix in (".yaml", ".yml") and path.is_file():
            return path.resolve()
        return self.recipes().get(name.removesuffix(".yaml"))

    # ------------------------------------------------------------------ refresh
    def refresh(self) -> Snapshot:
        info = service.status(self.db)
        if info and "gpus" in info:  # what a new job gets by default
            self.sch.cfg.gpus = list(info["gpus"] or [])
        elif self._own_gpus is None:  # nobody runs the queue yet
            self._own_gpus = self.sch.cfg.gpus = detect_gpus()
        version = self._version()
        if version is None or version != self._seen or self.filter != self._shown:
            self._jobs, self._counts = self._read_jobs(), self.sch.counts()
            self._running = self.sch.list(ACTIVE)
            self._seen, self._shown = version, self.filter
        return Snapshot(info, self._jobs, self._counts, self._gpus(info, self._running), self._system())

    def _version(self) -> Any:
        """A number that changes with the database, so an idle queue costs next to nothing (``None``: not SQLite)."""
        engine = self.sch.Session.kw["bind"]
        if engine.dialect.name != "sqlite":
            return None
        if self._watch is None:
            self._watch = engine.connect()
        value = self._watch.exec_driver_sql("PRAGMA data_version").scalar()
        self._watch.rollback()
        return value

    def close(self) -> None:
        if self._watch is not None:
            self._watch.close()
            self._watch = None

    def _read_jobs(self) -> list[JobRow]:
        """Running first, then those that wait in the order they will start, then the finished ones."""
        keep = FILTERS[self.filter]
        open_ = self.sch.list((*ACTIVE, "queued", "paused"), limit=2000) if self.filter in ("all", "active") else []
        order = {"queued": 1, "paused": 2}
        open_.sort(key=lambda j: (order.get(j.status, 0), -j.priority, j.id))
        final = [] if self.filter == "active" else self.sch.list(keep or FINAL, limit=1000)
        rows = []
        for j in open_:
            fresh = j.status == "queued" and not j.resume
            rows.append(self._row(j, None if fresh else self._progress(j), None if fresh else self.results.best(j)[0]))
        for j in final:  # their measurements do not change any more
            key = (j.id, j.status, j.finished_at)
            if key not in self._final:
                self._final[key] = (1.0 if j.status == "done" else self._progress(j), self.results.best(j)[0])
            rows.append(self._row(j, *self._final[key]))
        return rows

    def _progress(self, j: Job) -> float | None:
        return self.sch.latest([j.id], ("progress",)).get(j.id, {}).get("progress")

    def _row(self, j: Job, progress: float | None, value: float | None) -> JobRow:
        return JobRow(j.id, j.name, j.kind, j.status, j.priority, j.gpus, list(j.gpu_ids or []), progress,
                      self.results.recipe(j).get("metric", ""), value)

    def snapshots(self, task: str) -> list[dict[str, Any]]:
        """Frozen datasets that fit a task, newest first."""
        from cvlib.annotate import AnnotationStore

        store, out = AnnotationStore(self.db), []
        for p in store.list_projects():
            own = p.get("task") or "detect"
            if own != task and not (own == "detect" and task == "instance_seg"):
                continue
            for d in p["datasets"]:
                for s in store.get_dataset(d["id"]).get("snapshots") or []:
                    out.append({**s, "dataset": f"{p['name']}/{d['name']}",
                                "overrides": store.snapshot_overrides(s["id"])})
        return sorted(out, key=lambda s: -s["id"])

    def _gpus(self, info: dict[str, Any] | None, running: list[Job]) -> list[GpuRow]:
        by_gpu = {g: j for j in running for g in (j.gpu_ids or [])}
        reserved = set((info or {}).get("reserved") or [])
        out = []
        for g in gpu_status(max_age=0.9):
            util = None if g.get("util") is None else g["util"] / 100
            history = self._gpu_history.setdefault(g["index"], deque(maxlen=HISTORY))
            history.append(util or 0.0)
            owner, who = "free", ""
            if job := by_gpu.get(g["index"]):
                owner, who = "job", f"#{job.id} {job.name}"
            elif taken_by_others(g, SchedulerConfig.shared_gpu_mb or 0):
                infos = [process_info(p["pid"]) for p in g.get("processes") or []]
                users = sorted({i["user"] for i in infos if i and not is_server(i)})
                owner, who = "others", ", ".join(users)
            elif g["index"] in reserved:
                owner = "reserved"
            memory = None
            if g.get("memory_used") is not None and g.get("memory_total"):
                memory = (g["memory_used"] * 2**20, g["memory_total"] * 2**20)
            out.append(GpuRow(g["index"], g["name"], util, memory, g.get("temperature"), owner, who, history))
        return out

    def _system(self) -> System:
        cpu = psutil.cpu_percent(None) / 100
        self._cpu.append(cpu)
        vm = psutil.virtual_memory()
        try:
            d = psutil.disk_usage(str(cvlib_home()))
            disk = (float(d.used), float(d.used + d.free))  # what this user can fill, like `df`
        except OSError:
            disk = None
        return System(cpu, os.cpu_count() or 1, (float(vm.total - vm.available), float(vm.total)), disk, self._cpu)

    # ------------------------------------------------------------------ one job
    def curves_of(self, job: Job) -> _Curves:
        with self._lock:  # a page may ask while the display refreshes
            return self._read_curves(job)

    def _read_curves(self, job: Job) -> _Curves:
        c = self._curves.get(job.id)
        if c is None:
            c = self._curves[job.id] = _Curves()
            while len(self._curves) > 8:
                self._curves.pop(next(iter(self._curves)))
        while rows := self.sch.metrics(job.id, after_id=c.after, limit=20000):
            c.add(rows)
        return c

    def view(self, job_id: int) -> RunView | None:
        """:meth:`run_view`, read again only after something was written."""
        log = self.sch.cfg.runs_dir
        with contextlib.suppress(KeyError):
            log = Path(self.sch.get(job_id).work_dir) / "job.log"
        try:
            stat = (log.stat().st_size, log.stat().st_mtime_ns)
        except OSError:
            stat = (0, 0)
        key = (job_id, self._seen, stat)
        if self._seen is None or self._view is None or self._view[0] != key:
            self._view = (key, self.run_view(job_id, 12))
        return self._view[1]

    def log(self, job_id: int, lines: int = 5000) -> list[str]:
        return tail(Path(self.sch.get(job_id).work_dir) / "job.log", lines, 1 << 21)

    def metric_curve(self, job_id: int) -> list[tuple[float, float]]:
        """The main validation metric of a job."""
        j = self.sch.get(job_id)
        return self.curves_of(j).series("val", self.results.recipe(j).get("metric", ""))

    def run_view(self, job_id: int, log_lines: int = 200) -> RunView | None:
        try:
            j = self.sch.get(job_id)
        except KeyError:
            return None
        info, c = self.results.recipe(j), self.curves_of(j)
        progress = c.marks[-1][1] if c.marks else (1.0 if j.status == "done" else None)
        losses = [n for ph, n in c.points if ph == "train" and "loss" in n]
        loss = "loss" if "loss" in losses else losses[0] if losses else ""
        best = self.results.best(j)[0]
        return RunView(
            self._row(j, progress, best), j.error or "", int(c.epoch) if c.epoch is not None else None,
            info.get("epochs"), c.lr, c.series("train", loss), c.series("val", info.get("metric", "")), best,
            self.results.published(j), c.left(j.started_at) if j.status == "running" else None,
            tail(Path(j.work_dir) / "job.log", log_lines),
            {f"{n} ({ph})": c.series(ph, n) for ph, n in sorted(c.points)
             if (ph, n) not in (("train", loss), ("val", info.get("metric", "")))})

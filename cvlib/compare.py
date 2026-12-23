"""Several experiments side by side: what each measured, how large it is and what the paper reports."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from typing import Any

from sqlalchemy import func, select

from cvlib import catalog
from cvlib.core.config import load_recipe
from cvlib.scheduler import Job, Metric, Scheduler

PAPER_FILE = Path(__file__).resolve().parents[1] / "benchmarks" / "paper.yaml"
MODEL_KINDS = ("train", "eval", "bench", "predict", "export", "prelabel")
FIELDS = ("id", "name", "kind", "task", "recipe", "metric", "value", "paper", "epoch", "params", "gflops", "latency_ms",
          "dataset", "input", "status", "external")


class Results:
    """What the jobs of a queue measured. Keeps what it read of recipes; safe to use from one thread at a time."""

    def __init__(self, sch: Scheduler) -> None:
        self.sch = sch
        self._recipes: dict[Any, dict[str, Any]] = {}
        self._tasks: dict[str, dict[str, Any]] | None = None
        self._paper: dict[str, dict[str, Any]] | None = None

    @property
    def tasks(self) -> dict[str, dict[str, Any]]:
        if self._tasks is None:
            self._tasks = {t["name"]: t for t in catalog.task_list()}
        return self._tasks

    @property
    def paper(self) -> dict[str, dict[str, Any]]:
        """Published results by recipe name."""
        if self._paper is None:
            self._paper = {r["recipe"]: r for r in catalog.leaderboard(None, PAPER_FILE)}
        return self._paper

    def recipe(self, job: Job) -> dict[str, Any]:
        """``task``, ``metric``, ``better``, ``epochs``, ``dataset`` and ``input`` of a job's recipe; empty when it
        cannot be read."""
        if job.kind == "external":
            return self._external(job)
        if job.kind not in MODEL_KINDS:
            return {}
        # the jobs of a sweep differ in values that do not matter here
        used = tuple(o for o in job.overrides or [] if o.startswith(("model", "schedule", "data")))
        key = (job.recipe, used)
        if key not in self._recipes:
            info: dict[str, Any] = {}
            try:
                r = load_recipe(job.recipe, list(used))
                task = catalog._graph_task(Path(job.recipe), r.get("model"))
                t = self.tasks.get(task or "", {})
                epochs = (r.get("schedule") or {}).get("epochs")
                data = r.get("data") or {}
                val = (data.get("val") or {}).get("ann_file")
                info = {"task": task, "metric": t.get("metric", ""), "better": t.get("better", "higher"),
                        "epochs": epochs if isinstance(epochs, int) else None,
                        "dataset": str(val) if val else None, "input": data.get("img_size")}
            except Exception:  # noqa: BLE001  (a moved or broken recipe must not stop a display)
                info = {}
            self._recipes[key] = info
        return self._recipes[key]

    def _external(self, job: Job) -> dict[str, Any]:
        """The same of an external model, whose recipe is a description (:mod:`cvlib.external`)."""
        key = (job.recipe, tuple(job.overrides or []), job.status)
        if key not in self._recipes:
            from cvlib.external import ExternalError, load_spec

            try:
                spec = load_spec(job.recipe, job.overrides)
                rec = self.result(job)
                self._recipes[key] = {
                    "task": spec.task, "metric": rec.get("metric") or spec.metric, "better": "higher", "epochs": None,
                    "dataset": spec.data.ann_file or spec.data.root, "input": (rec.get("size") or {}).get("input")}
            except (ExternalError, ValueError):
                self._recipes[key] = {}
        return self._recipes[key]

    @staticmethod
    def result(job: Job) -> dict[str, Any]:
        """The record an evaluation or a speed measurement wrote."""
        try:
            data = json.loads((Path(job.work_dir) / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def best(self, job: Job) -> tuple[float | None, int | None]:
        """Best value of the task's main metric, and the training step it was measured at."""
        info = self.recipe(job)
        metric = info.get("metric")
        if not metric:
            return None, None
        if job.kind in ("eval", "external"):
            value = (self.result(job).get("metrics") or {}).get(metric)
            return (float(value) if isinstance(value, int | float) and math.isfinite(value) else None), None
        if job.kind != "train":
            return None, None
        order = Metric.value.asc() if info["better"] == "lower" else Metric.value.desc()
        with self.sch.Session() as s:
            row = s.execute(select(Metric.value, Metric.step).where(
                Metric.job_id == job.id, Metric.name == metric, Metric.phase == "val").order_by(order, Metric.step)
                .limit(1)).first()
        return (row[0], row[1]) if row else (None, None)

    def published(self, job: Job) -> float | None:
        """The paper's number for a built-in recipe, in the unit of the metric (0.405, not 40.5)."""
        if job.kind == "external" or not (catalog.config_id(Path(job.recipe)) or "").startswith("builtin/"):
            return None
        row = self.paper.get(Path(job.recipe).stem)
        if not row or row["metric"] != self.recipe(job).get("metric"):
            return None
        return float(row["published"]) / 100

    def rows(self, ids: list[int]) -> list[dict[str, Any]]:
        """One row per job (``KeyError``: no such job). Size and speed come from the newest finished measurement of the
        same recipe with the same settings."""
        benches = self.sch.list(("done",), limit=1000, kind="bench")
        out = []
        for i in ids:
            j = self.sch.get(i)
            info = self.recipe(j)
            value, step = self.best(j)
            model = self._model_settings(j)
            own = [j] if j.kind == "bench" else [b for b in benches if self._model_settings(b) == model]
            record = next((r for b in own if (r := self.result(b))), {})
            size, speed = record.get("size") or {}, record.get("speed") or {}
            if j.kind == "external":
                size, speed = self.result(j).get("size") or {}, self.result(j).get("speed") or {}
            elif not size:
                size = self.result(j).get("size") or {}
            dataset = info.get("dataset")
            out.append({
                "id": j.id, "name": j.name, "kind": j.kind, "status": j.status, "recipe": Path(j.recipe).stem,
                "task": info.get("task"), "metric": info.get("metric"), "better": info.get("better", "higher"),
                "value": value, "epoch": self._epoch_at(j, step), "paper": self.published(j),
                "params": size.get("params"), "gflops": size.get("gflops"), "latency_ms": speed.get("latency_ms"),
                "device": speed.get("device"), "dataset": dataset, "input": info.get("input"),
                "external": j.kind == "external",
            })
        return out

    @staticmethod
    def _model_settings(job: Job) -> tuple[str, tuple[str, ...]]:
        """What decides size and speed: the recipe and the overrides that change the network or its input."""
        return job.recipe, tuple(sorted(o for o in job.overrides or [] if o.startswith(
            ("model", "scale", "num_classes", "num_keypoints", "data.img_size", "input"))))

    def _epoch_at(self, job: Job, step: int | None) -> int | None:
        if step is None:
            return None
        with self.sch.Session() as s:
            v = s.scalar(select(func.max(Metric.value)).where(
                Metric.job_id == job.id, Metric.name == "epoch", Metric.step <= step))
        return None if v is None else int(v)


def markdown_table(rows: list[dict[str, Any]], fields: tuple[str, ...] = FIELDS) -> str:
    def cell(v: Any) -> str:
        text = "" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v)
        return text.replace("|", "\\|").replace("\n", " ")

    head = f"| {' | '.join(fields)} |\n|{'---|' * len(fields)}\n"
    return head + "".join(f"| {' | '.join(cell(r.get(f)) for f in fields)} |\n" for r in rows)


def csv_table(rows: list[dict[str, Any]], fields: tuple[str, ...] = FIELDS) -> str:
    out = io.StringIO()
    w = csv.DictWriter(out, fields, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def write_table(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write Markdown, or CSV when the name ends in ``.csv``."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(csv_table(rows) if path.suffix.lower() == ".csv" else markdown_table(rows), encoding="utf-8")
    return path

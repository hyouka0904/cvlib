"""Several experiments side by side: what each measured, how large it is and what the paper reports."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import func, select

from cvlib import catalog
from cvlib.core.config import load_recipe
from cvlib.home import share_dir
from cvlib.scheduler import Job, Metric, Scheduler

PAPER_FILE = share_dir() / "benchmarks" / "paper.yaml"
MODEL_KINDS = ("train", "eval", "bench", "predict", "export", "prelabel")
HASH_LIMIT = 200 << 20  # larger annotation files are told apart by name and size
IMAGE_ENDS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


DATA_KEYS = ("ann_file", "root", "ann_dir", "mask_dir", "depth_dir", "img_dir", "scene",
             "shape")  # what names the data, best first


@dataclass
class DataId:
    name: str
    label: str  # with the folder it is in, for people
    key: str | None  # the same key: the same data; None: not known
    images: int | None = None
    changed: float | None = None  # when the file was last written


def _scene_id(which: str, split: str) -> DataId:
    """A snapshot is known by its hash, wherever it lies; a scene that may still change is known by nothing."""
    from cvlib.home import cvlib_home

    p = Path(which)
    if p.suffix != ".json":
        p = (p if p.is_dir() else cvlib_home() / "scenes" / which) / "scene.json"
    file, label = p, p.parent.name
    if "snapshots" in file.parts:
        label = f"{file.parts[-4]}/{label}" if len(file.parts) > 3 else label
    try:
        d = json.loads(file.read_text(encoding="utf-8"))
        n = sum(v["split"] == split for v in d["views"])
        return DataId(file.parent.name, label, f"scene {d['hash']} {split}" if d.get("hash") else None, n)
    except (OSError, ValueError, KeyError, TypeError):
        return DataId(file.parent.name, label, None)


_ids: dict[tuple[str, str, int, int], DataId] = {}


def data_id(data: Any) -> DataId | None:
    """Identity of the data a recipe section (``data.val``) names: the content of a JSON annotation file, else the place
    of the file or folder with everything that selects a part of it."""
    if not isinstance(data, dict) or not (which := next((k for k in DATA_KEYS if data.get(k)), None)):
        return None
    if which == "scene":
        return _scene_id(str(data[which]), str(data.get("split") or "test"))
    p = Path(str(data[which]))
    own = which == "ann_file" and p.suffix.lower() == ".json"  # names its images and holds their labels
    skip = {which, "classes", *(("img_dir", "root") if own else ())}
    rest = json.dumps({k: v for k, v in sorted(data.items()) if k not in skip and v is not None}, default=str)
    rest = "" if rest == "{}" else f" {rest}"
    name, label = p.stem if which == "ann_file" else p.name, "/".join(p.parts[-2:]).lstrip("/")
    try:
        st = p.stat()
    except (OSError, ValueError):
        return DataId(name, label, None)
    at = (str(p), rest, st.st_mtime_ns, st.st_size)
    if at not in _ids:
        place, changed = f"{p.resolve()}{rest}", None if p.is_dir() else st.st_mtime
        if p.is_dir():
            # images/ and masks/ side by side: every image has a mask
            folder = p / "images" if (p / "images").is_dir() and (p / "masks").is_dir() else p
            n = sum(f.lower().endswith(IMAGE_ENDS) for _, _, files in os.walk(folder) for f in files)
            _ids[at] = DataId(name, label, f"folder {place}", n if which == "root" and n else None)
        elif st.st_size > HASH_LIMIT:
            _ids[at] = DataId(name, label, f"file {p.name} {st.st_size}{rest}", None, changed)
        else:
            raw, n = p.read_bytes(), None
            key = hashlib.sha256(raw).hexdigest() + rest
            if own:
                try:
                    content = json.loads(raw)
                    images = content.get("images") if isinstance(content, dict) else None
                    n = len(images) if isinstance(images, list) else None
                except ValueError:
                    pass
            else:
                key += f" {p.resolve().parent}"
            _ids[at] = DataId(name, label, key, n, changed)
    return _ids[at]


def number(v: Any) -> float | None:
    """A finite number, else ``None``."""
    ok = isinstance(v, int | float) and not isinstance(v, bool) and -1e18 < v < 1e18
    return v if ok else None


def clean_record(data: Any) -> dict[str, Any]:
    """A result record without the entries that have the wrong type: the file may come from another program."""
    if not isinstance(data, dict):
        return {}
    out = dict(data)

    def keep(part: dict[str, Any], names: tuple[str, ...], test: Any) -> None:
        for k in names:
            if part.get(k) is not None and not test(part[k]):
                del part[k]

    def side(v: Any) -> bool:
        return number(v) is not None or isinstance(v, str) or (
            isinstance(v, list) and len(v) == 2 and all(number(x) is not None for x in v))

    def is_number(v: Any) -> bool:
        return number(v) is not None

    parts = ("metrics", "size", "speed", "external", "errors", "own_metrics")
    keep(out, parts, lambda v: isinstance(v, dict))
    out.update({k: dict(out[k]) for k in parts if out.get(k)})
    keep(out, ("weights", "protocol", "dataset", "data_sha256", "metric", "data_code", "measured"),
         lambda v: isinstance(v, str))
    keep(out.get("own_metrics") or {}, tuple(out.get("own_metrics") or ()), lambda v: isinstance(v, dict))
    keep(out, ("images",), lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 0)
    size, speed, ext = (out.get(k) or {} for k in ("size", "speed", "external"))
    keep(ext, ("from",), lambda v: isinstance(v, str))
    keep(ext, ("info",), lambda v: isinstance(v, dict))
    info = ext["info"] = dict(ext.get("info") or {})
    for part in (size, speed, info):
        keep(part, ("params", "gflops", "latency_ms"), is_number)
        keep(part, ("input", "size"), side)
        keep(part, ("device", "dtype", "runtime", "source", "training", "notes", "hardware"),
             lambda v: isinstance(v, str))
    dap = (out.get("errors") or {}).get("dap")
    if out.get("errors") is not None:
        out["errors"]["dap"] = {k: v for k, v in dap.items() if is_number(v)} if isinstance(dap, dict) else None
    return out


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def published_weights(recipe: str, paper_file: Path | None = None) -> str | None:
    """The name of the weights published for a recipe."""
    models = catalog.published(paper_file or PAPER_FILE)
    return next((m["weights"] for m in models if m["recipe"] == recipe and m.get("weights")), None)


class Results:
    """What the jobs of a queue measured. Keeps what it read of recipes; safe to use from one thread at a time."""

    def __init__(self, sch: Scheduler, paper_file: Path | None = None, results_dir: Path | None = None) -> None:
        self.sch = sch
        self.paper_file = paper_file or PAPER_FILE
        self.results_dir = results_dir or PAPER_FILE.parent / "results"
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
            self._paper = {r["recipe"]: r for r in catalog.leaderboard(self.results_dir, self.paper_file)}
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
                task = catalog.recipe_task_name(Path(job.recipe), r)
                t = self.tasks.get(task or "", {})
                epochs = (r.get("schedule") or {}).get("epochs")
                data = r.get("data") or {}
                val = data.get("val")
                val = val if isinstance(val, dict) else {}
                info = {"task": task, "experiment": r.get("experiment"), "metric": t.get("metric", ""),
                        "better": t.get("better", "higher"),
                        "epochs": epochs if isinstance(epochs, int) else None,
                        "dataset": next((str(val[k]) for k in DATA_KEYS if val.get(k)), None), "val": val,
                        "input": data.get("img_size") or data.get("input_size")}
            except Exception:  # noqa: BLE001  (a moved or broken recipe must not stop a display)
                info = {}
            self._recipes[key] = info
        info = self._recipes[key]
        return {**info, **self._own(job)} if info.get("task") == "own" else info

    def _own(self, job: Job) -> dict[str, Any]:
        """Main metric of an own experiment, which its class names: known once the job has begun."""
        if job.kind == "eval":
            rec = self.result(job)
            info = (rec.get("own_metrics") or {}).get(rec.get("metric")) or {}
            return {"metric": rec.get("metric") or "", "better": info.get("better", "higher")}
        said = _read(Path(job.work_dir) / "run_info.json").get("metrics")
        metric = next(iter(said), "") if isinstance(said, dict) else ""
        return {"metric": metric, "better": "lower" if metric and said[metric] == "lower" else "higher"}

    def measured_by(self, job: Job, metric: str | None) -> dict[str, str | None]:
        """``{"code", "data"}``: what identifies the user's own code behind ``metric`` and behind the data of an own
        experiment; empty for a metric of cvlib."""
        if job.kind == "train":
            report = _read(Path(job.work_dir) / "report.json")
            infos = report.get("metric_info")
        else:
            report = self.result(job)
            infos = report.get("own_metrics")
        info = infos.get(metric) if isinstance(infos, dict) and metric else None
        out: dict[str, str | None] = {}
        if isinstance(info, dict) and "code" in info:
            out["code"] = str(info["code"]) if info["code"] else None
        if isinstance(report.get("data_code"), str):
            out["data"] = report["data_code"]
        return out

    def _external(self, job: Job) -> dict[str, Any]:
        """The same of an external model, whose recipe is a description (:mod:`cvlib.external`)."""
        key = (job.recipe, tuple(job.overrides or []), job.status)
        if key not in self._recipes:
            from cvlib.external import load_spec

            try:
                spec = load_spec(job.recipe, job.overrides)
                rec = self.result(job)
                self._recipes[key] = {
                    "task": spec.task, "metric": rec.get("metric") or spec.metric, "better": "higher", "epochs": None,
                    "dataset": spec.data.ann_file or spec.data.root,
                    "val": spec.data.model_dump(exclude_none=True), "input": (rec.get("size") or {}).get("input")}
            except Exception:  # noqa: BLE001  (as in recipe)
                self._recipes[key] = {}
        return self._recipes[key]

    @staticmethod
    def result(job: Job) -> dict[str, Any]:
        """The record an evaluation or a speed measurement wrote."""
        try:
            data = json.loads((Path(job.work_dir) / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return clean_record(data)

    def best(self, job: Job) -> tuple[float | None, int | None]:
        """Best value of the task's main metric, and the training step it was measured at."""
        info = self.recipe(job)
        metric = info.get("metric")
        if not metric:
            return None, None
        if job.kind in ("eval", "external"):
            return number((self.result(job).get("metrics") or {}).get(metric)), None
        if job.kind != "train":
            return None, None
        order = Metric.value.asc() if info["better"] == "lower" else Metric.value.desc()
        with self.sch.Session() as s:
            row = s.execute(select(Metric.value, Metric.step).where(
                Metric.job_id == job.id, Metric.name == metric, Metric.phase == "val").order_by(order, Metric.step)
                .limit(1)).first()
        return (row[0], row[1]) if row else (None, None)

    def paper_row(self, job: Job) -> dict[str, Any] | None:
        """The published model a job runs: a built-in recipe whose network and input are unchanged."""
        if job.kind == "external" or not (catalog.config_id(Path(job.recipe)) or "").startswith("builtin/"):
            return None
        return None if self._model_settings(job)[1] else self.paper.get(Path(job.recipe).stem)

    def published(self, job: Job) -> float | None:
        """The paper's number, in the unit of the metric (0.405, not 40.5), for a job on the paper's data."""
        row, info = self.paper_row(job), self.recipe(job)
        d = data_id(info.get("val"))
        if not row or not d or not self.protocol(row["task"], info.get("metric"), d.name, d.images, None):
            return None
        return float(row["published"]) / 100

    def protocol(self, task: str | None, metric: str | None, dataset: str, images: int | None, kind: str | None
                 ) -> dict[str, Any] | None:
        """A published model that was measured like this: the same metric on the whole of the same data."""
        for p in self.paper.values():
            how = (p["task"], p["metric"], p["dataset"], p["protocol"])
            if how == (task, metric, dataset, kind) and p["comparable"]:
                # without the files only a name of its own says which data it is
                if images == p["images"] or (images is None and dataset != "val"):
                    return p
        return None

    def rows(self, ids: list[int]) -> list[dict[str, Any]]:
        """One row per job (``KeyError``: no such job). Size and speed come from the newest finished measurement of the
        same recipe with the same settings."""
        # measured with a size of its own, a speed belongs to no other job
        benches = [b for b in self.sch.list(("done",), limit=1000, kind="bench")
                   if "--size" not in (b.extra_args or [])]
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
                "device": speed.get("device"), "speed": speed, "dataset": dataset, "input": info.get("input"),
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

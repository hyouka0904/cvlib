"""External models as jobs of the scheduler, and the evaluation data a form can offer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from cvlib.external.spec import TASKS, ExternalSpec, load_spec, save_spec

DATA_KEYS = ("ann_file", "img_dir", "mask_dir", "root", "scene", "shape")


def queue(sch: Any, spec: ExternalSpec, limit: int | None = None, gpus: int | None = None,
          priority: int | None = None) -> Any:
    """Keep the description under ``$CVLIB_HOME/external`` and queue its evaluation."""
    from cvlib.home import cvlib_home

    if spec.task == "novel_view":  # the job must score the photos and the split of today
        from cvlib.scene import SceneError
        from cvlib.scene.evaluate import frozen

        try:
            spec.data.scene = str(frozen(spec.data.scene or "").file)
        except SceneError as e:
            from cvlib.external import ExternalError

            raise ExternalError(str(e)) from None
    path = save_spec(spec, cvlib_home() / "external")
    try:
        return sch.add(path, kind="external", name=spec.name, gpus=gpus, priority=priority,
                       extra_args=["--limit", str(limit)] if limit else [])
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def check_job(recipe: str, overrides: list[str] | None, extra_args: list[str] | None) -> ExternalSpec:
    """What a queued job is checked for."""
    from cvlib.external import ExternalError
    from cvlib.external.run import check

    spec = load_spec(recipe, overrides)
    if spec.predictions and any(a.startswith("--limit") for a in extra_args or []):
        raise ExternalError("a limit works for an ONNX model; predictions are always scored on the whole set")
    check(spec)
    return spec


def gpu_possible() -> bool:
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return "CUDAExecutionProvider" in ort.get_available_providers()


def data_sets(session: sessionmaker) -> list[dict[str, Any]]:
    """Evaluation data on this machine: the snapshots of own data sets, then the validation sets of the recipes that
    are here. ``[{label, task, data, source}]``"""
    from cvlib import catalog
    from cvlib.annotate.db import Dataset, Project, Snapshot
    from cvlib.core.config import load_recipe

    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(label: str, task: str | None, data: dict[str, Any], source: str) -> None:
        data = {k: str(data[k]) for k in DATA_KEYS if data.get(k)}
        key = json.dumps([task, data], sort_keys=True)
        if task in TASKS and key not in seen and all(Path(p).exists() for p in data.values()):
            seen.add(key)
            out.append({"label": label, "task": task, "data": data, "source": source})

    with session() as s:
        rows = s.execute(select(Snapshot, Dataset.name, Project.task).join(Dataset, Snapshot.dataset_id == Dataset.id)
                         .join(Project, Dataset.project_id == Project.id).order_by(Snapshot.id.desc())).all()
    for snap, name, task in rows:
        for part in ("test", "val"):
            data = {"ann_file": (Path(snap.path) / f"{part}.json").as_posix(), "img_dir": "/"}
            if (snap.counts or {}).get(part, part == "val"):
                tasks = ("detect", "instance_seg") if task in ("detect", "instance_seg") else (task,)
                for t in tasks:
                    add(f"{name} / {snap.name}" + (" (test)" if part == "test" else ""), t, data, "snapshot")
    from cvlib.scene.scene import list_scenes

    for scene in list_scenes():
        for snap in reversed(scene["snapshots"]):
            add(f"{scene['name']} / {snap['name']}", "novel_view", {"scene": snap["file"]}, "snapshot")
    for _, path in catalog._files("recipes"):
        try:
            recipe = load_recipe(path)
            val = (recipe.get("data") or {}).get("val")
        except Exception:  # noqa: BLE001  (a broken recipe offers nothing)
            continue
        if isinstance(val, dict) and val:
            where = Path(str(val.get("ann_file") or val.get("root") or ""))
            add(f"{where.parent.name}/{where.name}", catalog.recipe_task_name(path, recipe), val, "recipe")
    return out

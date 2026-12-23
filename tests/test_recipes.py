"""Every shipped recipe parses and its model graph resolves."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from cvlib.api import graph_spec_from_recipe
from cvlib.core.config import load_recipe
from cvlib.core.registry import CRITERIA, POSTPROCESS
from cvlib.engine.base import build_optimizer
from cvlib.graph.validate import resolve
from cvlib.kits import kit_class
from cvlib.tasks import check_compatibility, recipe_task
from cvlib.weights.download import SOURCES

RECIPES = sorted((Path(__file__).resolve().parents[1] / "configs" / "recipes").glob("*.yaml"))


@pytest.mark.parametrize("path", RECIPES, ids=lambda p: p.stem)
def test_recipe_resolves(path):
    recipe = load_recipe(path)
    resolve(graph_spec_from_recipe(recipe))
    task = recipe_task(recipe)
    if task.kit:
        kit = kit_class(task.kit)  # registers the task's criterion
        assert kit.task == task.name and kit.best in kit.metric_info
        assert (recipe.get("criterion") or {}).get("type") in (CRITERIA.names() if kit.trains else [None])
        assert "postprocess" not in recipe and check_compatibility(task, recipe) == []
    else:
        assert recipe["criterion"]["type"] in CRITERIA.names()
        assert recipe["postprocess"]["type"] in POSTPROCESS.names()
    optim = {k: v for k, v in (recipe.get("optim") or {}).items() if k != "group_lr_mult"}  # names nodes of the graph
    build_optimizer(torch.nn.Linear(2, 2), optim, 1)
    src = (recipe.get("pretrained") or {}).get("source")
    assert src is None or src in SOURCES


def test_checked_types_are_the_ones_that_can_be_built():
    import torch

    from cvlib.engine.base import build_lr_schedule, build_optimizer
    from cvlib.tasks import OPTIMIZERS, SCHEDULES

    for t in OPTIMIZERS:
        assert type(build_optimizer(torch.nn.Linear(2, 2), {"type": t}, 1)).__name__ == t
    for t in SCHEDULES:
        assert build_lr_schedule({"type": t}, 0.1, 10, 5, 0)(20) > 0

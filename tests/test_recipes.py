"""Every shipped recipe parses and its model graph resolves."""

from __future__ import annotations

from pathlib import Path

import pytest

from cvlib.api import graph_spec_from_recipe
from cvlib.core.config import load_recipe
from cvlib.core.registry import CRITERIA, POSTPROCESS
from cvlib.graph.validate import resolve
from cvlib.weights.download import SOURCES

RECIPES = sorted((Path(__file__).resolve().parents[1] / "configs" / "recipes").glob("*.yaml"))


@pytest.mark.parametrize("path", RECIPES, ids=lambda p: p.stem)
def test_recipe_resolves(path):
    recipe = load_recipe(path)
    resolve(graph_spec_from_recipe(recipe))
    assert recipe["criterion"]["type"] in CRITERIA.names()
    assert recipe["postprocess"]["type"] in POSTPROCESS.names()
    src = (recipe.get("pretrained") or {}).get("source")
    assert src is None or src in SOURCES

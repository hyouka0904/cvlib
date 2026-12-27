"""High-level helpers that turn a recipe into ready-to-use objects."""

from __future__ import annotations

from typing import Any

import cvlib.modules  # noqa: F401  (register components)
from cvlib.core.config import recipe_model
from cvlib.custom.sources import is_own
from cvlib.detectors import Detector, build_detector
from cvlib.graph.spec import GraphSpec, load_graph_spec
from cvlib.weights.convert import LoadReport, convert_state_dict, load_into, read_state_dict
from cvlib.weights.download import SOURCES, fetch


def graph_spec_from_recipe(recipe: dict[str, Any]) -> GraphSpec:
    spec = load_graph_spec(recipe_model(recipe)).with_scale(recipe.get("scale")).with_code(recipe.get("_code"))
    head = recipe.get("head_node") or spec.outputs[0]  # the graph's output node is its head by default
    kpt_head = any(n.id == head and (n.type in ("KeypointHead", "DeconvKeypointHead")
                                     or (spec.task == "keypoint" and is_own(n.type))) for n in spec.nodes)
    if recipe.get("num_classes") is not None and not kpt_head and spec.task != "retrieval":
        # (a keypoint model has one class and an embedding none: neither has a class head)
        spec = spec.override_args({head: {"num_classes": int(recipe["num_classes"])}})
    embeds = [n.id for n in spec.nodes if n.type == "SkeletonEmbed"]  # action models: their input layer
    if recipe.get("num_keypoints") is not None and embeds:
        spec = spec.override_args({n: {"num_keypoints": int(recipe["num_keypoints"])} for n in embeds})
    if recipe.get("num_keypoints") is not None and kpt_head:  # one heatmap per skeleton keypoint (a detector
        spec = spec.override_args({head: {"num_keypoints": int(recipe["num_keypoints"])}})  # on a keypoint snapshot
        # ignores it)
    if recipe.get("graph_overrides"):
        spec = spec.override_args(recipe["graph_overrides"])
    return spec


def detector_from_recipe(recipe: dict[str, Any], with_criterion: bool = True) -> Detector:
    return build_detector(graph_spec_from_recipe(recipe), recipe, with_criterion=with_criterion)


def load_pretrained(detector: Detector, cfg: str | dict[str, Any]) -> LoadReport:
    """Load weights described by ``cfg``.

    * ``"yolox_s"`` or ``{"source": "yolox_s"}``: an official checkpoint from
      :data:`cvlib.weights.download.SOURCES` (downloaded and converted).
    * ``{"path": ..., "converter": ...}``: a local official checkpoint.
    * ``{"path": ...}``: a cvlib checkpoint.
    """
    if isinstance(cfg, str):
        cfg = {"source": cfg}
    if "source" in cfg:
        src = SOURCES[cfg["source"]]
        sd = convert_state_dict(fetch(src.name), src.converter)
    elif cfg.get("converter"):
        sd = convert_state_dict(cfg["path"], cfg["converter"])
    else:
        sd = read_state_dict(cfg["path"])
        sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
    report = load_into(detector.model, sd)
    if not report.loaded:  # going on would use random weights without a word
        raise ValueError(f"the weights {cfg.get('source') or cfg['path']} do not belong to this model: none of their "
                         f"{len(sd)} tensors fits ({report.summary()})")
    return report

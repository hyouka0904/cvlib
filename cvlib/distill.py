"""Knowledge distillation: a small model (the student) learns from a trained large one (the teacher).

.. code-block:: yaml

    distill:
      teacher: {recipe: runs/big/recipe.yaml, path: runs/big/best.pt}   # or {recipe: ..., source: dinov2_vits14}
      output: 1.0                                  # weight of matching the teacher's output; 0: do not
      temperature: 4                               # softens class probabilities
      nodes:                                       # and what nodes inside the two models give
        - {student: res5, teacher: norm, weight: 1.0}

The terms are added to the recipe's criterion (or its ``losses``). The teacher sees the same augmented pictures, never
changes, and is no part of the student: neither its checkpoints nor its number of parameters hold it.

An own experiment uses :class:`Teacher`, :func:`soft_targets` and :class:`FeatureMatch` in its ``training_step``.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["DistillError", "FeatureMatch", "Teacher", "soft_targets"]

SETTINGS = ("teacher", "output", "temperature", "nodes")
NODE_SETTINGS = ("student", "teacher", "weight", "how")
HOW = ("mse", "cosine")
SOFTMAX = ("classify", "semantic_seg", "action", "video", "interaction")  # tasks whose output is one class of several
SIGMOID = ("multilabel",)
PLAIN = ("depth", "retrieval", "keypoint", "pose3d")  # one tensor of numbers


class DistillError(ValueError):
    """A ``distill`` section that cannot be used."""


# ---------------------------------------------------------------------------- the recipe
@dataclasses.dataclass
class NodePair:
    student: str
    teacher: str
    weight: float = 1.0
    how: str = "mse"


@dataclasses.dataclass
class Settings:
    teacher: dict[str, Any]
    output: float = 1.0
    temperature: float = 4.0
    nodes: list[NodePair] = dataclasses.field(default_factory=list)


def _number(name: str, v: Any, low: float = 0.0) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v < math.inf:
        raise DistillError(f"distill: {name} is a number of at least {low:g}, not {v!r}")
    return float(v)


def settings(recipe: dict[str, Any]) -> Settings | None:
    given = recipe.get("distill")
    if not given:
        return None
    example = "distill: {teacher: {recipe: big.yaml, path: best.pt}}"
    if not isinstance(given, dict):
        raise DistillError(f"distill is a section with settings of its own, for example  {example}, not {given!r}")
    if unknown := [k for k in given if k not in SETTINGS]:
        raise DistillError(f"distill has no setting '{unknown[0]}' (it has {', '.join(SETTINGS)})")
    teacher = given.get("teacher")
    if not isinstance(teacher, dict) or not isinstance(teacher.get("recipe"), str) or not (
            teacher.get("path") or teacher.get("source")):
        raise DistillError(f"distill.teacher names a recipe and its weights, for example  {example}")
    if unknown := [k for k in teacher if k not in ("recipe", "path", "source", "converter")]:
        raise DistillError(f"distill.teacher has no setting '{unknown[0]}'")
    pairs = []
    listed = given.get("nodes") or []
    if not isinstance(listed, list):
        raise DistillError("distill.nodes is a list, for example  nodes: [{student: res5, teacher: res5}]")
    for e in listed:
        if not isinstance(e, dict) or not isinstance(e.get("student"), str) or not isinstance(e.get("teacher"), str):
            raise DistillError(f"an entry of distill.nodes is {{student: <node>, teacher: <node>}}, not {e!r}")
        if unknown := [k for k in e if k not in NODE_SETTINGS]:
            raise DistillError(f"distill.nodes has no setting '{unknown[0]}' (it has {', '.join(NODE_SETTINGS)})")
        if e.get("how", "mse") not in HOW:
            raise DistillError(f"distill.nodes: how is one of {', '.join(HOW)}, not {e['how']!r}")
        pair = NodePair(e["student"], e["teacher"], _number("weight", e.get("weight", 1.0)), e.get("how", "mse"))
        if pair.weight:
            pairs.append(pair)
    out = Settings(teacher, _number("output", given.get("output", 1.0)),
                   _number("temperature", given.get("temperature", 4.0), 1e-3), pairs)
    return out if out.output or out.nodes else None


def check(recipe: dict[str, Any], task: Any, nodes: set[str]) -> list[str]:
    """What is wrong with the ``distill`` section of a model graph with ``nodes``."""
    from cvlib.api import graph_spec_from_recipe
    from cvlib.custom.snapshot import check_kinds, own_types
    from cvlib.engine.predictor import weights_spec
    from cvlib.weights.convert import CONVERTERS
    from cvlib.weights.download import SOURCES

    try:
        cfg = settings(recipe)
        if cfg is None:
            return []
        if task.name in ("vos", "anomaly"):
            raise DistillError(f"distill does not work for {task.label.lower()} models")
        t = cfg.teacher
        if t.get("source") and t["source"] not in SOURCES:
            raise DistillError(f"distill.teacher: there are no published weights called '{t['source']}'")
        if t.get("converter") and t["converter"] not in CONVERTERS:
            raise DistillError(f"distill.teacher: unknown converter '{t['converter']}'")
        for what in ("recipe", "path"):
            if t.get(what) and not Path(weights_spec(str(t[what])).get("path", t[what])).is_file():
                raise DistillError(f"distill.teacher: no file {t[what]}")
        theirs = _teacher_recipe(t)
        spec = graph_spec_from_recipe(theirs)
        if wrong := check_kinds(own_types(spec), theirs.get("_code")):
            return [f"distill.teacher: {w}" for w in wrong]
    except (OSError, ValueError, KeyError) as e:
        return [str(e)]
    errors = []
    if cfg.output and spec.task != task.name:
        errors.append(f"the teacher is a {spec.task} model, the student a {task.name} model: their outputs say "
                      "different things; set distill.output to 0 and match nodes")
    of_teacher = {n.id for n in spec.nodes}
    for pair in cfg.nodes:
        for who, name, there in (("student", pair.student, nodes), ("teacher", pair.teacher, of_teacher)):
            if name not in there:
                errors.append(f"distill.nodes: the {who} has no node '{name}' (its nodes: "
                              f"{', '.join(sorted(there))})")
    return errors


def _teacher_recipe(teacher: dict[str, Any]) -> dict[str, Any]:
    from cvlib.core.config import load_recipe

    recipe = load_recipe(teacher["recipe"], None, teacher.get("path"))
    if recipe.get("experiment") or not recipe.get("model"):
        raise DistillError("the teacher has to be a model graph: an own experiment can be a teacher only in the code "
                           "of another one")
    return recipe


# ---------------------------------------------------------------------------- the teacher
class Teacher:
    """A trained model that only answers. It is deliberately no ``nn.Module``: assigned to an attribute of one it stays
    out of its parameters, its checkpoints and its moving average.

    ``teacher(images)`` takes pictures ``[B, 3, H, W]``, BGR from 0 to 255 as cvlib's loaders give them, and returns the
    model's output; what its ``nodes`` gave is then in ``teacher.nodes[name]``."""

    def __init__(self, recipe: str | Path, path: str | Path | None = None, source: str | None = None,
                 converter: str | None = None, nodes: tuple[str, ...] | list[str] = (), output: bool = True) -> None:
        from cvlib.api import detector_from_recipe, load_pretrained
        from cvlib.engine.predictor import resolve_classes

        cfg = {"source": source} if source else {"path": str(path), **({"converter": converter} if converter else {})}
        given = _teacher_recipe({"recipe": str(recipe), **cfg})
        name = Path(str(recipe)).name
        if path and not converter:
            resolve_classes(given, str(path))  # a run's recipe may leave their number to its data
        self.model = detector_from_recipe(given, with_criterion=False)
        report = load_pretrained(self.model, cfg)
        needed = self._upstream(set(nodes) | (set(self.model.model.output_ids) if output else set()))
        missing = [k for k in (*report.missing, *report.shape_mismatch) if k.split(".")[1] in needed]
        if missing or not report.loaded:
            raise DistillError(f"the weights {source or path} do not fit the teacher {name} ({report.summary()}"
                               + (f"; for example {missing[0]}" if missing else "") + ")")
        self.wanted = tuple(dict.fromkeys(nodes))
        self.model.model.keep = self.wanted
        self.model.eval().requires_grad_(False)
        self.nodes: dict[str, Any] = {}

    def _upstream(self, wanted: set[str]) -> set[str]:
        plan = {n: srcs for n, srcs, _ in self.model.model._plan}
        out, stack = set(), list(wanted)
        while stack:
            n = stack.pop()
            if n in plan and n not in out:
                out.add(n)
                stack += plan[n]
        return out

    def __deepcopy__(self, memo: dict[int, Any]) -> Teacher:
        return self  # the moving average of the student needs no second one

    def to(self, device: torch.device | str) -> Teacher:
        self.model.to(device)
        return self

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> Any:
        if self.model._mean.device != images.device:
            self.to(images.device)
        out = self.model(images)
        self.nodes, self.model.model.kept = self.model.model.kept, {}
        return out


# ---------------------------------------------------------------------------- what is compared
def soft_targets(student: torch.Tensor, teacher: torch.Tensor, temperature: float = 4.0, dim: int = 1) -> torch.Tensor:
    """Hinton et al. (2015): the divergence of the two softened class distributions, times the squared temperature.
    ``dim`` holds the classes; the mean over everything else."""
    if student.shape != teacher.shape:
        raise DistillError(f"the student gives {list(student.shape)}, the teacher {list(teacher.shape)}: do both have "
                           "the same classes?")
    s = F.log_softmax(student.float() / temperature, dim)
    t = F.log_softmax(teacher.float() / temperature, dim)
    return (t.exp() * (t - s)).sum(dim).mean() * temperature ** 2


def _map(x: Any, what: str) -> torch.Tensor:
    if isinstance(x, (list, tuple)) and len(x) == 1:
        x = x[0]
    if not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.dim() < 2:
        raise DistillError(f"{what} gives no single tensor of features; choose another node")
    return x


class FeatureMatch(nn.Module):
    """How far features of the student are from those of the teacher. A learned linear map (made at the first call or
    from the numbers of channels) brings the student's channels to the teacher's; maps of another size are resized.

    ``how``: ``mse``, of features normalised over their channels, or ``cosine``, one minus the similarity."""

    def __init__(self, student: int, teacher: int, how: str = "mse") -> None:
        super().__init__()
        if how not in HOW:
            raise DistillError(f"how is one of {', '.join(HOW)}, not {how!r}")
        self.how, self.channels = how, (student, teacher)
        self.map = nn.Linear(student, teacher)

    @staticmethod
    def _last(x: torch.Tensor, channels: int, who: str) -> torch.Tensor:
        """Channels last: ``[B, C, ...]`` as maps have them, or tokens ``[B, N, C]``."""
        if x.dim() == 3 and x.shape[2] == channels:
            return x
        if x.shape[1] != channels:
            raise DistillError(f"the {who} gives {list(x.shape)}, which has no {channels} channels")
        return x.movedim(1, -1)

    def forward(self, student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        s = self._last(student, self.channels[0], "student").float()
        t = self._last(teacher, self.channels[1], "teacher").detach().float()
        if s.dim() != t.dim():
            raise DistillError(f"the student's features {list(student.shape)} and the teacher's {list(teacher.shape)} "
                               "are of different kinds; choose two maps, two rows of tokens or two vectors")
        if s.dim() > 3 and s.shape[1:-1] != t.shape[1:-1]:
            mode = "bilinear" if s.dim() == 4 else "trilinear"
            t = F.interpolate(t.movedim(-1, 1), size=s.shape[1:-1], mode=mode, align_corners=False).movedim(1, -1)
        if s.shape[:-1] != t.shape[:-1]:
            raise DistillError(f"the student's features {list(student.shape)} do not fit the teacher's "
                               f"{list(teacher.shape)}")
        s = self.map(s)
        if self.how == "cosine":
            return (1 - F.cosine_similarity(s, t, -1)).mean()
        return F.mse_loss(F.layer_norm(s, s.shape[-1:]), F.layer_norm(t, t.shape[-1:]))


class NodeTerm(nn.Module):
    """The term of an entry of ``distill.nodes``."""

    def __init__(self, pair: NodePair, student: int, teacher: int) -> None:
        super().__init__()
        self.pair, self.node = pair, pair.student
        self.match = FeatureMatch(student, teacher, pair.how)

    def forward(self, output: Any, context: dict[str, Any]) -> torch.Tensor:
        return self.match(_map(context["nodes"][self.pair.student], f"the student's node {self.pair.student}"),
                          _map(context["teacher"].nodes[self.pair.teacher], f"the teacher's node {self.pair.teacher}"))


class OutputTerm(nn.Module):
    """The student's output against the teacher's, in the way of the task."""

    def __init__(self, task: str, temperature: float) -> None:
        super().__init__()
        self.task, self.temperature = task, temperature

    def forward(self, output: Any, context: dict[str, Any]) -> torch.Tensor:
        s, t, temp = output, context["teacher_output"], self.temperature
        if self.task in (*SOFTMAX, *SIGMOID, *PLAIN):
            s, t = (x[0] if isinstance(x, (list, tuple)) else x for x in (s, t))  # without the auxiliary head
            if isinstance(s, torch.Tensor) and isinstance(t, torch.Tensor):
                if self.task in SOFTMAX:
                    return soft_targets(s, t, temp)
                if s.shape != t.shape:
                    raise DistillError(f"the student gives {list(s.shape)}, the teacher {list(t.shape)}: do both have "
                                       "the same output?")
                if self.task in PLAIN:
                    return F.mse_loss(s.float(), t.float())
                return F.binary_cross_entropy_with_logits(s.float() / temp, (t.float() / temp).sigmoid()) * temp ** 2
        elif (a := _dense(s)) and (b := _dense(t)):
            return _dense_loss(a, b)
        raise DistillError("the outputs of these two models cannot be compared with each other place by place; set "
                           "distill.output to 0 and match nodes with distill.nodes")


def _dense(out: Any) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor] | None:
    """``(class logits [B, N, C], objectness logits [B, N, 1], box numbers [B, N, 4])`` of a detector that answers at
    every place of its maps; ``None`` for others."""
    if hasattr(out, "preds") and hasattr(out, "strides"):
        flat = torch.cat([p.flatten(2).transpose(1, 2) for p in out.preds], 1).float()
        return flat[..., 5:], flat[..., 4:5], flat[..., :4]
    if isinstance(out, dict) and isinstance(out.get("cls_logits"), torch.Tensor):
        if isinstance(d := out.get("distances"), torch.Tensor):  # pixels: in units of the stride
            return out["cls_logits"].float(), None, d.float() / out["strides"].reshape(1, -1, 1)
        if isinstance(b := out.get("bbox_regression"), torch.Tensor) and "bbox_ctrness" in out:
            return out["cls_logits"].float(), out["bbox_ctrness"].float(), b.float()
    return None


def _dense_loss(s: tuple[Any, ...], t: tuple[Any, ...]) -> torch.Tensor:
    """Places count as much as the teacher is sure of an object there: most of a picture is background, which would
    drown the rest."""
    if any((a is None) != (b is None) or (a is not None and a.shape != b.shape) for a, b in zip(s, t)):
        raise DistillError(f"the student gives {list(s[0].shape)} class scores, the teacher {list(t[0].shape)}: they "
                           "need the same classes and maps of the same strides; or set distill.output to 0 and match "
                           "nodes")
    probs = t[0].sigmoid()
    sure = probs.amax(-1, keepdim=True)
    if t[1] is not None:
        sure = sure * t[1].sigmoid()
    total = sure.sum().clamp(min=1.0)

    def scores(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # as in the quality focal loss
        p = b.sigmoid()
        gap = (a.sigmoid() - p).detach().square()
        return (F.binary_cross_entropy_with_logits(a, p, reduction="none") * gap).sum()

    loss = scores(s[0], t[0]) + ((s[2] - t[2]).abs().mean(-1, keepdim=True) * sure).sum()
    if t[1] is not None:
        loss = loss + scores(s[1], t[1])
    return loss / total


# ---------------------------------------------------------------------------- together with the other losses
def build(recipe: dict[str, Any]) -> tuple[Teacher, list[tuple[str, float, nn.Module]]] | None:
    """The teacher and the terms ``(name, weight, module)`` of a recipe; ``None`` without a ``distill`` section."""
    cfg = settings(recipe)
    if cfg is None:
        return None
    from cvlib.api import graph_spec_from_recipe
    from cvlib.graph.validate import resolve

    teacher = Teacher(**cfg.teacher, nodes=[p.teacher for p in cfg.nodes], output=bool(cfg.output))
    graph = resolve(graph_spec_from_recipe(recipe))
    terms: list[tuple[str, float, nn.Module]] = []
    if cfg.output:
        terms.append(("distill", cfg.output, OutputTerm(graph.spec.task, cfg.temperature)))
    for pair in cfg.nodes:
        channels = []
        for who, name, shapes in (("student", pair.student, graph.shapes),
                                  ("teacher", pair.teacher, teacher.model.model.graph.shapes)):
            if name not in shapes:
                raise DistillError(f"distill.nodes: the {who} has no node '{name}'")
            if len(shapes[name]) != 1 or shapes[name][0].kind == "head_output":
                raise DistillError(f"distill.nodes: the {who}'s node '{name}' gives no single feature map, tokens or "
                                   "vector")
            channels.append(shapes[name][0].channels)
        name = f"distill_{pair.student}"
        while any(n == name for n, _, _ in terms):
            name += "_"
        terms.append((name, pair.weight, NodeTerm(pair, *channels)))
    return teacher, terms

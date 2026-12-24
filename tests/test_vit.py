"""ViT components, the DINO layouts, LoRA and distillation: modules/vit.py, weights/lora.py, distill.py."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from conftest import ROOT, cls_sets, seg_sets
from torch import nn

from cvlib import distill
from cvlib.api import detector_from_recipe, graph_spec_from_recipe, load_pretrained
from cvlib.cli.main import main
from cvlib.core.config import load_recipe
from cvlib.custom import sources
from cvlib.engine.trial import trainer_class, trial
from cvlib.graph.model import build_graph_model
from cvlib.graph.spec import GraphSpec
from cvlib.graph.validate import GraphError, resolve
from cvlib.tasks import check_recipe
from cvlib.weights import lora
from cvlib.weights.convert import convert_state_dict, load_into, read_state_dict

RECIPES = ROOT / "configs" / "recipes"
CLS, SEG, FCOS = (RECIPES / f"{n}_synthetic_smoke.yaml" for n in ("dino_vit_cls", "dinov2_vit_seg", "dino_vit_fcos"))
QUIET = ["train.tensorboard=false", "train.log_interval=1", "data.num_workers=0"]
REFERENCE = json.loads((ROOT / "tests" / "data" / "vit_reference.json").read_text())


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))


def det_sets(data: Path) -> list[str]:
    return [f"data.{s}.{k}={v}" for s in ("train", "val")
            for k, v in (("ann_file", data / f"{s}.json"), ("img_dir", data / s))]


@pytest.fixture(params=["classify", "semantic_seg", "detect"])
def case(request, synthetic_cls, synthetic_seg, synthetic_dataset):
    base, sets = {"classify": lambda: (CLS, cls_sets(synthetic_cls)),
                  "semantic_seg": lambda: (SEG, seg_sets(synthetic_seg)),
                  "detect": lambda: (FCOS, det_sets(synthetic_dataset))}[request.param]()
    return request.param, base, [*sets, *QUIET, "train.max_steps=2", "train.batch=4"]


def train(recipe: dict, work: Path, resume: Path | None = None):
    t = trainer_class(recipe)(recipe, work, device="cpu", resume=resume)
    t.train()
    return t


def rows(work: Path) -> list[dict]:
    return [r for x in (work / "metrics.jsonl").read_text().splitlines() if (r := json.loads(x))["phase"] == "train"]


# ---------------------------------------------------------------------------- the same numbers as the official models
def tiny(kind: str) -> nn.Module:
    extra = {"dino": {}, "dinov2": {}, "dinov2_reg": {"registers": 2, "offset": 0, "antialias": True}}[kind]
    scale = {} if kind == "dino" else {"layer_scale": 1.0}
    recipe = {"model": str(ROOT / "configs/models/dino_vit16_cls.yaml"), "graph_overrides": {
        "embed": {"dim": 16, "patch": 4, "grid": 4, **extra},
        **{f"blocks{i}": {"n": 1, "head_dim": 8, **scale} for i in range(1, 5)}}}
    return build_graph_model(graph_spec_from_recipe(recipe)).eval()


@pytest.mark.parametrize("kind", list(REFERENCE))
def test_the_numbers_of_the_official_code(kind, tmp_path):
    """tests/data/vit_reference.json was made with the public code of DINO and DINOv2 and weights from a formula."""
    ref = REFERENCE[kind]
    state = {k: ((torch.arange(torch.Size(s).numel()).double() * 0.37 + i).sin().reshape(s) * 0.1).float()
             for i, (k, s) in enumerate(sorted(ref["shapes"].items()))}
    torch.save(state, tmp_path / "w.pth")
    model = tiny(kind)
    report = load_into(model, convert_state_dict(tmp_path / "w.pth", "dino_vit"))
    assert not report.unexpected and not report.shape_mismatch
    assert {k.split(".")[1] for k in report.missing} == {"head"}
    model.keep = ("norm",)
    for r in ref["rows"]:
        h, w = r["size"]
        with torch.no_grad():
            model((torch.arange(3 * h * w).double() * 0.01).cos().reshape(1, 3, h, w).float())
        y = model.kept["norm"]
        assert y.shape[1] == r["tokens"]
        assert y[0, 0, :6].tolist() == pytest.approx(r["first"], abs=2e-4)
        assert y[0, -1, :6].tolist() == pytest.approx(r["last"], abs=2e-4)
        assert float(y.square().mean()) == pytest.approx(r["mean_square"], abs=1e-4)
        order = (y * torch.arange(y.numel()).reshape(y.shape).cos()).sum()  # every token at its place
        assert float(order) == pytest.approx(r["checksum"], abs=5e-3)


def test_maps_and_vectors_keep_the_places():
    from cvlib.graph.shapes import Shape
    from cvlib.modules.vit import MapPyramid, TokensToMap, TokensToVector

    tokens = Shape(2, 4, "tokens")
    x = torch.arange(2 * 3 * 5).float().reshape(1, 2, 3, 5)
    row = torch.cat([torch.full((1, 3, 2), 99.0), x.flatten(2).transpose(1, 2)], 1)  # class token, two registers
    m = TokensToMap([tokens], TokensToMap.Args())
    assert torch.equal(m(row, image_size=(12, 20)), x)
    for use, size in (("cls", 2), ("mean", 2), ("cls_mean", 4)):
        v = TokensToVector([tokens], TokensToVector.Args(use=use))
        y = v(row, image_size=(12, 20))
        assert y.shape == (1, size) == (1, v.infer_shape([tokens], v.Args(use=use))[0].channels)
        if use != "cls":
            assert torch.allclose(y[:, -2:], x.mean((2, 3)))
    for zoom, side in ((4, 24), (2, 12), (1, 6), (0.5, 3)):
        s = Shape(8, 16)
        p = MapPyramid([s], MapPyramid.Args(out_ch=4, zoom=zoom))
        assert p(torch.randn(1, 8, 6, 6)).shape == (1, 4, side, side)
        assert p.infer_shape([s], p.Args(out_ch=4, zoom=zoom))[0].stride * side == 96
    with pytest.raises(ValueError, match="zoom"):
        MapPyramid.infer_shape([s], MapPyramid.Args(zoom=3))


def test_tokens_need_a_component_between():
    g = {"name": "g", "task": "classify", "inputs": [{"id": "image", "channels": 3}], "outputs": ["head"], "nodes": [
        {"id": "embed", "type": "ViTEmbed", "in": ["image"], "args": {"dim": 32}},
        {"id": "head", "type": "ClassifierHead", "in": ["embed"], "args": {"num_classes": 3}}]}
    with pytest.raises(GraphError, match="TokensToMap"):
        resolve(GraphSpec.model_validate(g))
    g["nodes"][1] = {"id": "head", "type": "ViTBlocks", "in": ["image"], "args": {}}
    with pytest.raises(GraphError, match="needs tokens"):
        resolve(GraphSpec.model_validate(g))
    g["nodes"][1]["in"] = ["embed"]
    with pytest.raises(GraphError, match="head_dim"):
        resolve(GraphSpec.model_validate(g))


def test_size_has_to_divide_into_patches():
    recipe = load_recipe(RECIPES / "dinov2_vits14_cls.yaml", ["data.img_size=256"])
    assert "multiple of 14" in check_recipe(recipe, scan_data=False)[0][0]
    recipe["data"]["img_size"] = [224, 280]
    assert check_recipe(recipe, scan_data=False)[0] == []
    recipe = load_recipe(FCOS, ["train.multi_scale=[192, 200]"])
    assert "200" in check_recipe(recipe, scan_data=False)[0][0]
    recipe = load_recipe(FCOS, ["graph_overrides.embed.patch=14"])
    assert "keep_ratio" in check_recipe(recipe, scan_data=False)[0][0]
    with pytest.raises(ValueError, match="patches of 4"):
        tiny("dino")(torch.zeros(1, 3, 18, 16))


def test_trains_and_positions_get_no_weight_decay(case, tmp_path):
    task, base, sets = case
    recipe = load_recipe(base, sets)
    assert check_recipe(recipe)[0] == []
    t = train(recipe, tmp_path / "run")
    assert (tmp_path / "run" / "last.pt").is_file()
    decayed = {id(p) for g in t.optimizer.param_groups if g["weight_decay"] for p in g["params"]}
    embed = t.detector.model.nodes["embed"]
    assert id(embed.pos_embed) not in decayed and id(embed.cls_token) not in decayed
    assert id(embed.proj.weight) in decayed


# ---------------------------------------------------------------------------- LoRA
def test_lora_trains_a_part_and_merges_to_the_same_output(case, tmp_path):
    task, base, sets = case
    recipe = load_recipe(base, [*sets, "lora={rank: 2, alpha: 4}"])
    assert check_recipe(recipe)[0] == [] and trial(recipe).ok
    torch.manual_seed(0)
    start = {k: v.clone() for k, v in detector_from_recipe({**recipe, "num_classes": 5}).state_dict().items()}
    torch.save({"model": start}, tmp_path / "start.pt")
    recipe["pretrained"] = {"path": str(tmp_path / "start.pt")}
    t = train(copy.deepcopy(recipe), tmp_path / "run")
    names = {n for n, p in t.detector.named_parameters() if p.requires_grad and ".blocks" in n}
    assert names and all(n.endswith((".0.a", ".0.b")) for n in names)
    assert any(p.requires_grad for p in t.detector.model.nodes["head"].parameters())
    assert not t.detector.model.nodes["norm"].norm.weight.requires_grad
    raw = torch.load(tmp_path / "run" / "last.pt", weights_only=True)["model"]
    base_key = "model.nodes.blocks1.layers.0.attn.qkv."
    assert torch.equal(raw[base_key + "parametrizations.weight.original"], start[base_key + "weight"])

    plain = detector_from_recipe(t.recipe, with_criterion=False).eval()  # as every reader of the checkpoint does
    report = load_pretrained(plain, {"path": str(tmp_path / "run" / "last.pt")})
    assert not report.missing and not report.shape_mismatch
    assert not torch.equal(plain.model.nodes["blocks1"].layers[0].attn.qkv.weight, start[base_key + "weight"])
    trained = t.detector.eval()
    x = torch.rand(1, 3, 64, 64) * 255

    def out(d: nn.Module) -> torch.Tensor:
        with torch.no_grad():
            y = d(x)
        return y["cls_logits"] if isinstance(y, dict) else y

    before = out(trained)
    assert torch.equal(out(plain), before)
    assert lora.merge(trained) >= 16 and torch.equal(out(trained), before)

    more = load_recipe(base, [*sets, "lora={rank: 2, alpha: 4}", "train.max_steps=3", "schedule.epochs=3"])
    assert train(more, tmp_path / "run", tmp_path / "run" / "last.pt").step == 3
    without = load_recipe(base, sets)
    with pytest.raises(ValueError, match="with LoRA, the recipe has no lora section"):
        trainer_class(without)(without, tmp_path / "other", device="cpu", resume=tmp_path / "run" / "last.pt")


def test_lora_layers_and_what_else_trains():
    d = detector_from_recipe(load_recipe(CLS, ["num_classes=3"]))
    s = lora.settings({"lora": {"rank": 2, "layers": ["blocks*.layers.*.attn.qkv", "head"], "train": ["embed.pos*"]}})
    said = lora.apply(d, s)
    assert "in 5 layers" in said
    names = {n.removeprefix("model.nodes.") for n, p in d.named_parameters() if p.requires_grad}
    assert "embed.pos_embed" in names and "head.fc.bias" not in names
    assert sum(".attn.qkv." in n for n in names) == 8 and not any("mlp" in n for n in names)
    for bad, words in (({"rank": -1}, "whole number"), ({"rank": 2, "layers": ["nothing"]}, "is called 'nothing'"),
                       ({"rank": 2, "train": ["x"]}, "no parameter"), ({"ranks": 2}, "no setting"),
                       ({"alpha": 0}, "above 0"), ({"layers": 3}, "list of names")):
        with pytest.raises(lora.LoRAError, match=words):
            lora.apply(detector_from_recipe(load_recipe(CLS, ["num_classes=3"])), lora.settings({"lora": bad}))
    assert lora.settings({"lora": {"rank": 0}}) is None


def test_lora_fits_attention_convolutions_and_shared_modules():
    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 32, 3, groups=1)
            self.depthwise = nn.Conv2d(32, 32, 3, padding=1, groups=32)
            self.attn = nn.MultiheadAttention(32, 4, batch_first=True)
            self.last = nn.Linear(32, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.depthwise(self.conv(x)).flatten(2).transpose(1, 2)
            return nn.functional.linear(self.attn(y, y, y)[0], self.last.weight)

    net = Net().eval()
    x = torch.randn(2, 3, 8, 8)
    before = net(x)
    lora.apply(net, lora.Settings(rank=8))
    assert torch.allclose(net(x), before)
    assert not hasattr(net.depthwise, "parametrizations")  # two factors would be larger than its weight
    net(x).square().mean().backward()
    assert net.attn.parametrizations.in_proj_weight[0].b.grad.abs().sum() > 0
    assert net.last.parametrizations.weight[0].b.grad.abs().sum() > 0
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, lora.LowRank):
                m.b.normal_()
    after = net(x)
    plain = Net().eval()
    plain.load_state_dict(lora.merged(net.state_dict()))
    assert torch.equal(plain(x), after)
    twin = copy.deepcopy(net)  # as the moving average does
    assert torch.equal(twin(x), after)


OWN = '''
import torch
from cvlib.distill import FeatureMatch, Teacher, soft_targets
from cvlib.experiment import Experiment


class Small(Experiment):
    metrics = {"error": "lower"}

    def __init__(self, recipe=None, weights=None):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 32, 3, 2)
        self.mix = torch.nn.Linear(32, 32)
        self.head = torch.nn.Linear(32, 3)
        self.match = FeatureMatch(32, 192)
        self.teacher = Teacher(recipe, weights, nodes=["norm"]) if recipe else None

    def dataset(self, split, data):
        x = torch.rand(8, 3, 32, 32) * 255
        return torch.utils.data.TensorDataset(x, x.mean((1, 2, 3)).long() % 3)

    def net(self, x):
        y = self.mix(self.conv(x / 255).mean((2, 3)))
        return y, self.head(y)

    def training_step(self, batch):
        x, y = batch
        f, out = self.net(x)
        loss = {"ce": torch.nn.functional.cross_entropy(out, y)}
        if self.teacher:
            loss["soft"] = soft_targets(out, self.teacher(x), 2.0)
            loss["feature"] = self.match(f, self.teacher.nodes["norm"][:, 0])
        return loss

    def validation_step(self, batch):
        return {"error": (self.net(batch[0])[1].argmax(1) != batch[1]).float()}
'''


def own_recipe(tmp_path: Path, **more) -> dict:
    f = tmp_path / "small.py"
    f.write_text(OWN, encoding="utf-8")
    sources.add_source(f)
    return {"experiment": "small.Small", "optim": {"type": "AdamW", "lr": 0.01}, "schedule": {"epochs": 1},
            "train": {"batch": 4, "tensorboard": False, "log_interval": 1}, **more}


def test_lora_in_an_own_experiment(tmp_path):
    from cvlib.kits.own import OwnModel

    train(own_recipe(tmp_path), tmp_path / "first")
    recipe = own_recipe(tmp_path, pretrained={"path": str(tmp_path / "first" / "best.pt")},
                        lora={"rank": 2, "layers": ["mix"], "train": ["head"]})
    assert check_recipe(recipe)[0] == []
    t = train(recipe, tmp_path / "second")
    assert {n for n, p in t.exp.named_parameters() if p.requires_grad} == {
        "mix.parametrizations.weight.0.a", "mix.parametrizations.weight.0.b", "head.weight", "head.bias"}
    first, second = (read_state_dict(tmp_path / n / "last.pt") for n in ("first", "second"))
    assert torch.equal(first["conv.weight"], second["conv.weight"])
    assert not torch.equal(first["mix.weight"], second["mix.weight"]) and set(first) == set(second)
    OwnModel(own_recipe(tmp_path), str(tmp_path / "second" / "last.pt"), "cpu")
    recipe["schedule"] = {"epochs": 2}
    assert train(recipe, tmp_path / "second", tmp_path / "second" / "last.pt").epoch == 2


def test_merged_weights_as_a_file(tmp_path, capsys):
    from cvlib.cli.main import main

    first, out = tmp_path / "run" / "last.pt", tmp_path / "out" / "merged.pt"
    train(own_recipe(tmp_path, lora={"rank": 2, "layers": ["mix"], "train": ["head"]}), tmp_path / "run")
    assert main(["weights", "merge", str(first), str(out)]) == 0
    raw = torch.load(out, weights_only=True)["model"]
    want = read_state_dict(first)
    assert not lora.has_lora(raw) and raw.keys() == want.keys() and all(torch.equal(raw[k], want[k]) for k in raw)
    assert main(["weights", "merge", str(first), str(out)]) == 2 and "exists already" in capsys.readouterr().err
    assert main(["weights", "merge", str(out), str(tmp_path / "again.pt")]) == 1
    assert "nothing to merge" in capsys.readouterr().err
    assert main(["weights", "merge", str(first)]) == 2 and main(["weights", "list", "x", "y"]) == 2


def test_comparisons_say_what_lora_and_the_teacher_were(tmp_path):
    import yaml

    from cvlib import catalog
    from cvlib.study import TOP

    f = tmp_path / "r.yaml"
    f.write_text(yaml.safe_dump(own_recipe(tmp_path, lora={"rank": 4}, distill={"teacher": {"path": "a/best.pt"}})))
    row = catalog.recipe_summary("r", f)
    assert row["lora"] == {"rank": 4} and row["distill"]["teacher"] and {"lora", "distill"} <= set(TOP)


# ---------------------------------------------------------------------------- distillation
@pytest.fixture
def teacher(case, tmp_path):
    task, base, sets = case
    recipe = load_recipe(base, [*sets, "train.max_steps=1"])
    train(recipe, tmp_path / "teacher")
    return {"recipe": str(tmp_path / "teacher" / "recipe.yaml"), "path": str(tmp_path / "teacher" / "last.pt")}


def test_distil_output_and_nodes(case, teacher, tmp_path):
    task, base, sets = case
    given = {"teacher": teacher, "output": 0.5, "nodes": [
        {"student": "blocks2", "teacher": "blocks4", "weight": 2},
        {"student": "embed", "teacher": "norm", "how": "cosine"}]}
    recipe = load_recipe(base, [*sets, f"distill={json.dumps(given)}", "graph_overrides.embed.dim=128"])
    assert check_recipe(recipe)[0] == []
    r = trial(recipe)
    assert r.ok, r.text()
    assert set(r.losses) == {"criterion", "distill", "distill_blocks2", "distill_embed"}
    recipe["train"]["ema"] = True
    t = train(recipe, tmp_path / "run")
    row = rows(tmp_path / "run")[0]
    assert row["loss"] == pytest.approx(sum(row[k] for k in r.losses), rel=1e-3)
    taught = t.detector.criterion.teacher
    kept = read_state_dict(teacher["path"])
    assert all(torch.equal(v, kept[k]) for k, v in taught.model.state_dict().items())
    assert not any(p.requires_grad for p in taught.model.parameters()) and not taught.model.training
    held = torch.load(tmp_path / "run" / "last.pt", weights_only=True)["model"]
    assert not any("teacher" in k for k in held)
    assert sum(v.numel() for k, v in held.items() if k.startswith("model.")) == sum(
        v.numel() for v in detector_from_recipe(t.recipe, with_criterion=False).model.state_dict().values())
    learned = {id(p) for g in t.optimizer.param_groups for p in g["params"]}
    assert all(id(p) in learned for p in t.detector.criterion.parts["distill_blocks2"].parameters())
    argv = ["eval", str(tmp_path / "run" / "recipe.yaml"), "--weights", str(tmp_path / "run" / "last.pt"), "--device",
            "cpu"]
    Path(teacher["path"]).unlink()  # the student stands alone
    assert main(argv) == 0


def test_distillation_pulls_towards_the_teacher(synthetic_cls, tmp_path):
    sets = [*cls_sets(synthetic_cls), *QUIET, "num_classes=3"]
    torch.manual_seed(1)
    big = detector_from_recipe(load_recipe(CLS, sets), with_criterion=False)
    with torch.no_grad():
        big.model.nodes["head"].fc.bias.copy_(torch.tensor([3.0, 0.0, -3.0]))
    torch.save({"model": big.state_dict()}, tmp_path / "t.pt")
    (tmp_path / "t.yaml").write_text(CLS.read_text().replace("../models", (ROOT / "configs/models").as_posix())
                                     + "num_classes: 3\n")
    given = {"teacher": {"recipe": str(tmp_path / "t.yaml"), "path": str(tmp_path / "t.pt")}, "temperature": 2}
    recipe = load_recipe(CLS, [*sets, "losses=[{type: criterion, weight: 0}]", f"distill={json.dumps(given)}"])
    det = detector_from_recipe(recipe)
    opt = torch.optim.AdamW([p for p in det.parameters() if p.requires_grad], 1e-3)
    x = torch.rand(8, 3, 64, 64) * 255
    losses = []
    for _ in range(15):
        loss = det.train()(x, [{"labels": torch.tensor([0])}] * 8)
        assert set(loss) == {"loss", "distill"}
        loss["loss"].backward()
        opt.step()
        opt.zero_grad()
        losses.append(float(loss["loss"]))
    assert losses[-1] < 0.2 * losses[0]


def test_teacher_of_dense_detectors_and_what_cannot_be_compared(tmp_path):
    from cvlib.distill import OutputTerm

    for name in ("yolox", "rtmdet", "fcos"):
        recipe = load_recipe(RECIPES / f"{name}_synthetic_smoke.yaml", ["num_classes=2"])
        s, t = (detector_from_recipe(recipe, with_criterion=False).train() for _ in range(2))
        x = torch.rand(1, 3, 128, 128) * 255
        a, b = s(x), t(x)
        term = OutputTerm("detect", 1.0)
        value = term(a, {"teacher_output": b})
        value.backward()
        assert float(value) > 0 and any(p.grad is not None for p in s.parameters())
        assert float(term(b, {"teacher_output": b})) == 0
    recipe = load_recipe(RECIPES / "rtdetr_synthetic_smoke.yaml", ["num_classes=2"])
    out = detector_from_recipe(recipe, with_criterion=False).eval()(x)
    with pytest.raises(distill.DistillError, match="distill.nodes"):
        term(out, {"teacher_output": out})
    for task in ("semantic_seg", "multilabel", "depth"):
        with pytest.raises(distill.DistillError, match="both have"):
            OutputTerm(task, 1.0)(torch.zeros(1, 3, 4, 4), {"teacher_output": torch.zeros(1, 5, 4, 4)})


def test_distill_section_is_checked(tmp_path):
    (tmp_path / "w.pt").touch()
    good = {"teacher": {"recipe": str(CLS), "path": str(tmp_path / "w.pt")}}

    def errors(base: Path = CLS, **given) -> str:
        return "; ".join(check_recipe({**load_recipe(base), "distill": {**good, **given}}, scan_data=False)[0])

    assert errors() == ""
    assert "no setting 'temp'" in errors(temp=1)
    assert "names a recipe and its weights" in errors(teacher={"recipe": "x"})
    assert "no file" in errors(teacher={"recipe": "x.yaml", "path": "y"})
    assert "no published weights" in errors(teacher={"recipe": str(CLS), "source": "dinov9"})
    assert "different things" in errors(SEG)
    assert errors(SEG, output=0, nodes=[{"student": "map", "teacher": "norm"}]) == ""
    assert "the student has no node 'nn'" in errors(nodes=[{"student": "nn", "teacher": "norm"}])
    assert "the teacher has no node 'nn'" in errors(nodes=[{"student": "norm", "teacher": "nn"}])
    assert "at least" in errors(temperature=0) and "is one of" in errors(
        nodes=[{"student": "norm", "teacher": "norm", "how": "l3"}])
    assert "calls its teacher itself" in check_recipe({"experiment": "a.B", "distill": good}, "train")[0][0]
    torch.save({"model": {"nodes.embed.cls_token": torch.zeros(1, 1, 192)}}, tmp_path / "w.pt")
    with pytest.raises(distill.DistillError, match="do not fit the teacher"):
        distill.Teacher(**good["teacher"])


def test_teacher_in_an_own_experiment(synthetic_cls, tmp_path):
    recipe = load_recipe(CLS, [*cls_sets(synthetic_cls), *QUIET, "train.max_steps=1"])
    train(recipe, tmp_path / "teacher")
    args = {"recipe": str(tmp_path / "teacher" / "recipe.yaml"), "weights": str(tmp_path / "teacher" / "last.pt")}
    own = own_recipe(tmp_path, args=args)
    own["train"]["ema"] = True
    r = trial(own)
    assert r.ok, r.text()
    t = train(own, tmp_path / "run")
    assert {"ce", "soft", "feature"} <= set(rows(tmp_path / "run")[0])
    assert not any("teacher" in k for k in t.exp.state_dict()) and t.ema.ema.teacher is t.exp.teacher


# ---------------------------------------------------------------------------- the other tools on these models
def test_export_and_heat_maps(case, tmp_path):
    from cvlib.analysis.explain import explainer
    from cvlib.export.onnx import check_onnx, export_onnx, load_for_export
    from cvlib.imageio import imread

    task, base, sets = case
    train(load_recipe(base, sets), tmp_path / "run")
    weights = str(tmp_path / "run" / "last.pt")
    if importlib.util.find_spec("onnxruntime"):
        det, _, size, _ = load_for_export(tmp_path / "run" / "recipe.yaml", weights, [])
        diffs = check_onnx(det, export_onnx(det, tmp_path / "m.onnx", size), size)
        assert diffs and max(diffs.values()) < 1e-2
    source = Path(next(s.split("=", 1)[1] for s in sets if s.startswith("data.val.ann_file")))
    image = imread(next(p for p in sorted(source.parent.rglob("*.jpg")) if "val" in str(p.relative_to(source.parent))))
    e = explainer(str(tmp_path / "run" / "recipe.yaml"), weights, [], [image], "cpu")
    h = e.heat()
    if task == "classify":  # the class token alone answers: after the last blocks no patch has a say any more
        assert h.node == "blocks3" and h.heat.max() == pytest.approx(1, abs=0.05) and not h.notes
    assert e.heat(method="attention").node == "blocks4"

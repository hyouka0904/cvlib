"""Own modules (cvlib.custom): from a plain PyTorch file to a trained, evaluated and exported model."""

from __future__ import annotations

import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from conftest import CLS_SMOKE, ROOT, cls_sets

import cvlib.modules  # noqa: F401
from cvlib.cli.main import main as cli_main
from cvlib.core.config import load_recipe
from cvlib.custom import helper, sources
from cvlib.custom.errors import CustomError
from cvlib.custom.loader import component, load_source
from cvlib.custom.snapshot import read_snapshot, trust, write_snapshot
from cvlib.graph import GraphError, build_graph_model, load_graph_spec, resolve
from cvlib.graph.shapes import Shape

EXAMPLE = ROOT / "examples" / "own_modules"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    yield tmp_path / "home"
    helper.helper().close()
    sources.set_enabled(True)


def add(path: Path, text: str, name: str | None = None) -> sources.Source:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("import torch\nfrom torch import nn\n" + text, encoding="utf-8")
    return sources.add_source(path, name)


def shapes(kind: str, *inputs: tuple[int, int], **args) -> list[Shape]:
    c = component(kind)
    return c.infer_shape([Shape.feature(*i) for i in inputs], c.Args.model_validate(args))


def test_arguments_come_from_the_constructor(tmp_path):
    add(tmp_path / "a.py", """
from typing import Literal, Optional
class Block(nn.Module):
    def __init__(self, in_channels, out_channels: int, k: int | tuple[int, int] = 3, act=nn.ReLU, drop=0,
                 depths=(1, 2), mode: Literal["a", "b"] = "a", size: Optional[int] = None, _x=1, *args, **kw):
        super().__init__()
        assert isinstance(depths, tuple) and act is nn.ReLU
        self.conv = nn.Conv2d(in_channels, out_channels, k, padding=k // 2 if isinstance(k, int) else 0)
    def forward(self, x): return self.conv(x)
class NeedsModule(nn.Module):
    def __init__(self, block: nn.Module): super().__init__()
    def forward(self, x): return x
class _Hidden(nn.Module): pass
class NoInput(nn.Module):
    def forward(self): return 1
def helper(): pass
""")
    c = component("a.Block")
    schema = c.Args.model_json_schema()
    assert list(schema["properties"]) == ["in_channels", "out_channels", "k", "drop", "depths", "mode", "size"]
    assert schema["required"] == ["out_channels"] and c.auto == "in_channels"
    assert schema["properties"]["mode"]["enum"] == ["a", "b"]
    assert shapes("a.Block", (8, 4), out_channels=16, drop=0.1, depths=[3, 4]) == [Shape.feature(16, 4)]
    with pytest.raises(ValueError):
        c.Args.model_validate({"out_channels": 16, "act": "x"})
    with pytest.raises(CustomError, match="argument 'block'"):
        shapes("a.NeedsModule", (8, 4))
    with pytest.raises(CustomError, match="takes no input"):
        shapes("a.NoInput", (8, 4))
    with pytest.raises(CustomError, match="has a.Block, a.NeedsModule, a.NoInput"):
        component("a._Hidden")


def test_shapes_from_the_trial(tmp_path):
    add(tmp_path / "s.py", """
class Down(nn.Module):
    def __init__(self, c1, c2=8, s=2):
        super().__init__(); self.c = nn.Conv2d(c1, c2, 3, s, 1)
    def forward(self, x: torch.Tensor): return self.c(x)
class Up(nn.Module):
    def forward(self, x): return nn.functional.interpolate(x, scale_factor=2)
class NoPad(nn.Module):
    def __init__(self, c1):
        super().__init__(); self.c = nn.Conv2d(c1, c1, 3)
    def forward(self, x): return self.c(x)
class OneSize(nn.Module):  # for images of 224 pixels only
    def __init__(self, dim):
        super().__init__(); self.pos = nn.Parameter(torch.zeros(1, dim, 14, 14))
    def forward(self, x): return x + self.pos
class RealNumbers(nn.Module):
    def forward(self, x): return x if float(x.sum()) == 0 else None
class Pool(nn.Module):
    def forward(self, x): return x.mean((2, 3))
class Two(nn.Module):
    def forward(self, a, b): return torch.cat([a, b], 1)
class Many(nn.Module):
    def forward(self, *xs): return list(xs)
class AsList(nn.Module):
    def __init__(self, in_channels_list):
        super().__init__(); self.n = len(in_channels_list)
    def forward(self, feats): assert len(feats) == self.n; return feats[0]
class One(nn.Module):
    def forward(self, x): return [x]
class Dict(nn.Module):
    def forward(self, x): return {"a": x}
class Declared(nn.Module):
    @staticmethod
    def cvlib_shapes(inputs, **kw): return [(c * 2, s * 4) for c, s in inputs]
    def forward(self, x): raise RuntimeError("never tried")
class Wrong(nn.Module):
    def forward(self, x):
        return x @ torch.zeros(3, 5)
""")
    f = Shape.feature
    assert shapes("s.Down", (4, 8)) == [f(8, 16)] and shapes("s.Up", (4, 8)) == [f(4, 4)]
    assert shapes("s.Down", (4, 3)) == [f(8, 6)] and shapes("s.Down", (4, 1), s=1) == [f(8, 1)]
    with pytest.raises(CustomError, match="padding"):
        shapes("s.NoPad", (4, 8))
    assert shapes("s.OneSize", (4, 16)) == [f(4, 16)]
    assert shapes("s.RealNumbers", (4, 16)) == [f(4, 16)]
    assert [s.kind for s in shapes("s.Pool", (4, 16))] == ["vector"]
    assert shapes("s.Two", (4, 8), (6, 8)) == [f(10, 8)]
    with pytest.raises(CustomError, match="s.py, line .*(tried with|Sizes)"):
        shapes("s.Two", (4, 8), (6, 16))
    assert shapes("s.Many", (4, 8), (6, 16)) == [f(4, 8), f(6, 16)]
    assert shapes("s.AsList", (4, 8), (6, 16)) == [f(4, 8)]
    assert shapes("s.One", (4, 8)) == [f(4, 8)] and shapes("s.Dict", (4, 8))[0].kind == "head_output"
    assert shapes("s.Declared", (4, 8)) == [f(8, 32)]
    with pytest.raises(CustomError, match=r"s.py, line 40: RuntimeError.*C=4, stride=8"):
        shapes("s.Wrong", (4, 8))


def test_a_trial_changes_no_random_number(tmp_path):
    add(tmp_path / "r.py", """
import random, numpy
class Noisy(nn.Module):
    def __init__(self, dim):
        super().__init__(); random.random(); numpy.random.rand(); self.c = nn.Conv2d(dim, dim, 1)
    def forward(self, x): return self.c(x)
""")
    def draw():
        return random.random(), float(np.random.rand()), float(torch.rand(1))

    for seed in (random.seed, np.random.seed, torch.manual_seed):
        seed(3)
    expected = draw()
    for seed in (random.seed, np.random.seed, torch.manual_seed):
        seed(3)
    shapes("r.Noisy", (4, 8))
    assert draw() == expected and torch.is_grad_enabled()


def test_imports_of_the_users_files(tmp_path):
    """Siblings, relative imports, equal names in two sources, imports inside functions, scripts that are not run."""
    for d, width in (("one", 3), ("two", 5)):
        (tmp_path / d).mkdir()
        (tmp_path / d / "utils.py").write_text(f"WIDTH = {width}\n")
        (tmp_path / d / "later.py").write_text(f"EXTRA = {width}\n")
    text = """
from utils import WIDTH
class M(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.c = nn.Conv2d(dim, WIDTH, 1)
    def forward(self, x):
        import json
        return self.c(x)
"""
    add(tmp_path / "one" / "m1.py", text)
    add(tmp_path / "two" / "m2.py", text)
    before = set(sys.modules)
    assert shapes("m1.M", (4, 8))[0].channels == 3 and shapes("m2.M", (4, 8))[0].channels == 5
    assert not {"utils", "m1", "m2"} & (set(sys.modules) - before)
    pkg = tmp_path / "my pkg"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "sub" / "__init__.py").write_text("")
    (pkg / "sub" / "base.py").write_text("from torch import nn\nclass Base(nn.Identity): pass\n")
    (pkg / "sub" / "net.py").write_text("from .base import Base\nclass Net(Base): pass\n")
    (pkg / "train.py").write_text("raise SystemExit('a script was run')\n")
    (pkg / "broken.py").write_text("from torch import nn\nclass A(nn.Module:\n")
    (pkg / "missing.py").write_text("import no_such_package.x\nfrom torch import nn\nclass B(nn.Module): pass\n")
    s = sources.add_source(pkg)
    loaded = load_source(s)
    assert s.name == "my_pkg" and sorted(loaded.components) == ["my_pkg.sub.base.Base", "my_pkg.sub.net.Net"]
    messages = [str(p) for p in loaded.problems]
    assert any("broken.py, line 2: SyntaxError" in m for m in messages)
    assert any("missing.py, line 1: the package 'no_such_package' is not installed" in m for m in messages)
    assert len(messages) == 2
    with pytest.raises(CustomError, match="no_such_package"):
        component("my_pkg.missing.B")


def test_a_package_folder_and_cvlib_beside_it(tmp_path):
    (tmp_path / "pk").mkdir()
    (tmp_path / "pk" / "__init__.py").write_text("from torch import nn\nfrom .a import A\n"
                                                 "class Top(nn.Identity): pass\n")
    (tmp_path / "pk" / "a.py").write_text("from torch import nn\nfrom pk import b\nclass A(nn.Identity): x = b.y\n")
    (tmp_path / "pk" / "b.py").write_text("y = 1\n")
    loaded = load_source(sources.add_source(tmp_path / "pk", "p"))
    assert sorted(loaded.components) == ["p.Top", "p.a.A"] and not loaded.problems
    assert component("p.a.A").cls.x == 1
    # a file next to the installed package must not unload cvlib
    here = sys.modules["cvlib.graph"]
    f = ROOT / "own_module_of_a_test.py"
    try:
        add(f, "import cvlib.modules.stcn\nclass Q(nn.Identity): pass\n")
        assert component("own_module_of_a_test.Q") and sys.modules["cvlib.graph"] is here
        assert "cvlib.modules.stcn" in sys.modules
    finally:
        f.unlink()


def test_a_changed_file_is_read_again(tmp_path):
    f = tmp_path / "c.py"
    text = "class M(nn.Module):\n    def forward(self, x): return x{}\n"
    add(f, text.format(""))
    assert shapes("c.M", (4, 8)) == [Shape.feature(4, 8)]
    f.write_text("import torch\nfrom torch import nn\n" + text.format("[:, :2]"))
    assert shapes("c.M", (4, 8)) == [Shape.feature(2, 8)]
    f.write_text("class M(")
    with pytest.raises(CustomError, match="c.py, line 1: SyntaxError"):
        component("c.M")
    f.unlink()
    with pytest.raises(CustomError, match="gone"):
        component("c.M")


def test_the_list_of_sources(tmp_path):
    a = add(tmp_path / "x" / "net.v2.py", "class M(nn.Identity): pass\n")
    b = add(tmp_path / "y" / "net.v2.py", "class M(nn.Identity): pass\n")
    assert (a.name, b.name) == ("net_v2", "net_v2_2") and component("net_v2.M") and component("net_v2_2.M")
    assert sources.add_source(tmp_path / "x" / "net.v2.py") == a and len(sources.sources()) == 2
    for path, name, message in ((tmp_path / "none.py", None, "does not exist"), (ROOT / "README.md", None, "neither"),
                                (tmp_path / "x" / "net.v2.py", "a.b", "no spaces, dots"),
                                (tmp_path / "x" / "net.v2.py", "net_v2_2", "already")):
        with pytest.raises(CustomError, match=message):
            sources.add_source(path, name)
    (tmp_path / "empty").mkdir()
    with pytest.raises(CustomError, match="no Python file"):
        sources.add_source(tmp_path / "empty")
    sources.remove_source("net_v2")
    assert [s.name for s in sources.sources()] == ["net_v2_2"] and (tmp_path / "x" / "net.v2.py").exists()
    with pytest.raises(CustomError, match="no source named"):
        sources.remove_source("net_v2")


def graph(nodes: list[dict], outputs: list[str], task: str = "detect", **kw) -> dict:
    return {"name": "g", "task": task, "nodes": nodes, "outputs": outputs, **kw}


def test_in_a_graph(tmp_path):
    sources.add_source(EXAMPLE / "blocks.py")
    spec = load_graph_spec(EXAMPLE / "classifier.yaml")
    model = build_graph_model(spec)
    assert model(torch.zeros(2, 3, 64, 64)).shape == (2, 10)
    assert "nodes.gate.gate.0.weight" in model.state_dict()  # the names of the user's class, nothing around it
    copy = json.loads(json.dumps(yaml.safe_load(spec.to_yaml())))
    assert resolve(load_graph_spec(copy)).node("p3").out_shapes == [Shape.feature(64, 8)]

    def issues(nodes, outputs):
        with pytest.raises(GraphError) as e:
            resolve(load_graph_spec(graph(nodes, outputs)))
        return [str(i) for i in e.value.issues]

    back = {"id": "b", "type": "blocks.Pyramid", "in": ["image"]}
    assert "put a Pick component" in issues([back, {"id": "c", "type": "Conv", "in": ["b"], "args": {"out_ch": 8}}],
                                            ["c"])[0]
    assert "there is no output 3" in issues([back, {"id": "c", "type": "Pick", "in": ["b"], "args": {"index": 3}}],
                                            ["c"])[0]
    assert "[c] unknown component 'blocks.Nope'" in issues([{"id": "c", "type": "blocks.Nope", "in": ["image"]}],
                                                           ["c"])[0]
    assert "cvlib modules add" in issues([{"id": "c", "type": "nowhere.X", "in": ["image"]}], ["c"])[0]
    head = {"id": "h", "type": "blocks.ChannelGate", "in": ["image"], "args": {"num_classes": 3}}
    assert "no argument num_classes" in issues([head], ["h"])[0]
    add(tmp_path / "d.py", "class D(nn.Module):\n    def forward(self, x): return {'a': x}\n")
    assert "cannot be connected" in issues([{"id": "a", "type": "d.D", "in": ["image"]},
                                            {"id": "c", "type": "Conv", "in": ["a"], "args": {"out_ch": 8}}], ["c"])[0]


def test_a_component_of_cvlib_as_base(tmp_path):
    """A class in the style of the built-in ones, or derived from one, is used as it is."""
    add(tmp_path / "n.py", """
from cvlib.modules.yolox import YOLOXHead
class MyHead(YOLOXHead):
    '''A detection head with cvlib's output format.'''
    def forward(self, *xs): return super().forward(*xs)
""")
    c = component("n.MyHead")
    assert c.native and "num_classes" in c.Args.model_fields
    data = yaml.safe_load((ROOT / "configs" / "models" / "yolox_nano.yaml").read_text())
    data["nodes"][-1]["type"] = "n.MyHead"
    from cvlib.tasks import check_graph

    spec = load_graph_spec(data)
    assert check_graph(spec) == [] and build_graph_model(spec)(torch.zeros(1, 3, 64, 64)) is not None


def test_the_helper_survives_the_users_code(tmp_path):
    s = add(tmp_path / "loop.py", "import time\nprint('hello')\nclass M(nn.Identity): pass\n")
    out = helper.own_components()["sources"][0]
    assert out["components"][0]["name"] == "loop.M" and not out["problems"]  # the print is not taken for an answer
    s.path.write_text("while True: pass\n")
    add(tmp_path / "good.py", "class G(nn.Identity): pass\n")
    helper.helper().timeout = 6
    try:
        loop, good = helper.own_components()["sources"]
        assert "did not finish within 6 s" in loop["problems"][0]["message"] and loop["problems"][0]["file"]
        assert good["components"][0]["name"] == "good.G"
        t0 = time.monotonic()  # it is not waited for again
        assert helper.own_components()["sources"][0]["problems"] == loop["problems"]
        with pytest.raises(CustomError, match="did not finish"):
            helper.ask_about(["loop.M", "good.G"], "check", kind="loop.M")
        assert time.monotonic() - t0 < 4
    finally:
        helper.helper().timeout = 60
    s.path.write_text("import os\nos._exit(3)\n")
    crash, good = helper.own_components()["sources"]
    assert "ended unexpectedly" in crash["problems"][0]["message"] and good["components"]
    s.path.write_text("import sys\nsys.exit('bye')\n")
    assert "SystemExit: bye" in helper.own_components()["sources"][0]["problems"][0]["message"]
    s.path.write_text("from torch import nn\nclass M(nn.Identity): pass\n")
    assert helper.own_components()["sources"][0]["components"]
    assert helper.helper().ask("check", kind="loop.M", inputs=[[8, "4"]])[0]["text"] == "(C=8, stride=4)"


def test_the_helper_follows_the_home(tmp_path, monkeypatch):
    for name in ("one", "two"):
        monkeypatch.setenv("CVLIB_HOME", str(tmp_path / name))
        f = tmp_path / f"{name}.py"
        f.write_text("from torch import nn\n\n\nclass Block(nn.Module):\n    def forward(self, x):\n        return x\n")
        sources.add_source(f)
        assert [s["name"] for s in helper.own_components()["sources"]] == [name]


def test_only_known_code_runs(tmp_path):
    s = add(tmp_path / "k.py", "class M(nn.Identity): pass\n")
    code = tmp_path / "run" / "code"
    assert write_snapshot(["k.M"], code) == str(code) and write_snapshot([], tmp_path / "x") is None
    assert component("k.M", code).cls is not component("k.M").cls
    s.path.unlink()
    assert component("k.M", code)
    kept = code / "k" / "k.py"
    kept.write_text(kept.read_text() + "x = 1\n")
    with pytest.raises(CustomError, match="cvlib modules trust"):
        component("k.M", code)
    trust(tmp_path / "run")
    assert component("k.M", code)
    manifest = json.loads((code / "modules.json").read_text())
    manifest["sources"][0]["path"] = "../../../evil.py"
    (code / "modules.json").write_text(json.dumps(manifest))
    trust(code)
    with pytest.raises(CustomError, match="leaves the folder"):
        read_snapshot(code)
    # the folder is never named by a recipe
    recipe = tmp_path / "r.yaml"
    recipe.write_text(f"_code: {code}\nmodel: m.yaml\n")
    assert "_code" not in load_recipe(recipe)


def test_switched_off(tmp_path):
    add(tmp_path / "k.py", "class M(nn.Identity): pass\n")
    sources.set_enabled(False)
    for action in (lambda: component("k.M"), lambda: sources.add_source(tmp_path / "k.py"), helper.own_components):
        with pytest.raises(CustomError, match="switched off"):
            action()


# ---------------------------------------------------------------------------- the whole way
@pytest.fixture()
def own_recipe(tmp_path, synthetic_cls):
    """A copy of the example with its recipe: ``(recipe, the user's file)``."""
    folder = tmp_path / "mine"
    shutil.copytree(EXAMPLE, folder)
    sources.add_source(folder / "blocks.py")
    data = yaml.safe_load(CLS_SMOKE.read_text(encoding="utf-8"))
    data["model"] = str(folder / "classifier.yaml")
    recipe = folder / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(data), encoding="utf-8")
    return recipe, folder / "blocks.py", cls_sets(synthetic_cls)


def test_train_change_the_file_evaluate_resume_predict_export(own_recipe, tmp_path, synthetic_cls, capsys):
    recipe, file, sets = own_recipe
    run = tmp_path / "run"
    base = ["--device", "cpu"]
    assert cli_main(["train", str(recipe), "--work-dir", str(run), *base, "--set", *sets, "schedule.epochs=1"]) == 0
    assert (run / "code" / "blocks" / "blocks.py").read_text() == file.read_text()

    def evaluate(name: str) -> dict:
        out = tmp_path / name
        assert cli_main(["eval", str(recipe), "--weights", str(run / "best.pt"), "--save", str(out), *base, "--set",
                         *sets]) == 0
        return json.loads(out.read_text())["metrics"]

    first = evaluate("a.json")
    file.write_text(file.read_text().replace("self.p3 = DownBlock(width * 2, width * 4)",
                                             "self.p3 = DownBlock(width * 2, width * 6)"))  # other tensors now
    assert evaluate("b.json") == first
    file.write_text("class Broken(")
    assert evaluate("c.json") == first
    assert cli_main(["train", str(recipe), "--work-dir", str(run), "--resume", str(run / "last.pt"), *base, "--set",
                     *sets, "schedule.epochs=2"]) == 0
    image = next((synthetic_cls).rglob("*.png"), None) or next(synthetic_cls.rglob("*.jpg"))
    assert cli_main(["predict", str(recipe), str(image), "--weights", str(run / "best.pt"), "--output",
                     str(tmp_path / "out.png"), *base, "--set", *sets]) == 0
    assert cli_main(["bench", str(recipe), "--weights", str(run / "best.pt"), "--iters", "1", "--warmup", "0", *base,
                     "--set", *sets]) == 0
    from cvlib.pipeline.runner import run_pipeline
    from cvlib.pipeline.spec import PipelineSpec
    from cvlib.pipeline.templates import template

    spec = template("classify-images", images=str(image), recipe=str(recipe), weights=str(run / "best.pt")).to_dict()
    spec["nodes"]["classifier"]["params"]["overrides"] = sets
    run_pipeline(PipelineSpec.from_dict(spec), tmp_path / "pipe", device="cpu", log=lambda *_: None)
    # weights away from their run use today's files, also when those change under a loaded model
    from cvlib.engine.inference import InferenceService

    shutil.copyfile(EXAMPLE / "blocks.py", file)
    alone = str(shutil.copyfile(run / "best.pt", tmp_path / "alone.pt"))
    service = InferenceService("cpu")
    model = service.load(recipe, alone, sets)
    assert service.load(recipe, alone, sets) is model
    file.write_text(file.read_text() + "\n# changed\n")
    assert service.load(recipe, alone, sets) is not model
    file.write_text("class Broken(")
    pytest.importorskip("onnxruntime")
    assert cli_main(["export", str(recipe), "--weights", str(run / "best.pt"), "--output", str(tmp_path / "m.onnx"),
                     "--check", "--set", *sets]) == 0
    capsys.readouterr()
    assert cli_main(["train", str(recipe), "--work-dir", str(tmp_path / "new"), *base, "--set", *sets]) == 2
    assert "blocks.py, line 1: SyntaxError" in capsys.readouterr().err


def test_a_queued_job_keeps_the_code_of_that_moment(own_recipe, tmp_path):
    from cvlib.scheduler import Scheduler
    from cvlib.scheduler.scheduler import SchedulerConfig

    recipe, file, sets = own_recipe
    sch = Scheduler(tmp_path / "q.db", SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"))
    job = sch.add(recipe, overrides=[*sets, "schedule.epochs=1"])
    assert (Path(job.work_dir) / "code" / "blocks" / "blocks.py").is_file()
    file.write_text("raise RuntimeError('half-finished edit')\n")
    end = time.time() + 120
    while sch.get(job.id).status not in ("done", "failed") and time.time() < end:
        sch.tick()
        time.sleep(0.2)
    log = (Path(job.work_dir) / "job.log").read_text()
    assert sch.get(job.id).status == "done", log[-2000:]
    best = str(Path(job.work_dir) / "best.pt")
    assert sch.add(recipe, kind="eval", overrides=sets, extra_args=["--weights", best]).id
    with pytest.raises(ValueError, match="has no class Pyramid"):
        sch.add(recipe, overrides=sets)
    with pytest.raises(ValueError, match="has no class Pyramid"):
        sch.add(recipe, kind="bench", overrides=sets)


def test_command_line(tmp_path, capsys):
    assert cli_main(["modules"]) == 0 and "no modules yet" in capsys.readouterr().out
    assert cli_main(["modules", "add", str(EXAMPLE / "blocks.py")]) == 0
    out = capsys.readouterr().out
    assert "blocks.DownBlock([in_channels], out_channels, depth=1)" in out
    assert cli_main(["modules", "check", "blocks.DownBlock", "--in", "32/8", "--set", "out_channels=48"]) == 0
    assert capsys.readouterr().out.strip() == "output 0: (C=48, stride=16)"
    for args, message in ((["check", "blocks.DownBlock"], "out_channels"), (["check", "blocks.X"], "unknown component"),
                          (["check", "blocks.ChannelGate", "--in", "x"], "CHANNELS/STRIDE"),
                          (["check", "blocks.ChannelGate", "--in", "8/0"], "error"), (["rm", "x"], "no source"),
                          (["add", str(tmp_path / "x.py")], "does not exist"), (["trust", str(tmp_path)], "no code")):
        assert cli_main(["modules", *args]) == 2 and message in capsys.readouterr().err, args
    assert cli_main(["modules", "rm", "blocks"]) == 0 and not sources.sources()


# ---------------------------------------------------------------------------- the server
@pytest.fixture()
def client(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cvlib.scheduler.scheduler import SchedulerConfig
    from cvlib.server import ServerConfig, create_app

    def make(**kw):
        return TestClient(create_app(ServerConfig(db=str(tmp_path / "q.db"), run_scheduler=False, **kw,
                                                  scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"))))
    return make


def test_the_server_lists_adds_and_checks(client, tmp_path):
    c = client()
    assert c.get("/api/modules").json() == {"enabled": True, "sources": []}
    r = c.post("/api/modules", json={"path": f" {EXAMPLE / 'blocks.py'} "})
    assert r.status_code == 201 and [x["name"] for x in r.json()["components"]][0] == "blocks.ChannelGate"
    graph_yaml = (EXAMPLE / "classifier.yaml").read_text()
    info = c.post("/api/graph/validate", json={"yaml": graph_yaml, "params": True}).json()
    nodes = {n["id"]: n for n in info["nodes"]}
    assert info["valid"] and nodes["backbone"]["category"] == "own" and len(nodes["backbone"]["out_shapes"]) == 3
    assert nodes["gate"]["params"] > 0 and nodes["head"]["out_shapes"][0]["channels"] == 10
    assert "blocks" not in sys.modules
    r = c.post("/api/graphs", json={"name": "mine", "yaml": graph_yaml})
    assert r.status_code == 201 and r.json()["valid"]
    r = c.post("/api/recipes", json={"base": str(CLS_SMOKE), "graph": r.json()["id"], "name": "mine"})
    assert r.status_code == 201, r.text
    first = c.get("/api/modules").json()["sources"][0]["stamp"]
    assert first and c.get("/api/modules").json()["sources"][0]["stamp"] == first
    broken = c.post("/api/graph/validate", json={"yaml": graph_yaml.replace("blocks.PoolHead", "blocks.Nope")}).json()
    assert broken["issues"][0]["node"] == "head" and "blocks.Nope" in broken["issues"][0]["message"]
    for path in (str(tmp_path / "none.py"), str(ROOT / "README.md")):
        assert c.post("/api/modules", json={"path": path}).status_code == 422
    assert c.delete("/api/modules/blocks").status_code == 204 and c.delete("/api/modules/blocks").status_code == 422


def test_the_server_can_refuse_own_modules(client):
    sources.add_source(EXAMPLE / "blocks.py")
    c = client(own_modules=False)
    assert c.get("/api/modules").json() == {"enabled": False, "sources": []}
    assert c.post("/api/modules", json={"path": str(EXAMPLE / "blocks.py")}).status_code == 403
    info = c.post("/api/graph/validate", json={"yaml": (EXAMPLE / "classifier.yaml").read_text()}).json()
    assert not info["valid"] and "switched off" in info["issues"][0]["message"]


def test_which_addresses_let_other_machines_in():
    from cvlib.cli.main import _only_this_machine

    assert [_only_this_machine(h) for h in ("127.0.0.1", "::1", "localhost", "127.0.0.9")] == [True] * 4
    assert not any(_only_this_machine(h) for h in ("0.0.0.0", "::", "192.168.1.5", "my-host"))


def test_layers_that_learn_their_size_and_outputs_that_change(tmp_path):
    add(tmp_path / "l.py", """
class Lazy(nn.Module):
    def __init__(self, out: int = 16):
        super().__init__()
        self.c = nn.Sequential(nn.LazyConv2d(out, 3, padding=1), nn.LazyBatchNorm2d())
    def forward(self, x): return self.c(x)
class Aux(nn.Module):
    def forward(self, x): return (x, x) if self.training else x
""")
    spec = {"name": "g", "inputs": [{"id": "image", "channels": 3}], "outputs": ["c"], "nodes": [
        {"id": "a", "type": "l.Lazy", "in": ["image"]}, {"id": "c", "type": "l.Lazy", "in": ["a"]}]}
    model = build_graph_model(load_graph_spec(spec))
    assert model.training and sum(p.numel() for p in model.parameters()) == 3 * 16 * 9 + 16 * 16 * 9 + 6 * 16
    spec["nodes"][0]["type"] = "l.Aux"
    model = build_graph_model(load_graph_spec(spec))
    assert model.eval()(torch.zeros(1, 3, 16, 16)).shape == (1, 16, 16, 16)
    with pytest.raises(ValueError, match="node 'a': l.Aux gives 2 outputs here, but 1"):
        model.train()(torch.zeros(2, 3, 16, 16))


@pytest.mark.parametrize("lang", ["en", "zh-TW"])
def test_the_tutorial_in_the_documentation(lang, tmp_path, capsys):
    import re

    text = (ROOT / "docs" / lang / "features" / "own-modules.md").read_text(encoding="utf-8")
    first, second = re.findall(r"```python\n(.*?)```", text, re.S)
    (tmp_path / "attention.py").write_text(first, encoding="utf-8")
    assert cli_main(["modules", "add", str(tmp_path / "attention.py")]) == 0
    capsys.readouterr()
    command = re.search(r"cvlib modules check (.*)", text)[1].split()
    assert cli_main(["modules", "check", *command]) == 0
    assert capsys.readouterr().out.strip() in text
    add(tmp_path / "odd.py", second)
    assert shapes("odd.Odd", (8, 4)) == [Shape.feature(16, 8)]
    node = yaml.safe_load(re.search(r"```yaml\n(.*?)```", text, re.S)[1])[0]
    data = yaml.safe_load((ROOT / "configs" / "models" / "yolox.yaml").read_text(encoding="utf-8"))
    data["nodes"].insert(-1, node)
    data["nodes"][-1]["in"][-1] = node["id"]
    assert build_graph_model(load_graph_spec(data)) is not None

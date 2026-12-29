"""Own losses, metrics and experiments: losses.py, own_metrics.py, experiment.py, kits/own.py and trial.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from conftest import CLS_SMOKE, ROOT, SEG_SMOKE, cls_sets, seg_sets

from cvlib.cli.main import main
from cvlib.core.config import load_recipe
from cvlib.custom import sources
from cvlib.custom.binding import OwnCall
from cvlib.custom.errors import CustomError
from cvlib.custom.identity import code_hash
from cvlib.engine.trial import trainer_class, trial
from cvlib.kits.own import OwnModel, OwnTrainer
from cvlib.tasks import check_recipe

EXAMPLES = ROOT / "examples" / "own_training"
YOLOX_SMOKE = ROOT / "configs" / "recipes" / "yolox_synthetic_smoke.yaml"
QUIET = ["train.tensorboard=false", "train.log_interval=1", "data.num_workers=0"]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))


def add(tmp_path: Path, name: str, text: str) -> Path:
    f = tmp_path / f"{name}.py"
    f.write_text(text, encoding="utf-8")
    sources.add_source(f)
    return f


def yolox_sets(data: Path) -> list[str]:
    return [f"data.{s}.{k}={v}" for s in ("train", "val")
            for k, v in (("ann_file", data / f"{s}.json"), ("img_dir", data / s))] + ["data.img_size=128"]


def lines(work: Path, phase: str) -> list[dict]:
    rows = [json.loads(x) for x in (work / "metrics.jsonl").read_text().splitlines()]
    return [r for r in rows if r["phase"] == phase]


# ---------------------------------------------------------------------------- losses in the built-in tasks
CASES = {
    "classify": (CLS_SMOKE, "{type: losses.focal, args: {gamma: 1.5}, weight: 0.5}", "focal"),
    "semantic_seg": (SEG_SMOKE, "{type: losses.dice}", "dice"),
    "detect": (YOLOX_SMOKE, "{type: losses.ObjectCount, name: objects, weight: 2}", "objects"),
}


@pytest.fixture
def case(request, synthetic_cls, synthetic_seg, synthetic_dataset):
    base, term, name = CASES[request.param]
    sets = {"classify": lambda: cls_sets(synthetic_cls), "semantic_seg": lambda: seg_sets(synthetic_seg),
            "detect": lambda: yolox_sets(synthetic_dataset)}[request.param]()
    sources.add_source(EXAMPLES / "losses.py")
    return base, [*sets, *QUIET, "train.max_steps=2", "train.batch=4"], term, name


@pytest.mark.parametrize("case", list(CASES), indirect=True)
def test_loss_beside_the_criterion(case, tmp_path):
    base, sets, term, name = case
    recipe = load_recipe(base, [*sets, f"losses=[criterion, {term}]"])
    assert check_recipe(recipe)[0] == []
    r = trial(recipe)
    assert r.ok, r.text()
    assert {"criterion", name} <= set(r.losses)
    work = tmp_path / "run"
    trainer_class(recipe)(recipe, work, device="cpu").train()
    row = lines(work, "train")[0]
    assert row["loss"] == pytest.approx(row["criterion"] + row[name], rel=1e-3)
    assert (work / "code" / "losses" / "losses.py").is_file()  # the code of the run


def test_loss_alone_changes_the_training(synthetic_cls, tmp_path):
    sources.add_source(EXAMPLES / "losses.py")
    recipe = load_recipe(CLS_SMOKE, [*cls_sets(synthetic_cls), *QUIET, "train.max_steps=2",
                                     "losses=[{type: losses.focal}, {type: losses.activity, node: neck, weight: 0.1}]"])
    node = check_recipe(recipe)[0]
    assert "has no node 'neck'" in node[0]
    from cvlib.graph.spec import load_graph_spec

    some = load_graph_spec(recipe["model"]).nodes[0].id
    recipe["losses"][1]["node"] = some
    trainer_class(recipe)(recipe, tmp_path / "run", device="cpu").train()
    row = lines(tmp_path / "run", "train")[0]
    assert set(row) >= {"loss", "focal", "activity"} and "loss_cls" not in row


@pytest.mark.parametrize(("losses", "message"), [
    ("{type: losses.focal}", "losses is a list"),
    ("[]", "no term"),
    ("[{type: losses.focal, weight: 0}]", "no term"),
    ("[{type: losses.focal, weight: heavy}]", "must be a number"),
    ("[{type: losses.focal, gamma: 2}]", "under args"),
    ("[{type: losses.nothing}]", "no class or function nothing"),
    ("[{type: other.focal}]", "no source named 'other'"),
    ("[{type: losses.focal}, {type: losses.focal}]", "taken"),
    ("[{type: losses.focal, name: lr}]", "taken"),
    ("[{type: focal}]", "neither the word criterion"),
    ("[{weight: 2}]", "needs a type"),
])
def test_loss_section_is_checked(losses, message):
    sources.add_source(EXAMPLES / "losses.py")
    errors = check_recipe(load_recipe(CLS_SMOKE, [f"losses={losses}"]), scan_data=False)[0]
    assert errors and message in errors[0], errors


def test_own_criterion_points_to_losses():
    errors = check_recipe(load_recipe(CLS_SMOKE, ["criterion.type=losses.focal"]), scan_data=False)[0]
    assert "losses: [{type: losses.focal}]" in errors[0]


@pytest.mark.parametrize(("body", "message"), [
    ("return logits.argmax(1).float().mean()", "gives no gradient"),
    ("return logits", "must be one number"),
    ("return (logits.sum() * 0) / 0", "not a finite number"),
    ("return logits[:, :1] @ labels.float()", "line 3"),
    ("return {'a': logits.mean(), 'b': 'x'}", "a tensor"),
    ("return (logits * 0).sqrt().sum()", "gradient of the loss 'bad' is not finite"),
    ("return logits.sum() + undefined_name", "NameError"),
])
def test_trial_names_the_faulty_loss(body, message, synthetic_cls, tmp_path):
    add(tmp_path, "mine", f"import torch\ndef bad(logits, labels):\n    {body}\n")
    r = trial(load_recipe(CLS_SMOKE, [*cls_sets(synthetic_cls), "losses=[criterion, {type: mine.bad}]"]))
    assert not r.ok and message in r.text(), r.text()


def test_trial_of_an_unchanged_recipe(synthetic_cls):
    r = trial(load_recipe(CLS_SMOKE, cls_sets(synthetic_cls)))
    assert r.ok and "loss" in r.losses


# ---------------------------------------------------------------------------- how arguments are found
def test_arguments_by_name(tmp_path):
    add(tmp_path, "f", """
import torch
def second(out, anything): return anything
def named(out, step, labels, *, scale=2): return labels, step, scale
def all_of_it(out, targets): return targets
def only_model(model): return model
def missing(out, a, b): return a
def boxes(out, boxes, labels): return boxes, labels
class Thing:
    def __init__(self, k): self.k = k
    def __call__(self, out, labels=None): return self.k, labels
imported = torch.nn.functional.l1_loss
""")
    one = [{"labels": torch.tensor([1])}, {"labels": torch.tensor([0])}]
    det = [{"boxes": torch.zeros(2, 4), "labels": torch.zeros(2)}] * 2
    ctx = {"step": 7, "model": "m"}
    out = torch.zeros(2, 3)
    assert OwnCall("f.second")(out, one, ctx).tolist() == [1, 0]
    labels, step, scale = OwnCall("f.named", {"scale": 5})(out, one, ctx)
    assert (labels.tolist(), step, scale) == ([1, 0], 7, 5)
    assert OwnCall("f.all_of_it")(out, one, ctx) is one
    assert OwnCall("f.second")(out, det, ctx) is det  # more than one target: all of them
    assert OwnCall("f.only_model")(out, one, ctx) == "m"
    b, lab = OwnCall("f.boxes")(out, det, ctx)
    assert isinstance(b, list) and isinstance(lab, list)  # also when every picture has as many
    k, lab = OwnCall("f.Thing", {"k": 3})(out, one, ctx)
    assert k == 3 and lab.tolist() == [1, 0]
    with pytest.raises(CustomError, match="'b' has no value"):
        OwnCall("f.missing")(out, one, ctx)
    with pytest.raises(CustomError, match="no argument 'q'"):
        OwnCall("f.second", {"q": 1})
    assert float(OwnCall("f.imported")(torch.ones(2, 1), [{"depth": torch.zeros(1)}] * 2, {})) == 1


def test_functions_in_a_folder(tmp_path):
    pkg = tmp_path / "study"
    pkg.mkdir()
    (pkg / "helpers.py").write_text("def twice(x):\n    return 2 * x\n")
    (pkg / "cost.py").write_text("from helpers import twice\ndef mean(out):\n    return twice(out.mean())\n")
    (pkg / "script.py").write_text("raise SystemExit('this file is not to be run')\n")
    sources.add_source(pkg)
    assert float(OwnCall("study.cost.mean")(torch.ones(2), [], {})) == 2
    (pkg / "helpers.py").write_text("def twice(x):\n    return 3 * x + 0\n")  # another size
    assert float(OwnCall("study.cost.mean")(torch.ones(2), [], {})) == 3
    with pytest.raises(CustomError, match="no class or function other"):
        OwnCall("study.cost.other")


def test_code_hash_follows_what_is_used(tmp_path):
    text = """
import torch
LIMIT = 3
def helper(x): return x * LIMIT
def metric(out, labels):
    '''Words.'''
    return helper(out)
class Model(torch.nn.Module):
    width = 1
    def evaluate(self, loader): return self.part(loader)
    def part(self, x): return helper(x)
    def training_step(self, b): return b
"""
    f = add(tmp_path, "h", text)
    first, method = code_hash("h.metric"), code_hash("h.Model", method="evaluate")
    f.write_text(text.replace("Words.", "Other words, longer.").replace("width = 1", "width = 100")
                 .replace("return b\n", "return b + 1\n"))
    assert code_hash("h.metric") == first and code_hash("h.Model", method="evaluate") == method
    f.write_text(text.replace("LIMIT = 3", "LIMIT = 40"))
    assert code_hash("h.metric") != first and code_hash("h.Model", method="evaluate") != method
    assert code_hash("h.metric", args={"a": 1}) != code_hash("h.metric")
    assert code_hash("h.gone") is None


# ---------------------------------------------------------------------------- metrics of the user's in built-in tasks
def test_own_metric(synthetic_cls, tmp_path, capsys):
    sources.add_source(EXAMPLES / "losses.py")
    f = add(tmp_path, "seen", """
class Count:
    def __init__(self): self.n = 0
    def update(self, out, labels): self.n += len(labels)
    def compute(self): return self.n
""")
    section = ("metrics=[{type: losses.confidence_error, better: lower, name: error}, "
               "{type: seen.Count, better: higher, name: images}]")
    sets = [*cls_sets(synthetic_cls), *QUIET, "schedule.epochs=1", section]
    recipe = load_recipe(CLS_SMOKE, sets)
    work = tmp_path / "run"
    last = trainer_class(recipe)(recipe, work, device="cpu").train()
    assert last["images"] == 9 and 0 <= last["error"] <= 1
    assert lines(work, "val")[-1]["error"] == last["error"]
    f.write_text("raise RuntimeError('the run has a copy of its own')\n")
    code = main(["eval", str(CLS_SMOKE), "--weights", str(work / "best.pt"), "--device", "cpu", "--batch", "4",
                 "--workers", "0", "--save", str(tmp_path / "result.json"), "--set", *sets])
    assert code == 0, capsys.readouterr()
    rec = json.loads((tmp_path / "result.json").read_text())
    assert rec["metrics"]["error"] == pytest.approx(last["error"], abs=1e-5)  # another batch size, the same number
    assert rec["own_metrics"]["error"]["better"] == "lower" and rec["own_metrics"]["error"]["code"]


@pytest.mark.parametrize("case", ["semantic_seg", "detect"], indirect=True)
def test_own_metric_in_other_tasks(case, tmp_path):
    base, sets, _, _ = case
    add(tmp_path, "m", """
def mean_target(out, targets, image_size):
    return [float(next(iter(t.values())).float().mean()) if len(next(iter(t.values()))) else None for t in targets]
def found(out, targets, predictions):
    return len(predictions) / len(targets)
""".replace(" else None for", " else 0.0 for"))
    recipe = load_recipe(base, [*sets, "metrics=[{type: m.mean_target, better: higher}, "
                                       "{type: m.found, better: higher}]"])
    r = trial(recipe)
    assert r.ok and r.metrics["found"] == 1, r.text()
    last = trainer_class(recipe)(recipe, tmp_path / "run", device="cpu").train()
    assert last["found"] == 1 and last["mean_target"] > 0


@pytest.mark.parametrize(("metrics", "message"), [
    ("[{type: losses.confidence_error}]", "better: higher"),
    ("[{type: losses.gone, better: lower}]", "no class or function gone"),
    ("[{type: accuracy, better: lower}]", "none of your functions"),
])
def test_metric_section_is_checked(metrics, message):
    sources.add_source(EXAMPLES / "losses.py")
    errors = check_recipe(load_recipe(CLS_SMOKE, [f"metrics={metrics}"]), "eval", scan_data=False)[0]
    assert errors and message in errors[0], errors


# ---------------------------------------------------------------------------- experiments
def own(recipe: str, *sets: str) -> dict:
    return load_recipe(EXAMPLES / recipe, ["train.tensorboard=false", *sets])


def weights(path: Path) -> dict:
    return torch.load(path, weights_only=True)


def same(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b


@pytest.mark.parametrize(("recipe", "whole", "part"), [
    ("fit_picture.yaml", ["schedule.epochs=4", "args.size=16"], ["train.max_steps=2"]),
    ("blobs.yaml", ["train.steps=160", "train.eval_steps=40", "args.blobs=20"], []),
])
def test_resume_equals_an_uninterrupted_run(recipe, whole, part, tmp_path):
    sources.add_source(EXAMPLES / "curves.py")
    OwnTrainer(own(recipe, *whole), tmp_path / "a", device="cpu").train()
    t = OwnTrainer(own(recipe, *whole), tmp_path / "b", device="cpu")
    saved = t._save_epoch

    def stop() -> None:  # the process ends right after the second checkpoint, before its evaluation
        saved()
        if t.epoch == 2:
            raise KeyboardInterrupt

    t._save_epoch = stop
    with pytest.raises(KeyboardInterrupt):
        t.train()
    OwnTrainer(own(recipe, *whole), tmp_path / "b", device="cpu", resume=tmp_path / "b" / "last.pt").train()
    a, b = weights(tmp_path / "a" / "last.pt"), weights(tmp_path / "b" / "last.pt")
    assert a["step"] == b["step"]
    for k in ("model", "optimizer", "rng"):
        assert same(a[k], b[k]), k


def test_number_of_parameters_changes(tmp_path, capsys):
    f = tmp_path / "curves.py"
    f.write_text((EXAMPLES / "curves.py").read_text())
    sources.add_source(f)
    recipe = own("blobs.yaml", "train.steps=160", "train.eval_steps=80", "args.blobs=20")
    last = OwnTrainer(recipe, tmp_path / "run", device="cpu").train()
    n = len(weights(tmp_path / "run" / "last.pt")["model"]["place"])
    assert n > 20 and last["blobs"] == n
    report = json.loads((tmp_path / "run" / "report.json").read_text())
    assert report["best_metric"] == "psnr" and report["metric_info"]["blobs"]["better"] == "lower"
    assert (tmp_path / "run" / report["files"][0]["file"]).read_text().count("\n") == n - 1
    assert (tmp_path / "run" / report["samples"][0]["image"]).is_file()
    f.write_text("raise RuntimeError('changed since')\n")  # the run has its own copy
    out = tmp_path / "eval" / "result.json"
    assert main(["eval", str(EXAMPLES / "blobs.yaml"), "--weights", str(tmp_path / "run" / "best.pt"), "--device",
                 "cpu", "--save", str(out)]) == 0, capsys.readouterr()
    rec = json.loads(out.read_text())
    assert rec["metric"] == "psnr" and rec["own_metrics"]["psnr"]["code"] == report["metric_info"]["psnr"]["code"]
    assert rec["metrics"]["psnr"] == pytest.approx(report["metrics"]["psnr"], abs=1e-3)


PLAIN = """
import torch
from torch import nn
class Plain(nn.Module):
    metrics = {"error": "lower"}
    def __init__(self, bias=True):
        super().__init__()
        self.a = nn.Linear(2, 1, bias=bias)
        self.b = nn.Linear(2, 1)
    def dataset(self, split, data):
        x = torch.randn(40, 2, generator=torch.Generator().manual_seed(len(split)))
        return [{"x": v, "y": v.sum()[None], "name": str(i)} for i, v in enumerate(x)]
    def training_step(self, batch):
        STEP
    def validation_step(self, batch):
        return {"error": (self.a(batch["x"]) - batch["y"]).abs().mean()}
    def predict(self, image):
        return {"mean": image.mean(), "image": image[..., ::-1]}
"""
GOOD = "return {'fit': ((self.a(batch['x']) - batch['y']) ** 2).mean(), 'small': 0.01 * self.b.weight.abs().sum()}"


def plain(tmp_path: Path, step: str = GOOD, **more) -> dict:
    add(tmp_path, "p", PLAIN.replace("STEP", step))
    f = tmp_path / "plain.yaml"
    f.write_text(json.dumps({"experiment": "p.Plain", "train": {"batch": 8, "tensorboard": False},
                             "schedule": {"epochs": 3}, "optim": {"type": "SGD", "lr": 0.1}, **more}))
    return load_recipe(f)


def test_a_plain_module_is_an_experiment(tmp_path):
    recipe = plain(tmp_path)
    r = trial(recipe)
    assert r.ok and set(r.losses) == {"loss", "fit", "small"} and "error" in r.metrics, r.text()
    assert any("b.bias" in n for n in r.notes)
    last = OwnTrainer(recipe, tmp_path / "run", device="cpu").train()
    assert last["error"] < 0.5
    m = OwnModel(load_recipe(tmp_path / "plain.yaml", None, tmp_path / "run" / "best.pt"),
                 str(tmp_path / "run" / "best.pt"), "cpu")
    import numpy as np

    p = m.predict(np.full((4, 5, 3), [0, 0, 30], np.uint8))  # red, as OpenCV reads it
    assert p.data == {"mean": 10.0} and p.image[0, 0].tolist() == [30, 0, 0]


@pytest.mark.parametrize(("step", "message"), [
    ("return self.a(batch['z']).mean()", "KeyError"),
    ("return self.a(batch['x'].T).mean()", "p.py, line 14"),
    ("return self.a(batch['x'])", "is a .mean() missing"),
    ("return self.a(batch['x']).mean().detach()", "does not depend on any parameter"),
    ("return self.a(batch['x']).mean() / 0", "not a finite number"),
    ("return 'nothing'", "a tensor with one number"),
])
def test_trial_of_a_faulty_experiment(step, message, tmp_path):
    r = trial(plain(tmp_path, step))
    assert not r.ok and message in r.text(), r.text()


def test_other_faults_of_experiments(tmp_path):
    recipe = plain(tmp_path)
    for text, message in (
            (PLAIN.replace('metrics = {"error": "lower"}', ""), "does not say which way"),
            (PLAIN.replace('"lower"', '"small"'), "which way is better"),
            (PLAIN.replace('return {"error"', 'return {"other"'), "is a higher or a lower 'other'"),
            (PLAIN.replace("training_step", "step"), "a class with a training_step"),
            (PLAIN.replace("return [{", "return []\n        [{"), "training set is empty")):
        (tmp_path / "p.py").write_text(text.replace("STEP", GOOD))
        r = trial(recipe)
        assert not r.ok and message in r.text(), r.text()
    for change, message in ({"model": "x.yaml"}, "remove the section model"), ({"experiment": "p"}, "a class of yours"):
        assert message in check_recipe({**recipe, **change})[0][0]
    assert "no 'export'" in check_recipe(recipe, "export")[0][0]


def test_two_optimizers_need_the_argument(tmp_path):
    recipe = plain(tmp_path)
    text = PLAIN.replace("STEP", "return self.a(batch['x']).mean()")
    text += "    def optimizers(self):\n" \
            "        return {k: torch.optim.SGD(getattr(self, k).parameters(), 0.1) for k in 'ab'}\n"
    (tmp_path / "p.py").write_text(text)
    assert "needs the second argument" in trial(recipe).text()
    (tmp_path / "p.py").write_text(text.replace("training_step(self, batch)", "training_step(self, batch, which)")
                                   .replace("return self.a(b", "return None if which == 'b' else self.a(b"))
    r = trial(recipe)
    assert r.ok and list(r.losses) == ["a_loss"], r.text()
    (tmp_path / "p.py").write_text(text.replace("training_step(self, batch)", "training_step(self, batch, which)"))
    assert "does not depend on any parameter" in trial(recipe).text()  # a is not trained by b's step


def test_steps_schedule_and_fine_tuning(tmp_path):
    recipe = plain(tmp_path, train={"batch": 8, "steps": 25, "eval_steps": 10, "accumulate": 2, "log_interval": 1,
                                    "tensorboard": False},
                   schedule={"type": "cosine", "warmup_epochs": 0})
    OwnTrainer(recipe, tmp_path / "run", device="cpu").train()
    rows = lines(tmp_path / "run", "train")
    assert [r["step"] for r in rows] == list(range(1, 26)) and rows[0]["lr"] > rows[-1]["lr"]
    assert [r["step"] for r in lines(tmp_path / "run", "val")] == [10, 20, 25]
    longer = load_recipe(tmp_path / "plain.yaml", ["train.steps=40"])
    t = OwnTrainer(longer, tmp_path / "run", device="cpu", resume=tmp_path / "run" / "last.pt")
    t.train()
    assert t.step == 40
    tuned = {**load_recipe(tmp_path / "plain.yaml"), "pretrained": {"path": str(tmp_path / "run" / "best.pt")}}
    t = OwnTrainer(tuned, tmp_path / "tuned", device="cpu")
    assert t.step == 0 and same(t.exp.state_dict(), weights(tmp_path / "run" / "best.pt")["model"])


def test_command_line(tmp_path, capsys):
    sources.add_source(EXAMPLES / "curves.py")
    assert main(["try", str(EXAMPLES / "blobs.yaml"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert main(["try", str(EXAMPLES / "blobs.yaml"), "--set", "args.colour=1"]) == 1
    assert "unexpected keyword argument 'colour'" in capsys.readouterr().out
    assert main(["try", str(tmp_path / "gone.yaml")]) == 2  # wrong input, not a training that fails


def test_queue_runs_an_experiment(tmp_path):
    from cvlib.compare import Results
    from cvlib.scheduler.scheduler import Scheduler, SchedulerConfig

    sources.add_source(EXAMPLES / "curves.py")
    sch = Scheduler(tmp_path / "q.db", SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"))
    job = sch.add(EXAMPLES / "blobs.yaml", overrides=["train.steps=40", "train.eval_steps=20"])
    assert (Path(job.work_dir) / "code" / "modules.json").is_file()
    with pytest.raises(ValueError, match="no 'bench'"):
        sch.add(EXAMPLES / "blobs.yaml", kind="bench")
    import time

    end = time.time() + 90
    while sch.get(job.id).status not in ("done", "failed") and time.time() < end:
        sch.tick()
        time.sleep(0.2)
    job = sch.get(job.id)
    assert job.status == "done", (Path(job.work_dir) / "log.txt").read_text()[-2000:]
    res = Results(sch)
    info = res.recipe(job)
    assert (info["task"], info["metric"], info["better"]) == ("own", "psnr", "higher")
    assert res.best(job)[0] is not None


def test_a_loss_with_weights_of_its_own(synthetic_cls, tmp_path, capsys):
    """Learned weighting: the parameters of a loss are trained, resumed, and in nobody's way in an evaluation."""
    add(tmp_path, "w", """
import torch
class Weighted(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.log_var = torch.nn.Parameter(torch.zeros(1))
    def forward(self, logits, labels):
        return (-self.log_var).exp() * torch.nn.functional.cross_entropy(logits, labels) + self.log_var
""")
    sets = [*cls_sets(synthetic_cls), *QUIET, "schedule.epochs=2", "schedule.warmup_epochs=0",
            "losses=[{type: w.Weighted}]"]
    recipe = load_recipe(CLS_SMOKE, sets)
    trainer_class(recipe)(recipe, tmp_path / "run", device="cpu").train()
    ckpt = torch.load(tmp_path / "run" / "last.pt", weights_only=True)
    key = next(k for k in ckpt["model"] if k.endswith("log_var"))
    assert float(ckpt["model"][key]) != 0
    longer = load_recipe(CLS_SMOKE, [*sets, "schedule.epochs=3"])
    t = trainer_class(longer)(longer, tmp_path / "run", device="cpu", resume=tmp_path / "run" / "last.pt")
    assert torch.equal(t.detector.state_dict()[key], ckpt["model"][key])
    plain_sets = [*cls_sets(synthetic_cls), *QUIET]
    assert main(["eval", str(CLS_SMOKE), "--weights", str(tmp_path / "run" / "best.pt"), "--device", "cpu",
                 "--workers", "0", "--set", *plain_sets]) == 0, capsys.readouterr()


# ---------------------------------------------------------------------------- comparison
def test_scores_of_different_code_are_not_ranked_together(tmp_path):
    from cvlib import fairness
    from cvlib.compare import Results
    from cvlib.scheduler import Metric
    from cvlib.scheduler.scheduler import Scheduler, SchedulerConfig

    f = add(tmp_path, "p", PLAIN.replace("STEP", GOOD))
    recipe = plain(tmp_path, schedule={"epochs": 1})
    sch = Scheduler(tmp_path / "q.db", SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"))

    def run(name: str, *sets: str):
        job = sch.add(tmp_path / "plain.yaml", name=name, overrides=list(sets))
        r = load_recipe(tmp_path / "plain.yaml", list(sets))
        last = OwnTrainer(r, job.work_dir, device="cpu").train()
        with sch.Session() as s:  # what the queue reads from the run
            s.add(Metric(job_id=job.id, name="error", phase="val", step=5, value=last["error"], time=0.0))
            s.commit()
        return job.id

    assert recipe["experiment"] == "p.Plain"
    a, b = run("a"), run("b", "optim.lr=0.2", "args.bias=false")
    f.write_text(f.read_text().replace(".abs().mean()}", ".abs().sum()}"))
    c = run("c")
    f.write_text(f.read_text().replace("randn(40", "randn(48"))
    d = run("d")
    rep = fairness.report(Results(sch), [a, b, c, d])
    groups = [r["group"] for r in rep["rows"]]
    assert groups == ["A", "A", "B", "C"], rep["rows"]
    assert [r["best"] for r in rep["rows"][2:]] == [False, False] and sum(r["best"] for r in rep["rows"][:2]) == 1
    checks = {x["key"]: x for x in rep["checks"]}
    assert "different code" in checks["metric"]["text"] and "bias=False" in str(checks["training"]["groups"])
    assert rep["rows"][0]["score"] == f"{rep['rows'][0]['value']:.4g}"  # no share, so no percent
    assert "own" in fairness.markdown(rep)


def test_server_makes_and_tries_recipes(tmp_path):
    from fastapi.testclient import TestClient

    from cvlib.server import ServerConfig, create_app

    with TestClient(create_app(ServerConfig(db=str(tmp_path / "s.db"), run_scheduler=False))) as c:
        r = c.post("/api/modules", json={"path": str(EXAMPLES / "curves.py")}).json()
        assert {e["name"] for e in r["experiments"]} == {"curves.FitPicture", "curves.Blobs"} and not r["components"]
        r = c.post("/api/modules", json={"path": str(EXAMPLES / "losses.py")}).json()
        assert {f["name"] for f in r["functions"] if f["likely"]} == {
            "losses.focal", "losses.dice", "losses.ObjectCount", "losses.confidence_error"}
        body = {"experiment": "curves.Blobs", "name": "b"}
        made = c.post("/api/modules/recipes", json=body)
        assert made.status_code == 201 and made.json()["task"] == "own" and made.json()["own"] == ["curves.Blobs"]
        assert c.post("/api/modules/recipes", json=body).status_code == 409
        assert c.post("/api/modules/recipes", json={**body, "experiment": "curves.No"}).status_code == 422
        assert any(x["id"] == made.json()["id"] and x["task"] == "own" for x in c.get("/api/recipes").json())
        nerf = {"experiment": "nerf.Nerf", "name": "n"}  # learns a scene, so its recipe names one
        r = c.post("/api/modules", json={"path": str(EXAMPLES.parent / "scenes" / "nerf.py")}).json()
        assert r["experiments"][0]["scene"]
        assert "there is none yet" in c.post("/api/modules/recipes", json=nerf).json()["detail"]
        assert c.post("/api/scenes/practice", json={}).status_code in (200, 201)
        assert c.post("/api/modules/recipes", json={**nerf, "scene": "no"}).status_code == 422
        n = c.post("/api/modules/recipes", json=nerf).json()
        assert "scene: practice" in Path(n["path"]).read_text(encoding="utf-8")
        t = c.post("/api/try", json={"recipe": n["id"], "overrides": []}).json()
        assert t["ok"] and "PSNR" in t["metrics"], t
        t = c.post("/api/try", json={"recipe": made.json()["id"], "overrides": []}).json()
        assert t["ok"] and "psnr" in t["metrics"], t
        t = c.post("/api/try", json={"recipe": made.json()["id"], "overrides": ["args.blobs=0.5"]}).json()
        assert not t["ok"] and t["problems"][0]["line"], t
    from cvlib.custom.sources import set_enabled

    try:  # a server that other machines can reach runs no code of the user's, the process it starts neither
        cfg = ServerConfig(db=str(tmp_path / "s.db"), run_scheduler=False, own_modules=False)
        with TestClient(create_app(cfg)) as c:
            t = c.post("/api/try", json={"recipe": made.json()["id"], "overrides": []}).json()
            assert not t["ok"] and "switched off" in t["problems"][0]["message"], t
            assert c.post("/api/modules/recipes", json=body).status_code == 403
    finally:
        set_enabled(True)


def test_override_of_a_list_entry():
    from cvlib.core.config import set_by_path

    cfg = {"losses": ["criterion", {"type": "a.dice"}, {"type": "a.f", "name": "x", "args": {"g": 1}}]}
    for k, v in (("losses.criterion.weight", 0), ("losses.dice.weight", 2), ("losses.x.args.g", 3),
                 ("losses.1.name", "d")):
        set_by_path(cfg, k, v)
    assert cfg["losses"] == [{"type": "criterion", "weight": 0}, {"type": "a.dice", "weight": 2, "name": "d"},
                             {"type": "a.f", "name": "x", "args": {"g": 3}}]
    with pytest.raises(KeyError, match="'losses' has no entry 'y'"):
        set_by_path(cfg, "losses.y.weight", 1)


def test_args_are_no_paths(tmp_path):
    f = tmp_path / "r.yaml"
    f.write_text("experiment: a.B\nargs: {model: vit, path: x}\ndata: {train: {root: d}}\n")
    r = load_recipe(f)
    assert r["args"] == {"model": "vit", "path": "x"} and r["data"]["train"]["root"] == str(tmp_path / "d")


# ---------------------------------------------------------------------------- tasks that evaluate in their own way
def test_metrics_of_a_task_that_runs_the_model_several_times_per_sample(tmp_path, monkeypatch):
    from cvlib.engine.own_metrics import OwnMetrics
    from cvlib.kits.video import CLIPS_AT_ONCE, VideoKit

    add(tmp_path, "m", """
import torch
def right(output, targets, images):
    assert len(output) == len(targets) == 1 and images.dim() == 5
    return (output.argmax(1) == torch.stack([t["labels"][0] for t in targets])).float()
def top(output): return output.softmax(1).max(1).values
""")
    recipe = load_recipe(ROOT / "configs/recipes/r2plus1d_r18_synthetic_smoke.yaml", [
        "metrics=[{type: m.right, better: higher}, {type: m.top, better: higher}]"])

    class Net(torch.nn.Module):
        kept: dict = {}

        def forward(self, x):
            return torch.stack([x.mean((1, 2, 3, 4)), x.amax((1, 2, 3, 4)), x[:, 0, 0, 0, 0]], 1)

    net, clips = Net(), [torch.randn(n, 3, 2, 4, 4) for n in (1, CLIPS_AT_ONCE + 3, 2)]
    want = [net(c).softmax(1).mean(0) for c in clips]
    batch = (clips, [{"labels": w.argmax()[None]} for w in want], [{}] * 3)
    own = OwnMetrics(recipe, net)
    for x, _, _ in own.watch([batch]):
        for c in x:
            VideoKit.probs(None, net, c, torch.device("cpu"))
    assert own.result() == {"right": 1.0, "top": pytest.approx(float(torch.stack(want).amax(1).mean()), abs=1e-5)}


@pytest.mark.parametrize(("name", "sets", "text"), [
    ("stcn", [], "takes no metrics of your own"),
    ("resnet18_seg", ["eval.flip=true"], "one run of the model per image"),
    ("resnet18_seg", ["eval.scales=[0.5, 1]"], "one run of the model per image"),
])
def test_metrics_that_cannot_be_measured_are_refused(tmp_path, name, sets, text):
    add(tmp_path, "m", "def f(output, targets): return 1.0\n")
    recipe = load_recipe(ROOT / f"configs/recipes/{name}_synthetic_smoke.yaml",
                         ["metrics=[{type: m.f, better: higher}]", *sets])
    errors, _ = check_recipe(recipe, "train", scan_data=False)
    assert any(text in e for e in errors), errors
    recipe.pop("metrics")
    assert not any("metrics" in e for e in check_recipe(recipe, "train", scan_data=False)[0])


# ---------------------------------------------------------------------------- the terminal
def test_queue_after_a_trial(tmp_path, capsys):
    from cvlib.scheduler import Scheduler

    add(tmp_path, "p", PLAIN.replace("STEP", GOOD))
    plain(tmp_path)
    db = str(tmp_path / "q.db")
    recipe = str(tmp_path / "plain.yaml")
    assert main(["queue", "--db", db, "add", recipe, "--set", "args.colour=1", "--try"]) != 0
    assert not Scheduler(db).list()
    capsys.readouterr()
    assert main(["queue", "--db", db, "add", recipe, "--try"]) == 0
    assert [j.recipe for j in Scheduler(db).list()] == [recipe]


def test_try_in_the_interface(tmp_path):
    from cvlib.tui.app import Backend
    from cvlib.tui.commands import CommandError, Context, execute
    from cvlib.tui.i18n import Translator

    add(tmp_path, "p", PLAIN.replace("STEP", GOOD))
    plain(tmp_path)
    ctx = Context(Backend(str(tmp_path / "q.db")), None, Translator("en"))
    assert "went through" in execute(ctx, f"/try {tmp_path / 'plain.yaml'}")[0] and not ctx.children
    with pytest.raises(CommandError, match="argument 'colour'"):
        execute(ctx, f"/try {tmp_path / 'plain.yaml'} --set args.colour=1")
    with pytest.raises(CommandError):
        execute(ctx, "/try")


@pytest.mark.parametrize(("sets", "text"), [
    ("train.steps=many", "train.steps must be a number, not 'many'"), ("optim.lr=true", "optim.lr must be a number"),
    ("schedule.epochs=[1]", "schedule.epochs must be a number"), ("optim.type=Wat", "unknown optim.type 'Wat'"),
])
def test_settings_that_are_no_numbers(tmp_path, sets, text):
    plain(tmp_path)
    errors, _ = check_recipe(load_recipe(tmp_path / "plain.yaml", [sets]))
    assert [e for e in errors if text in e], errors
    assert not check_recipe(load_recipe(tmp_path / "plain.yaml", ["optim.lr=1e-3"]))[0]


@pytest.mark.parametrize("data", ["{'x': 1}", "'abc'", "5", "iter([1])"])
def test_a_dataset_that_is_none(tmp_path, data):
    recipe = plain(tmp_path)
    add(tmp_path, "p", PLAIN.replace("STEP", "import sys; sys.exit(3)"))
    assert "SystemExit" in trial(recipe).problems[0]["message"]
    f = add(tmp_path, "p", PLAIN.replace("STEP", GOOD))
    f.write_text(f.read_text().replace("return [{", f"return {data}\n        return [{{"))
    assert "p.Plain: dataset must return a list" in trial(recipe).problems[0]["message"]


def test_a_metric_with_a_fixed_number_of_values(tmp_path, synthetic_cls):
    add(tmp_path, "m", "import torch\ndef two(output): return torch.ones(2)\ndef each(output): return output.sum(1)\n")
    sets = [*cls_sets(synthetic_cls), "metrics=[{type: m.two, better: higher}]"]
    assert "2 numbers for 3 images" in trial(load_recipe(CLS_SMOKE, sets)).text()
    assert trial(load_recipe(CLS_SMOKE, [*sets[:-1], "metrics=[{type: m.each, better: higher}]"])).ok

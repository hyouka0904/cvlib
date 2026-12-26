"""cvlib.analysis.profile: the clock finds the slow stage of a classifier, a detector and an experiment of the user's,
and leaves nothing behind."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from conftest import CLS_SMOKE, ROOT, _load_script, cls_sets

from cvlib.analysis import AnalysisError, jobs, profile
from cvlib.cli.main import main
from cvlib.custom import sources
from cvlib.engine import trial

CPU = torch.device("cpu")
SLEEP = 0.4  # well above what a real step takes on a busy machine
OWN = ROOT / "examples" / "own_training" / "fit_picture.yaml"
YOLOX = ROOT / "configs" / "recipes" / "yolox_synthetic_smoke.yaml"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    sources.add_source(OWN.with_name("curves.py"))


@pytest.fixture
def recipe(request, synthetic_cls, synthetic_dataset):
    if request.param == "classify":
        return CLS_SMOKE, [*cls_sets(synthetic_cls), "train.batch=2", "data.num_workers=0"]
    if request.param == "detect":
        return YOLOX, [f"data.{s}.{k}={v}" for s in ("train", "val") for k, v in
                       (("ann_file", synthetic_dataset / f"{s}.json"), ("img_dir", synthetic_dataset / s))
                       ] + ["data.img_size=64", "data.num_workers=0", "train.batch=2"]
    return OWN, ["train.batch=2", "data.num_workers=0", "train.steps=10", "train.eval_steps=5"]


class SlowData(torch.utils.data.Dataset):
    def __init__(self, data, call) -> None:
        self.data, self.call = data, call

    def __len__(self):
        return len(self.data)

    def __getattr__(self, name):
        if name.startswith("__") or name in ("data", "call"):
            raise AttributeError(name)
        return getattr(self.data, name)

    def __getitem__(self, i):
        self.call()
        return self.data[i]


def slow_down(trainer, where: str) -> None:
    def wait(*_):
        time.sleep(SLEEP)

    def read_file():
        time.sleep(SLEEP / 2)

    def warp():
        time.sleep(SLEEP / 2)

    module = next(iter(profile.parts_of(trainer).values()))[1]
    if where in ("read", "prepare"):
        name = "train_data" if hasattr(trainer, "train_data") else "train_set"  # what the loader reads
        setattr(trainer, name, SlowData(getattr(trainer, name), read_file if where == "read" else warp))
    elif where == "forward":
        module.register_forward_pre_hook(wait)
    elif where == "loss":
        trainer.detector.criterion.register_forward_pre_hook(wait)
    elif where == "backward":
        module.register_forward_hook(lambda m, i, o: [t.register_hook(wait) for t in (o if isinstance(o, (
            list, tuple)) else [o]) if t.requires_grad][:0] or None)
    elif where == "optimizer":
        trainer.optimizer.register_step_post_hook(wait)
    else:
        save, steps = trainer.save_checkpoint, trainer.steps_per_epoch

        def slow_save(name):
            time.sleep(SLEEP * steps)
            return save(name)

        trainer.save_checkpoint = slow_save


@pytest.mark.parametrize("recipe", ["classify", "detect", "own"], indirect=True)
@pytest.mark.parametrize("where", ["read", "prepare", "forward", "loss", "backward", "optimizer", "save"])
def test_the_slow_stage_is_named(recipe, where, tmp_path, monkeypatch):
    path, sets = recipe
    if where == "loss" and path == OWN:
        pytest.skip("the loss of an experiment is a part of its training step")
    real = trial.trainer_class

    def made(r):
        def build(*args, **kwargs):
            trainer = real(r)(*args, **kwargs)
            slow_down(trainer, where)
            return trainer
        return build

    monkeypatch.setattr(trial, "trainer_class", made)
    monkeypatch.setattr(profile, "data_cost", lambda t, f=profile.data_cost: f(t, most=3))
    data = jobs.run(jobs.parse({"analysis": "profile", "recipe": str(path), "set": sets, "steps": 2}), tmp_path, "cpu")
    assert data["bottleneck"] == where, data["stages"]
    stage = next(s for s in data["stages"] if s["name"] == where)
    assert 0.6 * SLEEP < stage["seconds"]
    assert sum(s["share"] for s in data["stages"]) == pytest.approx(1)
    assert any("<- " + profile.ADVICE[where] in line for line in profile.lines(data))
    if where in ("read", "prepare"):
        assert data["workers_needed"] >= 1
        assert "sleep" in {s["name"] for s in data["data"]["slow"]}


@pytest.mark.parametrize("recipe", ["classify", "detect", "own"], indirect=True)
def test_the_clock_leaves_nothing_behind(recipe, tmp_path):
    from cvlib.core.config import load_recipe

    path, sets = recipe
    r = load_recipe(path, sets)
    trainer = trial.trainer_class(r)(r, tmp_path / "run", device="cpu", logger=trial._Silent())
    backward = torch.autograd.backward

    def state():
        owners = [trainer, getattr(trainer, "exp", None)]
        return ([(n, len(m._forward_hooks), len(m._forward_pre_hooks)) for n, m in trainer.detector.named_modules()],
                [sorted(k for k, v in vars(o).items() if callable(v) and k != "lr_schedule")
                 for o in owners if o is not None],
                [(len(o._optimizer_step_pre_hooks), len(o._optimizer_step_post_hooks))
                 for o in getattr(trainer, "optims", {"": trainer.optimizer}).values()])

    before = state()
    with pytest.raises(RuntimeError, match="stop"), profile.watched(trainer, profile.Clock(CPU)):
        assert state() != before and torch.autograd.backward is not backward
        raise RuntimeError("stop")
    assert state() == before and torch.autograd.backward is backward
    profile.look_inside(trainer, profile.Clock(CPU), 1)
    assert state() == before


def test_a_stage_inside_another_counts_for_itself(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])
    c = profile.Clock(CPU)
    c.push("early")
    now[0] = 5.0
    c.pop("early")  # not started: nothing is counted
    c.start()
    c.push("loss")
    now[0] += 1
    c.push("forward")
    now[0] += 2
    c.pop("forward")
    c.pop("never opened")
    now[0] += 4
    c.pop("loss")
    now[0] += 8
    c.stop()
    now[0] += 16
    c.stop()
    assert c.seconds == {"loss": 5, "forward": 2, "other": 8}


@pytest.mark.parametrize("name, yes", [
    ("imread", True), ("cv2.imread", True), ("read", True), ("load", True), ("load_image", True), ("imdecode", True),
    ("fromfile", True), ("read_video", True), ("open", True), ("spread", False), ("thread", False), ("resize", False),
    ("load_state_dict", False), ("already", False), ("opening", False)])
def test_what_counts_as_reading(name, yes):
    key = ("~", 0, f"<built-in method {name}>") if "." in name else ("a.py", 3, name)
    assert bool(profile.READING.search(profile._name(key))) is yes


@pytest.mark.parametrize("recipe", ["classify"], indirect=True)
def test_from_the_command_line(recipe, tmp_path, capsys):
    path, sets = recipe
    out = tmp_path / "p"
    assert main(["analyze", "profile", str(path), "--steps", "2", "--out", str(out), "--device", "cpu", "--set", *sets,
                 "train.batch=4", "train.device_batch=2", "data.num_workers=1"]) == 0
    text = capsys.readouterr().out
    assert "samples per second" in text and "memory: parameters" in text
    d = json.loads((out / "profile.json").read_text())
    assert (d["accumulate"], d["workers"], d["steps"]) == (2, 1, 2)
    kept = {p["name"]: p["kept"] for p in d["parts"]}
    memory = {p["name"]: p["bytes"] for p in d["memory"]["parts"]}
    assert 0 < sum(kept.values()) <= memory["activations"]
    assert memory["gradients"] <= memory["parameters"] and d["checkpoint"]["bytes"] > memory["parameters"]


def test_what_cannot_be_measured(tmp_path):
    fitted = ROOT / "configs" / "recipes" / "patchcore_r18_synthetic_smoke.yaml"
    _load_script("make_synthetic_kits").anomaly(tmp_path / "home" / "datasets" / "synthetic_anomaly", 0.1, 0)
    with pytest.raises(AnalysisError, match="fitted in one go"):
        jobs.check(jobs.parse({"analysis": "profile", "recipe": str(fitted)}))
    with pytest.raises(AnalysisError, match="no recipe"):
        jobs.check(jobs.parse({"analysis": "profile", "recipe": str(Path(tmp_path) / "none.yaml")}))
    with pytest.raises(AnalysisError, match="steps"):
        jobs.parse({"analysis": "profile", "recipe": str(OWN), "steps": 1})


@pytest.mark.skipif(sys.version_info < (3, 12), reason="cProfile watches one thread there")
def test_other_threads_do_not_change_what_was_read():
    ended = threading.Event()

    def busy():
        for _ in range(8):  # only during the first measurement
            ended.wait(0.04)

    def read_file():
        time.sleep(0.2)

    data = SlowData(range(4), read_file)
    thread = threading.Thread(target=busy)
    thread.start()
    cost = profile.data_cost(SimpleNamespace(train_data=data), most=2)
    thread.join()
    assert cost["samples"] == 2 and cost["read"] == pytest.approx(0.2, rel=0.3) and cost["prepare"] < 0.05

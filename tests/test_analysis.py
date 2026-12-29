"""cvlib.analysis: the same tools on a classifier, a segmenter, a detector and an experiment of the user's."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml
from conftest import CLS_SMOKE, ROOT, SEG_SMOKE
from torch import nn

from cvlib.analysis import AnalysisError, corruptions, features, figure, jobs, pictures, robust, samples
from cvlib.analysis.evaluating import Model, Settings, evaluate, model_of
from cvlib.analysis.explain import Explainer, explainer, tokens
from cvlib.cli.main import main
from cvlib.custom import sources
from cvlib.imageio import as_input

CPU = Settings(device="cpu", workers=0)
RESTORE = '''
"""Takes noise out of pictures."""
import cv2, numpy as np, torch
from pathlib import Path
from torch import nn
from torch.nn import functional as F
from cvlib.experiment import Experiment
from cvlib.imageio import as_input


class Pictures(torch.utils.data.Dataset):
    def __init__(self, folder):
        self.files = sorted(Path(folder).glob("*.jpg"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        clean = cv2.imread(str(self.files[i]))[..., ::-1].copy()
        given = as_input(clean, self.files[i].name)
        return tuple(torch.from_numpy(a).permute(2, 0, 1).float() / 255 for a in (given, clean)), i % 2


class Restore(Experiment):
    metrics = {"psnr": "higher"}

    def __init__(self, width=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, width, 3, 2, 1), nn.ReLU())
        self.dec = nn.ConvTranspose2d(width, 3, 4, 2, 1)

    def forward(self, x):
        return x + self.dec(self.enc(x))

    def dataset(self, split, data):
        return Pictures(data["folder"])

    def training_step(self, batch):
        (given, clean), _ = batch
        return F.mse_loss(self(given), clean)

    def evaluate(self, loader):
        images, scores = [], {}
        for (given, clean), _ in loader:
            for a, x, y in zip(given, self(given), clean):
                name = f"picture {len(images)}"
                scores[name] = -10 * torch.log10(F.mse_loss(x, y)).item()
                images.append({"name": name, "image": x.clamp(0, 1), "input": a, "truth": y,
                               "note": f"{scores[name]:.1f} dB"})
        return {"psnr": sum(scores.values()) / len(scores), "scores": scores, "images": images[:4]}

    def predict(self, image):
        x = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255
        return self(x)[0].clamp(0, 1)


def stripes(image, strength):
    image[::7 - strength] = 0
    return image
'''


def write_run(folder: Path, recipe: Path, sets: list[str], state: dict) -> Path:
    """What a training leaves behind."""
    from cvlib.core.config import load_recipe

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "recipe.yaml").write_text(yaml.safe_dump(load_recipe(recipe, sets)), encoding="utf-8")
    torch.save(state, folder / "best.pt")
    return folder


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    folder = tmp_path_factory.mktemp("home")
    mp.setenv("CVLIB_HOME", str(folder))
    f = folder / "restore.py"
    f.write_text(RESTORE, encoding="utf-8")
    sources.add_source(f)
    yield folder
    mp.undo()


@pytest.fixture(scope="module")
def runs(home, synthetic_cls, synthetic_dataset, cls_trained, seg_trained):
    """``{task: [folder of a training, folder of another]}``."""
    from cvlib.core.config import load_recipe
    from cvlib.engine.trainer import Trainer
    from cvlib.kits.own import OwnTrainer

    out = {}
    for task, (work, _), base in (("classify", cls_trained, CLS_SMOKE), ("semantic_seg", seg_trained, SEG_SMOKE)):
        ck = torch.load(work / "best.pt", weights_only=True)
        recipe = work / "recipe.yaml"
        if not recipe.is_file():
            pytest.fail(f"{base} left no recipe")
        other = dict(ck)
        key = "ema" if ck.get("ema") else "model"
        gen = torch.Generator().manual_seed(1)
        other[key] = {k: v + v.std() * torch.randn(v.shape, generator=gen)
                      if v.is_floating_point() and v.dim() > 1 else v for k, v in ck[key].items()}
        out[task] = [work, write_run(home / "other" / task, recipe, [], other)]
    sets = [f"data.{s}.{k}={v}" for s in ("train", "val") for k, v in (
        ("ann_file", synthetic_dataset / f"{s}.json"), ("img_dir", synthetic_dataset / s))]
    quiet = ["data.img_size=128", "schedule.epochs=1", "train.batch=4", "train.max_steps=2", "data.num_workers=0",
             "train.tensorboard=false"]
    for task, name in (("detect", "yolox_synthetic_smoke"), ("instance_seg", "yolox_seg_synthetic_smoke")):
        recipe = load_recipe(ROOT / "configs" / "recipes" / f"{name}.yaml", sets + quiet)
        Trainer(recipe, home / task, device="cpu").train()
        out[task] = [home / task, home / task]
    (home / "restore.yaml").write_text(yaml.safe_dump({
        "experiment": "restore.Restore", "data": {"train": {"folder": str(synthetic_dataset / "train")},
                                                  "val": {"folder": str(synthetic_dataset / "val")}, "num_workers": 0},
        "train": {"batch": 2, "steps": 4, "eval_steps": 4, "tensorboard": False}}), encoding="utf-8")
    for i in (0, 1):
        OwnTrainer(load_recipe(home / "restore.yaml", [f"train.seed={i}"]), home / f"own{i}", device="cpu").train()
    out["own"] = [home / "own0", home / "own1"]
    return out


TASKS = ("classify", "semantic_seg", "detect", "instance_seg", "own")


# ---------------------------------------------------------------------------- disturbed pictures
@pytest.mark.parametrize("name", list(corruptions.CORRUPTIONS))
def test_a_corruption_grows_and_repeats(name):
    y, x = np.mgrid[:60, :80]
    img = np.stack([x * 3, y * 4, 200 - x * 2 * (y // 6 % 2)], -1).astype(np.uint8)
    before = img.copy()
    change = []
    for s in corruptions.STRENGTHS:
        out = corruptions.corrupt(img, name, s, 0, "a")
        assert out.shape == img.shape and out.dtype == np.uint8
        assert np.array_equal(out, corruptions.corrupt(img, name, s, 0, "a"))
        change.append(float(np.abs(out.astype(int) - img).mean()))
    assert change[0] > 0 and change[-1] > change[0] and np.array_equal(img, before)


def test_pictures_are_disturbed_only_while_asked_for(tmp_path):
    img = np.full((40, 40, 3), 120, np.uint8)
    assert as_input(img, "a") is img
    with corruptions.active("gaussian_noise", 3, 0, tmp_path) as seen:
        assert not seen()
        a, b, again = as_input(img, "a"), as_input(img, "b"), as_input(img, "a")
        assert seen() and not np.array_equal(a, b) and np.array_equal(a, again)
    assert as_input(img, "a") is img


@pytest.mark.parametrize("task", TASKS)
def test_robustness(runs, tmp_path, task):
    m = model_of(str(runs[task][0]))
    names = ["gaussian_noise", "restore.stripes"]
    said = []
    d = robust.run([m], tmp_path, CPU, names, [1, 5], progress=lambda share, text: said.append(share))
    row = d["models"][0]
    clean = evaluate(m, CPU, tmp_path / "eval")
    assert row["task"] == task and row["clean"] == clean.value and row["images"] == clean.samples
    assert [r["name"] for r in row["results"]] == names and row["results"][1]["group"] == "own"
    assert all(v is not None for r in row["results"] for v in r["values"]) and said[-1] == 1
    if task == "own":  # a score that shows every change
        assert row["results"][0]["values"][1] < row["results"][0]["values"][0] < row["clean"]
        assert row["kept"] == pytest.approx(row["mean"] / row["clean"])
    again = robust.run([m], tmp_path, CPU, names, [1, 5])  # nothing is measured twice
    assert again == json.loads((tmp_path / robust.FILE).read_text()) == d
    assert "gaussian_noise" in "\n".join(robust.table(d))


def test_an_interrupted_robustness_run_goes_on(runs, tmp_path, monkeypatch):
    m = model_of(str(runs["classify"][0]))
    whole = robust.run([m], tmp_path / "a", CPU, ["fog"], [1, 3, 5])
    real, calls = robust.evaluate, []

    def stop(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(robust, "evaluate", stop)
    with pytest.raises(KeyboardInterrupt):
        robust.run([m], tmp_path / "b", CPU, ["fog"], [1, 3, 5])
    assert robust.run([m], tmp_path / "b", CPU, ["fog"], [1, 3, 5]) == whole
    assert len(calls) == 5  # the clean score and fog 1 were kept


def test_robustness_says_why_not(action_trained, tmp_path, home):
    with pytest.raises(AnalysisError, match="poses"):
        robust.run([model_of(str(action_trained[0]))], tmp_path, CPU, ["fog"], [1])
    with pytest.raises(AnalysisError, match="unknown corruption 'nothing'"):
        robust.run([], tmp_path, CPU, ["nothing"])
    with pytest.raises(Exception, match="picture and a strength"):
        corruptions.function("restore.Pictures.__len__".replace(".__len__", ""))
    assert "restore.stripes" in corruptions.available()


# ---------------------------------------------------------------------------- sample by sample
def scores_(keys, values, better="higher", name="top1"):
    return {"name": name, "metric": name, "better": better, "exact": True, "keys": keys, "values": values}


def test_two_models_sample_by_sample():
    a, b = scores_(list("abcd"), [1, 0, .5, .2]), scores_(list("abcd"), [0, .5, .5, .1])
    d = samples.compare(a, b, ("A", "B"))
    assert [r["key"] for r in d["rows"]] == ["a", "b", "d", "c"] and d["rows"][0]["change"] == -1
    assert (d["better_count"], d["worse_count"], d["same_count"]) == (1, 2, 1)
    low = samples.compare({**a, "better": "lower"}, {**b, "better": "lower"}, ("A", "B"))
    assert low["rows"][0]["change"] == 1
    rows = list(csv.reader(io.StringIO(samples.to_csv(d, ("A", "B")).decode("utf-8-sig"))))
    assert rows[0] == ["sample", "A", "B", "change"] and len(rows) == 5
    assert samples.choose([a, b], ["A", "B"], 2) == ["b", "a"] and samples.choose([a], ["A"], 2) == ["b", "d"]
    for other, words in ((None, "no score for each"), (scores_(list("abc"), [1, 2, 3]), "not evaluated on the same"),
                         (scores_(list("abcd"), [1, 2, 3, 4], name="AP"), "was measured by")):
        with pytest.raises(AnalysisError, match=words):
            samples.compare(a, other, ("A", "B"))


# ---------------------------------------------------------------------------- pictures and figures
def test_a_model_with_masks_is_judged_and_drawn_by_its_masks(runs, tmp_path):
    m = model_of(str(runs["instance_seg"][0]))
    e = evaluate(m, CPU, tmp_path / "eval")
    assert (e.task, e.metric, e.value) == ("instance_seg", "mask_AP", e.metrics["mask_AP"])
    truth = {}
    for task in ("detect", "instance_seg"):  # the same pictures: with boxes only, and with the objects filled
        d = pictures.run([model_of(str(runs[task][0]))], tmp_path / task, CPU, count=1, keys=e.scores["keys"][:1])
        truth[task] = cv2.imread(str(tmp_path / task / d["rows"][0]["truth"]["image"]))
    assert not np.array_equal(truth["detect"], truth["instance_seg"])


@pytest.mark.parametrize("task", TASKS)
def test_pictures_and_a_figure(runs, tmp_path, task):
    models = [model_of(str(r)) for r in runs[task]]
    models[1].name = "other"
    d = pictures.run(models, tmp_path, CPU, count=3)
    assert len(d["rows"]) == 3 and [m["name"] for m in d["models"]] == [models[0].name, "other"]
    for r in d["rows"]:
        for c in (r["input"], r["truth"], *r["models"]):
            assert c and (c["image"] is None or (tmp_path / c["image"]).is_file()) and (c["image"] or c["text"])
        assert all(c["score"] is not None for c in r["models"])
    if task not in ("detect", "instance_seg"):  # there both are the same model
        changes = [r["models"][1]["score"] - r["models"][0]["score"] for r in d["rows"]]
        assert any(changes)
    again = pictures.run(models[:1], tmp_path / "named", CPU, keys=[d["rows"][1]["key"]])
    assert again["rows"][0]["models"][0] | {"image": ""} == d["rows"][1]["models"][0] | {"image": ""}

    o = figure.Options(crop=[0.25, 0.25, 0.5, 0.5], labels={"0": "Ours (100%)", "1": "方法"}, dpi=60, names=True)
    for kind in figure.FORMATS:
        data, _ = figure.render(tmp_path, kind, o)
        assert data.startswith({"png": b"\x89PNG", "svg": b"<svg", "pdf": b"%PDF"}[kind])
    png = cv2.imdecode(np.frombuffer(figure.render(tmp_path, "png", o)[0], np.uint8), 1)
    assert png.shape[1] == round(6.9 * 60)


def test_pictures_of_an_experiment_without_scores(home, runs, tmp_path):
    """Its pictures are enough; the first ones are taken."""
    (home / "bare.py").write_text(RESTORE.replace('"scores": scores, ', ""), encoding="utf-8")
    sources.add_source(home / "bare.py")
    ck = torch.load(runs["own"][0] / "best.pt", weights_only=True)
    text = json.dumps({k: v for k, v in ck.items() if isinstance(v, str)})
    assert "restore.Restore" in text
    folder = write_run(tmp_path / "bare", runs["own"][0] / "recipe.yaml", ["experiment=bare.Restore"], {
        k: v.replace("restore.Restore", "bare.Restore") if isinstance(v, str) else v for k, v in ck.items()})
    m = model_of(str(folder))
    d = pictures.run([m, Model(m.recipe, m.weights, [], "again")], tmp_path / "out", CPU, count=2)
    assert [r["key"] for r in d["rows"]] == ["picture 0", "picture 1"] and not d["left_out"]
    assert all(c["image"] for r in d["rows"] for c in r["models"])


def test_every_cell_shows_the_same_part(tmp_path):
    (tmp_path / "pictures").mkdir()
    img = np.zeros((40, 80, 3), np.uint8)
    img[10:20, 20:40] = 255
    for n, k in (("a", 1), ("b", 2)):  # the second model answers at twice the size
        cv2.imwrite(str(tmp_path / f"pictures/{n}.png"), np.kron(img, np.ones((k, k, 1), np.uint8)))
    cv2.imwrite(str(tmp_path / "pictures/c.png"), np.zeros((40, 40, 3), np.uint8))
    rows = [{"key": "x", "input": {"image": "pictures/a.png", "text": "", "score": None}, "truth": None,
             "models": [{"image": "pictures/b.png", "text": "", "score": 1}, None]}]
    d = {"models": [{"name": "m"}, {"name": "n"}], "rows": rows}
    (tmp_path / pictures.FILE).write_text(json.dumps(d))
    w, h, items, notes = figure.layout(tmp_path, figure.Options(crop=[0.25, 0.25, 0.25, 0.25]))
    cells = [i for i in items if isinstance(i, figure._Image)]
    assert len(cells) == 2 and not notes
    assert (cells[0].w, cells[0].h) == (cells[1].w, cells[1].h) and all((c.pixels == 255).all() for c in cells)
    rows[0]["models"][1] = {"image": "pictures/c.png", "text": "", "score": 1}
    (tmp_path / pictures.FILE).write_text(json.dumps(d))
    assert "is not cropped" in figure.layout(tmp_path, figure.Options(crop=[0, 0, .5, .5]))[3][0]
    for bad, words in (({"crop": [0, 0, 2, 1]}, "shares"), ({"dpi": 5}, "dpi must be"), ({"sise": 1}, "unknown option"),
                       ({"rows": ["y"]}, "no sample 'y'"), ({"columns": [7]}, "numbered 0 to 1")):
        with pytest.raises(AnalysisError, match=words):
            figure.render(tmp_path, "png", figure.Options.from_dict(bad))


# ---------------------------------------------------------------------------- feature maps
@pytest.mark.parametrize("task", TASKS)
def test_a_feature_map(runs, tmp_path, task):
    m = model_of(str(runs[task][0]))
    d = features.run([m], tmp_path, CPU)
    n = len(d["keys"])
    one = d["models"][0]
    assert n >= 3 and len(d["labels"]) == len(one["pca"]) == len(one["tsne"]) == n and one["node"] and one["dims"] > 1
    assert (tmp_path / d["sheets"]["files"][0]).is_file()
    assert any(v is not None for v in d["labels"])
    assert sum(v is not None for v in one["scores"]) >= n - 1  # (a picture without objects has no AP)
    assert features.run([m], tmp_path / "again", CPU) == d
    if task == "classify":
        e = features.run([m], tmp_path / "res3", CPU, node="res3")
        assert e["models"][0]["node"] == "res3" and e["models"][0]["dims"] == 128
        with pytest.raises(AnalysisError, match="no part 'nothing'"):
            features.run([m], tmp_path / "x", CPU, node="nothing")


def test_the_map_keeps_groups_together():
    g = torch.Generator().manual_seed(0)
    label = [i % 4 for i in range(120)]
    x = torch.randn(4, 20, generator=g)[label] * 8 + torch.randn(120, 20, generator=g)
    assert features.agreement(x, label) == 1 and features.agreement(features.tsne(x), label) > 0.99
    noise = torch.randn(120, 20, generator=g)
    assert features.agreement(noise, label) < 0.5
    y, share = features.pca(torch.tensor([[0., 0, 0], [1, 0, 0], [5, 0, 0], [6, 0.1, 0]]))
    assert share[0] > 0.99 and y[:, 0].diff().abs().tolist() == pytest.approx([1, 4, 1], abs=0.01)
    for odd in (torch.ones(9, 3), torch.randn(3, 1)):
        assert torch.isfinite(features.tsne(odd)).all()


# ---------------------------------------------------------------------------- heat maps
class Place(nn.Module):
    """The first score is what the first channel sees, the second what the second sees."""

    def __init__(self):
        super().__init__()
        self.see = nn.Conv2d(3, 2, 4, 4, bias=False)
        self.see.weight.data.zero_()
        self.see.weight.data[0, 0] = self.see.weight.data[1, 1] = 0.1

    def forward(self, x):
        return self.see(x).mean((2, 3))


class Attend(nn.Module):
    """One class token that looks at the brightest patch, by either way to write attention."""

    def __init__(self, ready_made: bool):
        super().__init__()
        self.ready_made = ready_made
        if ready_made:
            self.look = nn.MultiheadAttention(4, 1, batch_first=True, bias=False)
            self.look.in_proj_weight.data = torch.cat([torch.eye(4)] * 3) * 3
        else:
            self.look = nn.Identity()

    def forward(self, x):
        t = nn.functional.avg_pool2d(x, 8).flatten(2).transpose(1, 2)
        t = torch.cat([t, torch.ones_like(t[..., :1])], -1)
        t = torch.cat([torch.ones(1, 1, 4), t], 1)
        if self.ready_made:
            return self.look(t, t, t, need_weights=False)[0][:, 0]
        return self.look(nn.functional.scaled_dot_product_attention(9 * t, t, t))[:, 0]


class Wrap(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def predict(self, x):
        with torch.inference_mode():
            return self.net(x)


@pytest.fixture
def spots():
    x = torch.zeros(1, 3, 32, 32)
    x[:, 0, :8, :8] = 1
    x[:, 1, -8:, -8:] = 0.6
    return x


def test_gradcam_lights_up_what_the_score_comes_from(spots):
    m = Wrap(Place())
    e = Explainer(m, lambda: m.predict(spots), ["red", "green"])
    assert e.default_node() == "net.see"
    for wanted, name, bright, dark in ((0, "red", (4, 4), (28, 28)), (1, "green", (28, 28), (4, 4)),
                                       (None, "red", (4, 4), (28, 28))):
        h = e.heat(wanted=wanted)
        assert name in h.target and h.heat[bright] == 1 and h.heat[dark] == 0 and h.grid == (8, 8)
        assert h.image.shape == (32, 32, 3) and h.overlay().shape == (32, 32, 3)
    assert e.heat(method="activation").heat[28, 28] > 0
    with pytest.raises(AnalysisError, match="no attention"):
        e.heat(method="attention")
    with pytest.raises(AnalysisError, match="class must be 0 to 1"):
        e.heat(wanted=5)
    assert {p.grad for p in m.parameters()} == {None}


@pytest.mark.parametrize("ready_made", [True, False])
def test_attention_of_both_kinds(spots, ready_made):
    m = Wrap(Attend(ready_made))
    e = Explainer(m, lambda: m.predict(spots))
    h = e.heat(method="attention")
    assert "class token" in h.target and h.grid == (4, 4) and h.heat[1, 1] == 1 and h.heat[1, 28] < 0.5


def test_tokens_over_a_picture():
    assert tokens(196, (224, 224)) == (14, 14, 0) and tokens(201, (224, 224)) == (14, 14, 5)
    assert tokens(300, (224, 224)) is None and tokens(64, (128, 256)) is None or tokens(32, (128, 256)) == (4, 8, 0)


@pytest.mark.parametrize("task", TASKS)
def test_a_heat_map_of_every_kind_of_model(runs, synthetic_dataset, task):
    m = model_of(str(runs[task][0]))
    img = cv2.imread(str(next((synthetic_dataset / "val").glob("*.jpg"))))
    e = explainer(m.recipe, m.weights, [], [img], "cpu")
    parts = e.nodes()
    works = [p["id"] for p in parts if p["gradcam"] is None]
    assert works
    for node in (None, works[0]):
        h = e.heat(node)
        assert h.heat.shape == h.image.shape[:2] and 0 <= h.heat.min() and h.heat.max() <= 1 and h.target
    # the picture is the one that was given, not a tinted one
    small = cv2.resize(img, h.image.shape[1::-1], interpolation=cv2.INTER_AREA)
    if task in ("semantic_seg", "own"):
        assert np.abs(small.astype(int) - h.image).mean() < 12
    with pytest.raises(AnalysisError, match="no part 'nothing'"):
        e.heat("nothing")


def test_no_heat_map_for_poses(action_trained):
    m = model_of(str(action_trained[0]))
    with pytest.raises(AnalysisError, match="reads poses"):
        explainer(m.recipe, m.weights, [], [np.zeros((64, 64, 3), np.uint8)], "cpu")


# ---------------------------------------------------------------------------- descriptions, jobs, command line
def test_descriptions(runs, tmp_path, home):
    a, b = runs["classify"]
    one = {"recipe": str(a / "recipe.yaml"), "weights": str(a / "best.pt"), "name": "same"}
    spec = jobs.parse({"analysis": "features", "models": [one, one]})
    assert [m.name for m in spec.models] == ["same", "same (2)"] and spec.title() == "same +1-features"
    assert jobs.check(spec) == []
    for bad, words in (({"analysis": "x", "models": [one]}, "analysis"),
                       ({"analysis": "robust", "models": []}, "1 to 6"),
                       ({"analysis": "robust", "models": [one], "limits": 3}, "limits")):
        with pytest.raises(AnalysisError, match=words):
            jobs.parse(bad)
    seg = {"recipe": str(runs["semantic_seg"][0] / "recipe.yaml"), "weights": str(runs["semantic_seg"][0] / "best.pt")}
    with pytest.raises(AnalysisError, match="different tasks"):
        jobs.check(jobs.parse({"analysis": "pictures", "models": [one, seg]}))
    with pytest.raises(AnalysisError, match="there is no recipe"):
        jobs.check(jobs.parse({"analysis": "robust", "models": [{**one, "recipe": "nowhere.yaml"}]}))


def test_an_analysis_in_the_queue(runs, tmp_path, home, capsys):
    from cvlib.scheduler import Scheduler

    a, b = runs["classify"]
    db = str(tmp_path / "q.db")
    assert main(["analyze", "--db", db, "pictures", str(a), str(b), "--count", "2", "--queue", "--gpus", "0"]) == 0
    assert "job 1" in capsys.readouterr().out
    sch = Scheduler(db)
    job = sch.get(1)
    assert job.kind == "analyze" and Path(job.recipe).parent == home / "analysis"
    cmd = sch.command(job)
    assert main(cmd[cmd.index("cvlib") + 1:]) == 0
    done = json.loads((Path(job.work_dir) / pictures.FILE).read_text())
    assert len(done["rows"]) == 2
    last = json.loads((Path(job.work_dir) / "metrics.jsonl").read_text().splitlines()[-1])
    assert last["progress"] == 1
    with pytest.raises(ValueError, match="described by its file"):
        sch.add(job.recipe, kind="analyze", overrides=["a=1"])
    with pytest.raises(AnalysisError, match="has no model that can run"):
        jobs.models_of(["1"], sch)


def test_the_command_line(runs, tmp_path, monkeypatch, capsys, synthetic_dataset, synthetic_cls):
    monkeypatch.chdir(tmp_path)
    a, b = map(str, runs["classify"])
    picture = str(next((synthetic_dataset / "val").glob("*.jpg")))
    assert main(["analyze", "robust", a, "--corruptions", "fog", "--strengths", "2", "--device", "cpu", "--name",
                 "r"]) == 0
    assert "fog" in capsys.readouterr().out and (tmp_path / "analysis/r/robustness.json").is_file()
    assert main(["analyze", "explain", a, picture, "--class", "red", "--device", "cpu"]) == 0
    assert "the score of red" in capsys.readouterr().out and (tmp_path / "heatmap.png").is_file()
    assert main(["analyze", "explain", a, picture, "--list", "--device", "cpu"]) == 0
    assert "res5" in capsys.readouterr().out
    assert main(["analyze", "corruptions", picture, "--names", "fog", "restore.stripes"]) == 0
    assert cv2.imread(str(tmp_path / "corruptions.png")).shape[1] == 6 * 240
    own = [str(r) for r in runs["own"]]
    assert main(["analyze", "compare", *own, "--save", "c.csv"]) == 0
    assert "picture 0" in (tmp_path / "c.csv").read_text(encoding="utf-8-sig")
    for bad, words in ((["compare", a, own[0]], "was measured by"), (["robust", "nowhere"], "there is no nowhere"),
                       (["explain", a, "nowhere.png"], "cannot read"), (["explain", a, picture, "--class", "pink"],
                                                                        "no class 'pink'"),
                       (["robust", a, "--gpus", "1"], "--queue"),
                       (["figure", str(tmp_path), "f.png"], "pictures.json")):
        capsys.readouterr()
        assert main(["analyze", *bad]) == 2, bad
        assert words in capsys.readouterr().err


def test_a_limited_evaluation_of_poses(action_trained, tmp_path):
    """``--limit`` wraps the data set, which the report asks for the sources of the windows."""
    e = evaluate(model_of(str(action_trained[0])), Settings(limit=5, device="cpu", workers=0), tmp_path)
    assert e.samples == 5
    assert Model("x.yaml").name == "x"



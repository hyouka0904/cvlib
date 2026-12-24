"""Studies: seeds, ablations, early stopping, statistics and tables."""

from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from conftest import CLS_SMOKE, ROOT

from cvlib import stats, study, study_report
from cvlib.cli.main import main as cli_main
from cvlib.compare import Results
from cvlib.engine import scores
from cvlib.graph.spec import load_graph_spec
from cvlib.scheduler import Metric, Scheduler
from cvlib.scheduler.scheduler import SchedulerConfig
from cvlib.scheduler.stopping import verdict

RECIPES = ROOT / "configs" / "recipes"
YOLOX = "yolox_synthetic_smoke"
CLS = "resnet18_cls_synthetic_smoke"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def sch(tmp_path) -> Scheduler:
    return Scheduler(tmp_path / "q.db", SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"))


def plan(**kw) -> study.Plan:
    return study.plan(study.parse({"recipe": CLS, **kw}))


# ---------------------------------------------------------------------------- statistics
def test_intervals_hold_what_they_promise():
    rng = np.random.default_rng(0)
    runs, inside, false, diff_inside, found = 2000, 0, 0, 0, 0
    for _ in range(runs):
        a, b = rng.normal(0.5, 0.02, 5), rng.normal(0.5, 0.05, 4)  # unequal spread and number
        m = stats.summary(a)
        inside += m.low <= 0.5 <= m.high
        false += stats.difference(a, b).verdict in (stats.BETTER, stats.WORSE)
        d = stats.difference(a + 0.1, b)
        diff_inside += d.low <= 0.1 <= d.high
        found += stats.difference(a + 0.3, b).verdict == stats.BETTER
    assert 0.935 < inside / runs < 0.965 and false / runs < 0.07 and 0.93 < diff_inside / runs < 0.97
    assert found / runs > 0.95


def test_sample_differences_with_known_answers():
    rng = np.random.default_rng(1)
    runs, false, inside = 1000, 0, 0
    for _ in range(runs):
        hard = rng.random(60)  # samples differ much more than the models do
        a, b = hard + rng.normal(0, 0.05, 60), hard + rng.normal(0, 0.05, 60)
        false += stats.sample_difference(a, b).verdict in (stats.BETTER, stats.WORSE)
        d = stats.sample_difference(a + 0.03, b)
        inside += d.low <= 0.03 <= d.high
    assert false / runs < 0.075 and 0.93 < inside / runs < 0.97
    hard = rng.random(60)
    assert stats.sample_difference(hard + 0.05 + rng.normal(0, 0.05, 60), hard).verdict == stats.BETTER
    assert stats.sample_difference(hard + 0.05 + rng.normal(0, 0.05, 60), hard, "lower").verdict == stats.WORSE
    with pytest.raises(ValueError, match="same samples"):
        stats.sample_difference([1.0], [1.0, 2.0])


def test_too_little_to_conclude():
    assert stats.difference([0.9, 0.91], [0.1, 0.11, 0.12]).verdict == stats.TOO_FEW
    assert stats.sample_difference([1.0] * 19, [0.0] * 19).verdict == stats.TOO_FEW
    assert stats.difference([0.5] * 3, [0.4] * 3).verdict == stats.NO_SPREAD
    assert stats.difference([0.5] * 3, [0.5] * 3).verdict == stats.SAME
    assert stats.sample_difference([0.5] * 30, [0.5] * 30).verdict == stats.SAME
    assert stats.summary([0.4]).std is None and stats.summary([0.4, 0.6]).low is None and stats.summary([]) is None
    assert stats.difference([], [1.0]) is None
    # three equal numbers whose mean is rounded are equal numbers
    assert stats.summary([0.1, 0.1, 0.1]).std == 0


def test_many_comparisons_are_corrected():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([]) == [] and stats.holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])
    rng = np.random.default_rng(2)
    wrong = 0
    for _ in range(400):  # ten changes that do nothing
        base = rng.normal(0, 1, 5)
        found = [stats.difference(rng.normal(0, 1, 5), base) for _ in range(10)]
        stats.judge(found)
        wrong += any(d.verdict != stats.UNCLEAR for d in found)
    assert wrong / 400 < 0.08


# ---------------------------------------------------------------------------- the plan
def test_a_variant_for_every_part():
    p = plan(seeds=[3, 5], baseline="full", variants={
        "no flip": {"without": "aug:hflip"}, "no res4": {"without": "node:res4"},
        "small steps": {"set": "optim.lr=0.0001"}, "average pool": {"nodes": {"pool": {"args": {"pool": "max"}}}}})
    assert not p.errors and p.jobs == 10 and [v.name for v in p.variants][0] == "full"
    full, flip, res4, lr, pool = p.variants
    assert flip.overrides == ["augment.hflip=0"] and flip.graph is None and lr.overrides == ["optim.lr=0.0001"]
    graph = load_graph_spec(yaml.safe_load(res4.graph))
    assert "res4" not in {n.id for n in graph.nodes} and next(n for n in graph.nodes if n.id == "res5").inputs == [
        "res3"]
    assert res4.params < full.params == pool.params and any("another resolution" in w for w in res4.warnings)
    table = {c["part"]: c["cells"] for c in p.to_dict()["parts"]}
    assert table["aug:hflip"] == [True, False, True, True, True] and table["node:res4"][2] is False
    assert table["optim.lr"] == [0.001, 0.001, 0.001, 0.0001, 0.001] and "max" in table["node:pool"][4]


@pytest.mark.parametrize("variant, says", [
    ({"without": "node:nope"}, "has no node 'nope'"),
    ({"without": "node:head"}, "is the output of the model"),
    ({"without": "aug:mixup"}, "has no 'augment.mixup'"),
    ({"without": "aug:hsv"}, "is off already"),
    ({"without": "loss:dice"}, "has no loss term 'dice'"),
    ({"without": "optim.lr"}, "cannot be taken out, only changed"),
    ({"without": "train.amp"}, "no way to switch"),
    ({"set": "train.seed=4"}, "sets train.seed itself"),
    ({"set": "augment.hflip=0.5"}, "is the same as 'baseline'"),
    ({"recipe": YOLOX}, "another task"),
    ({"recipe": "nothing_like_it"}, "no recipe"),
    ({"nodes": {"pool": {"type": "Nope"}}}, "unknown component type 'Nope'"),
    ({"nodes": {"pool": {}}}, "gets neither"),
    ({"set": "optim=3"}, "optim is a section"),
    ({"set": "input.size=96"}, "input has no setting 'size'"),
    ({"nodes": {"stem": {"type": "ConvNorm", "args": {"out_ch": -1}}}}, ""),
])
def test_what_cannot_be_trained_is_said_before(variant, says):
    p = plan(seeds=2, variants={"x": variant})
    assert len(p.variants[1].errors) == 1 and says in p.variants[1].errors[0] and not p.variants[0].errors


def test_a_misspelled_setting_is_pointed_out():
    p = plan(variants={"x": {"set": ["optim.learning_rate=1"]}, "y": {"set": ["optim.lr=1"]},
                       "z": {"without": ["optim.weight_decay", "node:res4"]}})
    assert not p.errors and "does not mention optim.learning_rate" in p.variants[1].warnings[0]
    assert not p.variants[2].warnings



def test_lora_in_a_study_is_checked_not_only_noted():
    p = plan(variants={"x": {"set": ["lora.rank=4"]}, "y": {"set": ["lora.rnak=4"]}})
    assert not p.variants[1].warnings and not p.variants[1].errors
    assert "lora has no setting 'rnak'" in p.variants[2].errors[0]

def test_parts_that_do_not_fit_together_any_more():
    p = study.plan(study.parse({"recipe": YOLOX, "seeds": 1, "variants": {
        "a": {"without": "node:dark4_down"}, "b": {"without": "node:cat_p4"}, "c": {"without": "node:cat_p4=up0"},
        "d": {"without": ["node:cat_p4=up0", "node:up0"]}}}))
    a, b, c, d = p.variants[1:]
    assert "one stride" in a.errors[0] and "ConvNorm" in a.errors[0] and "say which one takes its place" in b.errors[0]
    assert not c.errors
    assert d.errors  # without the upsampling the strides differ


def test_a_branch_that_led_only_to_the_removed_node_goes_too():
    spec = load_graph_spec({"name": "g", "task": "classify", "nodes": [
        {"id": "a", "type": "ConvNorm", "in": ["image"], "args": {"out_ch": 8}},
        {"id": "b", "type": "ConvNorm", "in": ["a"], "args": {"out_ch": 8}},
        {"id": "c", "type": "Concat", "in": ["a", "b"]},
        {"id": "p", "type": "GlobalPool", "in": ["c"]},
        {"id": "h", "type": "ClassifierHead", "in": ["p"], "args": {"num_classes": 3}}], "outputs": ["h"]})
    assert [n.id for n in study.without_node(spec, "c", "a").nodes] == ["a", "p", "h"]


@pytest.mark.parametrize("data, says", [
    ({}, "recipe"), ({"recipe": CLS, "seeds": 0}, "between 1 and 100"), ({"recipe": CLS, "seeds": [1, 1]}, "different"),
    ({"recipe": CLS, "variants": {"a": {}}}, "changes nothing"), ({"recipe": CLS, "nodes": {}}, "unknown setting"),
    ({"recipe": CLS, "variants": {"Baseline": {"set": ["a=1"]}}}, "same name"),
    ({"recipe": CLS, "stop": {"after": 2}}, "less than 1"), ([], "mapping"),
    ({"recipe": CLS, "variants": {"a\nb": {"set": ["a=1"]}}}, "cannot be the name"),
])
def test_a_wrong_study(data, says):
    with pytest.raises(study.StudyError, match=says):
        study.parse(data)
    with pytest.raises(study.StudyError, match="single training"):
        plan(seeds=1)


def test_every_offered_part_can_be_taken_out():
    for recipe in (CLS, YOLOX, "raft_synthetic_smoke", "pose_tcn_action_synthetic_smoke"):
        found = study.parts(recipe)
        offered = [e["without"] for k in ("nodes", "losses", "augment", "settings") for e in found[k]
                   if e["without"] and not e.get("problem")]
        assert offered or recipe.startswith("raft")
        p = study.plan(study.parse({"recipe": recipe, "seeds": 1, "variants": {
            f"v{i}": {"without": o} for i, o in enumerate(offered)}}), count=False)
        # the recipes name data that is not here: that is said of all alike
        assert not [e for v in p.variants[1:] for e in v.errors if e not in p.variants[0].errors]


# ---------------------------------------------------------------------------- the queue
def test_queued_seed_by_seed(sch, home):
    sweep, jobs, _ = study.queue(sch, study.parse({"recipe": CLS, "name": "abl/ation", "seeds": 2, "variants": {
        "no res4": {"without": "node:res4"}, "lr": {"set": ["optim.lr=0.1"]}}}), priority=3)
    assert [(j.variant, j.seed) for j in jobs] == [(v, s) for s in (0, 1) for v in ("baseline", "no res4", "lr")]
    assert all(j.sweep_id == sweep.id and j.priority == 3 and j.overrides[-1] == f"train.seed={j.seed}" for j in jobs)
    model = next(o for o in jobs[1].overrides if o.startswith("model="))
    assert model in jobs[4].overrides and Path(json.loads(model[6:])).is_file() and home in Path(
        json.loads(model[6:])).parents
    assert len({j.work_dir for j in jobs}) == 6 and sch.sweeps()[0][1] == {"queued": 6}
    before = list((home / "studies").iterdir())
    with pytest.raises(study.StudyError, match="no node"):
        study.queue(sch, study.parse({"recipe": CLS, "variants": {"a": {"without": "node:x"},
                                                                 "b": {"without": "node:res4"}}}))
    assert len(sch.list()) == 6 and list((home / "studies").iterdir()) == before  # all or nothing


def finish(sch: Scheduler, job, values: list[float], status: str = "done", metric: str = "top1", steps: int = 100,
           each: list[float] | None = None, **others: float) -> None:
    """A training as it leaves its traces: an evaluation after every share of its steps."""
    with sch.Session.begin() as s:
        for i, v in enumerate(values, 1):
            at = i * steps // 10
            s.add(Metric(job_id=job.id, step=at, phase="train", name="progress", value=i / 10, time=0))
            for k, x in {metric: v, **others}.items():
                s.add(Metric(job_id=job.id, step=at, phase="val", name=k, value=x, time=0))
        row = s.merge(job)
        row.status = status
    if each:
        scores.save(scores.make("top1", "higher", range(len(each)), each, "top1", None), job.work_dir)


def make(sch, seeds=3, stop=None, variants=("a", "b")):
    return study.queue(sch, study.parse({"recipe": CLS, "name": "s_1 & 50%", "seeds": seeds, "stop": stop, "variants": {
        v: {"set": [f"optim.lr=0.{i + 2}"]} for i, v in enumerate(variants)}}))


def test_only_finished_trainings_count(sch):
    sweep, jobs, _ = make(sch)
    by = {(j.variant, j.seed): j for j in jobs}
    rng = np.random.default_rng(0)
    for s, v in enumerate((0.50, 0.52, 0.51)):
        finish(sch, by["baseline", s], [0.2, v, 0.4], each=list(rng.random(40)), macro_f1=v / 2, val_loss=1.0)
    for s, v in enumerate((0.70, 0.72, 0.71)):
        finish(sch, by["a", s], [v], each=list(rng.random(40) + 1), macro_f1=v / 2, val_loss=0.5)
    finish(sch, by["b", 0], [0.9])
    finish(sch, by["b", 1], [0.1], status="failed")
    t = study_report.table(Results(sch), sweep.id)
    base, a, b = t["rows"]
    assert base["text"] == {"top1": "51.0 ± 1.0", "macro_f1": "25.5 ± 0.5", "val_loss": "1.000 ± 0.000"}
    assert a["seeds_test"]["verdict"] == "better" and a["samples_test"]["verdict"] == "better"
    assert a["seeds_test"]["mean"] == pytest.approx(0.2) and t["samples"]["n"] == 40
    assert (b["used"], b["total"], b["missing"]) == (1, 3, {"running": 1, "failed": 1}) and b["text"]["top1"] == "90.0"
    assert b["seeds_test"]["verdict"] == "too_few" and b["samples_test"] is None
    assert [r["rank"].get("top1") for r in t["rows"]] == [None, 2, 1] and a["rank"]["val_loss"] == 1
    assert not t["finished"] and any("b: 1 of 3 trainings" in n for n in t["notes"])
    assert "1 次失敗" in " ".join(study_report.table(Results(sch), sweep.id, "zh-TW")["notes"])
    json.dumps(study_report.plain(t), allow_nan=False)
    with pytest.raises(KeyError):
        study_report.table(Results(sch), 99)


def test_a_training_that_ended_early_is_named_and_not_averaged(sch):
    sweep, jobs, _ = make(sch, stop=True)
    empty = study_report.table(Results(sch), sweep.id)
    assert not any("best" in n for n in empty["notes"]) and len(empty["notes"]) == 3
    for j in jobs:
        finish(sch, j, [0.5 + j.seed / 100])
    assert not any(r["rank"] for r in study_report.table(Results(sch), sweep.id)["rows"])  # all alike
    with sch.Session.begin() as s:
        row = s.merge(jobs[1])
        row.status, row.stop_reason = "cancelled", "top1 0.1 was too low"
    t = study_report.table(Results(sch), sweep.id)
    a = t["rows"][1]
    assert a["used"] == 2 and a["stopped"] == 1 and a["seeds_test"]["verdict"] == "stopped" and not a["rank"]
    assert "1 ended early" in " ".join(t["notes"])


def test_the_rule_of_early_stopping(sch):
    sweep, jobs, _ = make(sch, seeds=2, stop={"after": 0.3, "margin": 0.1, "others": 3})
    base, a, b, base1, a1, b1 = jobs

    def judge(job) -> str:
        with sch.Session() as s:
            return verdict(s, s.merge(job, load=True))

    finish(sch, base, [0.1, 0.4, 0.6, 0.9], status="running")
    finish(sch, a, [0.1, 0.4, 0.5, 0.95], status="running")
    finish(sch, a1, [0.1, 0.2, 0.3], status="running")
    assert judge(a1) == ""  # two others are too few
    finish(sch, b, [0.1, 0.4, 0.55], status="done")
    # 0.9 and 0.95 came later than the third evaluation: 0.55 is the median there
    assert "top1 0.3 after 30%" in judge(a1) and "median of 3 others was 0.55" in judge(a1)
    finish(sch, b1, [0.5, 0.2, 0.2], status="running")
    assert judge(b1) == ""  # its best so far is what counts: 0.5 is within 10 % of the median
    finish(sch, base1, [0.0, 0.0, 0.0], status="running")
    assert judge(base1) == ""  # the baseline is what the others are compared with


def test_the_scheduler_ends_it_and_a_resumed_one_goes_on(sch, monkeypatch):
    sweep, jobs, _ = make(sch, seeds=2, stop={"after": 0.1, "margin": 0.1, "others": 3})
    for j in (jobs[0], jobs[2], jobs[3]):
        finish(sch, j, [0.5] * 10)
    bad = jobs[1]
    wd = Path(bad.work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    line = [{"step": 10, "phase": "train", "progress": 0.1, "time": 1}, {"step": 10, "phase": "val", "top1": 0.1}]
    (wd / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in line))
    alive = {bad.id}
    monkeypatch.setattr(Scheduler, "_alive", lambda self, job: (job.id in alive, None))
    monkeypatch.setattr("cvlib.scheduler.scheduler.terminate_tree", lambda pid, force=False: alive.clear())
    monkeypatch.setattr(Scheduler, "_start_jobs", lambda self, s, others: None)
    with sch.Session.begin() as s:
        row = s.merge(bad)
        row.status, row.pid = "running", 12345
    sch.tick()
    assert sch.get(bad.id).status == "cancelling" and "median of 3" in sch.get(bad.id).stop_reason
    sch.tick()  # stops it
    sch.tick()  # and finds it gone
    assert sch.get(bad.id).status == "cancelled" and sch.get(bad.id).stop_reason
    job = sch.resume(bad.id)
    assert job.status == "queued" and not job.stop_reason and job.stop_exempt
    with sch.Session.begin() as s:
        s.merge(job).status = "running"
    alive.add(bad.id)
    with (wd / "metrics.jsonl").open("a") as f:
        f.write(json.dumps({"step": 20, "phase": "val", "top1": 0.1}) + "\n")
    sch.tick()
    assert sch.get(bad.id).status == "running"


def test_a_sweep_reads_like_a_study(sch):
    sweep, jobs = sch.add_sweep(CLS_SMOKE, {"optim.lr": [0.1, 0.2], "train.seed": [0, 1, 2]})
    for i, j in enumerate(jobs):
        finish(sch, j, [0.4 + i / 100])
    t = study_report.table(Results(sch), sweep.id)
    assert [r["name"] for r in t["rows"]] == ["lr=0.1", "lr=0.2"] and [r["used"] for r in t["rows"]] == [3, 3]
    assert t["seeds"] == [0, 1, 2] and t["parts"] == [{"part": "optim.lr", "cells": [0.1, 0.2]}]
    assert not t["study"] and t["rows"][0]["seeds_test"] is None


# ---------------------------------------------------------------------------- files
def test_the_tables(sch, tmp_path):
    names = ("50% & more_#1", "ε ~ {x} \\ ^2 <b>|", "=1+1")
    sweep, jobs, _ = make(sch, variants=names)
    for i, j in enumerate(jobs):
        finish(sch, j, [0.4 + (i % 4) / 50 + j.seed / 1000], macro_f1=0.3)
    t = study_report.table(Results(sch), sweep.id)
    tex = study_report.write(t, tmp_path / "t.tex").read_text(encoding="utf-8")
    assert r"50\% \& more\_\#1" in tex and r"\textbackslash{}" in tex and tex.count(r"\textbf{") >= 1
    md = study_report.write(t, tmp_path / "t.md").read_text(encoding="utf-8")
    lines = [x for x in md.splitlines() if x.startswith("| ")]
    assert len({x.replace("\\|", "").count("|") for x in lines}) == 1 and "**" in md and "<ins>" in md
    rows = list(csv.reader(io.StringIO(study_report.write(t, tmp_path / "t.csv").read_text(encoding="utf-8-sig"))))
    assert len(rows) == 5 and len({len(r) for r in rows}) == 1 and rows[4][0] == "'=1+1"
    assert float(rows[1][rows[0].index("top1")]) == pytest.approx(t["rows"][0]["metrics"]["top1"]["mean"])
    assert "macro" not in study_report.latex(t, ["top1"])
    with pytest.raises(ValueError, match="no metric 'mAP'"):
        study_report.latex(t, ["mAP"])
    with pytest.raises(ValueError, match="written as .tex"):
        study_report.write(t, tmp_path / "t.xlsx")
    if shutil.which("pdflatex"):
        (tmp_path / "doc.tex").write_text("\\documentclass{article}\n\\usepackage[utf8]{inputenc}\n\\usepackage[T1]"
                                          "{fontenc}\n\\usepackage{booktabs,amssymb}\n\\begin{document}\n"
                                          f"{tex.replace('ε', 'e')}\n\\end{{document}}\n", encoding="utf-8")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "doc.tex"], cwd=tmp_path,
                           capture_output=True, text=True, errors="replace")
        assert r.returncode == 0, r.stdout[-1500:]


def test_scores_of_the_samples(tmp_path):
    s = scores.make("AP of the image", "higher", ["a", "a", "b", "c"], [0.5, 1, None, 0], "AP", 0.5)
    assert s["keys"] == ["a", "a#2", "c"] and not s["exact"]
    scores.save(s, tmp_path)
    assert scores.load(tmp_path) == s
    other = {**s, "keys": ["c", "a", "a#2"], "values": [1, 2, 3]}
    assert scores.pair([s, other])[1].tolist() == [[0.5, 1, 0], [2, 3, 1]]
    assert scores.pair([s, {**s, "name": "other"}]) is None and scores.pair([s, {**s, "keys": ["x"]}]) is None
    for bad in ("", "{}", '{"keys": ["a"], "values": [NaN]}', '{"keys": ["a"], "values": []}'):
        (tmp_path / scores.FILE).write_text(bad)
        assert scores.load(tmp_path) is None


def test_ap_of_every_image(tmp_path):
    from cvlib.engine.evaluator import COCOEvaluator

    data = {"images": [{"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 100} for i in (1, 2, 3, 4)],
            "categories": [{"id": 1, "name": "x"}, {"id": 2, "name": "y"}],
            "annotations": [{"id": n, "image_id": i, "category_id": c, "bbox": b, "area": b[2] * b[3], "iscrowd": 0}
                            for n, (i, c, b) in enumerate([(1, 1, [0, 0, 20, 20]), (2, 1, [0, 0, 20, 20]),
                                                           (2, 2, [50, 50, 20, 20]), (3, 2, [0, 0, 20, 20])], 1)]}
    (tmp_path / "a.json").write_text(json.dumps(data))
    ev = COCOEvaluator(str(tmp_path / "a.json"), [1, 2])

    def det(i, c, b, s):
        return {"image_id": i, "category_id": c, "bbox": b, "score": s}

    ev.score([det(1, 1, [0, 0, 20, 20], 0.9), det(2, 1, [0, 0, 20, 20], 0.9), det(3, 1, [0, 0, 20, 20], 0.9),
              det(4, 1, [0, 0, 20, 20], 0.9)])
    s = ev.sample_scores
    assert s["keys"] == ["1.jpg [1]", "2.jpg [2]", "3.jpg [3]"]  # an image without a box has no AP
    assert s["values"] == pytest.approx([1.0, 51 / 101, 0.0], abs=1e-4)
    ev.score([])
    assert ev.sample_scores["values"] == [0.0] * 3 and ev.sample_scores["keys"] == s["keys"]


# ---------------------------------------------------------------------------- interfaces
def test_command_line(tmp_path, capsys):
    db = ["study", "--db", str(tmp_path / "c.db")]
    f = tmp_path / "abl.yaml"
    f.write_text(yaml.safe_dump({"recipe": CLS, "seeds": [0, 1], "variants": {"no flip": {"without": "aug:hflip"}}}))
    assert cli_main([*db, "check", str(f), "--without", "node:res4", "node:nope"]) == 1
    out = capsys.readouterr().out
    assert "abl: 4 variants x 2 seeds = 8 trainings" in out and "no node 'nope'" in out
    assert cli_main([*db, "add", str(f), "--vary", "optim.lr=0.1,0.2", "--stop"]) == 0
    assert "study 1: queued 8 trainings (1-8)" in capsys.readouterr().out
    assert cli_main([*db, "ls"]) == 0 and "0/8" in capsys.readouterr().out
    assert cli_main([*db, "show", "1"]) == 0 and "lr=0.2" in capsys.readouterr().out
    assert cli_main([*db, "table", "1", str(tmp_path / "t.md")]) == 0 and (tmp_path / "t.md").is_file()
    assert cli_main([*db, "show", "7"]) == 2 and "no study 7" in capsys.readouterr().err
    assert cli_main([*db, "parts", YOLOX]) == 0 and "node:dark3" in capsys.readouterr().out
    assert cli_main([*db, "add", CLS, "--seeds", "x"]) == 2 and cli_main([*db, "add", CLS, "--vary", "a"]) == 2


def test_the_server_loads_its_modules_before_it_answers(tmp_path):
    code = f"""
import sys, threading
from fastapi.testclient import TestClient
from cvlib.server.app import ServerConfig, create_app
from cvlib.server import app
loaded = lambda: {{m for m in sys.modules if m.startswith("cvlib.")}}
go, load = threading.Event(), app._load_modules
app._load_modules = lambda: (go.wait(), load())
with TestClient(create_app(ServerConfig(db={str(tmp_path / "p.db")!r}, run_scheduler=False))) as c:
    before = loaded()
    for u in app.READY:  # the window does not wait for the slow imports
        assert c.get(u).status_code == 200, u
    assert loaded() == before
    threading.Timer(0.5, go.set).start()
    assert c.get("/api/tasks").status_code == 200 and "cvlib.server.inference" in loaded()
    before = loaded()
    for u in ("studies/parts?recipe=builtin/recipes/{CLS}.yaml", "compare", "external/data", "leaderboard", "modules"):
        assert c.get("/api/" + u).status_code == 200, u
    print(sorted(loaded() - before))
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.strip() == "[]", r.stdout + r.stderr[-2000:]


def test_server(tmp_path):
    from fastapi.testclient import TestClient

    from cvlib.server.app import ServerConfig, create_app

    app = create_app(ServerConfig(db=str(tmp_path / "s.db"), run_scheduler=False))
    recipe = f"builtin/recipes/{CLS}.yaml"
    with TestClient(app) as c:
        found = c.get("/api/studies/parts", params={"recipe": recipe, "set": ["augment.hflip=0"]}).json()
        assert [a["name"] for a in found["augment"]] == ["scale"] and found["nodes"][0]["id"] == "stem"
        body = {"study": {"recipe": recipe, "seeds": 2, "variants": {"x": {"without": ["node:nope"]}}}}
        r = c.post("/api/studies/check", json=body)
        assert r.status_code == 200 and "no node" in r.json()["errors"][0] and "graph" not in r.json()["variants"][0]
        assert c.post("/api/studies", json=body).status_code == 422
        assert c.post("/api/studies/check", json={"study": {"recipe": "nope"}}).status_code == 422
        body["study"]["variants"]["x"]["without"] = ["node:res4"]
        r = c.post("/api/studies", json=body)
        assert r.status_code == 201 and r.json()["jobs"] == 4
        i = r.json()["id"]
        assert c.get("/api/studies").json()[0]["jobs"] == {"queued": 4}
        t = c.get(f"/api/studies/{i}", params={"lang": "zh-TW"}).json()
        assert [x["name"] for x in t["rows"]] == ["baseline", "x"] and "folder" not in json.dumps(t["rows"])
        for kind in ("tex", "md", "csv"):
            assert c.get(f"/api/studies/{i}/export", params={"format": kind}).status_code == 200
        assert c.get(f"/api/studies/{i}/export", params={"metrics": "no"}).status_code == 422
        assert c.get("/api/studies/99").status_code == c.get(f"/api/studies/{2**70}").status_code == 404
        assert c.post(f"/api/studies/{i}/cancel").json() == {"cancelled": 4}
        assert c.post("/api/studies/99/cancel").status_code == 404

"""The comparison report: which scores compare, what differs, and the files it writes."""

import csv
import io
import json
import os
import time
from pathlib import Path

import pytest

from cvlib.compare import Results, data_id
from cvlib.fairness import TEXT, csv_text, markdown, report, write
from cvlib.scheduler import Job, Metric, Scheduler
from cvlib.scheduler.scheduler import SchedulerConfig

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs" / "recipes" / "yolox_synthetic_smoke.yaml"
COCO = ROOT / "configs" / "recipes" / "yolox_s_coco.yaml"


@pytest.fixture
def sch(tmp_path):
    return Scheduler(tmp_path / "q.db", SchedulerConfig(gpus=[]))


@pytest.fixture
def ann(tmp_path):
    def make(name: str, images: int = 4) -> str:
        f = tmp_path / name / "val.json"
        f.parent.mkdir()
        f.write_text(json.dumps({"images": [{"id": i} for i in range(images)], "annotations": [], "categories": [],
                                 "info": name}))
        return str(f)
    return make


def add(sch, tmp_path, name, kind="eval", recipe=SMOKE, record=None, ap=None, data=None, overrides=(), extra=()):
    over = [*overrides, *([f"data.val.ann_file={data}"] if data else [])]
    with sch.Session.begin() as s:
        j = Job(name=name, kind=kind, status="done", recipe=str(recipe), gpus=0, priority=0, extra_args=list(extra),
                overrides=over, work_dir="", started_at=time.time(), finished_at=time.time() + 5)
        s.add(j)
        s.flush()
        run = tmp_path / "runs" / str(j.id)
        run.mkdir(parents=True)
        j.work_dir = str(run)
        if ap is not None and kind == "train":
            s.add(Metric(job_id=j.id, step=1, phase="val", name="AP", value=ap, time=0))
        if kind == "eval" or record:
            (run / "result.json").write_text(json.dumps(
                {"kind": kind, "metrics": {"AP": ap}, "images": 4, "size": {"input": 128}, **(record or {})}))
        return j.id


def checks(rep):
    return {c["key"]: c for c in rep["checks"]}


def test_scores_compare_on_the_same_data_only(sch, tmp_path, ann):
    a, b = ann("a"), ann("b")
    copy = tmp_path / "elsewhere.json"
    copy.write_bytes(Path(a).read_bytes())
    ids = [add(sch, tmp_path, "one", ap=.3, data=a), add(sch, tmp_path, "two", ap=.4, data=copy),
           add(sch, tmp_path, "other", ap=.9, data=b)]
    rep = report(Results(sch), ids)
    assert [(r["group"], r["best"], r["score"]) for r in rep["rows"]] == [
        ("A", False, "30.0"), ("A", True, "40.0"), ("B", False, "90.0")]
    c = checks(rep)["data"]
    assert c["level"] == "bad" and len(c["groups"]) == 3 and len({g["value"] for g in c["groups"]}) == 3
    assert checks(report(Results(sch), ids[:2]))["data"]["level"] == "ok"
    assert report(Results(sch), ids[:1])["checks"] == []
    with pytest.raises(KeyError):
        report(Results(sch), [99])
    with pytest.raises(KeyError):
        report(Results(sch), [], ["no_such_model"])


def test_a_score_on_the_training_data_is_marked_and_not_ranked(sch, tmp_path, ann):
    val, train = ann("val"), ann("train")
    copy = tmp_path / "train.json"
    copy.write_bytes(Path(val).read_bytes())
    cheat = add(sch, tmp_path, "cheat", kind="train", ap=.9, data=val, overrides=[f"data.train.ann_file={copy}"])
    honest = add(sch, tmp_path, "honest", kind="train", ap=.4, data=val, overrides=[f"data.train.ann_file={train}"])
    alone = report(Results(sch), [cheat])
    assert [c["key"] for c in alone["checks"]] == ["seen"] and "train_key" not in alone["rows"][0]["training"]
    rep = report(Results(sch), [cheat, honest, honest])
    assert [(r["seen"], r["group"], r["best"]) for r in rep["rows"]] == [(True, "A", False), (False, "A", False)]
    assert checks(rep)["seen"]["level"] == "bad" and checks(rep)["seen"]["groups"][0]["models"] == f"#{cheat}"
    third = add(sch, tmp_path, "third", kind="train", ap=.3, data=val, overrides=[f"data.train.ann_file={train}"])
    assert [r["best"] for r in report(Results(sch), [cheat, honest, third])["rows"]] == [False, True, False]


def test_own_data_is_never_ranked_against_a_paper(sch, tmp_path, ann):
    i = add(sch, tmp_path, "mine", recipe=COCO, ap=.9, data=ann("a"))
    rep = report(Results(sch), [i], ["yolox_s_coco", "yolox_m_coco"])
    mine, s, m = rep["rows"]
    assert mine["group"] == "A" and s["group"] == m["group"] == "B" and not mine["best"] and m["best"]
    assert mine["paper"] is None  # not even shown next to it
    text = checks(rep)["data"]["text"]
    assert TEXT["paper_data"][0] in text and TEXT["paper_data"][1] in checks(
        report(Results(sch), [i], ["yolox_s_coco"], "zh-TW"))["data"]["text"]


def test_a_full_run_on_the_papers_data_joins_its_group(sch, tmp_path):
    # the data is not on this machine; the record says that all images were used
    full = add(sch, tmp_path, "full", recipe=COCO, ap=.404, record={"images": 5000})
    part = add(sch, tmp_path, "part", recipe=COCO, ap=.6, record={"images": 50}, extra=["--limit", "50"])
    rep = report(Results(sch), [full, part], ["yolox_s_coco"])
    a, b, paper = rep["rows"]
    assert a["group"] == paper["group"] and a["paper"] == .405 and paper["best"]
    assert b["trial"] and b["group"] != a["group"] and b["paper"] is None


def test_a_hidden_test_set_has_its_own_group(sch):
    rows = report(Results(sch), [], ["deeplabv3_r101_voc", "deeplabv3_r50_ade20k"])["rows"]
    assert rows[0]["group"] != rows[1]["group"] and "test server" in rows[0]["data"]


def test_data_that_changed_after_the_run(sch, tmp_path, ann):
    a = ann("a")
    i, j = add(sch, tmp_path, "old", ap=.3, data=a), add(sch, tmp_path, "old2", ap=.4, data=a)
    os.utime(a, (time.time() + 100,) * 2)
    rep = report(Results(sch), [i, j])
    assert [r["group"] for r in rep["rows"]] == [None, None] and "changed" in rep["rows"][0]["data"]
    assert checks(rep)["data"]["level"] == "bad" and "no telling" in checks(rep)["data"]["text"]


def test_data_without_an_annotation_file(tmp_path):
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    for f in ("one/val.txt", "one/test.txt", "two/val.txt"):
        (tmp_path / f).write_text("1.png\n2.png\n")
    base = {"img_dir": str(tmp_path / "one"), "mask_dir": str(tmp_path / "one")}
    video = [data_id({**base, "list": str(tmp_path / "one" / f"{n}.txt")}) for n in ("val", "test")]
    assert video[0].key != video[1].key  # two parts of one folder
    lists = [data_id({"ann_file": str(tmp_path / n / "val.txt")}) for n in ("one", "two")]
    assert lists[0].key != lists[1].key  # the same names in two folders
    assert data_id({"root": str(tmp_path / "one")}).key == data_id({"root": f"{tmp_path}/two/../one"}).key
    assert data_id({"ann_file": str(tmp_path / "gone.json")}).key is None and data_id({}) is None and data_id(3) is None


def test_input_training_and_hardware(sch, tmp_path, ann):
    a = ann("a")
    runs = [add(sch, tmp_path, f"train{e}", kind="train", ap=.3, data=a, overrides=[f"schedule.epochs={e}"])
            for e in (2, 3)]
    evals = []
    for k, r in enumerate(runs):
        w = Path(sch.get(r).work_dir) / "best.pt"
        w.with_name("recipe.yaml").write_text(f"schedule: {{epochs: {k + 2}}}\n")
        evals.append(add(sch, tmp_path, f"eval{k}", ap=.3 + k / 10, data=a, record={
            "weights": str(w), "size": {"input": [128, 128] if k else 128}}))
    for k, dev in enumerate(("cpu", "RTX 4090")):
        evals.append(add(sch, tmp_path, dev, kind="external", recipe=tmp_path / "x.yaml", record={
            "speed": {"latency_ms": 3.0 + k, "device": dev, "dtype": "fp32"}, "size": {"input": [192, 256]},
            "external": {"from": "onnx", "info": {"training": "300 epochs"}}}))
    c = checks(report(Results(sch), evals[:2]))
    assert c["input"]["level"] == "ok"  # 128 and [128, 128]
    assert c["training"]["level"] == "note"
    assert [g["value"] for g in c["training"]["groups"]] == ["epochs: 2", "epochs: 3"]
    assert "hardware" not in c
    teacher = "distill: {teacher: {recipe: big.yaml, path: runs/big/best.pt}}"
    for k, more in enumerate((f"lora: {{rank: 0}}\n{teacher}\n", "lora: {rank: 4}\n")):
        w = Path(sch.get(runs[k]).work_dir) / "recipe.yaml"
        w.write_text(f"schedule: {{epochs: {k + 2}}}\n{more}")
    groups = [g["value"] for g in checks(report(Results(sch), evals[:2]))["training"]["groups"]]
    assert groups == ["epochs: 2", "epochs: 3", "LoRA: rank=4", f"teacher: big {Path('big') / 'best.pt'}"]
    c = checks(report(Results(sch), evals))
    assert {g["value"] for g in c["input"]["groups"]} == {"128", "192x256"}
    assert c["hardware"]["level"] == "bad" and len(c["hardware"]["groups"]) == 2
    assert any("declared by the user: 300 epochs" == g["value"] for g in c["training"]["groups"])


def test_files(sch, tmp_path, ann):
    a = ann("a")
    dap = dict.fromkeys(("cls", "loc", "both", "dupe", "bkg", "miss"), .125)
    ids = [add(sch, tmp_path, "=1|<b>\nx", ap=.3, data=a, record={"errors": {"dap": dap}}),
           add(sch, tmp_path, "two", ap=float("nan"), data=a)]
    for lang in ("en", "zh-TW"):
        rep = report(Results(sch), ids, ["yolox_s_coco"], lang)
        json.dumps(rep, allow_nan=False)
        md = markdown(rep)
        tables = [x for x in md.split("\n\n") if x.startswith("|")]
        assert len(tables) == 3 and "+12.5" in md and "YOLOX model zoo" in md and "<b>" not in md
        for t in tables:  # every line has as many cells as the head
            assert len({x.replace("\\|", "").count("|") for x in t.strip().splitlines()}) == 1
    rows = list(csv.DictReader(io.StringIO(csv_text(report(Results(sch), ids)))))
    assert rows[0]["label"].startswith("'=1") and rows[0]["error_cls"] == "0.125" and rows[1]["value"] == ""
    assert rows[0]["data"] == "a/val.json" and "Training" in rows[0]["warnings"]
    assert write(rep, tmp_path / "out" / "r.csv").read_bytes().startswith(b"\xef\xbb\xbfid,label")
    assert write(rep, tmp_path / "out" / "r.md").read_text(encoding="utf-8").startswith("# 比較報告")


def test_over_http(sch, tmp_path, ann):
    from fastapi.testclient import TestClient

    from cvlib.server import ServerConfig, create_app

    i = add(sch, tmp_path, "one", ap=.3, data=ann("a"))
    with TestClient(create_app(ServerConfig(db=str(tmp_path / "q.db"), run_scheduler=False))) as c:
        rep = c.get("/api/compare", params={"jobs": str(i), "papers": "yolox_s_coco"}).json()
        want = report(Results(sch), [i], ["yolox_s_coco"])
        assert rep["rows"] == json.loads(json.dumps(want["rows"])) and rep["checks"] == want["checks"]
        md = c.get("/api/compare/export", params={"jobs": str(i), "lang": "zh-TW"})
        assert md.text.startswith("# 比較報告") and 'filename="comparison.md"' in md.headers["content-disposition"]
        table = c.get("/api/compare/export", params={"jobs": str(i), "format": "csv"})
        assert table.content.startswith(b"\xef\xbb\xbf")
        assert c.get("/api/compare").json()["rows"] == []
        for q, code in (("jobs=9", 404), ("papers=x", 404), ("jobs=a", 422), ("jobs=-1", 422), ("lang=fr", 422),
                        ("jobs=99999999999999999999", 422), ("jobs=" + ",".join("1" * 51), 422)):
            assert c.get(f"/api/compare?{q}").status_code == code, q


def test_from_the_command_line(sch, tmp_path, ann, monkeypatch, capsys):
    from cvlib import scheduler
    from cvlib.cli.main import main

    a = ann("a")
    one, two = (add(sch, tmp_path, n, ap=v, data=a) for n, v in (("first", .3), ("second", .4)))
    monkeypatch.setattr(scheduler, "Scheduler", lambda: sch)
    assert main(["compare", str(one), str(two), "yolox_s_coco", str(one)]) == 0
    out = capsys.readouterr().out
    assert out.count("| first") <= 1 and "first" in out and "second" in out and "YOLOX" in out.upper()
    assert main(["compare", str(one), "--export", str(tmp_path / "r.csv")]) == 0 and (tmp_path / "r.csv").is_file()
    capsys.readouterr()
    for wrong, says in (("nope", "neither the number"), ("99", "99")):
        assert main(["compare", wrong]) == 2 and says in capsys.readouterr().err

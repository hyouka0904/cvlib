"""A comparison report: jobs, external models and published models side by side, and what makes them hard to compare.

Two scores compare only when the metric and the evaluation data are the same; :func:`report` puts such rows in one group
and names a best one per group only. Everything else that differs (input, training, hardware) is listed, not judged.
"""

from __future__ import annotations

import csv
import io
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cvlib import __version__, run_folder
from cvlib.compare import Results, clean_record, data_id
from cvlib.job_kinds import argument
from cvlib.scheduler import Job

ERRORS = ("cls", "loc", "both", "dupe", "bkg", "miss")
LANGS = ("en", "zh-TW")

TEXT: dict[str, tuple[str, str]] = {
    "metric": ("Metric", "指標"),
    "data": ("Evaluation data", "評測資料"),
    "seen": ("Validation data", "驗證資料"),
    "seen_text": ("scored on the data it was trained on: the score is too high and is not ranked",
                  "用訓練過的資料評分：分數偏高，不列入排名"),
    "input": ("Input size", "輸入尺寸"),
    "training": ("Training", "訓練設定"),
    "hardware": ("Speed measurement", "速度量測"),
    "metric_differs": ("different metrics: these scores cannot be compared", "指標不同，分數不能互相比較"),
    "metric_code": ("the same name for different code: these scores cannot be compared",
                    "名稱相同，但計算的程式不同，分數不能互相比較"),
    "measured_differs": ("measured differently: these scores cannot be compared", "量測方式不同，分數不能互相比較"),
    "own_data": ("data of {name}", "{name} 的資料"),
    "data_differs": ("different data: scores compare only within one group", "資料不同，只有同一組內的分數能比較"),
    "data_unknown": ("no telling whether this is the same data, so these scores are not ranked",
                     "無法確定資料是否相同，所以不排名"),
    "paper_data": ("Paper numbers hold for the paper's data only. Do not rank a score on other data against them.",
                   "論文數字只在論文使用的資料上成立，不能和其他資料上的分數比高低。"),
    "input_differs": ("different input sizes: a larger input is usually more accurate and slower",
                      "輸入尺寸不同；較大的輸入通常較準也較慢"),
    "training_differs": ("trained differently", "訓練方式不同"),
    "hardware_differs": ("speeds were measured under different conditions: do not compare the latencies",
                         "速度的量測條件不同，延遲不能互相比較"),
    "same": ("the same for all", "全部相同"),
    "unknown": ("unknown", "未知"),
    "declared": ("declared by the user: {text}", "使用者自述：{text}"),
    "published_weights": ("published weights {name}", "官方權重 {name}"),
    "weights_file": ("weights file {name}, training unknown", "權重檔 {name}，訓練方式未知"),
    "paper_training": ("as published ({name})", "依原論文（{name}）"),
    "changed": ("{name}, the file changed after the run", "{name}，檔案在執行後被改過"),
    "gone": ("{name}, not on this machine", "{name}，不在這台機器上"),
    "part": ("{data}, only {n} of the images", "{data}，只用其中 {n} 張"),
    "images": ("{n} images", "{n} 張圖"),
    "epochs": ("epochs", "訓練輪數"), "batch": ("batch size", "批次大小"), "optimizer": ("optimizer", "最佳化器"),
    "losses": ("losses", "損失函數"), "args": ("arguments", "參數"),
    "augment": ("augmentation", "資料增強"), "start": ("start weights", "起始權重"), "scratch": ("none", "無"),
    "lora": ("LoRA", "LoRA"), "teacher": ("teacher", "老師模型"),
    "train_data": ("training data", "訓練資料"), "from": ("trained as", "訓練來源"),
    "title": ("Comparison", "比較報告"),
    "created": ("Created {when} with cvlib {version}.", "{when} 由 cvlib {version} 產生。"),
    "model": ("Model", "模型"), "task": ("Task", "任務"), "score": ("Score", "分數"),
    "group": ("Group", "組別"),
    "paper": ("Paper", "論文"), "epoch": ("Epoch", "輪次"), "params": ("Params", "參數量"),
    "latency": ("Latency", "延遲"),
    "source": ("Source", "來源"), "conditions": ("Conditions", "條件"),
    "fairness": ("Can they be compared?", "能不能互相比較"), "errors": ("Where the AP goes", "AP 損失在哪裡"),
    "errors_note": ("AP50 points gained if only this kind of error were fixed.",
                    "只修正這一種錯誤時，AP50 會增加的點數。"),
    "best_note": ("★ is the best score within a group of the same metric and data (letters).",
                  "★ 是同一組（同指標、同資料，以字母標示）內最好的分數。"),
    "cls": ("class", "類別"), "loc": ("location", "位置"), "both": ("class + loc.", "類別加位置"),
    "dupe": ("duplicate", "重複"), "bkg": ("background", "背景"), "miss": ("missed", "漏檢"),
    "job": ("cvlib job #{id}", "cvlib 工作 #{id}"), "external": ("external, {what}", "外部匯入，{what}"),
    "predictions": ("prediction file", "預測結果檔"), "onnx": ("ONNX file", "ONNX 檔"),
    "published": ("published: {name}", "發表數字：{name}"), "trial": ("trial", "試跑"),
    "nothing": ("no differences found", "沒有發現差異"),
}


def tr(lang: str, key: str, **values: Any) -> str:
    text = TEXT[key][1 if lang.lower().startswith("zh") else 0]
    return text.format(**values) if values else text


# ---------------------------------------------------------------------------- one model
@dataclass
class Row:
    """One model of the report. ``group``: rows with the same letter have scores that compare."""

    label: str
    kind: str  # job kind, or "paper"
    id: int | None = None
    recipe: str | None = None
    task: str | None = None
    metric: str | None = None
    metric_code: str | None = None  # of an own metric: differs when its code does
    measured: str | None = None  # how, where a number means nothing without it
    percent: bool | None = None  # None: known by the name of the metric
    better: str = "higher"
    value: float | None = None
    paper: float | None = None
    epoch: int | None = None
    params: float | None = None
    gflops: float | None = None
    latency_ms: float | None = None
    status: str = "done"
    external: bool = False
    trial: bool = False
    seen: bool = False  # scored on the very data it was trained on
    group: str | None = None
    best: bool = False
    data: str = ""
    data_key: str | None = None
    images: int | None = None
    input: str | None = None
    training: dict[str, str] = field(default_factory=dict)
    hardware: str | None = None
    source: str = ""
    note: str | None = None
    errors: dict[str, float] | None = None


def _size(v: Any) -> str | None:
    """``640`` or ``192x256`` (width x height), whatever the source calls it."""
    if isinstance(v, list | tuple):
        return str(v[0]) if len(v) == 2 and v[0] == v[1] else "x".join(str(x) for x in v)
    return str(v) if v else None


class Reporter:
    """Collects the rows of a report from a queue."""

    def __init__(self, results: Results, lang: str = "en") -> None:
        self.res, self.lang = results, lang

    def t(self, key: str, **values: Any) -> str:
        return tr(self.lang, key, **values)

    # ---------------------------------------------------------------- training
    def _setup(self, run: Path, job: Job | None = None) -> dict[str, str]:
        """How a run was trained: from the recipe it kept in its folder, else from the job's."""
        try:
            return self._read_setup(run, job)
        except Exception:  # noqa: BLE001  (a moved or broken recipe must not stop a display)
            return {}

    def _read_setup(self, run: Path, job: Job | None) -> dict[str, str]:
        from cvlib.core.config import load_recipe

        kept = run / "recipe.yaml"
        if not kept.is_file() and job is None:
            return {}
        r = load_recipe(kept) if kept.is_file() or job is None else load_recipe(job.recipe, job.overrides)
        info = run_folder.read(run, "run_info.json")
        optim, data = r.get("optim") or {}, (r.get("data") or {}).get("train") or {}
        out: dict[str, str] = {}
        if (epochs := (r.get("schedule") or {}).get("epochs")) is not None:
            out["epochs"] = str(epochs)
        if (batch := info.get("effective_batch") or (r.get("train") or {}).get("batch")) is not None:
            out["batch"] = str(batch)
        if optim:
            out["optimizer"] = " ".join(str(x) for x in (optim.get("type"), "lr", optim.get("lr")) if x is not None)
        if r.get("losses"):
            from cvlib.detectors.losses import terms

            out["losses"] = " + ".join((f"{t.weight:g} " if t.weight != 1 else "") + t.type + (
                f" {json.dumps(t.args)}" if t.args else "") for t in terms(r))
        if r.get("args"):  # of an own experiment
            out["args"] = ", ".join(f"{k}={v}" for k, v in sorted(r["args"].items()))
        if (steps := (r.get("train") or {}).get("steps")) is not None:
            out["epochs"] = f"{steps} steps"
        if aug := r.get("augment"):
            pairs = sorted(aug.items()) if isinstance(aug, dict) else []
            out["augment"] = ", ".join(f"{k}={v}" for k, v in pairs) or str(aug)
        start = (argument(list(job.extra_args or []), "--weights") if job else None) or r.get("pretrained")
        start = (start.get("source") or start.get("path")) if isinstance(start, dict) else start
        out["start"] = Path(str(start)).name if start else self.t("scratch")
        if (low := r.get("lora")) and (not isinstance(low, dict) or low.get("rank", 8)):
            pairs = {"rank": 8, **low} if isinstance(low, dict) else {}
            out["lora"] = ", ".join(f"{k}={v}" for k, v in sorted(pairs.items())) or str(low)
        if isinstance(teacher := (r.get("distill") or {}).get("teacher"), dict):
            given = [Path(str(teacher[k])) for k in ("recipe", "source", "path") if teacher.get(k)]
            out["teacher"] = " ".join(str(Path(p.parent.name) / p.name) if p.suffix in (".pt", ".pth") else p.stem
                                      for p in given)  # every training calls its file best.pt
        if isinstance(data, dict) and (d := data_id(data)):
            mark = "" if not d.key or d.key.startswith(("folder ", "file ")) else d.key  # the hash of the file
            out["train_data"] = d.label + (f" ({mark[:8]})" if mark else "")
            out["train_key"] = d.key or ""
        return out

    def _training(self, job: Job, record: dict[str, Any]) -> dict[str, str]:
        if job.kind == "train":
            return self._setup(Path(job.work_dir), job)
        if job.kind == "external":
            said = ((record.get("external") or {}).get("info") or {}).get("training")
            return {"from": self.t("declared", text=said)} if said else {}
        weights = record.get("weights") or argument(list(job.extra_args or []), "--weights")
        if not weights:
            return {}
        from cvlib.weights.download import SOURCES

        if weights in SOURCES:
            return {"from": self.t("published_weights", name=weights)}
        if setup := self._setup(Path(str(weights)).parent):
            return setup  # a checkpoint in the folder of its run
        return {"from": self.t("weights_file", name=Path(str(weights)).name)}

    # ---------------------------------------------------------------- rows
    def job(self, base: dict[str, Any], job: Job) -> Row:
        record = self.res.result(job) if job.kind != "train" else {}
        info = self.res.recipe(job)
        metric, value = base["metric"] or None, base["value"]
        if record.get("protocol") == "coco" and (v := (record.get("metrics") or {}).get("OKS_AP")) is not None:
            metric, value = "OKS_AP", float(v)
        row = Row(label=job.name, kind=job.kind, id=job.id, recipe=base["recipe"], task=base["task"], metric=metric,
                  better=base["better"], value=value, epoch=base["epoch"], params=base["params"], gflops=base["gflops"],
                  latency_ms=base["latency_ms"], status=job.status, external=job.kind == "external")
        by = self.res.measured_by(job, metric)
        if row.task == "own" and job.kind != "external":
            row.percent, row.metric_code = False, by.get("code") or "unknown"
        if metric != "PSNR":  # which does not depend on it
            row.measured = record.get("measured")
        d = data_id(info.get("val"))
        n = record.get("images") if isinstance(record.get("images"), int) else None
        full = d.images if d else None
        limited = record.get("trial") or any(str(a).split("=")[0] == "--limit" for a in job.extra_args or [])
        row.trial = bool(limited and n is not None and (full is None or n < full))
        if by.get("code") == "cvlib" and by.get("data"):  # an own model that cvlib measured on data it knows
            row.metric_code = None
            row.data, row.data_key = d.label if d else self.t("unknown"), by["data"]
            row.images = d.images if d else None
        elif d:
            row.data, row.data_key, row.images = d.label, d.key, n if n is not None and row.trial else full or n
            recorded = record.get("data_sha256")
            changed = d.key is not None and ((recorded and recorded != d.key.split()[0]) or (
                    not recorded and d.changed and job.finished_at and d.changed > job.finished_at + 1))
            proto = self.res.protocol(row.task, metric, d.name, n if n is not None else full, record.get("protocol"))
            if changed:
                row.data, row.data_key = self.t("changed", name=d.label), None
            elif proto and not row.trial:
                row.data_key, row.data = f"paper {proto['set']}", str(proto["set"])
                row.paper = self._published(job, metric)
            elif d.key is None:
                row.data = self.t("gone", name=d.label)
            elif row.trial and row.data_key:
                row.data_key = f"{row.data_key} {n}"
        elif by.get("data"):
            row.data, row.data_key = self.t("own_data", name=info.get("experiment") or base["recipe"]), by["data"]
        row.input = _size((record.get("size") or {}).get("input")) or _size(info.get("input"))
        speed = record.get("speed") if job.kind == "external" else None
        if row.latency_ms is not None:
            row.hardware = self._hardware(speed or base.get("speed") or {}, base)
        row.training = self._training(job, record)
        if (key := row.training.pop("train_key", "")) and d and d.key:
            hashed = not key.startswith(("folder ", "file ", "scene "))  # what follows the hash is no other data
            row.seen = key.split()[0] == d.key.split()[0] if hashed else key == d.key
        if job.kind == "external":
            ext = record.get("external") or {}
            said = ext.get("info") or {}
            what = self.t(ext.get("from") if ext.get("from") in ("onnx", "predictions") else "unknown")
            row.source = self.t("external", what=what) + (f", {said['source']}" if said.get("source") else "")
            row.params, row.gflops = row.params or said.get("params"), row.gflops or said.get("gflops")
            if row.latency_ms is None and said.get("latency_ms"):
                row.latency_ms = said["latency_ms"]
                row.hardware = self.t("declared", text=said.get("hardware") or self.t("unknown"))
            row.input = row.input or _size(said.get("input"))
            row.note = said.get("notes")
        else:
            row.source = self.t("job", id=job.id)
        errors = record.get("errors")
        if job.kind == "train":
            errors = clean_record({"errors": run_folder.read(job.work_dir, "errors.json")})["errors"]
        if errors and errors.get("dap"):
            row.errors = {k: float(errors["dap"].get(k) or 0) for k in ERRORS}
        return row

    @staticmethod
    def _hardware(speed: dict[str, Any], base: dict[str, Any]) -> str:
        size = _size(speed.get("size"))
        parts = [speed.get("device") or base.get("device"), speed.get("dtype"), speed.get("runtime"),
                 f"{size} px" if size else None]
        return ", ".join(str(x) for x in parts if x) or "?"

    def _published(self, job: Job, metric: str | None) -> float | None:
        row = self.res.paper_row(job)
        return float(row["published"]) / 100 if row and row["metric"] == metric and row["comparable"] else None

    def paper(self, name: str) -> Row:
        p = self.res.paper.get(name)
        if p is None:
            raise KeyError(f"no published model {name}")
        data = str(p["set"]) if p["comparable"] else str(p.get("note") or p["set"])
        return Row(label=str(p["name"]), kind="paper", recipe=name, task=p["task"], metric=p["metric"],
                   value=float(p["published"]) / 100, params=p.get("params"), gflops=p.get("gflops"), data=data,
                   data_key=f"paper {data}", images=p["images"] if p["comparable"] else None,
                   input=_size(p.get("input")),
                   training={"from": self.t("paper_training", name=p["source"])}, note=p.get("note"),
                   source=self.t("published", name=p["source"]))


# ---------------------------------------------------------------------------- the report
def _who(rows: list[Row], which: list[int]) -> str:
    return ", ".join(f"#{rows[i].id}" if rows[i].id is not None else rows[i].label for i in which)


def _groups(values: list[str | None]) -> dict[str | None, list[int]]:
    out: dict[str | None, list[int]] = {}
    for i, v in enumerate(values):
        out.setdefault(v, []).append(i)
    return out


def _checks(rows: list[Row], lang: str) -> list[dict[str, Any]]:
    """``{key, title, level, text, groups: [{value, models}]}``; level ``bad``: scores or speeds do not compare,
    ``note``: something to keep in mind, ``ok``: the same for all."""
    def t(key: str, **values: Any) -> str:
        return tr(lang, key, **values)

    seen = [i for i, r in enumerate(rows) if r.seen]
    warned = [{"key": "seen", "title": t("seen"), "level": "bad", "text": t("seen_text"),
               "groups": [{"value": rows[i].data, "models": _who(rows, [i])} for i in seen]}] if seen else []
    if len(rows) < 2:
        return warned

    def named(values: list[str | None], which: list[int]) -> list[dict[str, str]]:
        return [{"value": v if v is not None else t("unknown"), "models": _who(rows, [which[i] for i in at])}
                for v, at in _groups(values).items()]

    out: list[dict[str, Any]] = warned

    def add(key: str, level: str, text: str, groups: list[dict[str, str]]) -> None:
        if len(groups) == 1 and groups[0]["value"] == t("unknown"):
            level, text = "note", t("unknown")
        out.append({"key": key, "title": t(key), "level": level, "text": text, "groups": groups})

    every = list(range(len(rows)))
    names = [r.metric for r in rows]
    mixed = {m for m in names if m and len({r.metric_code for r in rows if r.metric == m}) > 1}
    ways = len({r.measured for r in rows if r.metric}) > 1 and len(set(names)) == 1
    metrics = [f"{r.metric} [{(r.metric_code or 'cvlib')[:8]}]" if r.metric in mixed else r.metric for r in rows]
    if ways:
        metrics = [f"{r.metric} ({r.measured or t('unknown')})" for r in rows]
    same = len(set(metrics)) == 1 and metrics[0] is not None
    add("metric", "ok" if same else "bad", t("same") if same else t("metric_code") if len(set(names)) == 1 and mixed
        else t("measured_differs") if ways else t("metric_differs"), named(metrics, every))
    shown = []
    for r in rows:
        text = r.data or None
        if text and r.trial:
            text = t("part", data=text, n=r.images)
        elif text and r.images:
            text = f"{text} ({t('images', n=r.images)})"
        shown.append(text)
    keys = [r.data_key for r in rows]
    same = len(set(keys)) == 1 and keys[0] is not None
    text = t("same") if same else t("data_unknown") if len({k for k in keys if k}) < 2 else t("data_differs")
    if not same and any(r.kind == "paper" or r.paper is not None for r in rows):
        text += f". {t('paper_data')}" if lang == "en" else f"。{t('paper_data')}"
    # two files of one name and size are told apart by a piece of their hash
    twins = {s for s in shown if s and len({k for k, x in zip(keys, shown) if x == s}) > 1}
    shown = [f"{s} [{(k or '?').split()[0][:8]}]" if s in twins else s for s, k in zip(shown, keys)]
    add("data", "ok" if same else "bad", text, named(shown, every))
    sizes = [r.input for r in rows]
    same = len(set(sizes)) == 1 and sizes[0] is not None
    add("input", "ok" if same else "note", t("same") if same else t("input_differs") if len(
        {s for s in sizes if s}) > 1 else t("unknown"), named(sizes, every))
    fields = [k for k in ("from", "args", "losses", "epochs", "batch", "optimizer", "augment", "start", "lora",
                          "teacher", "train_data")
              if len({r.training.get(k) for r in rows}) > 1]
    unknown = [i for i, r in enumerate(rows) if not r.training]
    groups = []
    for k in fields:
        have = [i for i in every if rows[i].training.get(k) is not None]
        for g in named([rows[i].training.get(k) for i in have], have):
            groups.append({**g, "value": f"{t(k)}: {g['value']}" if k != "from" else g["value"]})
    if unknown:
        groups.append({"value": t("unknown"), "models": _who(rows, unknown)})
    alike = not fields and not unknown
    text = t("same") if alike else t("training_differs") if fields else t("unknown")
    add("training", "ok" if alike else "note", text, groups)
    timed = [i for i in every if rows[i].latency_ms is not None]
    if len(timed) > 1:
        places = [rows[i].hardware for i in timed]
        same = len(set(places)) == 1
        text = t("same") if same else t("hardware_differs")
        add("hardware", "ok" if same else "bad", text, named(places, timed))
    return out


def report(results: Results, ids: list[int], papers: list[str] | None = None, lang: str = "en") -> dict[str, Any]:
    """``{rows, checks, lang, created, version}`` for jobs and published models (recipe names). ``KeyError``: no such
    job or model."""
    rep = Reporter(results, lang)
    ids = list(dict.fromkeys(ids))
    rows = [rep.job(base, results.sch.get(base["id"])) for base in results.rows(ids)]
    rows += [rep.paper(n) for n in dict.fromkeys(papers or [])]
    letters: dict[tuple[str | None, ...], str] = {}
    for r in rows:
        if r.metric and r.data_key and r.value is not None:
            key = (r.metric, r.metric_code, r.measured, r.data_key)
            if key not in letters:
                n = len(letters)
                letters[key] = (chr(64 + n // 26) if n >= 26 else "") + chr(65 + n % 26)
            r.group = letters[key]
    for g in set(letters.values()):
        mine = [r for r in rows if r.group == g and not r.seen]
        if len(mine) > 1:
            top = (min if mine[0].better == "lower" else max)(r.value for r in mine if r.value is not None)
            for r in mine:
                r.best = r.value == top
    out = []
    for r in rows:
        d = dict(vars(r))
        d["training"] = "; ".join(v if k == "from" else f"{tr(lang, k)}: {v}" for k, v in r.training.items()) or None
        for k, v in d.items():
            if isinstance(v, float) and not math.isfinite(v):
                d[k] = None  # JSON has no such number
        d["score"], d["paper_score"] = score(d), score(d, "paper")
        d["size_text"] = _count(d["params"])
        d["speed_text"] = f"{d['latency_ms']:.1f}" if d["latency_ms"] is not None else ""
        out.append(d)
    return {"rows": out, "checks": _checks(rows, lang), "lang": lang, "version": __version__,
            "created": time.strftime("%Y-%m-%d %H:%M")}


# ---------------------------------------------------------------------------- files
def percent(metric: str | None) -> bool:
    """Whether a metric is a share, which papers print times 100."""
    return metric not in ("EPE", "MPJPE", "abs_rel", "PSNR", "SSIM", "LPIPS", "chamfer", None)


def score(r: dict[str, Any], key: str = "value") -> str:
    v = r[key]
    if v is None:
        return ""
    share = r["percent"] if r.get("percent") is not None else percent(r["metric"])
    return f"{v * 100:.1f}" if share else f"{v:.4g}"


def _count(v: float | None) -> str:
    if v is None:
        return ""
    for unit, size in (("G", 1e9), ("M", 1e6), ("K", 1e3)):
        if v >= size:
            return f"{v / size:.1f}{unit}"
    return f"{v:.0f}"


def _cell(v: Any) -> str:
    text = "" if v is None else str(v)
    return text.replace("\\", "\\\\").replace("<", "&lt;").replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _table(head: list[str], rows: list[list[Any]]) -> str:
    return "".join(f"| {' | '.join(_cell(c) for c in r)} |\n" for r in [head]) + f"|{'---|' * len(head)}\n" + "".join(
        f"| {' | '.join(_cell(c) for c in r)} |\n" for r in rows)


def name_of(r: dict[str, Any]) -> str:
    return f"#{r['id']} {r['label']}" if r["id"] is not None else r["label"]


def markdown(rep: dict[str, Any]) -> str:
    lang, rows = rep["lang"], rep["rows"]

    def t(key: str, **values: Any) -> str:
        return tr(lang, key, **values)

    out = f"# {t('title')}\n\n{t('created', when=rep['created'], version=rep['version'])}\n\n"
    out += _table(
        [t("model"), t("task"), t("metric"), t("score"), t("group"), t("paper"), t("epoch"), t("params"), "GFLOPs",
         t("latency"), t("source")],
        [[name_of(r), r["task"], r["metric"], ("★ " if r["best"] else "") + score(r) + (
            f" ({t('trial')})" if r["trial"] else ""), r["group"], score(r, "paper"), r["epoch"], r["size_text"],
          r["gflops"], f"{r['speed_text']} ms" if r["speed_text"] else "", r["source"]] for r in rows])
    out += f"\n{t('best_note')}\n"
    if rep["checks"]:
        out += f"\n## {t('fairness')}\n\n"
        mark = {"bad": "✗", "note": "!", "ok": "✓"}
        for c in rep["checks"]:
            out += f"- {mark[c['level']]} **{c['title']}**: {_cell(c['text'])}\n"
            if c["level"] != "ok":
                out += "".join(f"  - {_cell(g['value'])}: {_cell(g['models'])}\n" for g in c["groups"])
    out += f"\n## {t('conditions')}\n\n" + _table(
        [t("model"), t("data"), t("input"), t("training"), t("hardware")],
        [[name_of(r), data_text(r, lang), r["input"], r["training"], r["hardware"]] for r in rows])
    if any(r["errors"] for r in rows):
        out += f"\n## {t('errors')}\n\n{t('errors_note')}\n\n" + _table(
            [t("model"), *(t(k) for k in ERRORS)],
            [[name_of(r), *(f"+{r['errors'][k] * 100:.1f}" for k in ERRORS)] for r in rows if r["errors"]])
    notes = [r for r in rows if r["note"]]
    if notes:
        out += "\n" + "".join(f"- {_cell(name_of(r))}: {_cell(r['note'])}\n" for r in notes)
    return out


def data_text(r: dict[str, Any], lang: str) -> str:
    if r["trial"]:
        return tr(lang, "part", data=r["data"], n=r["images"])
    return r["data"] + (f" ({tr(lang, 'images', n=r['images'])})" if r["data"] and r["images"] else "")


CSV_FIELDS = ("id", "label", "kind", "recipe", "task", "metric", "value", "group", "best", "paper", "epoch", "params",
              "gflops", "latency_ms", "status", "external", "trial", "data", "data_key", "images", "input", "training",
              "hardware", "source", "note")


def csv_text(rep: dict[str, Any]) -> str:
    """One line per model with its conditions; the last column names what differs from other models."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow([*CSV_FIELDS, *(f"error_{k}" for k in ERRORS), "warnings"])
    warn = "; ".join(f"{c['title']}: {c['text']}" for c in rep["checks"] if c["level"] != "ok")
    for r in rep["rows"]:
        cells = [r[k] for k in CSV_FIELDS]
        # a spreadsheet runs a text cell that begins like a formula
        cells = [f"'{c}" if isinstance(c, str) and c[:1] in ("=", "+", "-", "@") else c for c in cells]
        w.writerow([*cells, *((r["errors"] or {}).get(k) for k in ERRORS), warn])
    return out.getvalue()


def write(rep: dict[str, Any], path: str | Path) -> Path:
    """Write Markdown, or CSV when the name ends in ``.csv``."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        path.write_text(csv_text(rep), encoding="utf-8-sig", newline="")  # Excel reads UTF-8 only with this mark
    else:
        path.write_text(markdown(rep), encoding="utf-8")
    return path


"""The table of a study: every variant with the mean and spread of its seeds, how it differs from the baseline and
whether that is more than chance (:mod:`cvlib.stats`). Any sweep can be read this way: its combinations are the
variants, and values of ``train.seed`` are seeds.

Only finished trainings count. One that was ended early or failed is named in its row, never averaged.
"""

from __future__ import annotations

import csv
import io
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select

from cvlib import run_folder, stats
from cvlib.compare import Results, number
from cvlib.core.config import parse_overrides
from cvlib.engine import scores
from cvlib.fairness import _cell
from cvlib.fairness import percent as is_percent
from cvlib.scheduler import Job, Metric
from cvlib.study import SEED

STOPPED = "stopped"
MAX_COLUMNS = 5  # metrics in a table, unless they are named
# parts of the names of metrics that are better when lower or are no shares, for those that no report describes
LOWER = ("loss", "err", "epe", "mpjpe", "rel", "rmse", "log10", "cer", "nme", "fl_all")
NO_SHARE = ("loss", "px", "mpjpe", "epe", "rmse", "log10", "nme", "rel", "psnr")

TEXT = {
    "variant": ("Variant", "變體"), "seeds": ("Seeds", "種子數"), "params": ("Params", "參數量"),
    "change": ("Δ {metric}", "Δ {metric}"), "interval": ("95% interval", "95% 信賴區間"),
    "verdict": ("Against the baseline", "與基準相比"),
    "better": ("better", "較好"), "worse": ("worse", "較差"), "unclear": ("no clear difference", "看不出差異"),
    "same": ("identical", "完全相同"), "too_few": ("too few seeds to tell", "種子太少，無法下結論"),
    "no_spread": ("the seeds changed nothing: no statement about chance", "換種子結果都不變，無法判斷是不是巧合"),
    "stopped": ("ended early, not judged", "提前停止，不列入判斷"), "": ("", ""),
    "samples_too_few": ("too few test samples to tell", "測試樣本太少，無法下結論"),
    "samples_no_spread": ("every sample changed by the same amount", "每個樣本的變化量都一樣"),
    "std_note": ("Mean ± standard deviation over the seeds.", "數字是各種子的平均 ± 標準差。"),
    "star_note": ("* best, + second best", "* 最佳，+ 次佳"),
    "rank_note": ("Bold: best, underlined: second best.", "粗體為最佳，底線為次佳。"),
    "test_note": ("Intervals are for the difference of the means (Welch); the verdict is at the 5% level after Holm's "
                  "correction (comparisons: {n}).",
                  "區間是平均值差異的 95% 信賴區間（Welch）；判斷採 5% 顯著水準，並以 Holm 法修正 {n} 次比較。"),
    "missing_note": ("{name}: {used} of {total} trainings are finished and counted ({why}).",
                     "{name}：{total} 次訓練中有 {used} 次完成並列入計算（{why}）。"),
    "running": ("{n} not finished", "{n} 次未完成"), "failed": ("{n} failed", "{n} 次失敗"),
    "cancelled": ("{n} cancelled", "{n} 次取消"), "no_value": ("{n} without a result", "{n} 次沒有結果"),
    "stopped_n": ("{n} ended early", "{n} 次提前停止"),
}


def tr(lang: str, key: str, **values: Any) -> str:
    text = TEXT[key][1 if lang.lower().startswith("zh") else 0]
    return text.format(**values) if values else text


def describe(name: str, infos: dict[str, Any]) -> tuple[str, bool]:
    """``(higher | lower, is a share)`` of a metric; ``infos``: what a report says about its metrics."""
    info = infos.get(name)
    if isinstance(info, dict):
        return "lower" if info.get("better") == "lower" else "higher", bool(info.get("percent"))
    low = name.lower()
    return ("lower" if any(k in low for k in LOWER) else "higher",
            is_percent(name) and not any(k in low for k in NO_SHARE))


# ---------------------------------------------------------------------------- reading
def table(results: Results, sweep_id: int, lang: str = "en") -> dict[str, Any]:
    """Everything the page and the files show. ``KeyError``: no such study."""
    sweep = results.sch.sweep(sweep_id)
    with results.sch.Session() as s:
        jobs = list(s.scalars(select(Job).where(Job.sweep_id == sweep_id).order_by(Job.id)))
    plan = sweep.plan or {}
    named = [v["name"] for v in plan.get("variants") or []]
    groups: dict[str, list[tuple[int | None, Job]]] = {n: [] for n in named}
    for j in jobs:
        name, seed = (j.variant, j.seed) if j.variant else _combination(j, list(sweep.grid or {}))
        groups.setdefault(name, []).append((seed, j))
    info = results.recipe(jobs[0]) if jobs else {}
    done = next((j for j in jobs if j.status == "done"), None)
    metric = (results.recipe(done) if done else info).get("metric") or ""
    infos = _infos(results, done)
    better = info.get("better", "higher") if metric not in infos else describe(metric, infos)[0]
    progress = results.sch.latest([j.id for j in jobs if j.status in ("running", "pausing", "paused")], ("progress",))

    rows, names = [], [metric] if metric else []
    for name, members in groups.items():
        row, seen = _row(results, name, members, metric, progress)
        names += [n for n in seen if n not in names]
        rows.append(row)
    baseline = plan.get("baseline") if plan else None
    first = next((r for r in rows if r["name"] == baseline), None)
    for r in rows:
        r["baseline"] = r is first
        r["params"] = next((v.get("params") for v in plan.get("variants") or [] if v["name"] == r["name"]), None)
    columns = []
    for n in names:
        how = describe(n, infos)
        columns.append({"name": n, "better": better if n == metric else how[0], "percent": how[1]})
    for c in columns:
        _column(rows, c)
    samples = _judge(rows, first, metric, better, lang) if first and metric else None
    parts = plan.get("parts") or [{"part": k, "cells": [_given(m[0][1]).get(k) for m in groups.values()]}
                                  for k in sweep.grid or {} if k != SEED]
    return {"id": sweep.id, "name": sweep.name, "recipe": Path(sweep.recipe).stem, "created_at": sweep.created_at,
            "task": info.get("task"), "metric": metric, "better": better, "baseline": baseline,
            "stop": plan.get("stop"), "seeds": plan.get("seeds") or sorted(
                {m["seed"] for r in rows for m in r["jobs"] if m["seed"] is not None}),
            "study": bool(plan), "metrics": columns, "parts": parts, "rows": rows, "samples": samples,
            "finished": bool(jobs) and all(j.status in ("done", "failed", "cancelled") for j in jobs),
            "notes": _notes(rows, first, lang), "lang": lang}


def _combination(job: Job, keys: list[str]) -> tuple[str, int | None]:
    """The variant and the seed of a job of a sweep."""
    given = _given(job)
    seed = given.get(SEED) if SEED in keys else None
    rest = [k for k in keys if k != SEED]
    return ", ".join(f"{k.rsplit('.', 1)[-1]}={given.get(k)}" for k in rest) or "baseline", \
        seed if isinstance(seed, int) else None


def _given(job: Job) -> dict[str, Any]:
    try:
        return dict(parse_overrides(job.overrides))
    except ValueError:
        return {}


def _infos(results: Results, job: Job | None) -> dict[str, Any]:
    if job is None:
        return {}
    if job.kind == "train":
        for name in ("report.json", "classification.json", "segmentation.json", "keypoints.json"):
            if isinstance(found := run_folder.read(job.work_dir, name).get("metric_info"), dict):
                return found
        return {}
    return results.result(job).get("own_metrics") or {}


def _row(results: Results, name: str, members: list[tuple[int | None, Job]], metric: str, progress: dict[int, Any]
         ) -> tuple[dict[str, Any], list[str]]:
    jobs, values = [], {}
    count = dict.fromkeys(("running", "failed", "cancelled", "stopped_n", "no_value"), 0)
    for seed, j in members:
        value, step = results.best(j)
        one = {"id": j.id, "name": j.name, "seed": seed, "status": j.status, "value": value, "step": step,
               "stop_reason": j.stop_reason or "", "error": j.error or "", "used": False,
               "progress": progress.get(j.id, {}).get("progress")}
        jobs.append(one)
        if j.status != "done":
            count["stopped_n" if j.stop_reason else j.status if j.status in ("failed", "cancelled") else "running"] += 1
        elif value is None:
            count["no_value"] += 1
        else:
            one["used"] = True
            for k, v in _measured(results, j, step).items():
                values.setdefault(k, []).append(v)
            one["folder"] = j.work_dir
    used = sum(j["used"] for j in jobs)
    # a metric that some of the trainings did not report is no mean of the same trainings
    values = {k: v for k, v in values.items() if len(v) == used}
    return {"name": name, "jobs": jobs, "total": len(jobs), "used": used, "stopped": count["stopped_n"],
            "missing": {k: n for k, n in count.items() if n}, "values": values, "seeds_test": None,
            "samples_test": None, "metrics": {k: vars(stats.summary(v)) for k, v in values.items()},
            "text": {}, "rank": {}}, list(values)


def _measured(results: Results, job: Job, step: int | None) -> dict[str, float]:
    """All metrics of the evaluation at which the main one was best: those of one model."""
    if job.kind != "train":
        return {k: v for k, v in (results.result(job).get("metrics") or {}).items() if number(v) is not None}
    with results.sch.Session() as s:
        rows = s.execute(select(Metric.name, Metric.value).where(
            Metric.job_id == job.id, Metric.phase == "val", Metric.step == step).order_by(Metric.id))
        return {k: v for k, v in rows if k not in ("epoch", "progress", "lr")}


def _column(rows: list[dict[str, Any]], c: dict[str, Any]) -> None:
    """Texts of one metric with as many digits as its values need, and the two best rows."""
    name, sign = c["name"], -1 if c["better"] == "lower" else 1
    means = {i: r["metrics"][name]["mean"] for i, r in enumerate(rows) if name in r["metrics"]}
    c["digits"] = 1 if c["percent"] else _digits(max((abs(v) for v in means.values()), default=0))
    shown = {i: round(v * (100 if c["percent"] else 1), c["digits"]) for i, v in means.items()}
    # rows that lost their worst seeds to the early stopping take no place
    places = sorted({v * sign for i, v in shown.items() if not rows[i]["stopped"]}, reverse=True)[:2]
    if len(set(shown.values())) == 1:  # all alike: none is best
        places = []
    for i, r in enumerate(rows):
        r["text"][name] = value_text(r["metrics"].get(name), c)
        if i in shown and not r["stopped"] and shown[i] * sign in places:
            r["rank"][name] = places.index(shown[i] * sign) + 1


def _digits(top: float) -> int:
    return 3 if not top else min(max(3 - math.floor(math.log10(top)), 0), 6)


def value_text(m: dict[str, Any] | None, c: dict[str, Any]) -> str:
    if m is None:
        return ""
    k, d = 100 if c["percent"] else 1, c["digits"]
    return f"{m['mean'] * k:.{d}f}" + (f" ± {m['std'] * k:.{d}f}" if m["std"] is not None else "")


def _judge(rows: list[dict[str, Any]], first: dict[str, Any], metric: str, better: str, lang: str
           ) -> dict[str, Any] | None:
    """Compare every row with the baseline: over the seeds, and over the test samples."""
    base = first["values"].get(metric, [])
    found = []
    for r in rows:
        if r is first or not base or not r["values"].get(metric):
            continue
        d = stats.difference(r["values"][metric], base, better)
        if d and (r["stopped"] or first["stopped"]):  # the seeds that are left are not a fair choice
            d.verdict, d.low, d.high, d.p = STOPPED, None, None, None
        found.append((r, d))
    stats.judge([d for _, d in found if d], better)
    for r, d in found:
        r["seeds_test"] = d and {**vars(d), "text": tr(lang, d.verdict)}
    return _judge_samples(rows, first, lang)


def _judge_samples(rows: list[dict[str, Any]], first: dict[str, Any], lang: str) -> dict[str, Any] | None:
    kept = {r["name"]: [s for j in r["jobs"] if j["used"] and (s := scores.load(j["folder"]))] for r in rows}
    mine = kept[first["name"]]
    if not mine:
        return None
    found, about = [], mine[0]
    for r in rows:
        theirs = kept[r["name"]]
        if r is first or not theirs:
            continue
        both = scores.pair([*mine, *theirs])
        if both is None:
            continue
        a, b = both[1][:len(mine)].mean(0), both[1][len(mine):].mean(0)
        found.append((r, stats.sample_difference(b, a, about["better"])))
    stats.judge([d for _, d in found if d], about["better"])
    for r, d in found:
        key = f"samples_{d.verdict}" if d and f"samples_{d.verdict}" in TEXT else d and d.verdict
        r["samples_test"] = d and {**vars(d), "text": tr(lang, key)}
    return {"name": about["name"], "better": about["better"], "n": len(about["keys"])} if found else None


def _notes(rows: list[dict[str, Any]], first: dict[str, Any] | None, lang: str) -> list[str]:
    out = []
    tests = [r["seeds_test"] for r in rows if r["seeds_test"] and r["seeds_test"]["p"] is not None]
    if any(m["std"] is not None for r in rows for m in r["metrics"].values()):
        out.append(tr(lang, "std_note"))
    if any(r["rank"] for r in rows):
        out.append(tr(lang, "rank_note"))
    if tests:
        out.append(tr(lang, "test_note", n=len(tests)))
    for r in rows:
        if r["used"] != r["total"]:
            sep = "、" if lang.lower().startswith("zh") else ", "
            out.append(tr(lang, "missing_note", name=r["name"], used=r["used"], total=r["total"],
                          why=sep.join(tr(lang, k, n=n) for k, n in r["missing"].items())))
    return out


# ---------------------------------------------------------------------------- files
def _chosen(t: dict[str, Any], metrics: list[str] | None) -> list[dict[str, Any]]:
    if not metrics:
        return t["metrics"][:MAX_COLUMNS]
    known = {c["name"]: c for c in t["metrics"]}
    if unknown := [m for m in metrics if m not in known]:
        raise ValueError(f"no metric '{unknown[0]}' in this study (it has {', '.join(known) or 'none yet'})")
    return [known[m] for m in dict.fromkeys(metrics)]


def _count(v: int | None) -> str:
    return "" if v is None else f"{v / 1e6:.2f}M" if v >= 1e6 else f"{v / 1e3:.1f}K" if v >= 1e3 else str(v)


def _delta(t: dict[str, Any], d: dict[str, Any], which: str = "mean") -> str:
    c = t["metrics"][0]
    return "" if d[which] is None else f"{d[which] * (100 if c['percent'] else 1):+.{c['digits']}f}"


def part_name(part: str) -> str:
    return part.split(":", 1)[1] if part.startswith(("node:", "loss:", "aug:")) else part


def _state(cell: Any, yes: str, no: str) -> str:
    if cell is True or cell is False:
        return yes if cell else no
    if isinstance(cell, float):
        return f"{cell:g}"
    return "" if cell is None else ", ".join(map(str, cell)) if isinstance(cell, list) else str(cell)


def _layout(t: dict[str, Any], columns: list[dict[str, Any]]) -> dict[str, Any]:
    """Which columns the table has."""
    return {"parts": t["parts"], "metrics": columns, "params": any(r["params"] for r in t["rows"]),
            "tests": any(r["seeds_test"] for r in t["rows"]),
            "seeds": any(r["total"] > 1 for r in t["rows"])}


def markdown(t: dict[str, Any], metrics: list[str] | None = None) -> str:
    lang, has = t["lang"], _layout(t, _chosen(t, metrics))
    head = [tr(lang, "variant"), *(part_name(p["part"]) for p in has["parts"])]
    head += [f"{c['name']}{' (%)' if c['percent'] else ''} {'↓' if c['better'] == 'lower' else '↑'}"
             for c in has["metrics"]]
    head += [tr(lang, "seeds")] * has["seeds"] + [tr(lang, "params")] * has["params"]
    head += [tr(lang, "change", metric=t["metric"]), tr(lang, "interval"), tr(lang, "verdict")] if has["tests"] else []
    lines = [head, ["---"] * len(head)]
    for i, r in enumerate(t["rows"]):
        cells = [_cell(r["name"]), *(_cell(_state(p["cells"][i], "✓", "✗")) for p in has["parts"])]
        for c in has["metrics"]:
            text, rank = r["text"].get(c["name"], ""), r["rank"].get(c["name"])
            cells.append(f"**{text}**" if rank == 1 else f"<ins>{text}</ins>" if rank == 2 else text)
        cells += [f"{r['used']}/{r['total']}"] * has["seeds"] + [_count(r["params"])] * has["params"]
        if has["tests"]:
            d = r["seeds_test"]
            cells += [_delta(t, d), f"[{_delta(t, d, 'low')}, {_delta(t, d, 'high')}]" if d["low"] is not None else "",
                      d["text"]] if d else ["", "", ""]
        lines.append(cells)
    head[:] = [_cell(h) for h in head]
    return f"# {_cell(t['name'])}\n\n" + "".join(f"| {' | '.join(x)} |\n" for x in lines) + "".join(
        f"\n{_cell(n)}\n" for n in t["notes"])


_LATEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
          "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}",
          ">": r"\textgreater{}", "|": r"\textbar{}", "–": "--", "—": "---", "±": r"$\pm$", "→": r"$\rightarrow$",
          "Δ": r"$\Delta$", "\"": r"\textquotedbl{}", "−": "$-$"}


def tex(text: Any) -> str:
    """Text as LaTeX prints it."""
    return "".join(_LATEX.get(ch, ch if ch.isprintable() else " ") for ch in str(text))


def latex(t: dict[str, Any], metrics: list[str] | None = None) -> str:
    has = _layout(t, _chosen(t, metrics))
    head = ["Variant", *(tex(part_name(p["part"])) for p in has["parts"])]
    share, arrow = r" (\%)", {"lower": r"$\downarrow$", "higher": r"$\uparrow$"}
    head += [f"{tex(c['name'])}{share if c['percent'] else ''} {arrow[c['better']]}" for c in has["metrics"]]
    head += ["Params"] * has["params"]
    marks = {stats.BETTER: r"$^{+}$", stats.WORSE: r"$^{-}$"}
    body = []
    for i, r in enumerate(t["rows"]):
        cells = [tex(r["name"])]
        for p in has["parts"]:
            cell = p["cells"][i]
            cells.append({True: r"\checkmark", False: "--"}[cell] if isinstance(cell, bool) else
                         tex(_state(cell, "", "")))
        for c in has["metrics"]:
            text, rank = tex(r["text"].get(c["name"], "")), r["rank"].get(c["name"])
            text = text.replace(" $\\pm$ ", r" $\pm$ ")
            text = rf"\textbf{{{text}}}" if rank == 1 else rf"\underline{{{text}}}" if rank == 2 else text or "--"
            if c["name"] == t["metric"] and r["seeds_test"]:
                text += marks.get(r["seeds_test"]["verdict"], "")
            cells.append(text)
        cells += [_count(r["params"])] * has["params"]
        body.append(cells)
        if r["baseline"] and i == 0 and len(t["rows"]) > 1:
            body.append([])
    align = "l" + "c" * len(has["parts"]) + "r" * (len(has["metrics"]) + has["params"])
    notes = [n.replace("\n", " ") for n in table_notes(t)]
    about = [n for n in notes if n in (tr("en", "std_note"), tr("en", "rank_note"))]
    asian = any(ord(ch) > 0x2E7F for ch in str(t["rows"]) + t["name"])
    return "\n".join([
        r"% needs \usepackage{booktabs,amssymb}" + (" and XeLaTeX or LuaLaTeX with a font for its characters"
                                                    if asian else ""),
        *(f"% {n}" for n in notes),
        r"\begin{table}[t]", r"  \centering", rf"  \caption{{{tex(t['name'])}. {tex(' '.join(about))}"
        + (r" $^{+}$/$^{-}$: better/worse than the baseline at the 5\% level (Welch's test, Holm's correction)."
           if any(r["seeds_test"] and r["seeds_test"]["verdict"] in marks for r in t["rows"]) else "") + "}",
        rf"  \begin{{tabular}}{{{align}}}", r"    \toprule", f"    {' & '.join(head)} \\\\", r"    \midrule",
        *(f"    {' & '.join(x)} \\\\" if x else r"    \midrule" for x in body),
        r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""])


def table_notes(t: dict[str, Any]) -> list[str]:
    """The notes in English, whatever language the page has."""
    return _notes(t["rows"], None, "en")


def csv_text(t: dict[str, Any], metrics: list[str] | None = None) -> str:
    """Plain numbers, not rounded and not times 100: one line per variant."""
    cols = _chosen(t, metrics) if metrics else t["metrics"]
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["variant", *(p["part"] for p in t["parts"]), "trainings", "counted", "ended_early", "params",
                *(f"{c['name']}{x}" for c in cols for x in ("", "_std", "_low", "_high")),
                "difference", "difference_low", "difference_high", "p", "verdict",
                "samples_difference", "samples_low", "samples_high", "samples_p", "samples_verdict", "jobs"])
    for i, r in enumerate(t["rows"]):
        cells = [r["name"], *(_state(p["cells"][i], "yes", "no") for p in t["parts"]), r["total"], r["used"],
                 r["stopped"], r["params"]]
        for c in cols:
            m = r["metrics"].get(c["name"]) or {}
            cells += [m.get(k) for k in ("mean", "std", "low", "high")]
        for key in ("seeds_test", "samples_test"):
            d = r[key] or {}
            cells += [d.get(k) for k in ("mean", "low", "high", "p", "verdict")]
        cells.append(" ".join(str(j["id"]) for j in r["jobs"]))
        # a spreadsheet runs a text cell that begins like a formula
        w.writerow([f"'{c}" if isinstance(c, str) and c[:1] in ("=", "+", "-", "@") else c for c in cells])
    return out.getvalue()


FORMATS = {"md": markdown, "tex": latex, "csv": csv_text}


def write(t: dict[str, Any], path: str | Path, metrics: list[str] | None = None) -> Path:
    path = Path(path).expanduser()
    kind = path.suffix.lower().lstrip(".")
    if kind not in FORMATS:
        raise ValueError(f"a table is written as .tex, .md or .csv, not '{path.suffix or path.name}'")
    text = FORMATS[kind](t, metrics)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8-sig" if kind == "csv" else "utf-8", newline="" if kind == "csv" else None)
    return path


def plain(t: dict[str, Any]) -> dict[str, Any]:
    """For JSON: without folders, and without numbers that JSON does not have."""
    def clean(v: Any) -> Any:
        if isinstance(v, dict):
            return {str(k): clean(x) for k, x in v.items() if k != "folder"}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, (float, np.floating)):
            return float(v) if math.isfinite(v) else None
        return v

    return clean({**t, "read_at": time.time()})

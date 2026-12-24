"""``cvlib study`` and ``/study``: several seeds, ablations and their tables."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from cvlib.scheduler import Scheduler
    from cvlib.study import Plan, StudySpec


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--db", help="database file or SQLAlchemy URL (default $CVLIB_HOME/cvlib.db)")
    sub = p.add_subparsers(dest="action")
    sub.add_parser("ls", help="studies and sweeps")
    a = sub.add_parser("parts", help="what can be taken out of a recipe: nodes, losses, augmentation, settings")
    a.add_argument("recipe")
    a.add_argument("--set", nargs="+", default=[], metavar="key=value")
    for name in ("check", "add"):
        a = sub.add_parser(name, help="say what would be trained and what is wrong with it" if name == "check" else
                           "queue the trainings of a study")
        a.add_argument("study", help="a study file, or a recipe with the options below")
        a.add_argument("--seeds", help="how many (default 3), or which: 0,1,2")
        a.add_argument("--without", nargs="+", default=[], metavar="PART",
                       help="one variant for each: node:<id>, loss:<name>, aug:<key> or a recipe key")
        a.add_argument("--vary", nargs="+", default=[], metavar="key=v1,v2",
                       help="one variant for each value of a setting")
        a.add_argument("--set", nargs="+", default=[], metavar="key=value", help="for all of them")
        a.add_argument("--stop", action="store_true", help="end trainings early that are clearly worse")
        a.add_argument("--name")
        a.add_argument("--try", dest="try_first", action="store_true",
                       help="send one batch through every variant first")
        if name == "add":
            a.add_argument("--gpus", type=int)
            a.add_argument("--priority", type=int)
    a = sub.add_parser("show", help="the table of a study")
    a.add_argument("id", type=int)
    a = sub.add_parser("table", help="write the table as LaTeX (.tex), Markdown (.md) or numbers (.csv)")
    a.add_argument("id", type=int)
    a.add_argument("file")
    for name in ("show", "table"):
        sub.choices[name].add_argument("--metrics", nargs="+", help="columns (default: the first five; .csv: all)")


def is_study(path: str) -> bool:
    """A file with a study rather than a recipe."""
    p = Path(path).expanduser()
    if p.suffix not in (".yaml", ".yml") or not p.is_file():
        return False
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return False
    return isinstance(data, dict) and "recipe" in data and "model" not in data and "experiment" not in data


def spec_of(args: argparse.Namespace) -> StudySpec:
    from cvlib.study import load, parse

    if is_study(args.study):
        spec = load(args.study)
        data = spec.model_dump(by_alias=True)
        data["name"] = args.name or spec.name or Path(args.study).stem
    else:
        data = {"recipe": args.study, "name": args.name, "variants": {}}
    if args.seeds:
        numbers = args.seeds.split(",")
        if not all(n.strip().isdigit() for n in numbers):
            raise ValueError(f"--seeds takes how many (5) or a list (0,1,2), not '{args.seeds}'")
        data["seeds"] = int(numbers[0]) if len(numbers) == 1 else [int(n) for n in numbers]
    data["set"] = [*(data.get("set") or []), *args.set]
    if args.stop and not data.get("stop"):
        data["stop"] = True
    more: dict[str, Any] = {}
    for part in dict.fromkeys(args.without):
        name = f"without {part.split(':', 1)[-1].split('=')[0]}"
        more[f"without {part}" if name in more else name] = {"without": part}
    for item in args.vary:
        key, sep, values = item.partition("=")
        if not sep or not values:
            raise ValueError(f"--vary expects key=v1,v2,...; got '{item}'")
        more.update({f"{key.rsplit('.', 1)[-1]}={v}": {"set": [f"{key}={v}"]} for v in values.split(",")})
    if twice := set(more) & set(data["variants"]):
        raise ValueError(f"the study has a variant '{min(twice)}' already")
    data["variants"] = {**data["variants"], **more}
    return parse(data)


def said(plan: Plan) -> list[str]:
    lines = [f"{plan.name}: {len(plan.variants)} variants x {len(plan.seeds)} seeds = {plan.jobs} trainings"]
    common = [w for w in plan.variants[0].warnings if all(w in v.warnings for v in plan.variants)]
    lines += [f"  note: {w}" for w in common]
    for v in plan.variants:
        what = ", ".join(f"without {c['part']}" if c["value"] is None else f"{c['part']}={c['value']}"
                         for c in v.changes)
        size = f"  {v.params / 1e6:.2f}M parameters" if v.params else ""
        lines.append(f"  {v.name}{size}{'  ' + what if what else ''}")
        lines += [f"    error: {e}" for e in v.errors] + [f"    note: {w}" for w in v.warnings if w not in common]
    if plan.stop:
        lines.append("  a variant that is clearly worse ends early: after {after:.0%} of the training, more than "
                     "{margin:.0%} worse than the median of at least {others} others".format(**plan.stop))
    return lines


def run(args: argparse.Namespace, sch: Scheduler | None = None, lang: str = "en") -> tuple[list[str], int]:
    """``(lines, exit code)``; ``ValueError`` and ``KeyError`` for what the user can put right."""
    from cvlib import study

    action = args.action or "ls"
    if action == "parts":
        return _parts(study.parts(args.recipe, args.set)), 0
    if action == "check":
        plan = study.plan(spec_of(args))
        if args.try_first and not plan.errors:
            study.try_variants(plan)
        return said(plan), 1 if plan.errors else 0
    if sch is None:
        from cvlib.scheduler import Scheduler as Made

        sch = Made(args.db)
    if action == "add":
        sweep, jobs, plan = study.queue(sch, spec_of(args), args.gpus, args.priority, args.try_first)
        return [*said(plan), f"study {sweep.id}: queued {len(jobs)} trainings ({jobs[0].id}-{jobs[-1].id})"], 0
    if action == "ls":
        lines = [f"{s.id:>4}  {'study' if s.plan else 'sweep'}  "
                 f"{n.get('done', 0):>3}/{sum(n.values()):<4} {s.name}" for s, n in sch.sweeps()]
        return lines or ["no study yet:  cvlib study add RECIPE --seeds 3 --without aug:hflip"], 0
    from cvlib import study_report
    from cvlib.compare import Results

    table = study_report.table(Results(sch), args.id, lang)
    if action == "table":
        return [f"saved {study_report.write(table, args.file, args.metrics)}"], 0
    return shown(table, args.metrics), 0


def _parts(found: dict[str, Any]) -> list[str]:
    lines = []
    for n in found["nodes"]:
        why = f"  no: {n['problem']}" if n["problem"] else ""
        lines.append(f"{n['without']:<24} {n['type']:<18} {', '.join(n['out'])}{why}")
    lines += [f"{e['without']:<24} weight {e['weight']}" for e in found["losses"]]
    lines += [f"{e['without']:<24} {e['value']}" for e in found["augment"]]
    lines += [f"{e['without']:<24} {e['value']}" for e in found["settings"] if e["without"]]
    return lines or ["nothing in this recipe can be taken out by name; change its settings with --vary key=v1,v2"]


def shown(t: dict[str, Any], metrics: list[str] | None = None) -> list[str]:
    """The table in a terminal: columns of equal width (a CJK character takes two places)."""
    from rich.cells import cell_len

    from cvlib.study_report import _chosen, _delta, tr

    columns = _chosen(t, metrics)
    rows = [[tr(t["lang"], "variant"), tr(t["lang"], "seeds"),
             *(f"{c['name']}{' (%)' if c['percent'] else ''}" for c in columns),
             *([tr(t["lang"], "change", metric=t["metric"]), tr(t["lang"], "verdict")] if t["baseline"] else [])]]
    for r in t["rows"]:
        d = r["seeds_test"]
        rows.append([r["name"], f"{r['used']}/{r['total']}",
                     *(r["text"].get(c["name"], "") + {1: " *", 2: " +"}.get(r["rank"].get(c["name"]), "")
                       for c in columns),
                     *(([_delta(t, d), d["text"]] if d else ["", ""]) if t["baseline"] else [])])
    widths = [max(cell_len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c + " " * (w - cell_len(c)) for c, w in zip(r, widths)).rstrip() for r in rows]
    stopped = [f"#{j['id']} {j['name']}: {j['stop_reason']}" for r in t["rows"] for j in r["jobs"] if j["stop_reason"]]
    # stars instead of bold here
    notes = [tr(t["lang"], "star_note") if n == tr(t["lang"], "rank_note") else n for n in t["notes"]]
    return [*lines, "", *notes, *stopped]

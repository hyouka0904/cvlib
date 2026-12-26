"""``cvlib analyze`` and ``/analyze``: how models behave, beyond one score."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cvlib.analysis.jobs import Spec
    from cvlib.scheduler import Scheduler

QUEUED = ("robust", "features", "pictures", "explore", "profile")  # what can go to the scheduler
MODEL = "the folder of a training, recipe.yaml=weights.pt, or the number of a job"


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--db", help="database file or SQLAlchemy URL (default $CVLIB_HOME/cvlib.db)")
    sub = p.add_subparsers(dest="action", required=True)
    for name, text in (("robust", "how much of the score is left when the pictures get worse"),
                       ("features", "a map of the samples as a part of the model sees them"),
                       ("pictures", "the same samples through several models, for comparison figures")):
        a = sub.add_parser(name, help=text)
        a.add_argument("models", nargs="+", metavar="MODEL", help=MODEL)
        a.add_argument("--limit", type=int, help="evaluate this many samples, spread evenly")
        a.add_argument("--batch", type=int)
        a.add_argument("--workers", type=int)
        a.add_argument("--set", nargs="+", default=[], metavar="key=value", help="for all models")
        _common(a)
        if name == "robust":
            a.add_argument("--corruptions", nargs="+", default=[], metavar="NAME",
                           help="default: all built-in ones (cvlib analyze corruptions); your own: <file>.<function>")
            a.add_argument("--strengths", nargs="+", type=int, default=[], metavar="1-5")
            a.add_argument("--seed", type=int, default=0)
        elif name == "features":
            a.add_argument("--node", help="the part to look at (default: the one before the output)")
        else:
            a.add_argument("--samples", nargs="+", default=[], metavar="KEY",
                           help="names of samples (default: those that tell the models apart)")
            a.add_argument("--count", type=int, default=12)
            a.add_argument("--conf", type=float, default=0.3, help="detections below this score are not drawn")
    a = sub.add_parser("explore", help="what is in the data: duplicates, odd pictures, what to label next")
    a.add_argument("source", nargs="+", metavar="SOURCE",
                   help="a recipe (its training and validation data), folders of pictures, or dataset:<number> of the "
                   "annotation pages")
    a.add_argument("--pool", metavar="FOLDER", help="pictures without labels, to choose the next ones from")
    a.add_argument("--features", default="pixels", metavar="pixels|dinov2|MODEL",
                   help=f"what tells pictures apart (default pixels; duplicates always use the pixels); {MODEL}")
    a.add_argument("--node", help="with a model: the part whose features count (default: the one before the output)")
    a.add_argument("--like", metavar="IMAGE", help="list the pictures most like this one")
    a.add_argument("--suggest", type=int, default=20, metavar="N", help="how many to label next (default 20)")
    a.add_argument("--outliers", type=int, default=20, metavar="N", help="at most this many odd ones (default 20)")
    a.add_argument("--same", type=float, default=0.98, metavar="0.5-1", help="correlation of two pictures that count "
                   "as one (default 0.98)")
    a.add_argument("--limit", type=int, help="look at this many pictures, spread evenly")
    a.add_argument("--workers", type=int)
    a.add_argument("--set", nargs="+", default=[], metavar="key=value", help="for the recipe")
    _common(a)
    a = sub.add_parser("profile", help="what a training spends its time and memory on")
    a.add_argument("recipe")
    a.add_argument("--steps", type=int, default=20, help="optimizer steps to measure (default 20)")
    a.add_argument("--set", nargs="+", default=[], metavar="key=value")
    _common(a)
    a = sub.add_parser("run", help="run an analysis from its description")
    a.add_argument("spec")
    a.add_argument("--out", required=True)
    a.add_argument("--device")
    a = sub.add_parser("compare", help="two finished runs sample by sample")
    a.add_argument("models", nargs=2, metavar="RUN", help="the folder of a training or an evaluation, or a job")
    a.add_argument("--show", type=int, default=10, help="how many samples to list (default 10)")
    a.add_argument("--save", help="all samples as .csv or .json")
    a = sub.add_parser("explain", help="a heat map of where a model looks in a picture")
    a.add_argument("model", metavar="MODEL", help=MODEL)
    a.add_argument("images", nargs="*", metavar="IMAGE", help="two for a model that compares pictures")
    a.add_argument("--node", help="the part to look at; --list shows them")
    a.add_argument("--method", default="gradcam", choices=("gradcam", "activation", "attention"))
    a.add_argument("--class", dest="wanted", metavar="CLASS", help="a class name or number (default: the answer)")
    a.add_argument("--output", default="heatmap.png")
    a.add_argument("--list", action="store_true", help="show the parts and what works there")
    a.add_argument("--set", nargs="+", default=[], metavar="key=value")
    a.add_argument("--device")
    a = sub.add_parser("figure", help="a comparison figure from the folder of `cvlib analyze pictures`")
    a.add_argument("folder")
    a.add_argument("output", help="a .png, .pdf or .svg file")
    a.add_argument("--rows", nargs="+", metavar="KEY", help="samples, in this order")
    a.add_argument("--columns", nargs="+", type=int, metavar="N", help="models by position, from 0")
    a.add_argument("--label", nargs="+", default=[], metavar="COLUMN=TEXT",
                   help="headings: input=…, truth=…, 0=Ours")
    a.add_argument("--crop", nargs=4, type=float, metavar=("X", "Y", "W", "H"), help="as shares of the picture")
    a.add_argument("--no-input", action="store_true")
    a.add_argument("--no-truth", action="store_true")
    a.add_argument("--no-values", action="store_true", help="without the line below each result")
    a.add_argument("--names", action="store_true", help="with the names of the samples")
    a.add_argument("--width", type=float, default=6.9, help="inches (default 6.9: a page with two columns)")
    a.add_argument("--dpi", type=int, default=300)
    a.add_argument("--font", type=float, default=8.0, help="points")
    a = sub.add_parser("corruptions", help="list the disturbances, or show what they do to a picture")
    a.add_argument("image", nargs="?")
    a.add_argument("--output", default="corruptions.png")
    a.add_argument("--names", nargs="+", metavar="NAME")


def _common(a: argparse.ArgumentParser) -> None:
    a.add_argument("--name")
    where = a.add_mutually_exclusive_group()
    where.add_argument("--out", help="folder for the results (default: analysis/<name>)")
    where.add_argument("--queue", action="store_true", help="send it to the scheduler instead of running it here")
    a.add_argument("--gpus", type=int, help="with --queue")
    a.add_argument("--priority", type=int, help="with --queue")
    a.add_argument("--device")


def explore_spec(args: argparse.Namespace, sch: Scheduler | None = None) -> Any:
    from cvlib.analysis.jobs import model_in, models_of, parse

    data: dict[str, Any] = {k: getattr(args, k) for k in ("node", "suggest", "outliers", "same", "limit", "workers",
                                                          "set")}
    data.update({"analysis": "explore", "name": args.name or ""})
    first = args.source[0]
    if len(args.source) == 1 and first.startswith("dataset:") and first[8:].isdigit():
        data.update(dataset=int(first[8:]), db=getattr(args, "db", None))
    elif len(args.source) == 1 and Path(first).suffix in (".yaml", ".yml"):
        data["recipe"] = str(Path(first).resolve())
    else:
        data["folders"] = [str(Path(f).resolve()) for f in args.source]
    for k in ("pool", "like"):
        if getattr(args, k):
            data[k] = str(Path(getattr(args, k)).resolve())
    if args.features in ("pixels", "dinov2"):
        data["features"] = args.features
    else:
        data["model"] = model_in(models_of([args.features], sch)[0]).model_dump()
    return parse(data)


def spec_of(args: argparse.Namespace, sch: Scheduler | None = None) -> Spec:
    from cvlib.analysis.jobs import model_in, models_of, parse

    models = []
    for m in models_of(args.models, sch):
        one = model_in(m).model_dump()
        one["set"] = [*one["set"], *args.set]
        models.append(one)
    data: dict[str, Any] = {"analysis": args.action, "models": models, "name": args.name or "", "limit": args.limit,
                            "batch": args.batch, "workers": args.workers}
    for k in ("corruptions", "strengths", "seed", "node", "samples", "count", "conf"):
        if hasattr(args, k):
            data[k] = getattr(args, k)
    return parse(data)


def run(args: argparse.Namespace, sch: Scheduler | None = None, say: Callable[[str], None] | None = None
        ) -> list[str]:
    """What it has to say; ``ValueError`` for what the user can put right."""
    action = args.action
    if sch is None and getattr(args, "db", None):
        from cvlib.scheduler import Scheduler as Made

        sch = Made(args.db)
    if action in QUEUED:
        from cvlib.analysis import jobs

        spec = explore_spec(args, sch) if action == "explore" else jobs.parse(
            {"analysis": "profile", "recipe": str(Path(args.recipe).resolve()), "set": args.set, "steps": args.steps,
             "name": args.name or ""}) if action == "profile" else spec_of(args, sch)
        notes = [f"note: {w}" for w in jobs.check(spec)]
        if args.queue:
            if args.device:
                raise ValueError("a queued job gets its device from the scheduler: use --gpus 0 for the CPU")
            if sch is None:
                from cvlib.scheduler import Scheduler as Made

                sch = Made()
            job = jobs.queue(sch, spec, args.gpus, args.priority)
            return [*notes, f"job {job.id}: {job.name}"]
        if args.gpus is not None or args.priority is not None:
            raise ValueError("--gpus and --priority go with --queue")
        out = Path(args.out or Path("analysis") / spec.title())
        return [*notes, *_run(spec, out, args.device, say)]
    if action == "run":
        from cvlib.analysis import jobs

        return _run(jobs.load(args.spec), Path(args.out), args.device, say)
    return {"compare": _compare, "explain": _explain, "figure": _figure, "corruptions": _corruptions}[action](args, sch)


def _run(spec: Spec, out: Path, device: str | None, say: Callable[[str], None] | None) -> list[str]:
    from cvlib.analysis import explore, jobs, profile, robust

    data = jobs.run(spec, out, device, (lambda share, text: say(f"{share:4.0%}  {text}")) if say else None)
    where = f"{out / jobs.FILES[spec.analysis]}"
    if spec.analysis == "robust":
        return [*robust.table(data), where]
    if spec.analysis in ("explore", "profile"):
        return [*(explore if spec.analysis == "explore" else profile).lines(data), where]
    if spec.analysis == "features":
        lines = []
        for m in data["models"]:
            text = f"{m['name']}: {len(data['keys'])} samples, {m['dims']} numbers from {m['node']}"
            if m["neighbours"] is not None:
                text += f"; {m['neighbours']:.1%} of the nearest neighbours have the same class"
            lines.append(text)
        return [*lines, where]
    return [f"{len(data['rows'])} samples: {', '.join(r['key'] for r in data['rows'])}", *data["left_out"], where]


def scores_of(text: str, sch: Any) -> tuple[str, Any]:
    from cvlib.analysis import AnalysisError
    from cvlib.analysis.jobs import _job
    from cvlib.engine import scores

    folder = Path(text)
    if text.isdigit() and not folder.exists():
        job = _job(int(text), sch)
        return job.name, scores.load(job.work_dir)
    if not folder.is_dir():
        raise AnalysisError(f"there is no folder {folder}")
    return folder.resolve().name, scores.load(folder)


def _compare(args: argparse.Namespace, sch: Any) -> list[str]:
    from cvlib.analysis import samples

    (a, x), (b, y) = (scores_of(t, sch) for t in args.models)
    d = samples.compare(x, y, (a, b))
    if args.save:
        path = Path(args.save)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            path.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        elif path.suffix == ".csv":
            path.write_bytes(samples.to_csv(d, (a, b)))
        else:
            raise ValueError("--save writes .csv or .json")
    width = max([len(r["key"]) for r in d["rows"][:args.show]] + [6])
    lines = [f"{b} against {a}, by {d['name']} ({d['better']} is better), {len(d['rows'])} samples:",
             f"  better on {d['better_count']}, worse on {d['worse_count']}, the same on {d['same_count']}; "
             f"on average {d['mean']:+.4f}", f"  {'sample':<{width}}  {'first':>9}  {'second':>9}  {'change':>9}"]
    lines += [f"  {r['key']:<{width}}  {r['a']:>9.4f}  {r['b']:>9.4f}  {r['change']:>+9.4f}"
              for r in d["rows"][:args.show]]
    return lines


def _explain(args: argparse.Namespace, sch: Any) -> list[str]:
    from cvlib.analysis import AnalysisError
    from cvlib.analysis.explain import explainer
    from cvlib.analysis.jobs import models_of
    from cvlib.imageio import imread, imwrite

    m = models_of([args.model], sch)[0]
    if not args.images:
        raise AnalysisError("name a picture")
    images = []
    for p in args.images:
        img = imread(p)
        if img is None:
            raise AnalysisError(f"cannot read {p}")
        images.append(img)
    e = explainer(m.recipe, m.weights, [*m.overrides, *args.set], images, args.device)
    if args.list:
        lines = []
        for n in e.nodes():
            works = [k for k in ("gradcam", "attention") if n[k] is None]
            why = f"  ({n['gradcam']})" if n["gradcam"] else ""
            lines.append(f"  {n['id']:<28} {n['type']:<22} {'x'.join(map(str, n['shape'] or [])):<18} "
                         f"{' '.join(works) or '-'}{why}")
        return lines
    wanted = None
    if args.wanted is not None:
        names = e.names or []
        if args.wanted in names:
            wanted = names.index(args.wanted)
        elif args.wanted.isdigit():
            wanted = int(args.wanted)
        else:
            raise AnalysisError(f"there is no class '{args.wanted}'" + (f" (there are {', '.join(names[:20])})"
                                                                         if names else ""))
    h = e.heat(args.node, args.method, wanted)
    if not imwrite(args.output, h.overlay()):
        raise ValueError(f"cannot write {args.output}")
    return [f"{h.method} at {h.node} ({h.grid[0]}x{h.grid[1]}): {h.target}", *(f"note: {n}" for n in h.notes),
            "a heat map is a hint, no proof of why the model decided so", args.output]


def _figure(args: argparse.Namespace, sch: Any) -> list[str]:
    from cvlib.analysis.figure import Options, render

    labels = {}
    for t in args.label:
        k, sep, v = t.partition("=")
        if not sep or not (k in ("input", "truth") or k.isdigit()):
            raise ValueError(f"--label takes input=…, truth=… or the position of a model (0=…), not '{t}'")
        labels[k] = v
    o = Options.from_dict({"rows": args.rows, "columns": args.columns, "labels": labels, "crop": args.crop,
                           "show_input": not args.no_input, "show_truth": not args.no_truth,
                           "values": not args.no_values, "names": args.names, "width": args.width, "dpi": args.dpi,
                           "font": args.font})
    out = Path(args.output)
    data, notes = render(Path(args.folder), out.suffix.lstrip(".").lower(), o)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return [*(f"note: {n}" for n in notes), str(out)]


def _corruptions(args: argparse.Namespace, sch: Any) -> list[str]:
    from cvlib.analysis import corruptions

    names = args.names or corruptions.available()
    if not args.image:
        return [f"  {corruptions.group(n):<8} {n}" for n in names]
    from cvlib.imageio import imread, imwrite

    img = imread(args.image)
    if img is None:
        raise ValueError(f"cannot read {args.image}")
    if not imwrite(args.output, corruptions.sheet(img, names)):
        raise ValueError(f"cannot write {args.output}")
    return [args.output]

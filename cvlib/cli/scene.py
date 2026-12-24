"""``cvlib scene`` and ``/scene``: photos with cameras, and what can be done with them."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cvlib.scene.scene import Scene
    from cvlib.scheduler import Scheduler

PRACTICE = "practice"


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--db", help="database file or SQLAlchemy URL (default $CVLIB_HOME/cvlib.db)")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("ls", help="the scenes that were imported")
    a = sub.add_parser("import", help="keep a scene whose cameras are known: COLMAP's result or transforms.json")
    a.add_argument("source", help="its folder, or the .json file")
    _scene_options(a)
    a.add_argument("--images", help="folder of the photos, if they are not beside the cameras")
    a.add_argument("--copy", action="store_true", help="copy the photos into cvlib's folder (default: leave them)")
    a = sub.add_parser("estimate", help="find the cameras of photos or a video with COLMAP")
    a.add_argument("source", help="a folder of photos, or a video")
    _scene_options(a)
    a.add_argument("--frames", type=int, default=150, help="photos to take from a video (default 150)")
    a.add_argument("--matching", choices=("auto", "exhaustive", "sequential"), default="auto",
                   help="sequential: photos taken one after the other are compared, not all with all")
    a.add_argument("--camera", default="OPENCV", choices=("OPENCV", "SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL",
                                                          "RADIAL", "OPENCV_FISHEYE"))
    a.add_argument("--one-camera", action=argparse.BooleanOptionalAction, default=None,
                   help="all photos come from one camera with one zoom (default: if they have the same size)")
    where = a.add_mutually_exclusive_group()
    where.add_argument("--out", help="folder for COLMAP's files (default: scenes/<name>-colmap)")
    where.add_argument("--queue", action="store_true", help="send it to the scheduler instead of running it here")
    a.add_argument("--gpus", type=int, help="with --queue")
    a.add_argument("--priority", type=int, help="with --queue")
    a.add_argument("--device", help="cuda, if COLMAP is built for it (default: cpu)")
    a = sub.add_parser("run-estimate", help="run an estimate from its description")
    a.add_argument("spec")
    a.add_argument("--out", required=True)
    a.add_argument("--device")
    sub.add_parser("colmap", help="whether COLMAP is here, and how to get it")
    a = sub.add_parser(PRACTICE, help="make a small scene with exact cameras, to try things out")
    a.add_argument("--name", default=PRACTICE)
    a.add_argument("--views", type=int, default=24)
    a = sub.add_parser("show", help="what is in a scene")
    a.add_argument("scene")
    a.add_argument("--views", action="store_true", help="also list the photos")
    a = sub.add_parser("check", help="whether the cameras fit the photos")
    a.add_argument("scene")
    a.add_argument("--picture", metavar="FILE", help="also draw the scene's points on a photo")
    a.add_argument("--view", help="which photo (default: the first)")
    a = sub.add_parser("split", help="choose the photos for the test")
    a.add_argument("scene")
    a.add_argument("--every", type=int, help="each N-th photo, beginning with the first; 0: none")
    a.add_argument("--test", nargs="+", metavar="PHOTO")
    a.add_argument("--unused", nargs="+", metavar="PHOTO")
    a = sub.add_parser("snapshot", help="freeze cameras, photos and split")
    a.add_argument("scene")
    a.add_argument("--name")
    a = sub.add_parser("export", help="write a scene for another program")
    a.add_argument("scene")
    a.add_argument("out", help="a new folder")
    a.add_argument("--format", choices=("colmap", "transforms"), default="colmap")
    a.add_argument("--undistort", action="store_true", help="take the distortion of the lens out of the photos")
    a = sub.add_parser("rm", help="remove a scene and its snapshots (not photos outside cvlib's folder)")
    a.add_argument("scene")


def _scene_options(a: argparse.ArgumentParser) -> None:
    a.add_argument("--name")
    a.add_argument("--every", type=int, help="every N-th photo is for the test (default: the split of the source, else "
                                             "8; 0: none)")
    a.add_argument("--unit", default="", help="what a length of 1 is, e.g. m")


def run(args: argparse.Namespace, sch: Scheduler | None = None, say: Callable[[str], None] | None = None) -> list[str]:
    """What it has to say; ``ValueError`` for what the user can put right."""
    from cvlib.scene import scene as S

    if args.action == "ls":
        rows = S.list_scenes()
        if not rows:
            return [f"no scenes yet: cvlib scene import FOLDER, or cvlib scene {PRACTICE}"]
        width = max(len(r["name"]) for r in rows)
        return [f"{r['name']:<{width}}  " + (r["error"] or f"{r['views']:>5} photos  {r['train']:>5} train "
                                             f"{r['test']:>4} test  snapshots: "
                                             + (", ".join(s["name"] for s in r["snapshots"]) or "-")) for r in rows]
    if args.action == "import":
        return _made(S.import_scene(args.source, args.name, args.images, args.every, args.copy, args.unit))
    if args.action == PRACTICE:
        return _made(practice(args.name, args.views))
    if args.action == "colmap":
        from cvlib.scene.estimate import status

        s = status()
        return [f"{s['with']}: {s['path']}" if s["path"] else s["with"] or s["how"]]
    if args.action in ("estimate", "run-estimate"):
        return _estimate(args, sch, say)
    if args.action == "rm":
        S.delete(args.scene)
        return [f"removed {args.scene}"]
    scene = S.load(args.scene)
    if args.action == "show":
        lines = _about(scene)
        return lines + ([f"  {v.split:<6} {v.name}" for v in scene.views] if args.views else [])
    if args.action == "check":
        return _check(args, scene)
    if args.action == "split":
        return _split(args, scene)
    if args.action == "snapshot":
        s = S.snapshot(scene, args.name)
        return [f"{s.file}", f"{len(s.split('train'))} photos for the training, {len(s.split('test'))} for the test"]
    S.export(scene, Path(args.out), args.format, args.undistort)
    return [args.out]


def practice(name: str = PRACTICE, views: int = 24) -> Scene:
    """Render the practice scene and keep it, with its real surface as ``mesh.ply``."""
    import shutil

    from cvlib.scene import SceneError
    from cvlib.scene import scene as S
    from cvlib.scene.shapes import write_ply
    from cvlib.scene.synthetic import make, mesh

    if not 3 <= views <= 500:
        raise SceneError("views must be between 3 and 500")
    folder = S.new_folder(name)
    try:
        scene = make(folder, views)
        scene.name = name
        S.set_split(scene, S.EVERY)
        write_ply(folder / "mesh.ply", mesh())
        scene.save(folder)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return scene


def _made(scene: Scene) -> list[str]:
    return [*_about(scene), f"next: cvlib scene check {scene.name}"]


def _about(scene: Scene) -> list[str]:
    d = scene.summary()
    sizes = ", ".join(f"{w}x{h}" for w, h in d["sizes"])
    return [f"{d['name']}: {d['views']} photos ({sizes}), {d['cameras']} cameras, {d['points']} points",
            f"  {d['train']} for the training, {d['test']} for the test, {d['unused']} unused",
            f"  {d['source']}" + (f", unit {d['unit']}" if d["unit"] else ""), *(f"note: {n}" for n in d["notes"]),
            f"  {d['file']}"]


def _check(args: argparse.Namespace, scene: Scene) -> list[str]:
    from cvlib.scene import SceneError
    from cvlib.scene.check import check, overlay

    r = check(scene)
    lines = [f"{r['verdict']}: {r['text']}", *(f"  {a}" for a in r["advice"])]
    if args.picture:
        from cvlib.imageio import imwrite

        v = next((v for v in scene.views if args.view in (None, v.name)), None)
        if v is None:
            raise SceneError(f"the scene has no photo {args.view}")
        if not imwrite(args.picture, overlay(scene, v)[..., ::-1]):
            raise SceneError(f"cannot write {args.picture}")
        lines.append(f"{args.picture}: {v.name}")
    return lines


def _split(args: argparse.Namespace, scene: Scene) -> list[str]:
    from cvlib.scene import SceneError
    from cvlib.scene import scene as S

    if scene.hash:
        raise SceneError("a snapshot does not change: choose the photos in the scene, then make a new one")
    if (args.every is None) == (args.test is None):
        raise SceneError("say either --every N or --test PHOTO ...")
    S.set_split(scene, args.every, args.test, args.unused)
    scene.save(scene.file.parent)  # type: ignore[union-attr]
    return _about(scene)[:2]


def _estimate(args: argparse.Namespace, sch: Scheduler | None, say: Callable[[str], None] | None) -> list[str]:
    from cvlib.scene import estimate as E
    from cvlib.scene import scene as S

    def tell(share: float, text: str) -> None:
        if say and text:
            say(f"{share:4.0%}  {text}")

    if args.action == "run-estimate":
        out = Path(args.out)
        s = E.run(E.load_spec(args.spec), out, args.device == "cuda", E.writer(out, tell))
        (out / "result.json").write_text(json.dumps({"scene": s.name, "kind": "cameras", **s.summary()}, indent=1),
                                         encoding="utf-8")
        return _made(s)
    spec = E.parse({"source": str(Path(args.source).expanduser().resolve()), "name": args.name or "",
                    "frames": args.frames, "matching": args.matching, "camera": args.camera,
                    "one_camera": args.one_camera, "every": S.EVERY if args.every is None else args.every,
                    "unit": args.unit})
    if args.queue:
        if args.device:
            raise ValueError("a queued job gets its device from the scheduler: use --gpus 1 for a GPU")
        if sch is None:
            from cvlib.scheduler import Scheduler as Made

            sch = Made(args.db)
        job = E.queue(sch, spec, args.gpus, args.priority)
        return [f"job {job.id}: {job.name}"]
    if args.gpus is not None or args.priority is not None:
        raise ValueError("--gpus and --priority go with --queue")
    spec.name = spec.name or S.free_name(Path(spec.source).stem)
    return _made(E.run(spec, Path(args.out or Path("scenes") / f"{spec.name}-colmap"), args.device == "cuda", tell))

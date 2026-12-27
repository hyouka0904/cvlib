"""Pictures or videos sorted into one folder per class (``zebra/0001.jpg``), the usual way to pass on a classification
dataset.

The class of a picture is the folder it lies in, so ``train/zebra/0001.jpg`` is a zebra too. A picture the dataset holds
already, whatever its name, gets the class; any other one is added to the dataset with it.
"""

from __future__ import annotations

import filecmp
import shutil
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from cvlib.annotate.store import IMAGE_SUFFIXES, without_clashes
from cvlib.annotate.video import VIDEO_SUFFIXES
from cvlib.projects import CLASS_TASKS

if TYPE_CHECKING:
    from cvlib.annotate.store import AnnotationStore


def _wanted(name: PurePosixPath, suffixes: Iterable[str] = IMAGE_SUFFIXES) -> bool:
    """A picture (or a video), not one of the shadow files that macOS puts into archives."""
    return (name.suffix.lower() in suffixes and "__MACOSX" not in name.parts
            and not any(p.startswith(".") for p in name.parts))


def add_pictures(store: AnnotationStore, dataset_id: int, files: dict[str, bytes],
                 known: Callable[[str], bool]) -> dict[str, int]:
    """Copy the pictures of an archive that the dataset does not hold (``known`` says no) next to uploaded ones.
    Returns the item id of each one by its name in the archive."""
    names = [n for n in sorted(files) if _wanted(PurePosixPath(n)) and not known(n)]
    if not names:
        return {}
    root = store.files_dir / "files" / f"{dataset_id:05d}" / uuid.uuid4().hex[:8]
    for n in names:
        (root / n).parent.mkdir(parents=True, exist_ok=True)
        (root / n).write_bytes(files[n])
    store.add_files(dataset_id, [root / n for n in names], root=root)
    ids = store.item_paths(dataset_id)
    out = {n: ids[p] for n in names if (p := str((root / n).resolve())) in ids}
    for n in set(names) - set(out):  # not readable as a picture
        (root / n).unlink()
    return out


def same_pictures(store: AnnotationStore, dataset_id: int, files: dict[str, bytes]) -> dict[str, int]:
    """The items whose file is the same as a picture of the archive, by its name in the archive."""
    by_size: dict[int, list[tuple[str, int]]] = {}
    for path, iid in store.item_paths(dataset_id).items():
        if Path(path).is_file():
            by_size.setdefault(Path(path).stat().st_size, []).append((path, iid))
    out = {}
    for n in files:
        if _wanted(PurePosixPath(n)):
            for path, iid in by_size.get(len(files[n]), ()):
                if Path(path).read_bytes() == files[n]:
                    out[n] = iid
                    break
    return out


def import_class_folders(store: AnnotationStore, dataset_id: int, source: str | Path | dict[str, bytes],
                         mode: str = "replace", status: str | None = "done",
                         progress: Callable[[int], None] | None = None) -> dict[str, Any]:
    """Take the classes (and the pictures that are new) from the folders of ``source``: a folder, whose files stay where
    they are, or the content of an archive, whose new pictures are copied next to uploaded ones."""
    from cvlib.annotate.formats import _tags_by_name

    if mode not in ("replace", "append"):
        raise ValueError("mode must be replace or append")
    task = store.get_dataset(dataset_id)["project"].get("task")
    if task not in CLASS_TASKS:
        raise ValueError("one folder per class (format folders) is for classification projects")
    suffixes, what = (VIDEO_SUFFIXES, "videos") if task == "video" else (IMAGE_SUFFIXES, "pictures")
    copied = isinstance(source, dict)
    if isinstance(source, dict):
        names = [n for n in source if _wanted(PurePosixPath(n), suffixes)]
        if not any(len(PurePosixPath(n).parts) > 1 for n in names):
            raise ValueError(f"no {what} in folders: the archive needs one folder per class, for example "
                             f"{'run/0001.mp4' if task == 'video' else 'zebra/0001.jpg'}")
        root = store.files_dir / "files" / f"{dataset_id:05d}" / uuid.uuid4().hex[:8]
        for n in names:
            (root / n).parent.mkdir(parents=True, exist_ok=True)
            (root / n).write_bytes(source[n])
    else:
        root = Path(source).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"not a folder: {root}")
    try:
        found = sorted(f for f in root.rglob("*")
                       if f.is_file() and _wanted(PurePosixPath(f.relative_to(root).as_posix()), suffixes))
        if all(f.parent == root for f in found):
            raise ValueError(f"{root} has no folders with {what}: it needs one folder per class")
        return _take(store, dataset_id, root, found, copied, mode, status, progress, _tags_by_name)
    except BaseException:
        if copied and not any(Path(p).is_relative_to(root) for p in store.item_paths(dataset_id)):
            shutil.rmtree(root, ignore_errors=True)
        raise


def _take(store: AnnotationStore, dataset_id: int, root: Path, files: list[Path], copied: bool, mode: str,
          status: str | None, progress: Callable[[int], None] | None,
          tags_by_name: Callable[..., dict[str, int]]) -> dict[str, Any]:
    loose = [f for f in files if f.parent == root]
    sorted_ = [f for f in files if f.parent != root]

    by_size: dict[int, list[tuple[str, int]]] = {}
    for path, iid in store.item_paths(dataset_id).items():
        if Path(path).is_file():
            by_size.setdefault(Path(path).stat().st_size, []).append((path, iid))
    classes: dict[int, list[str]] = {}
    new: list[Path] = []
    for f in sorted_:
        same = next((iid for path, iid in by_size.get(f.stat().st_size, ())
                     if path == str(f) or filecmp.cmp(path, f, shallow=False)), None)
        if same is None:
            new.append(f)
            continue
        classes.setdefault(same, []).append(f.parent.name)
        if copied:
            f.unlink()
    added = store.add_files(dataset_id, new, root=root)
    ids = store.item_paths(dataset_id)
    for f in new:
        classes.setdefault(ids[str(f)], []).append(f.parent.name)
    for f in loose if copied else ():
        f.unlink()

    tags = tags_by_name(store, dataset_id, sorted({f.parent.name for f in sorted_}))
    count = 0
    for n, (iid, names) in enumerate(classes.items()):
        rows = [{"shape_type": "tag", "geometry": [], "label_id": tags[c], "source": "import"}
                for c in dict.fromkeys(names)]
        if mode == "append":
            old = store.get_annotations(iid)
            have = {a["label_id"] for a in old if a["shape_type"] == "tag" and a["status"] == "accepted"}
            rows = old + without_clashes(old, [r for r in rows if r["label_id"] not in have])
        store.save_annotations(iid, rows, status=status)
        count += len(rows)
        if progress:
            progress(n + 1)
    left = [f.relative_to(root).as_posix() for f in loose]
    return {"items": len(classes), "annotations": count, "added": added, "unmatched": left[:100],
            "unmatched_count": len(left)}


def export_class_folders(store: AnnotationStore, dataset_id: int, statuses: tuple[str, ...] | None) -> dict[str, bytes]:
    """The pictures with exactly one accepted class, each in the folder of its class."""
    names = {c["id"]: str(c["name"]).replace("/", "_").replace("\\", "_")
             for c in store.get_dataset(dataset_id)["project"]["tags"]}
    out: dict[str, bytes] = {}
    for it, anns in store.iter_annotations(dataset_id, statuses, include_pending=False):
        mine = {a["label_id"] for a in anns if a["shape_type"] == "tag" and a["label_id"] in names}
        path = Path(it["path"])
        if it["kind"] == "video" or len(mine) != 1 or not path.is_file():
            continue
        name = f"{names[mine.pop()]}/{PurePosixPath(it['name']).name}"
        if name in out:
            name = f"{PurePosixPath(name).parent}/{it['id']}-{PurePosixPath(name).name}"
        out[name] = path.read_bytes()
    if not out:
        raise ValueError("no finished picture with exactly one class to export")
    return out

"""A small labelled dataset to try cvlib with: made-up pictures of squares, circles and triangles."""

from __future__ import annotations

import threading
from typing import Any

from cvlib.annotate.store import AnnotationStore
from cvlib.home import cvlib_home

NAME = "Practice shapes"
RECIPE = "yolox_synthetic_smoke"  # trains on a CPU in a minute or two
LABELLED, OPEN = 60, 6
_lock = threading.Lock()


def practice_dataset(store: AnnotationStore) -> dict[str, Any]:
    """The practice dataset, made on the first call: 60 labelled pictures, and 6 to label oneself."""
    with _lock:  # a second click finds what the first one made
        return _practice_dataset(store)


def _practice_dataset(store: AnnotationStore) -> dict[str, Any]:
    from cvlib.annotate.formats import import_annotations
    from cvlib.data.shapes import CLASSES, make_split

    old = next((p for p in store.list_projects() if p["name"] == NAME and p["datasets"]), None)
    if old:
        return store.get_dataset(old["datasets"][0]["id"])
    folder = cvlib_home() / "datasets" / "practice"
    ann = make_split(folder, "shapes", LABELLED + OPEN, 256, seed=7)
    project = store.create_project(NAME, CLASSES)
    try:
        dataset = store.create_dataset(project["id"], "default")["id"]
        store.import_folder(dataset, folder / "shapes")
        import_annotations(store, dataset, "coco", {ann.name: ann.read_bytes()})
        items = store.list_items(dataset, limit=1000)["items"]
        store.set_status([i["id"] for i in items], "done")  # a picture without a shape is a finished one too
        for item in items[-OPEN:]:
            store.save_annotations(item["id"], [])
        store.set_status([i["id"] for i in items[-OPEN:]], "unlabeled")
    except BaseException:
        store.delete_project(project["id"])
        raise
    return store.get_dataset(dataset)

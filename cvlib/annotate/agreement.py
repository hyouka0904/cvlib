"""How well two people agree who labelled the same files independently.

The files of two datasets that are finished in both are compared; what is measured depends on the labels:

* **classes** (classification, whole videos, state of anomaly images): the share of equal answers and Cohen's kappa,
  which takes off what two people would agree on by chance. 1 is perfect, 0 is chance.
* **shapes** (boxes, polygons, rotated boxes, texts, keypoint instances, segments of videos and of tracks, objects in
  videos): the
  shapes of a frame are paired one to one so that the overlap is largest; a pair needs ``iou`` or more. ``f1`` is the
  share of shapes that have a partner with the same class, ``overlap`` the mean IoU of the pairs, ``texts`` the share
  of pairs with the same text, ``points`` the share of keypoints within a tenth of the larger side of the box.
* **pixels** (semantic and panoptic segmentation): the classes of the pixels both labelled, as for classes, and the
  mean IoU over the classes. Instances of panoptic images are not compared.

Neither side is the truth: the numbers do not change when the datasets change places.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from typing import Any

import cv2
import numpy as np

from cvlib.annotate.anomaly import image_state
from cvlib.annotate.shapes import outline
from cvlib.annotate.video import annotated_frames, shapes_at

DONE = ("done", "reviewed")
NONE = "-"  # stands for "no class" and "no partner"
CLOSE = 0.7  # paired shapes that overlap less are the same object, but one of them is drawn better
FRAME_STEP = 10  # tracks are compared on every keyframe and every tenth frame


def kappa(table: Counter[tuple[str, str]]) -> float | None:
    """Cohen's kappa of ``{(answer of a, answer of b): count}``; ``None`` when chance alone agrees always."""
    n = sum(table.values())
    if not n:
        return None
    a: Counter[str] = Counter()
    b: Counter[str] = Counter()
    for (x, y), k in table.items():
        a[x] += k
        b[y] += k
    same = sum(k for (x, y), k in table.items() if x == y) / n
    chance = sum(a[c] * b[c] for c in a) / n ** 2
    return None if chance >= 1 - 1e-12 else (same - chance) / (1 - chance)


def _frame(points: np.ndarray) -> list[float]:
    (x0, y0), (x1, y1) = points.min(0), points.max(0)
    return [x0, y0, x1 - x0, y1 - y0]


def overlap(a: dict[str, Any], b: dict[str, Any]) -> float:
    """IoU of two shapes. A polygon and an upright box are compared by the box around the polygon."""
    from cvlib.annotate.store import box_iou

    kinds = {a["shape_type"], b["shape_type"]}
    if kinds == {"mask"}:
        inter = np.count_nonzero(a["mask"] & b["mask"])
        return inter / max(1, np.count_nonzero(a["mask"] | b["mask"]))
    if kinds == {"tag"}:  # segments of a video, both ends included
        (a0, a1), (b0, b1) = a["geometry"], b["geometry"]
        inter = max(0.0, min(a1, b1) - max(a0, b0) + 1)
        return inter / (a1 - a0 + b1 - b0 + 2 - inter)
    if kinds == {"keypoints"}:
        return box_iou(a["geometry"], b["geometry"])
    pa, pb = outline(a), outline(b)
    if pa is None or pb is None:
        return 0.0
    if "bbox" in kinds:
        return box_iou(_frame(pa), _frame(pb))
    lo, hi = np.minimum(pa.min(0), pb.min(0)), np.maximum(pa.max(0), pb.max(0))
    if (np.minimum(pa.max(0), pb.max(0)) <= np.maximum(pa.min(0), pb.min(0))).any():
        return 0.0
    scale = 512 / max(float((hi - lo).max()), 1e-6)
    size = np.ceil((hi - lo) * scale).astype(int) + 2
    masks = []
    for p in (pa, pb):
        m = np.zeros((size[1], size[0]), np.uint8)
        cv2.fillPoly(m, [np.round((p - lo) * scale).astype(np.int32)], 1)
        masks.append(m)
    return float(np.count_nonzero(masks[0] & masks[1]) / max(1, np.count_nonzero(masks[0] | masks[1])))


def pair_up(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]], iou: float) -> list[tuple[int, int, float]]:
    """Pairs ``(index in a, index in b, IoU)`` with the largest total overlap; of equal ones those of one class."""
    from scipy.optimize import linear_sum_assignment

    if not a or not b:
        return []
    m = np.array([[overlap(x, y) for y in b] for x in a])
    same = np.array([[x["label_id"] == y["label_id"] for y in b] for x in a])
    rows, cols = linear_sum_assignment(-np.where(m >= iou, 1 + m + 1e-3 * same, 0.0))
    return [(int(r), int(c), float(m[r, c])) for r, c in zip(rows, cols) if m[r, c] >= iou]


def _points(a: dict[str, Any], b: dict[str, Any]) -> tuple[int, int]:
    """Keypoints both labelled, and how many of them are close."""
    ka, kb = (np.asarray(x["attributes"]["keypoints"], float).reshape(-1, 3) for x in (a, b))
    both = (ka[:, 2] > 0) & (kb[:, 2] > 0)
    size = max(*a["geometry"][2:4], *b["geometry"][2:4])
    return int(both.sum()), int((np.hypot(*(ka - kb)[both, :2].T) <= 0.1 * size).sum())


def same_answer(a: dict[str, Any], b: dict[str, Any], iou: float) -> bool:
    """Whether nobody has to decide between two paired shapes: class, text and keypoints are the same, and the shapes
    lie close together."""
    if iou < CLOSE:
        return False
    ta, tb = ((x.get("attributes") or {}).get("text", "") for x in (a, b))
    if a["label_id"] != b["label_id"] or ta != tb:
        return False
    n, close = _points(a, b) if a["shape_type"] == b["shape_type"] == "keypoints" else (0, 0)
    return n == close


def _frames(task: str, item: dict[str, Any], anns: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    """``{frame: shapes}`` of an item; a frame that is missing was not labelled."""
    shapes = [a for a in anns if a["shape_type"] != "tag" or task == "video"]
    if item["kind"] != "video" or task == "video":
        return {0: shapes}
    if task == "keypoint":
        out = defaultdict(list)
        for a in shapes:
            out[int(a["frame"])].append(a)
        return dict(out)
    return {f: shapes_at(shapes, f) for f in annotated_frames(shapes, item["frames"], FRAME_STEP)}


def _object_frames(store: Any, item: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    out = {}
    for f in store.mask_frames(item["id"])["frames"]:
        if f["state"] == "confirmed":
            m, _ = store.read_frame_mask(item["id"], f["frame"])
            out[f["frame"]] = [{"shape_type": "mask", "label_id": 0, "mask": m == v}
                               for v in np.unique(m) if v] if m is not None else []
    return out


def _classes(store: Any, project: dict[str, Any], item: dict[str, Any]) -> np.ndarray:
    """The class of every pixel, 0 where nothing is labelled."""
    m = store.read_item_mask(item["id"])
    if m is None:
        return np.zeros((item["height"], item["width"]), np.uint8)
    if project["task"] == "panoptic":
        table = np.zeros(256, np.uint8)
        for number, label in store.segments(item["id"]).items():
            table[number] = label
        m = table[m]
    return m


def _summary(table: Counter[tuple[str, str]]) -> dict[str, Any]:
    n = sum(table.values())
    return {"same": sum(k for (x, y), k in table.items() if x == y) / n if n else None, "kappa": kappa(table)}


def agreement(store: Any, first: int, second: int, iou: float = 0.5,
              progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    """Compare two datasets of one project. ``items``: files compared; ``waiting``: files in both that one side has not
    finished. ``pairs`` counts the answers that differ (:data:`NONE`: only one side has something there), ``files``
    lists every file with its score, the worst first (of masks: the share of the pixels anyone labelled that got the
    same class). ``differs``: also those with paired shapes of which one has to be chosen (:func:`same_answer`)."""
    if first == second:
        raise ValueError("choose two different datasets")
    if not 0 < iou <= 1:
        raise ValueError("the overlap must be above 0 and at most 1")
    a, b = store.get_dataset(first), store.get_dataset(second)
    if a["project_id"] != b["project_id"]:
        raise ValueError("the datasets belong to different projects, so their classes cannot be compared")
    project, task = a["project"], a["project"]["task"]
    store = store.original()  # settled files count with what their first annotator had answered
    ours, theirs = store.item_paths(first), store.item_paths(second)
    shared = [(ours[p], theirs[p]) for p in ours if p in theirs]
    videos = store.shared_sources(first, second) if task == "action" else []
    names = {("tag" if tags else "box", int(lb["id"])): lb["name"]
             for tags, group in ((True, project["tags"]), (False, project["labels"])) for lb in group}

    def name(x: dict[str, Any]) -> str:
        key = ("tag" if x["shape_type"] == "tag" and task != "action" else "box", int(x["label_id"]))
        return names.get(key, f"#{x['label_id']}")

    classes: Counter[tuple[str, str]] = Counter()
    shapes: Counter[tuple[str, str]] = Counter()
    pixels = np.zeros((256, 256), np.int64)
    ious: list[float] = []
    texts, points = [0, 0], [0, 0]
    files, waiting, unshared = [], 0, 0
    score = 0.0
    odd = False  # paired shapes of the current file that do not say the same

    def compare(xs: list[dict[str, Any]], ys: list[dict[str, Any]]) -> tuple[int, int]:
        """Count the shapes of one frame; returns how many agree and how many there are."""
        nonlocal odd
        pairs, good = pair_up(xs, ys, iou), 0
        for i, j, v in pairs:
            x, y = xs[i], ys[j]
            shapes[name(x), name(y)] += 1
            good += x["label_id"] == y["label_id"]
            odd |= not same_answer(x, y, v)
            ious.append(v)
            if task == "ocr":
                texts[0] += 1
                texts[1] += x["attributes"].get("text", "") == y["attributes"].get("text", "")
            if x["shape_type"] == "keypoints":
                n, close = _points(x, y)
                points[0] += n
                points[1] += close
        left, right = {p[0] for p in pairs}, {p[1] for p in pairs}
        for i, x in enumerate(xs):
            if i not in left:
                shapes[name(x), NONE] += 1
        for j, y in enumerate(ys):
            if j not in right:
                shapes[NONE, name(y)] += 1
        return 2 * good, len(xs) + len(ys)

    for sa, sb in videos:  # action projects: the segments of each track
        if not (sa["finished"] and sb["finished"]):
            waiting += 1
            continue
        if sa["poses_sha256"] != sb["poses_sha256"]:  # the job ran again, its tracks are others
            unshared += 1
            continue
        odd = False
        by_track: dict[int, tuple[list[Any], list[Any]]] = defaultdict(lambda: ([], []))
        for side, src in enumerate((sa, sb)):
            for x in store.answers_of_source(src["id"]):
                by_track[x["track_id"]][side].append(x)
        got = [compare(*xy) for xy in by_track.values()]
        total = sum(n for _, n in got)
        score = sum(g for g, _ in got) / total if total else 1.0
        files.append({"first": sa["id"], "second": sb["id"], "name": sa["sequence"], "job": sa["job_id"],
                      "score": score, "by": [sa["labeled_by"], sb["labeled_by"]],
                      "settled": sa["settled_with"] == second, "differs": odd or score < 1})
    for k, (ia, ib) in enumerate(shared):
        if progress:
            progress(k, len(shared))
        items = store.get_item(ia), store.get_item(ib)
        if any(it["status"] not in DONE for it in items):
            waiting += 1
            continue
        odd = False
        if task in ("semantic_seg", "panoptic"):
            ma, mb = (_classes(store, project, it) for it in items)
            if ma.shape != mb.shape:
                unshared += 1
                continue
            both, either = (ma > 0) & (mb > 0), (ma > 0) | (mb > 0)
            unshared += not both.any()
            table = np.bincount(ma[both].astype(np.int64) * 256 + mb[both], minlength=65536).reshape(256, 256)
            pixels += table
            score = float(np.trace(table) / either.sum()) if either.any() else 1.0  # what one side left out counts here
        elif task == "vos":
            fa, fb = (_object_frames(store, it) for it in items)
            common = sorted(set(fa) & set(fb))
            if not common:
                unshared += 1
                continue
            got = [compare(fa[f], fb[f]) for f in common]
            total = sum(n for _, n in got)
            score = sum(g for g, _ in got) / total if total else 1.0
        else:
            anns = [[x for x in store.get_annotations(it["id"]) if x["status"] == "accepted"] for it in items]
            whole = task == "classify" or (task == "video" and not any(x["geometry"] for xs in anns for x in xs))
            if whole or task == "anomaly":
                if task == "anomaly":
                    kinds = {int(lb["id"]): lb["name"] for lb in project["labels"]}
                    x, y = (image_state(xs, kinds) or NONE for xs in anns)
                else:
                    x, y = (" + ".join(sorted({name(t) for t in xs if t["shape_type"] == "tag"})) or NONE
                            for xs in anns)
                classes[x, y] += 1
                score = float(x == y)
            else:
                if task == "video":  # a video with one class is one segment from its first to its last frame
                    for it, xs in zip(items, anns):
                        for x in xs:
                            x["geometry"] = x["geometry"] or [0, max(0, it["frames"] - 1)]
                fa, fb = (_frames(task, it, xs) for it, xs in zip(items, anns))
                common = set(fa) & set(fb) if task == "keypoint" and items[0]["kind"] == "video" else set(fa) | set(fb)
                if task == "keypoint" and items[0]["kind"] == "video" and not common and (fa or fb):
                    unshared += 1
                    continue
                if items[0]["kind"] == "video" and task not in ("keypoint", "video"):
                    # tracks go on between the frames one side put a keyframe on
                    fa, fb = ({f: shapes_at(xs, f) for f in common} for xs in anns)
                got = [compare(fa.get(f, []), fb.get(f, [])) for f in sorted(common)]
                total = sum(n for _, n in got)
                score = sum(g for g, _ in got) / total if total else 1.0
        files.append({"first": ia, "second": ib, "name": items[0]["name"], "score": score,
                      "by": [it["labeled_by"] for it in items], "settled": items[0]["settled_with"] == second,
                      "differs": odd or score < 1})

    out: dict[str, Any] = {"task": task, "first": {"id": first, "name": a["name"]},
                           "second": {"id": second, "name": b["name"]}, "items": len(files), "waiting": waiting,
                           "unshared": unshared, "classes": None, "shapes": None, "pixels": None}
    differ: Counter[tuple[str, str]] = Counter()
    if classes:
        out["classes"] = _summary(classes)
        differ.update({k: v for k, v in classes.items() if k[0] != k[1]})
    if shapes:
        good = sum(v for (x, y), v in shapes.items() if x == y)
        paired = sum(v for (x, y), v in shapes.items() if NONE not in (x, y))
        na, nb = (sum(v for k, v in shapes.items() if k[side] != NONE) for side in (0, 1))
        out["shapes"] = {"first": na, "second": nb, "paired": paired, "f1": 2 * good / (na + nb), "iou": iou,
                         "overlap": float(np.mean(ious)) if ious else None,
                         "texts": texts[1] / texts[0] if texts[0] else None,
                         "points": points[1] / points[0] if points[0] else None}
        differ.update({k: v for k, v in shapes.items() if k[0] != k[1]})
    if pixels.any():
        label = {i: names.get(("box", i), f"#{i}") for i in range(256)}
        table = Counter({(label[int(i)], label[int(j)]): int(pixels[i, j]) for i, j in zip(*pixels.nonzero())})
        union = pixels.sum(0) + pixels.sum(1) - np.diag(pixels)
        seen = union > 0
        out["pixels"] = {**_summary(table), "miou": float((np.diag(pixels)[seen] / union[seen]).mean())}
        differ.update({k: v for k, v in table.items() if k[0] != k[1]})
    out["pairs"] = [{"first": x, "second": y, "count": n} for (x, y), n in differ.most_common(20)]
    out["files"] = sorted(files, key=lambda f: (f["score"], f["first"]))
    return out

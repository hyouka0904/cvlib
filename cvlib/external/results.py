"""Read the predictions another program wrote and refuse what would give a wrong score: missing images, other classes,
boxes in another unit. The formats are described in ``docs/en/features/external-models.md``."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from cvlib.external.evalset import EvalSet, listing, read_results
from cvlib.external.spec import ExternalError


def _number(v: Any) -> bool:
    """A number a coordinate or score can have; larger ones overflow in the evaluators (and nan is none)."""
    return isinstance(v, int | float) and not isinstance(v, bool) and -1e9 <= v <= 1e9


def _unwrap(data: Any, what: str) -> tuple[list[Any], list[Any] | None, list[Any] | None]:
    """``(records, images that were looked at, class names)`` from a list or ``{results, images, classes}``."""
    if isinstance(data, dict):
        rows = next((data[k] for k in ("results", "predictions", "annotations") if isinstance(data.get(k), list)), None)
        if rows is None:
            raise ExternalError(f"{what}: expected a list of results, or a mapping with 'results'")
        images, classes = data.get("images"), data.get("classes")
        if classes is not None:
            if not isinstance(classes, list) or not classes:
                raise ExternalError(f"{what}: 'classes' must be a list of names")
            classes = [c.get("name") if isinstance(c, dict) else c for c in classes]
            if not all(c is None or isinstance(c, str) for c in classes):
                raise ExternalError(f"{what}: 'classes' must be a list of names")
        if images is not None and not isinstance(images, list):
            raise ExternalError(f"{what}: 'images' must be a list of image ids or file names")
        return rows, images, classes
    if not isinstance(data, list):
        raise ExternalError(f"{what}: expected a list of results")
    return data, None, None


class _Images:
    """Finds the image of every record, and reports at the end what does not fit."""

    def __init__(self, ev: EvalSet, looked_at: list[Any] | None) -> None:
        self.ev, self.unknown, self.seen = ev, Counter(), set()
        self.looked_at = None
        if looked_at is not None:
            found = [self._find(im) for im in looked_at]
            self.looked_at = {i for i in found if i is not None}

    def _find(self, im: Any) -> Any:
        i = (self.ev.index.find(im.get("id"), im.get("file_name", im.get("file"))) if isinstance(im, dict)
             else self.ev.index.find(im))
        if i is None:
            self.unknown[str(im)[:80]] += 1
        return i

    def of(self, row: dict[str, Any]) -> Any:
        given, file = row.get("image_id"), row.get("file", row.get("file_name"))
        if given is None and file is None:
            raise ExternalError("a result names no image (image_id or file)")
        i = self.ev.index.find(given, file)
        if i is None:
            self.unknown[str(given if file is None else file)[:80]] += 1
        else:
            self.seen.add(i)
        return i

    def check(self, allow_empty: bool, hint: str = "") -> int:
        """Refuse unknown and missing images; returns how many images have no result."""
        if self.unknown:
            raise ExternalError(f"{len(self.unknown)} images are not in the evaluation data: {listing(self.unknown)}. "
                                "Are these predictions of another data set?")
        names = {i: n for i, n, _ in self.ev.images}
        if self.looked_at is not None and (gone := [n for i, n in names.items()
                                                    if i not in self.looked_at and i not in self.seen]):
            raise ExternalError(f"the file covers {len(names) - len(gone)} of {len(names)} images; missing: "
                                f"{listing(gone)}")
        empty = [n for i, n in names.items() if i not in self.seen]
        if empty and self.looked_at is None and not allow_empty:
            raise ExternalError(f"{len(empty)} of {len(names)} images have no prediction: {listing(empty)}.{hint}")
        return len(empty)


EMPTY_HINT = (" If the model did look at them and found nothing, say so with allow_empty: true, or list all images "
              "under 'images' in the file")


def _category_lookup(ev: EvalSet, names: list[str | None] | None) -> dict[Any, Any]:
    """Category id for each class number of the file (``None``: a class to leave out)."""
    ids = [c["id"] for c in ev.classes]
    if names is not None or ev.spec.classes is not None:
        return {k: (ids[p] if p >= 0 else None) for k, p in enumerate(ev.order(names).tolist())}
    if ev.spec.numbers == "index":
        return dict(enumerate(ids))
    return {i: i for i in ids}


def _bad_classes(ev: EvalSet, bad: Counter, lookup: dict[Any, Any], used: set[Any]) -> ExternalError:
    text = (f"{len(bad)} class numbers are not in the evaluation data: {listing(sorted(bad, key=str), 8)} (it has "
            f"{listing(lookup, 10)}).")
    numbers = set(bad) | used
    if ev.spec.numbers == "id" and all(isinstance(n, int) and 0 <= n < len(ev.classes) for n in numbers):
        text += " They look like positions 0, 1, 2, ...: set labels: index if the model's class order is the data's"
    return ExternalError(text)


def read_detections(ev: EvalSet, path: Path) -> tuple[list[dict[str, Any]], int]:
    """``(COCO results, images without a detection)``."""
    rows, looked_at, names = _unwrap(read_results(path), path.name)
    images, masks = _Images(ev, looked_at), ev.spec.task == "instance_seg"
    lookup, bad, used = _category_lookup(ev, names), Counter(), set()
    out: list[dict[str, Any]] = []
    largest = 0.0
    for n, r in enumerate(rows):
        where = f"{path.name}, result {n + 1}"
        if not isinstance(r, dict):
            raise ExternalError(f"{where}: expected a mapping with image_id, category_id, bbox and score")
        i = images.of(r)
        cat = r.get("category_id")
        if isinstance(cat, bool | list | dict) or cat not in lookup:
            bad[cat if isinstance(cat, int | str) else str(cat)] += 1
            continue
        used.add(cat)
        if not _number(r.get("score")):
            raise ExternalError(f"{where}: score is {str(r.get('score'))[:40]}, not a number")
        rec: dict[str, Any] = {"image_id": i, "category_id": lookup[cat], "score": float(r["score"])}
        if masks and i is not None:
            rec["segmentation"] = _rle(r.get("segmentation"), ev.sizes[i], where)
        box = r.get("bbox")
        if box is None and masks and i is not None:
            from pycocotools import mask as mask_utils

            box = [float(v) for v in mask_utils.toBbox(rec["segmentation"])]
        if not isinstance(box, list) or len(box) != 4 or not all(_number(v) for v in box):
            raise ExternalError(f"{where}: bbox is {str(box)[:60]}, expected [x, y, width, height]")
        if box[2] < 0 or box[3] < 0:
            raise ExternalError(f"{where}: the box has a negative size; bbox is [x, y, width, height]")
        largest = max(largest, box[0] + box[2], box[1] + box[3])
        rec["bbox"] = [float(v) for v in box]
        if i is not None and lookup[cat] is not None:
            out.append(rec)
    if bad:
        raise _bad_classes(ev, bad, lookup, used)
    empty = images.check(ev.spec.allow_empty, EMPTY_HINT)
    if len(out) >= 3 and largest <= 2 and max(max(s) for s in ev.sizes.values()) > 16:
        raise ExternalError("the boxes lie between 0 and 1; they must be in pixels of the original image")
    _check_corners(out, ev)
    return out, empty


def _check_corners(rows: list[dict[str, Any]], ev: EvalSet) -> None:
    """Corners given as [x1, y1, x2, y2] would reach far out of most images when read as sizes."""
    n = far = ordered = 0
    for r in rows:
        h, w = ev.sizes[r["image_id"]]
        if h and w:
            x, y, bw, bh = r["bbox"]
            n += 1
            far += x + bw > 1.05 * w + 2 or y + bh > 1.05 * h + 2
            ordered += bw >= x and bh >= y and bw <= 1.05 * w + 2 and bh <= 1.05 * h + 2
    if n >= 10 and far > 0.3 * n and ordered > 0.95 * n:
        raise ExternalError(f"{far} of {n} boxes reach out of their image; they look like corners [x1, y1, x2, y2], "
                            "but bbox is [x, y, width, height]")


def _rle(seg: Any, size: tuple[int, int], where: str) -> dict[str, Any]:
    """COCO RLE with text counts, from RLE (compressed or not) or polygons."""
    from pycocotools import mask as mask_utils

    h, w = size
    try:
        if isinstance(seg, list) and seg:
            if not (h and w):
                raise ValueError("polygons need the image's width and height in the annotation file")
            polys = seg if isinstance(seg[0], list) else [seg]
            if any(len(p) < 6 or len(p) % 2 or not all(_number(v) for v in p) for p in polys):
                raise ValueError("a polygon needs at least three points")
            rle = mask_utils.merge(mask_utils.frPyObjects(polys, h, w))
        elif isinstance(seg, dict) and "counts" in seg and "size" in seg:
            if (not isinstance(seg["size"], list) or len(seg["size"]) != 2
                    or not all(map(_number, seg["size"]))):
                raise ValueError("size must be [height, width]")
            sh, sw = (int(v) for v in seg["size"])
            if h and w and (sh, sw) != (h, w):
                raise ValueError(f"the mask is {sw}x{sh} but the image is {w}x{h}")
            if isinstance(seg["counts"], list):
                counts = seg["counts"]
                if not all(map(_number, counts)) or sum(counts) != sh * sw or min(counts, default=0) < 0:
                    raise ValueError("the counts do not add up to the mask's size")
                rle = mask_utils.frPyObjects({"counts": seg["counts"], "size": [sh, sw]}, sh, sw)
            else:
                rle = {"size": [sh, sw], "counts": str(seg["counts"]).encode("ascii")}
                _check_counts(str(seg["counts"]), sh * sw)
        else:
            raise ValueError("no segmentation (RLE or polygons)")
    except (TypeError, ValueError, KeyError) as e:
        raise ExternalError(f"{where}: {e}") from None
    return {"size": [int(v) for v in rle["size"]], "counts": rle["counts"].decode("ascii")}


def _check_counts(text: str, area: int) -> None:
    """pycocotools trusts a compressed mask; broken text would make it read or write where it must not."""
    counts: list[int] = []
    value = shift = 0
    total = 0
    for ch in text:
        c = ord(ch) - 48
        if not 0 <= c < 64 or shift > 30:
            raise ValueError("the mask's counts are damaged")
        value |= (c & 31) << shift
        shift += 5
        if not c & 32:
            if c & 16:
                value -= 1 << shift
            if len(counts) > 2:
                value += counts[-2]
            if value < 0:
                raise ValueError("the mask's counts are damaged")
            counts.append(value)
            total += value
            value = shift = 0
    if shift or total != area:
        raise ValueError("the mask's counts do not add up to its size")


# ---------------------------------------------------------------------------- classification
def _class_table(ev: EvalSet, path: Path) -> tuple[list[dict[str, Any]], list[Any] | None]:
    """``[{file | image_id, label | scores}]`` and class names from a CSV or JSON file."""
    if path.suffix.lower() in (".csv", ".tsv", ".txt"):
        try:
            with path.open(encoding="utf-8-sig", newline="") as f:
                table = [r for r in csv.reader(f, delimiter="\t" if path.suffix.lower() == ".tsv" else ",") if r]
        except (OSError, UnicodeDecodeError, csv.Error) as e:
            raise ExternalError(f"{path.name} cannot be read: {e}") from None
        head = [h.strip() for h in table[0]] if table else []
        if len(head) < 2 or head[0] not in ("file", "file_name", "image_id"):
            raise ExternalError(f"{path.name}: the first line must name the columns: file,label or file,<class>,...")
        if head[1] == "label" and len(head) <= 3:
            names = None
        else:
            names = head[1:]
        rows = []
        for n, r in enumerate(table[1:], 2):
            if len(r) != len(head):
                raise ExternalError(f"{path.name}, line {n}: {len(r)} columns, expected {len(head)}")
            rec: dict[str, Any] = {"file" if head[0] != "image_id" else "image_id": r[0].strip()}
            if names is None:
                rec["label"] = r[1].strip()
            else:
                try:
                    rec["scores"] = [float(v) for v in r[1:]]
                except ValueError as e:
                    raise ExternalError(f"{path.name}, line {n}: {e}") from None
            rows.append(rec)
        return rows, names
    data = read_results(path)
    if isinstance(data, dict) and not any(isinstance(data.get(k), list) for k in ("results", "predictions")):
        data = [{"file": k, **({"scores": v} if isinstance(v, list) else {"label": v})} for k, v in data.items()]
    rows, _, names = _unwrap(data, path.name)
    return rows, names


def read_classes(ev: EvalSet, path: Path) -> tuple[np.ndarray, bool]:
    """``(probabilities or scores [N, C] in the order of the images, whether they rank all classes)``."""
    rows, names = _class_table(ev, path)
    images, c = _Images(ev, None), len(ev.classes)
    by_name = {k["name"]: i for i, k in enumerate(ev.classes)}
    ids = {k["id"]: i for i, k in enumerate(ev.classes)}
    order = ev.order(names) if names is not None or ev.spec.classes is not None else None
    if order is not None:
        listed = names if names is not None else ev.spec.classes or []
        numbers = {k: int(p) for k, p in enumerate(order)}
        by_name = {n: int(p) for n, p in zip(listed, order) if n is not None}
    else:
        numbers = {i: i for i in range(c)} if ev.spec.numbers == "index" else ids
    out: dict[Any, np.ndarray] = {}
    bad: Counter = Counter()
    kinds = set()
    for n, r in enumerate(rows):
        where = f"{path.name}, prediction {n + 1}"
        if not isinstance(r, dict):
            raise ExternalError(f"{where}: expected a mapping with file and label or scores")
        i = images.of(r)
        if i is not None and i in out:
            raise ExternalError(f"{where}: a second prediction for the image {r.get('file', r.get('image_id'))}")
        scores = r.get("scores", r.get("probs"))
        row = np.full(c, -np.inf)
        if scores is not None:
            kinds.add("scores")
            if not isinstance(scores, list) or not all(_number(v) for v in scores):
                raise ExternalError(f"{where}: scores must be a list of numbers")
            pos = order if order is not None else np.arange(c)
            if len(scores) != len(pos):
                raise ExternalError(f"{where}: {len(scores)} scores for {len(pos)} classes "
                                    f"({listing([k['name'] for k in ev.classes])})")
            row[pos[pos >= 0]] = np.asarray(scores, float)[pos >= 0]
        else:
            kinds.add("label")
            label = r.get("label", r.get("category_id"))
            p = _label(label, by_name, numbers)
            if p is None:
                bad[str(label)] += 1
                continue
            if p < 0:
                raise ExternalError(f"{where}: '{label}' is a class the data does not have, so the image has no "
                                    "answer; give the scores of all classes instead")
            row = np.zeros(c)
            row[p] = 1.0
        if i is not None:
            out[i] = row
    if bad:
        text = f"{len(bad)} labels are not classes of the data: {listing(bad, 8)} (it has {listing(by_name, 10)})"
        if ev.spec.numbers == "id" and all(b.isdigit() and int(b) < c for b in bad):
            text += ". They look like positions 0, 1, 2, ...: set labels: index if the class order is the data's"
        raise ExternalError(text)
    if len(kinds) > 1:
        raise ExternalError(f"{path.name}: some images have scores and others only a label")
    images.check(False)
    return np.stack([out[i] for i, _, _ in ev.images]), kinds == {"scores"}


def _label(label: Any, names: dict[Any, int], numbers: dict[Any, int]) -> int | None:
    if isinstance(label, str):
        if label in names:
            return names[label]
        if not label.isdigit():
            return None
        label = int(label)
    return numbers.get(label) if isinstance(label, int) and not isinstance(label, bool) else None


# ---------------------------------------------------------------------------- semantic segmentation
class MaskFolder:
    """The predicted masks of a folder: ``<image name>.png`` (sub-folders as in the data), or ``<image id>.png``."""

    def __init__(self, ev: EvalSet, folder: Path) -> None:
        if not folder.is_dir():
            raise ExternalError(f"{folder} is not a folder of masks")
        self.ev = ev
        masks = {it["id"]: Path(str(it["mask"])).stem for it in ev.dataset.items}
        ways = [lambda i, n: Path(n).with_suffix(".png"), lambda i, n: Path(Path(n).stem + ".png"),
                lambda i, n: Path(masks[i] + ".png"), lambda i, n: Path(f"{i}.png")]
        best: tuple[int, list[str], list[Path]] | None = None
        for way in ways:
            files = [folder / way(i, n) for i, n, _ in ev.images]
            if len(set(files)) < len(files):  # a/1.jpg and b/1.jpg would share a mask
                continue
            gone = [n for (_, n, _), f in zip(ev.images, files) if not f.is_file()]
            if best is None or len(gone) < best[0]:
                best = (len(gone), gone, files)
            if not gone:
                break
        assert best is not None  # image ids are never shared
        if best[0]:
            raise ExternalError(f"{best[0]} of {len(ev.images)} images have no mask in {folder}: {listing(best[1])}. A "
                                "mask is a PNG named like its image")
        self.files = best[2]
        n = len(ev.classes)
        order = ev.order(None) if ev.spec.classes is not None else None
        self.lut = np.full(256, 255, np.uint8)
        self.dropped: set[int] = set()
        if order is not None:
            for k, p in enumerate(order[:256].tolist()):
                self.lut[k] = p if p >= 0 else 255
            self.dropped = {k for k, p in enumerate(order.tolist()) if p < 0}
        elif ev.spec.numbers == "index":
            self.lut[:n] = np.arange(n)
        else:
            for p, cls in enumerate(ev.classes):
                self.lut[int(cls["id"])] = p

    def read(self, k: int, size: tuple[int, int]) -> np.ndarray:
        from cvlib.data.segmentation import read_mask

        try:
            raw = read_mask(self.files[k], size)
        except (ValueError, OSError) as e:
            raise ExternalError(str(e)) from None
        return self.lut[raw]

    def raw_values(self, k: int) -> list[int]:
        from cvlib.data.segmentation import decode_mask

        return np.unique(decode_mask(self.files[k])).tolist()

    def predict(self, k: int, size: tuple[int, int]) -> np.ndarray:
        return self.read(k, size)

    def check(self) -> None:
        """Every mask: its size, and class numbers that exist (0 or 255 may mark pixels without a label)."""
        from cvlib.data.segmentation import IGNORE_INDEX, read_mask

        items = {it["id"]: it for it in self.ev.dataset.items}
        bad: Counter = Counter()
        first = ""
        values: set[int] = set()
        for k, (i, name, _) in enumerate(self.ev.images):
            gt = self.ev.dataset.lut[read_mask(items[i]["mask"])]
            pred = self.read(k, gt.shape)
            wrong = (pred == 255) & (gt != IGNORE_INDEX)
            values |= set(self.raw_values(k))
            if wrong.any():
                from cvlib.data.segmentation import decode_mask

                first = first or name
                for v, c in zip(*np.unique(decode_mask(self.files[k])[wrong], return_counts=True)):
                    bad[int(v)] += int(c)
        if bad:
            names = [f"{c['id']}: {c['name']}" for c in self.ev.classes]
            text = (f"labelled pixels have the values {listing(sorted(bad), 8)}, which are not classes of the data "
                    f"(first in {first}); its classes are {listing(names, 10)}")
            if self.ev.spec.numbers == "id" and self.ev.spec.classes is None and max(values - {255}, default=0) < len(
                    self.ev.classes):
                text += ". They look like positions 0, 1, 2, ...: set labels: index if the class order is the data's"
            raise ExternalError(text)


# ---------------------------------------------------------------------------- keypoints
def read_keypoints(ev: EvalSet, path: Path) -> tuple[dict[Any, np.ndarray | None] | None, list[dict[str, Any]], int]:
    """``(points for each ground truth or None, COCO results, images without a result)``."""
    rows, looked_at, _ = _unwrap(read_results(path), path.name)
    k = ev.skeleton.num_keypoints
    if not rows and looked_at is None and not ev.spec.allow_empty:
        raise ExternalError(f"{path.name} has no results")
    own = [isinstance(r, dict) and r.get("ann_id") is not None for r in rows]
    if any(own) and not all(own):
        raise ExternalError(f"{path.name}: some results have an ann_id and others do not")
    images = _Images(ev, looked_at)
    points: dict[Any, np.ndarray | None] = {}
    people: list[dict[str, Any]] = []
    known = {a.get("id") for a in ev.data.get("annotations") or []}
    for n, r in enumerate(rows):
        where = f"{path.name}, result {n + 1}"
        if not isinstance(r, dict):
            raise ExternalError(f"{where}: expected a mapping with image_id, keypoints and score")
        kps = r.get("keypoints")
        if own[n] and kps is None:
            pts = None
        else:
            flat = [v for p in kps for v in p] if isinstance(kps, list) and kps and all(
                isinstance(p, list) for p in kps) else kps
            if not isinstance(flat, list) or not all(_number(v) for v in flat):
                raise ExternalError(f"{where}: keypoints must be a list of numbers [x1, y1, c1, ...]")
            if len(flat) != 3 * k:
                raise ExternalError(f"{where}: {len(flat)} numbers for keypoints, but the data's skeleton has {k} "
                                    f"points of three numbers each ({listing(ev.skeleton.keypoints)})")
            pts = np.asarray(flat, np.float64).reshape(k, 3)
        if own[n]:
            ann = r["ann_id"]
            if isinstance(ann, list | dict) or ann not in known:
                raise ExternalError(f"{where}: the data has no annotation {str(ann)[:40]}")
            if ann in points:
                raise ExternalError(f"{where}: a second result for annotation {ann}")
            points[ann] = pts
            continue
        i = images.of(r)
        cat = r.get("category_id", ev.category)
        if cat != ev.category:
            raise ExternalError(f"{where}: category {cat} is not the keypoint category {ev.category} of the data")
        if not _number(r.get("score")):
            raise ExternalError(f"{where}: score is {str(r.get('score'))[:40]}, not a number")
        assert pts is not None
        flat_out = np.concatenate([pts[:, :2], np.ones((k, 1))], 1).reshape(-1).tolist()
        people.append({"image_id": i, "category_id": ev.category, "keypoints": flat_out, "score": float(r["score"])})
    if any(own):
        gone = [a for a in ev.instances if a not in points]
        if gone:
            raise ExternalError(f"{len(gone)} of {len(ev.instances)} labelled instances have no result: annotation "
                                f"{listing(gone)}. Write keypoints: null for one the model did not find")
        return {a: points[a] for a in ev.instances}, [], 0
    return None, people, images.check(ev.spec.allow_empty, EMPTY_HINT)

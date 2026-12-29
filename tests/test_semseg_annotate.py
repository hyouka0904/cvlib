"""Semantic segmentation in the annotation store: masks, pending predictions, readiness, snapshots, export /
import and pre-labelling."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from cvlib.annotate import AnnotationStore
from cvlib.annotate.formats import bundle_from_bytes, export, import_annotations
from cvlib.data.segmentation import read_mask

SEG_SMOKE = Path(__file__).resolve().parents[1] / "configs" / "recipes" / "resnet18_seg_synthetic_smoke.yaml"


def _bundle(data: Path, split: str = "train") -> dict[str, bytes]:
    """A mask export built from a synthetic_seg split (classes ids 1, 2, 5)."""
    info = json.loads((data / f"{split}.json").read_text())
    files = {"classes.json": json.dumps({"classes": info["categories"], "ignore_value": 0}).encode()}
    for im in info["images"]:
        files[f"masks/{Path(im['file_name']).stem}.png"] = (data / im["mask_file"]).read_bytes()
    return files


@pytest.fixture
def seg_project(tmp_path, synthetic_seg):
    store = AnnotationStore(tmp_path / "db.sqlite", tmp_path / "files")
    p = store.create_project("shapes", ["background", "square", "disc"], task="semantic_seg")
    ds = store.create_dataset(p["id"], "train")
    store.add_files(ds["id"], sorted((synthetic_seg / "images").glob("train_*.jpg")), root=synthetic_seg / "images")
    return store, p, ds


def test_masks_are_validated_and_counted(seg_project):
    store, p, ds = seg_project
    assert [lb["id"] for lb in p["labels"]] == [1, 2, 3] and p["task"] == "semantic_seg"
    it = store.list_items(ds["id"])["items"][0]
    h, w = it["height"], it["width"]
    with pytest.raises(ValueError, match="image is"):
        store.save_item_mask(it["id"], np.zeros((h + 1, w), np.uint8))
    with pytest.raises(ValueError, match=r"values \[7\]"):
        store.save_item_mask(it["id"], np.full((h, w), 7, np.uint8))
    with pytest.raises(ValueError, match="8-bit"):
        store.save_item_mask(it["id"], np.zeros((h, w), np.int32))
    with pytest.raises(ValueError, match="save class masks"):
        store.save_annotations(it["id"], [{"label_id": 1, "geometry": [0, 0, 4, 4]}])
    m = np.zeros((h, w), np.uint8)
    m[:5] = 1
    m[5:10, :10] = 3
    row = store.save_item_mask(it["id"], m)
    assert row["n_ann"] == 2 and row["status"] == "in_progress"
    assert np.array_equal(store.read_item_mask(it["id"]), m)
    assert store.read_item_mask(it["id"], "pending") is None
    with pytest.raises(ValueError, match="1..254"):
        store.update_project(p["id"], labels=p["labels"] + [{"id": 255, "name": "x"}])


def test_simultaneous_saves_of_one_mask_do_not_collide(seg_project):
    """Two saves of the same mask (two tabs, or a save racing a pre-label job) each write a temporary file of their
    own; they used to share one, so a save could fail or replace the mask with another save's half-written file."""
    import threading

    store, _, ds = seg_project
    it = store.list_items(ds["id"])["items"][0]
    h, w = it["height"], it["width"]
    errors: list[BaseException] = []

    def save(v: int) -> None:
        try:
            for _ in range(10):
                store.save_item_mask(it["id"], np.full((h, w), v, np.uint8))
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=save, args=(v,)) for v in (1, 2, 3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    mask = store.read_item_mask(it["id"])
    assert len(np.unique(mask)) == 1 and int(mask[0, 0]) in (1, 2, 3)  # one whole save won
    assert not list(store.mask_path(it["id"]).parent.glob("*.tmp.png"))


def test_pending_predictions_never_overwrite_confirmed_pixels(seg_project):
    store, _, ds = seg_project
    it = store.list_items(ds["id"])["items"][0]
    h, w = it["height"], it["width"]
    label = np.zeros((h, w), np.uint8)
    label[:, :10] = 1  # confirmed background on the left
    store.save_item_mask(it["id"], label)
    pred = np.full((h, w), 2, np.uint8)
    row = store.save_item_mask(it["id"], pred, layer="pending")
    pending = store.read_item_mask(it["id"], "pending")
    assert row["n_pending"] == 1 and (pending[:, :10] == 0).all() and (pending[:, 10:] == 2).all()
    label[:, 10:12] = 3  # a manual edit covers some pending pixels: they go away
    store.save_item_mask(it["id"], label)
    pending = store.read_item_mask(it["id"], "pending")
    assert (pending[:, 10:12] == 0).all() and (pending[:, 12:] == 2).all()
    assert store.resolve_mask_pending(ds["id"], accept=True) == 1
    merged = store.read_item_mask(it["id"])
    assert (merged[:, :10] == 1).all() and (merged[:, 10:12] == 3).all() and (merged[:, 12:] == 2).all()
    assert store.read_item_mask(it["id"], "pending") is None and store.get_item(it["id"])["n_pending"] == 0
    store.save_item_mask(it["id"], np.full((h, w), 0, np.uint8) + 0, layer="pending")
    assert store.get_item(it["id"])["n_pending"] == 0  # nothing left on unlabelled pixels


def test_readiness_snapshot_and_partial_images(seg_project, synthetic_seg):
    store, p, ds = seg_project
    res = import_annotations(store, ds["id"], "masks", _bundle(synthetic_seg), status="done")
    assert res["items"] == 18 and res["unmatched_count"] == 0
    items = store.list_items(ds["id"])["items"]
    st = store.stats(ds["id"])["segmentation"]["counts"]
    assert st["valid"] == 15 and st["all_ignore"] == 3  # every 6th synthetic mask is blank
    # a partly labelled image that is not done, and a removed class
    store.set_status([items[0]["id"]], "in_progress")
    st = store.stats(ds["id"])["segmentation"]["counts"]
    assert st["partial"] == 1 and st["valid"] == 14
    with pytest.raises(ValueError, match="no image is ready"):
        empty = store.create_dataset(p["id"], "empty")
        store.snapshot(empty["id"])
    snap = store.snapshot(ds["id"], val_fraction=0.25, seed=1)
    c = snap["counts"]
    assert c["task"] == "semantic_seg" and c["train"]["images"] + c["val"]["images"] == 14
    assert c["skipped"]["partial"] == 1 and c["skipped"]["all_ignore"] == 3
    three = store.snapshot(ds["id"], val_fraction=0.2, test_fraction=0.2)
    test = json.loads((Path(three["path"]) / "test.json").read_text())
    assert len(test["images"]) == 3 and all((Path(three["path"]) / im["mask_file"]).is_file() for im in test["images"])
    snap2 = store.snapshot(ds["id"], include_partial=True)
    assert snap2["counts"]["train"]["images"] + snap2["counts"]["val"]["images"] == 15
    train = json.loads((Path(snap["path"]) / "train.json").read_text())
    assert train["task"] == "semantic_seg" and [c["id"] for c in train["categories"]] == [1, 2, 3]
    im = train["images"][0]
    m = read_mask(Path(snap["path"]) / im["mask_file"], (im["height"], im["width"]))
    assert set(np.unique(m)) <= {0, 1, 2, 3}
    # removing "disc" makes its pixels invalid: counted, and written as unlabelled in snapshots
    store.update_project(p["id"], labels=[lb for lb in p["labels"] if lb["name"] != "disc"])
    full = store.stats(ds["id"])["segmentation"]
    assert full["counts"]["invalid"] > 0 and full["invalid_values"] == [3]
    snap3 = store.snapshot(ds["id"])
    for im in json.loads((Path(snap3["path"]) / "train.json").read_text())["images"]:
        assert 3 not in np.unique(read_mask(Path(snap3["path"]) / im["mask_file"]))
    assert "num_classes=2" in store.snapshot_overrides(snap3["id"])


def test_export_import_round_trip_keeps_pixels_and_maps_classes(seg_project, synthetic_seg, tmp_path):
    store, p, ds = seg_project
    import_annotations(store, ds["id"], "masks", _bundle(synthetic_seg), status="done")
    data, name = export(store, ds["id"], "masks", statuses=None)
    assert name == "masks.zip"
    files = bundle_from_bytes(data, name)
    info = json.loads(files["classes.json"])
    assert info["ignore_value"] == 0 and [c["name"] for c in info["classes"]] == ["background", "square", "disc"]
    first = store.list_items(ds["id"])["items"][0]
    png = files[f"masks/{Path(first['name']).with_suffix('.png').as_posix()}"]
    m = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    assert m.shape == (first["height"], first["width"]) and m.dtype == np.uint8
    assert np.array_equal(m, store.read_item_mask(first["id"]))
    prev = cv2.imdecode(np.frombuffer(files[f"color/{Path(first['name']).with_suffix('.png').as_posix()}"], np.uint8),
                        cv2.IMREAD_UNCHANGED)
    assert prev.ndim == 3  # the preview is a colour image, the training mask is not
    with pytest.raises(ValueError, match="format masks"):
        export(store, ds["id"], "coco")

    # into a project whose classes have other ids (and one more): mapped by name
    p2 = store.create_project("other", ["disc", "car", "square", "background"], task="semantic_seg")
    ds2 = store.create_dataset(p2["id"], "copy")
    store.add_files(ds2["id"], sorted((synthetic_seg / "images").glob("train_*.jpg")), root=synthetic_seg / "images")
    res = import_annotations(store, ds2["id"], "masks", files, status="in_progress")
    assert res["items"] == 18
    by = {c["name"]: c["id"] for c in store.get_project(p2["id"])["labels"]}
    it2 = store.find_item(ds2["id"], first["path"])
    m2 = store.read_item_mask(it2["id"])
    src = store.read_item_mask(first["id"])
    old = {c["name"]: c["id"] for c in p["labels"]}
    for n in ("background", "square", "disc"):
        assert np.array_equal(m2 == by[n], src == old[n])
    assert np.array_equal(m2 == 0, src == 0)

    # VOC-style 255 reads as unlabelled; colour, wrong size and unknown values are refused
    k = f"masks/{Path(first['name']).with_suffix('.png').as_posix()}"
    voc = m.copy()
    voc[:3] = 255
    ok, enc = cv2.imencode(".png", voc)
    import_annotations(store, ds2["id"], "masks", {**files, k: enc.tobytes()})
    assert (store.read_item_mask(it2["id"])[:3] == 0).all()
    for bad, msg in ((np.zeros((4, 4, 3), np.uint8), "one channel"), (np.zeros((4, 4), np.uint8), "mask is 4x4"),
                     (np.full(m.shape, 9, np.uint8), r"values \[9\]")):
        ok, enc = cv2.imencode(".png", bad)
        with pytest.raises(ValueError, match=msg):
            import_annotations(store, ds2["id"], "masks", {"classes.json": files["classes.json"], k: enc.tobytes()})
    with pytest.raises(ValueError, match="classes.json"):
        import_annotations(store, ds2["id"], "masks", {k: png})
    det = store.create_project("boxes", ["a"])
    dd = store.create_dataset(det["id"], "d")
    with pytest.raises(ValueError, match="projects of the task semantic_seg"):
        import_annotations(store, dd["id"], "masks", files)
    # the zip itself is a valid archive
    assert zipfile.is_zipfile(io.BytesIO(data))


def test_prelabel_keeps_confirmed_pixels_and_low_confidence_unlabelled(seg_project, seg_trained):
    from cvlib.annotate.prelabel import prelabel

    store, p, ds = seg_project
    work, _ = seg_trained
    items = store.list_items(ds["id"])["items"]
    a, b, done = items[0], items[1], items[2]
    h, w = a["height"], a["width"]
    manual = np.zeros((h, w), np.uint8)
    manual[:8] = 3  # a person painted "disc" over the top rows (whatever the model thinks)
    store.save_item_mask(a["id"], manual)
    store.save_item_mask(done["id"], np.ones((done["height"], done["width"]), np.uint8), status="done")
    res = first = prelabel(store, ds["id"], SEG_SMOKE, str(work / "best.pt"), conf=0.0, mode="all")
    assert res["task"] == "semantic_seg" and res["items"] == len(items) - 1  # the done image is left alone
    pa = store.read_item_mask(a["id"], "pending")
    assert (pa[:8] == 0).all() and (pa[8:] > 0).all()  # only unlabelled pixels get predictions
    assert np.array_equal(store.read_item_mask(a["id"]), manual)
    assert store.read_item_mask(done["id"], "pending") is None
    assert set(np.unique(pa)) <= {0, 1, 2, 3}  # model ids 1, 2, 5 mapped to the project's by name
    # rerun with a confidence floor: the pending mask is replaced, low pixels stay unlabelled
    res = prelabel(store, ds["id"], SEG_SMOKE, str(work / "best.pt"), conf=0.999, mode="all")
    pb = store.read_item_mask(b["id"], "pending")
    assert res["low_confidence_pixels"] > 0 and res["predicted_pixels"] < first["predicted_pixels"]
    assert pb is None or (pb == 0).any()
    assert np.array_equal(store.read_item_mask(a["id"]), manual)
    with pytest.raises(ValueError, match="error analysis"):
        prelabel(store, ds["id"], SEG_SMOKE, str(work / "best.pt"), mode="analyze")
    other = store.create_project("o", ["sky", "road"], task="semantic_seg")
    od = store.create_dataset(other["id"], "d")
    with pytest.raises(ValueError, match="segmenter's classes"):
        prelabel(store, od["id"], SEG_SMOKE, str(work / "best.pt"))


def test_cli_creates_imports_and_exports_mask_projects(tmp_path, synthetic_seg):
    from cvlib.cli.main import main

    db = str(tmp_path / "cli.db")
    zp = tmp_path / "in.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for name, data in _bundle(synthetic_seg).items():
            z.writestr(name, data)
    assert main(["annotate", "--db", db, "new", "shapes", "--task", "semantic_seg",
                 "--labels", "background", "square", "disc"]) == 0
    assert main(["annotate", "--db", db, "add-images", "1", str(synthetic_seg / "images")]) == 0
    assert main(["annotate", "--db", db, "import", "1", str(zp), "--format", "masks"]) in (0, None)
    out = tmp_path / "out.zip"
    assert main(["annotate", "--db", db, "export", "1", str(out), "--format", "masks"]) in (0, None)
    with zipfile.ZipFile(out) as z:
        info = json.loads(z.read("classes.json"))
        masks = [n for n in z.namelist() if n.startswith("masks/")]
    assert [c["name"] for c in info["classes"]] == ["background", "square", "disc"]
    assert [c["id"] for c in info["classes"]] == [1, 2, 3]  # ids 1, 2, 5 of the file were mapped by name
    assert masks and info["ignore_value"] == 0


def _png(m: np.ndarray, mode: str | None = None) -> bytes:
    """``m`` as a PNG through PIL (mode ``P`` gets a VOC-like palette)."""
    from PIL import Image

    im = Image.fromarray(m) if mode is None else Image.fromarray(m, mode)
    if im.mode == "P":
        im.putpalette([v for i in range(256) for v in ((i * 37) % 256, (i * 91) % 256, (i * 53) % 256)])
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_palette_and_grey_alpha_masks_read_as_class_ids(tmp_path):
    from PIL import Image

    from cvlib.data.segmentation import decode_mask

    m = np.zeros((6, 8), np.uint8)
    m[:2] = 2
    m[4:, 4:] = 255
    pal = _png(m, "P")
    assert Image.open(io.BytesIO(pal)).mode == "P"
    assert np.array_equal(decode_mask(pal), m)  # the palette indices, not the colours
    (tmp_path / "voc.png").write_bytes(pal)
    assert np.array_equal(read_mask(tmp_path / "voc.png", (6, 8)), m)
    la = np.dstack([m, np.full_like(m, 255)])
    assert np.array_equal(decode_mask(_png(la, "LA")), m)
    assert np.array_equal(decode_mask(_png(m.astype(np.uint16))), m)
    with pytest.raises(ValueError, match="one channel"):
        decode_mask(_png(np.dstack([m, m, m])))
    with pytest.raises(ValueError, match="does not fit"):
        decode_mask(_png(np.full((2, 2), 300, np.uint16)))
    with pytest.raises(ValueError, match="not an image"):
        decode_mask(b"not a png")
    with pytest.raises(FileNotFoundError):
        read_mask(tmp_path / "missing.png")


def test_import_takes_voc_palette_masks(seg_project, synthetic_seg):
    store, p, ds = seg_project
    files = _bundle(synthetic_seg)
    k = sorted(f for f in files if f.startswith("masks/"))[0]
    m = cv2.imdecode(np.frombuffer(files[k], np.uint8), cv2.IMREAD_UNCHANGED)
    voc = m.copy()
    voc[:2] = 255
    import_annotations(store, ds["id"], "masks", {**files, k: _png(voc, "P")}, status="done")
    it = next(i for i in store.list_items(ds["id"])["items"] if Path(i["name"]).stem == Path(k).stem)
    got = store.read_item_mask(it["id"])
    assert (got[:2] == 0).all() and np.array_equal(got[2:] > 0, m[2:] > 0)


def test_failed_import_writes_nothing(seg_project, synthetic_seg):
    store, p, ds = seg_project
    files = _bundle(synthetic_seg)
    info = json.loads(files["classes.json"])
    info["classes"].append({"id": 9, "name": "brand-new"})
    keys = sorted(f for f in files if f.startswith("masks/"))
    bad = {**files, "classes.json": json.dumps(info).encode(), keys[-1]: _png(np.zeros((3, 3), np.uint8))}
    with pytest.raises(ValueError, match="mask is 3x3"):
        import_annotations(store, ds["id"], "masks", bad, status="done")
    items = store.list_items(ds["id"])["items"]
    assert all(it["status"] != "done" for it in items)
    assert not any(store.mask_path(it["id"]).exists() for it in items)
    assert [lb["name"] for lb in store.get_project(p["id"])["labels"]] == ["background", "square", "disc"]


def test_import_refuses_class_id_255(seg_project, synthetic_seg):
    store, p, ds = seg_project
    files = _bundle(synthetic_seg)
    info = json.loads(files["classes.json"])
    info["classes"].append({"id": 255, "name": "void-as-class"})
    with pytest.raises(ValueError, match="outside 1..254"):
        import_annotations(store, ds["id"], "masks", {**files, "classes.json": json.dumps(info).encode()})
    assert len(store.get_project(p["id"])["labels"]) == 3


def test_a_new_class_never_takes_the_pixels_of_a_deleted_one(seg_project):
    store, p, ds = seg_project
    it, it2 = store.list_items(ds["id"])["items"][:2]
    m = np.zeros((it["height"], it["width"]), np.uint8)
    m[:4] = 3  # disc
    store.save_item_mask(it["id"], m)
    pend = np.zeros((it2["height"], it2["width"]), np.uint8)
    pend[:2] = 3
    store.save_item_mask(it2["id"], pend, layer="pending")
    keep = [lb for lb in p["labels"] if lb["name"] != "disc"]
    store.update_project(p["id"], labels=keep)
    labels = store.update_project(p["id"], labels=keep + [{"name": "car"}])["labels"]
    car = next(lb["id"] for lb in labels if lb["name"] == "car")
    assert car == 4  # not 3: the old disc pixels must not turn into cars
    hist = store.stats(ds["id"])["segmentation"]
    assert hist["counts"]["invalid"] >= 1


def test_accept_drops_pending_pixels_of_deleted_classes(seg_project):
    store, p, ds = seg_project
    it = store.list_items(ds["id"])["items"][0]
    h, w = it["height"], it["width"]
    pend = np.zeros((h, w), np.uint8)
    pend[:2] = 3  # disc, deleted below
    pend[2:4] = 2
    store.save_item_mask(it["id"], pend, layer="pending")
    store.update_project(p["id"], labels=[lb for lb in p["labels"] if lb["name"] != "disc"])
    assert store.resolve_mask_pending(ds["id"], accept=True) == 1
    got = store.read_item_mask(it["id"])
    assert (got[:2] == 0).all() and (got[2:4] == 2).all() and (got[4:] == 0).all()
    assert store.read_item_mask(it["id"], "pending") is None and store.get_item(it["id"])["n_pending"] == 0


def test_prelabel_skips_an_image_whose_size_changed(tmp_path, synthetic_seg, seg_trained):
    import shutil

    from cvlib.annotate.prelabel import prelabel

    store = AnnotationStore(tmp_path / "db.sqlite", tmp_path / "files")
    p = store.create_project("shapes", ["background", "square", "disc"], task="semantic_seg")
    ds = store.create_dataset(p["id"], "d")
    folder = tmp_path / "imgs"
    folder.mkdir()
    for f in sorted((synthetic_seg / "images").glob("train_*.jpg"))[:3]:
        shutil.copy(f, folder / f.name)
    store.add_files(ds["id"], sorted(folder.glob("*.jpg")), root=folder)
    first = store.list_items(ds["id"])["items"][0]
    cv2.imwrite(first["path"], np.zeros((first["height"] + 7, first["width"] + 3, 3), np.uint8))  # file replaced
    res = prelabel(store, ds["id"], SEG_SMOKE, str(seg_trained[0] / "best.pt"), conf=0.0)
    assert res["items"] == 2 and res["size_changed"] == 1
    assert store.read_item_mask(first["id"], "pending") is None


def test_masks_of_an_unreadable_image_are_refused(tmp_path):
    store = AnnotationStore(tmp_path / "db.sqlite", tmp_path / "files")
    p = store.create_project("s", ["a", "b"], task="semantic_seg")
    ds = store.create_dataset(p["id"], "d")
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    store.add_files(ds["id"], [tmp_path / "broken.jpg"], root=tmp_path)
    it = store.list_items(ds["id"])["items"][0]
    assert (it["width"], it["height"]) == (0, 0)
    with pytest.raises(ValueError, match="cannot read the image"):
        store.save_item_mask(it["id"], np.zeros((0, 0), np.uint8))


def test_masks_go_with_their_dataset(seg_project):
    store, p, ds = seg_project
    it = store.list_items(ds["id"])["items"][0]
    store.save_item_mask(it["id"], np.ones((it["height"], it["width"]), np.uint8))
    path = store.mask_path(it["id"])
    assert path.is_file()
    store.delete_dataset(ds["id"])
    assert not path.exists()  # SQLite may give the item's id to a new image

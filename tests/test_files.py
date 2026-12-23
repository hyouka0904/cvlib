"""Files replaced while they are read. Windows refuses both sides for a moment; simulated here, so it runs anywhere."""

import io
import os
import threading
from pathlib import Path

import numpy as np
import pytest

from cvlib.core.files import read_file, remove_file, replace_file, retry_busy


def _busy(monkeypatch, owner, name, times):
    """``owner.name`` raises ``PermissionError`` for its first ``times`` calls."""
    real, calls = getattr(owner, name), []

    def fn(*a, **kw):
        calls.append(a)
        if len(calls) <= times:
            raise PermissionError(13, "in use")
        return real(*a, **kw)

    monkeypatch.setattr(owner, name, fn)
    return calls


def test_a_busy_file_is_tried_again(tmp_path, monkeypatch):
    src, dst = tmp_path / "a", tmp_path / "b"
    src.write_bytes(b"new")
    dst.write_bytes(b"old")
    with monkeypatch.context() as m:
        _busy(m, os, "replace", 2)
        replace_file(src, dst)
    with monkeypatch.context() as m:
        _busy(m, Path, "read_bytes", 2)
        assert read_file(dst) == b"new"
    with monkeypatch.context() as m:
        _busy(m, Path, "unlink", 2)
        remove_file(dst)
    assert not dst.exists()
    remove_file(dst)  # nothing there: fine


def test_a_file_that_stays_busy_is_an_error():
    def never():
        raise PermissionError(13, "in use")

    with pytest.raises(PermissionError):
        retry_busy(never, timeout=0.05)


def test_reading_a_mask_that_is_being_replaced(tmp_path, monkeypatch):
    """It was reported as 'not an image', so a save next to another save failed on Windows."""
    from cvlib.data.segmentation import read_mask, write_mask

    mask = np.full((4, 6), 2, np.uint8)
    write_mask(tmp_path / "1.png", mask)
    real, calls = io.open, []

    def busy(file, *a, **kw):
        if str(file).endswith("1.png"):
            calls.append(file)
            if len(calls) == 1:
                raise PermissionError(13, "in use")
        return real(file, *a, **kw)

    monkeypatch.setattr(io, "open", busy)  # pathlib
    monkeypatch.setattr("builtins.open", busy)  # Pillow
    assert np.array_equal(read_mask(tmp_path / "1.png", (4, 6)), mask)


def test_training_survives_a_reader_of_its_checkpoint(tmp_path, monkeypatch):
    """best.pt is read by the GUI's inference and by queued jobs while the training still rewrites it."""
    import torch

    from cvlib.engine.base import BaseTrainer

    t = BaseTrainer.__new__(BaseTrainer)
    t.work_dir = tmp_path
    monkeypatch.setattr(BaseTrainer, "checkpoint_state", lambda self: {"epoch": 3})
    (tmp_path / "best.pt").write_bytes(b"old")
    _busy(monkeypatch, os, "replace", 2)
    t.save_checkpoint("best.pt")
    assert torch.load(tmp_path / "best.pt", weights_only=True) == {"epoch": 3}


def test_a_busy_hash_cache_does_not_stop_a_run(tmp_path, monkeypatch):
    from cvlib.engine import predictor
    from cvlib.weights.download import sha256sum

    monkeypatch.setenv("CVLIB_HOME", str(tmp_path))
    f = tmp_path / "w.pt"
    f.write_bytes(b"weights")
    monkeypatch.setattr(predictor, "replace_file", lambda *a: (_ for _ in ()).throw(PermissionError(13, "in use")))
    assert predictor.file_sha256(f) == sha256sum(f)
    assert not list((tmp_path / "cache").glob("*.tmp"))


def test_label_and_pending_saves_at_the_same_time_stay_consistent(tmp_path):
    """A label save and a pre-label save each read the other's layer: without a lock a confirmed pixel could keep a
    prediction, and the item's counters could describe a file that was already replaced."""
    from cvlib.annotate import AnnotationStore
    from cvlib.imageio import imwrite

    store = AnnotationStore(tmp_path / "a.db", tmp_path / "files")
    p = store.create_project("m", ["a", "b"], task="semantic_seg")
    ds = store.create_dataset(p["id"], "d")
    imwrite(tmp_path / "x.png", np.zeros((16, 16, 3), np.uint8))
    store.add_files(ds["id"], [tmp_path / "x.png"])
    item = store.list_items(ds["id"])["items"][0]["id"]
    errors = []

    def save(layer):
        try:
            for k in range(25):
                m = np.zeros((16, 16), np.uint8)
                m[: k % 16] = 1
                store.save_item_mask(item, m if layer == "label" else np.full((16, 16), 2, np.uint8), layer)
                if layer == "pending" and k % 5 == 0:
                    store.resolve_mask_pending(ds["id"], accept=False)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=save, args=(x,)) for x in ("label", "pending", "label")]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors, errors
    label, pending = store.read_item_mask(item), store.read_item_mask(item, "pending")
    row = store.get_item(item)
    assert row["n_ann"] == len(set(np.unique(label)) - {0})
    assert row["n_pending"] == int(pending is not None)
    if pending is not None:
        assert not pending[label > 0].any()


def test_a_folder_in_use_is_removed_when_it_is_free(tmp_path, monkeypatch):
    from cvlib.core import files

    (tmp_path / "d" / "e").mkdir(parents=True)
    files.remove_dir(tmp_path / "none")
    real, left = files.shutil.rmtree, [2]

    def busy(path):
        if left[0]:
            left[0] -= 1
            raise PermissionError(13, "in use")
        real(path)

    monkeypatch.setattr(files.shutil, "rmtree", busy)
    monkeypatch.setattr(files.sys, "platform", "win32")
    files.remove_dir(tmp_path / "d")
    assert not (tmp_path / "d").exists() and left == [0]
    (tmp_path / "d").mkdir()
    left[0] = 99
    with pytest.raises(PermissionError):
        files.remove_dir(tmp_path / "d", timeout=0.3)

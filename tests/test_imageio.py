"""Image files through bytes: any path characters (Windows CI checks the non-ASCII names), same results as cv2."""

from __future__ import annotations

import threading

import cv2
import numpy as np

from cvlib.imageio import imread, imwrite, imwrite_atomic


def test_round_trip_with_non_ascii_names_equals_cv2(tmp_path):
    img = np.random.default_rng(0).integers(0, 255, (12, 20, 3), dtype=np.uint8)
    folder = tmp_path / "使用者 Zoë"
    folder.mkdir()
    for name in ("影像.png", "café.jpg"):
        p = folder / name
        assert imwrite(p, img)
        back = imread(p)
        assert back is not None and back.shape == img.shape
        ascii_copy = tmp_path / f"copy{p.suffix}"
        ascii_copy.write_bytes(p.read_bytes())
        assert np.array_equal(back, cv2.imread(str(ascii_copy)))  # same decoder, same pixels
        assert np.array_equal(imread(p, cv2.IMREAD_GRAYSCALE), cv2.imread(str(ascii_copy), cv2.IMREAD_GRAYSCALE))
    assert np.array_equal(imread(folder / "影像.png"), img)  # PNG is lossless


def test_failures_are_reported_like_cv2(tmp_path):
    assert imread(tmp_path / "missing.png") is None
    (tmp_path / "empty.png").write_bytes(b"")
    assert imread(tmp_path / "empty.png") is None
    (tmp_path / "text.png").write_bytes(b"not an image")
    assert imread(tmp_path / "text.png") is None
    img = np.zeros((4, 4, 3), np.uint8)
    assert not imwrite(tmp_path / "no" / "such" / "dir.png", img)
    assert not imwrite(tmp_path / "x.unknownext", img)


def test_concurrent_writers_of_one_cache_file(tmp_path):
    """Two requests for the same thumbnail used to share one temporary file: one of them failed."""
    dest = tmp_path / "thumb.jpg"
    img = np.full((64, 64, 3), 128, np.uint8)
    results: list[bool] = []
    threads = [threading.Thread(target=lambda: results.extend(imwrite_atomic(dest, img) for _ in range(20)))
               for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(results) and len(results) == 80
    assert imread(dest) is not None and [p.name for p in tmp_path.iterdir()] == ["thumb.jpg"]

import urllib.error

import pytest

from cvlib.weights import download


def test_no_internet_says_which_file_goes_where(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(download.urllib.request, "urlopen", refuse)
    with pytest.raises(ConnectionError) as e:
        download.fetch("yolox_s", tmp_path)
    for part in ("yolox_s", download.SOURCES["yolox_s"].url, "no route to host", str(tmp_path)):
        assert part in str(e.value)
    assert not list(tmp_path.iterdir())

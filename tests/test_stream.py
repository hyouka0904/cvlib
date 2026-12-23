"""Live pictures: newest-frame reading, the worker, the API and ``cvlib stream``."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from cvlib import stream
from cvlib.cli.main import main
from cvlib.stream import FrameSource, LiveStream, StreamManager, VideoRecorder, hide_password, source_kind
from cvlib.viz import video_writer

RECIPES = Path(__file__).resolve().parents[1] / "configs" / "recipes"
SMOKE = "yolox_synthetic_smoke.yaml"


@pytest.fixture
def clip(tmp_path) -> Path:
    """One second of 30 pictures that get brighter."""
    p = tmp_path / "clip.mp4"
    w = video_writer(p, 30.0, (64, 48))
    for i in range(30):
        w.write(np.full((48, 64, 3), 8 * i, np.uint8))
    w.release()
    return p


def wait(check, seconds: float = 10) -> None:
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_kinds_of_sources():
    assert [source_kind(s) for s in ("0", "/dev/video2", "rtsp://cam/1", "HTTP://x/y.mjpg", "a.mp4", "C:\\v.mp4")] == [
        "camera", "camera", "url", "url", "file", "file"]
    assert hide_password("rtsp://me:secret@10.0.0.2/live") == "rtsp://me:***@10.0.0.2/live"
    assert hide_password("rtsp://10.0.0.2:554/a@b") == "rtsp://10.0.0.2:554/a@b"


def test_slow_model_skips_pictures_and_stays_current(clip):
    seen: list[int] = []

    def render(image):
        time.sleep(0.12)
        return image, {"mean": float(image.mean())}

    s = LiveStream(str(clip), lambda: render, on_result=lambda n, at, im, r: seen.append(n)).start()
    s.join(15)
    st = s.status()
    assert st["state"] == "ended" and st["error"] is None and seen == sorted(set(seen)) and seen[-1] == 30
    assert 4 <= st["frames"] <= 12 and st["skipped"] == 30 - seen[0] + 1 - st["frames"]
    assert st["latency_ms"]["mean"] < 300 and st["model_ms"] >= 110 and (st["width"], st["height"]) == (64, 48)
    assert cv2.imdecode(np.frombuffer(s.jpeg[1], np.uint8), 1).shape == (48, 64, 3)


def test_file_plays_at_its_own_speed_and_loops(clip):
    t0 = time.monotonic()
    s = LiveStream(str(clip), lambda: lambda im: (im, {})).start()
    s.join(15)
    assert 0.8 < time.monotonic() - t0 < 5 and s.state == "ended"
    s = LiveStream(str(clip), lambda: lambda im: (im, {}), loop=True).start()
    wait(lambda: s.source.count > 35)
    s.stop()
    s.join(10)
    assert s.state == "stopped" and not s.source.is_alive()


def test_errors_end_the_stream(clip, tmp_path):
    def broken(image):
        raise RuntimeError("no memory")

    s = LiveStream(str(clip), lambda: broken).start()
    s.join(10)
    assert (s.state, s.error) == ("failed", "no memory")
    (tmp_path / "no.mp4").write_text("text")
    s = LiveStream(str(tmp_path / "no.mp4"), lambda: lambda im: (im, {})).start()
    s.join(10)
    assert s.state == "failed" and "cannot read no.mp4" in s.error


def test_lost_camera_is_opened_again(monkeypatch):
    class Camera:
        opened = 0

        def __init__(self, *a):
            Camera.opened += 1
            self.left = 3 if Camera.opened in (1, 3) else 0

        def isOpened(self):  # noqa: N802
            return self.left > 0

        def get(self, _):
            return 0.0

        def read(self):
            self.left -= 1
            return self.left >= 0, np.zeros((4, 4, 3), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(stream.cv2, "VideoCapture", Camera)
    src = FrameSource("0", retries=2, retry_wait=0.01)
    src.start()
    src.join(10)
    assert src.count == 6 and Camera.opened == 5 and "no picture from 0" in src.error and src.fps == 30


def test_manager_limits_and_removes(clip):
    m = StreamManager(limit=1)
    a = m.start(lambda: LiveStream(str(clip), lambda: lambda im: (im, {}), loop=True))
    with pytest.raises(ValueError, match="stop one first"):
        m.start(lambda: LiveStream(str(clip), lambda: lambda im: (im, {})))
    a.stop()
    b = m.start(lambda: LiveStream(str(clip), lambda: lambda im: (im, {}), loop=True))
    assert {s.id for s in m.list()} == {a.id, b.id}
    m.remove(b.id)
    m.remove(b.id)
    assert b.state == "stopped" and [s.id for s in m.list()] == [a.id]


def test_recording_keeps_the_time_of_the_source(tmp_path):
    v = VideoRecorder(tmp_path / "o.mp4", 10)
    for at, value in ((5.0, 10), (5.5, 120), (6.0, 240)):
        v.add(at, np.full((48, 64, 3), value, np.uint8))
    v.close()
    cap = cv2.VideoCapture(str(tmp_path / "o.mp4"))
    got = []
    while (r := cap.read())[0]:
        got.append(int(r[1].mean()))
    assert len(got) == 11 and abs(got[4] - 10) < 8 and abs(got[5] - 120) < 8 and abs(got[10] - 240) < 8
    VideoRecorder(tmp_path / "none.mp4").close()


def test_stream_command(clip, tmp_path, capsys):
    out, save = tmp_path / "o" / "out.mp4", tmp_path / "s" / "out.jsonl"
    assert main(["stream", str(clip), str(RECIPES / SMOKE), "--device", "cpu", "--frames", "2", "--loop",
                 "--output", str(out), "--save", str(save)]) == 0
    st = json.loads(capsys.readouterr().out)
    rows = [json.loads(x) for x in save.read_text().splitlines()]
    assert st["state"] == "stopped" and st["frames"] == 2 == len(rows) and out.stat().st_size > 0
    assert rows[0]["time"] == 0 and isinstance(rows[0]["detections"], list)
    assert main(["stream", str(tmp_path / "gone.mp4"), str(RECIPES / SMOKE)]) == 2
    assert main(["stream", str(clip), str(RECIPES / "stcn_synthetic_smoke.yaml"), "--device", "cpu"]) == 2
    assert "whole video" in capsys.readouterr().err


def test_stream_api(clip, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from cvlib.scheduler.scheduler import SchedulerConfig
    from cvlib.server import ServerConfig, create_app

    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    cfg = ServerConfig(db=str(tmp_path / "s.db"), scheduler=SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"),
                       run_scheduler=False, static_dir=tmp_path / "no-gui", infer_device="cpu")
    body = {"source": str(clip), "recipe": f"builtin/recipes/{SMOKE}"}
    with TestClient(create_app(cfg)) as c:
        assert c.get("/api/streams").json() == []
        assert c.post("/api/streams", json={**body, "source": "/no/file.mp4"}).status_code == 422
        assert c.post("/api/streams", json={**body, "recipe": "builtin/recipes/no.yaml"}).status_code == 404
        r = c.post("/api/streams", json=body)
        assert r.status_code == 201
        url = f"/api/streams/{r.json()['id']}"
        video = c.get(f"{url}/video")  # ends with the file
        assert video.headers["content-type"].startswith("multipart/x-mixed-replace")
        parts = video.content.split(b"--frame\r\n")[1:]
        assert parts and video.content.endswith(b"--frame--\r\n")
        head, data = parts[-1].split(b"\r\n\r\n", 1)
        assert cv2.imdecode(np.frombuffer(data, np.uint8), 1).shape == (48, 64, 3)
        st = c.get(url).json()
        assert st["state"] == "ended" and st["result"]["detections"] is not None and st["recipe"] == body["recipe"]
        assert c.get(f"{url}/picture").headers["content-type"] == "image/jpeg"
        two = c.post("/api/streams", json={**body, "loop": True}).json()["id"]
        assert c.post(f"/api/streams/{two}/stop").json()["state"] == "stopped"
        assert c.delete(url).status_code == 204 and c.get(url).status_code == 404
        bad = c.post("/api/streams", json={**body, "weights": "no_weights.pt"}).json()["id"]
        wait(lambda: c.get(f"/api/streams/{bad}").json()["state"] == "failed")
        assert "no_weights.pt" in c.get(f"/api/streams/{bad}").json()["error"]
        c.post("/api/streams", json={**body, "loop": True})  # the server ends it when it closes


@pytest.mark.parametrize("name", ["raft_synthetic_smoke", "midas_small_synthetic_smoke",
                                  "panoptic_deeplab_synthetic_smoke"])
def test_kits_render_live_pictures(name):
    from cvlib.server.inference import InferenceService

    render = InferenceService("cpu").renderer(RECIPES / f"{name}.yaml", None, 0.3, ["pretrained=null"])
    for _ in range(2):
        image, result = render(np.random.default_rng(0).integers(0, 255, (96, 128, 3), np.uint8))
        assert image.ndim == 3 and json.dumps(result)


def test_a_file_as_pictures(clip, tmp_path):
    start = time.monotonic()
    parts = list(stream.play(clip))
    assert 0.8 < time.monotonic() - start < 5 and parts[-1] == b"--frame--\r\n"
    assert 3 <= len(parts) <= 31 and all(p.startswith(b"--frame\r\nContent-Type: image/jpeg") for p in parts[:-1])
    first = cv2.imdecode(np.frombuffer(parts[0].split(b"\r\n\r\n", 1)[1], np.uint8), cv2.IMREAD_COLOR)
    assert first.shape == (48, 64, 3)
    (tmp_path / "bad.mp4").write_bytes(b"no video")
    with pytest.raises(ValueError, match=r"bad\.mp4"):
        stream.play(tmp_path / "bad.mp4")

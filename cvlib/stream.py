"""A model on a live picture: a camera, a network stream or a video file played at its own speed.

One thread reads the source and keeps only the newest frame; a second one runs the model on it. A model slower than the
source skips frames instead of falling behind, so the delay stays near one model run."""

from __future__ import annotations

import re
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np

URL = re.compile(r"^(rtsps?|rtmp|https?|udp|tcp)://", re.I)
VIEW_SIDE = 1280  # longest side of the pictures sent to viewers


def source_kind(source: str) -> str:
    """``camera`` (a number, or a Linux device), ``url`` or ``file``."""
    s = str(source).strip()
    if s.isascii() and s.isdigit() or s.startswith("/dev/video"):
        return "camera"
    return "url" if URL.match(s) else "file"


def hide_password(source: str) -> str:
    """The source without the password an address may hold."""
    return re.sub(r"(://[^/@:]*):[^/@]*@", r"\1:***@", str(source))


class FrameSource(threading.Thread):
    """Reads ``source`` and offers its newest frame. A lost camera or address is opened again up to ``retries`` times in
    a row; a file ends, or starts over with ``loop``."""

    def __init__(self, source: str, loop: bool = False, retries: int = 5, retry_wait: float = 2.0) -> None:
        super().__init__(name="cvlib-stream-source", daemon=True)
        self.source, self.kind = str(source).strip(), source_kind(source)
        self.loop, self.retries, self.retry_wait = loop, retries, retry_wait
        self.fps = 0.0
        self.count = 0  # frames read
        self.error: str | None = None
        self.ended = False
        self._new = threading.Condition()
        self._frame: tuple[int, float, np.ndarray] | None = None
        self._stop_event = threading.Event()

    def _open(self) -> cv2.VideoCapture | None:
        if self.kind == "camera":
            cap = cv2.VideoCapture(int(self.source) if self.source.isdigit() else self.source)
        elif self.kind == "url":  # an address that does not answer must not hold the thread for ever
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000])
        else:
            cap = cv2.VideoCapture(self.source)
        if cap.isOpened():
            return cap
        cap.release()
        return None

    def run(self) -> None:
        try:
            self._run()
        except Exception as e:  # noqa: BLE001  (reported by whoever waits for frames)
            self.error = f"{type(e).__name__}: {e}"
        with self._new:
            self.ended = True
            self._new.notify_all()

    def _run(self) -> None:
        failures = 0
        while not self._stop_event.is_set():
            cap = self._open()
            got = 0
            if cap is not None:
                fps = cap.get(cv2.CAP_PROP_FPS)
                self.fps = float(fps) if 1 <= fps <= 1000 else 30.0
                got = self._read(cap)
                cap.release()
            if self._stop_event.is_set():
                return
            if self.kind == "file":
                if not got:
                    self.error = f"cannot read {Path(self.source).name}"
                if not got or not self.loop:
                    return
                continue
            failures = 1 if got else failures + 1
            if failures > self.retries:
                self.error = f"no picture from {hide_password(self.source)}"
                return
            self._stop_event.wait(self.retry_wait)

    def _read(self, cap: cv2.VideoCapture) -> int:
        n, start = 0, time.monotonic()
        while not self._stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            if self.kind == "file":  # play at the file's own speed
                wait = start + n / self.fps - time.monotonic()
                if wait > 0 and self._stop_event.wait(wait):
                    break
            n += 1
            with self._new:
                self.count += 1
                self._frame = (self.count, time.monotonic(), frame)
                self._new.notify_all()
        return n

    def newest(self, after: int, timeout: float = 0.5) -> tuple[int, float, np.ndarray] | None:
        """``(number, time it was read, picture)`` of the newest frame once it is later than number ``after``."""
        with self._new:
            self._new.wait_for(lambda: self.ended or (self._frame is not None and self._frame[0] > after), timeout)
            return self._frame if self._frame is not None and self._frame[0] > after else None

    def stop(self) -> None:
        self._stop_event.set()


class LiveStream:
    """Runs ``render`` (picture -> annotated picture and result) on the newest frame of a source until it ends.

    ``make`` builds ``render`` in the worker thread, because loading a model takes a while."""

    def __init__(self, source: str, make: Callable[[], Callable[[np.ndarray], tuple[np.ndarray, dict[str, Any]]]],
                 info: dict[str, Any] | None = None, loop: bool = False,
                 on_result: Callable[[int, float, np.ndarray, dict[str, Any]], None] | None = None,
                 encode: bool = True, **source_options: Any) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.info, self.make, self.on_result, self.encode = info or {}, make, on_result, encode
        self.source = FrameSource(source, loop, **source_options)
        self.state = "starting"  # starting | running | ended | failed | stopped
        self.error: str | None = None
        self.created = time.time()
        self.frames = 0
        self.first_read = 0  # frames the source had read before the model was ready
        self.size: tuple[int, int] | None = None
        self.result: dict[str, Any] | None = None
        self.jpeg: tuple[int, bytes] | None = None
        self._last = 0
        self._done: deque[tuple[float, float, float]] = deque(maxlen=120)  # finished at, delay, model time
        self._stop = threading.Event()
        self._over = threading.Event()  # the last picture is done; the source may still be closing
        self._thread = threading.Thread(target=self._run, name="cvlib-stream", daemon=True)

    def start(self) -> LiveStream:
        self._thread.start()
        return self

    @property
    def active(self) -> bool:
        return self.state in ("starting", "running")

    def _run(self) -> None:
        try:
            render = self.make()
            if self._stop.is_set():
                self.state = "stopped"
                return
            self.source.start()
            while not self._stop.is_set():
                item = self.source.newest(self._last)
                if item is None:
                    if self.source.ended:
                        break
                    continue
                n, read_at, frame = item
                t0 = time.monotonic()
                image, result = render(frame)
                t1 = time.monotonic()
                if self.encode:
                    self.jpeg = (n, self._jpeg(image))
                if self.frames == 0:
                    self.first_read, self.state = n - 1, "running"
                self._last, self.result, self.size = n, result, (frame.shape[1], frame.shape[0])
                self.frames += 1
                self._done.append((time.monotonic(), time.monotonic() - read_at, t1 - t0))
                if self.on_result:
                    self.on_result(n, read_at, image, result)
            if self._stop.is_set():
                self.state = "stopped"
            elif self.source.error:
                self.state, self.error = "failed", self.source.error
            else:
                self.state = "ended"
        except Exception as e:  # noqa: BLE001  (shown to the user; the server goes on)
            self.state, self.error = "failed", str(e) or type(e).__name__
        finally:
            self.source.stop()
            self._over.set()
            if self.source.ident:  # a thread inside OpenCV when Python ends would abort the process
                self.source.join(12)

    @staticmethod
    def _jpeg(image: np.ndarray) -> bytes:
        f = VIEW_SIDE / max(image.shape[:2])
        if f < 1:
            image = cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise RuntimeError("cannot encode the picture")
        return buf.tobytes()

    def stop(self, timeout: float | None = 10.0) -> None:
        """End it, and wait for the picture in work (``timeout`` 0: do not wait)."""
        self._stop.set()
        self.source.stop()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._over.wait(timeout)

    def join(self, timeout: float | None = None) -> None:
        """Wait until it has ended and its source is closed."""
        self._thread.join(timeout)

    def status(self) -> dict[str, Any]:
        done = list(self._done)
        out: dict[str, Any] = {
            "id": self.id, "source": hide_password(self.source.source), "kind": self.source.kind, "state": self.state,
            "error": self.error, "created": self.created, "frames": self.frames,
            "skipped": max(self._last - self.first_read - self.frames, 0), "source_fps": round(self.source.fps, 2),
            "width": self.size[0] if self.size else None, "height": self.size[1] if self.size else None, **self.info}
        if len(done) > 1 and done[-1][0] > done[0][0]:
            out["fps"] = round((len(done) - 1) / (done[-1][0] - done[0][0]), 2)
        if done:
            delay = np.asarray([d[1] for d in done]) * 1000
            out["latency_ms"] = {"mean": round(float(delay.mean()), 1),
                                 "p95": round(float(np.percentile(delay, 95)), 1)}
            out["model_ms"] = round(float(np.mean([d[2] for d in done])) * 1000, 1)
        return out


def play(path: Path) -> Iterator[bytes]:
    """A video file as the parts of a Motion JPEG answer (boundary ``frame``), at the speed of the video. A slow
    viewer gets fewer pictures. ``ValueError`` when it cannot be read."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 0 < fps <= 240 else 25.0
    ok, image = cap.read()
    if not ok:
        cap.release()
        raise ValueError(f"{path.name} cannot be read as a video")

    def parts() -> Iterator[bytes]:
        ok, picture, n, start = True, image, 0, time.monotonic()
        try:
            while ok:
                late = time.monotonic() - start - n / fps
                if late < 0:
                    time.sleep(-late)
                if late <= 0.2 or n % 10 == 0:
                    good, buf = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if good:
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                ok, picture = cap.read()
                n += 1
            yield b"--frame--\r\n"
        finally:
            cap.release()

    return parts()


class StreamManager:
    """The live streams of the server. A finished one stays listed until it is removed."""

    def __init__(self, limit: int = 4) -> None:
        self.limit = limit
        self._streams: dict[str, LiveStream] = {}
        self._lock = threading.Lock()

    def start(self, make: Callable[[], LiveStream]) -> LiveStream:
        with self._lock:
            running = [s for s in self._streams.values() if s.active]
            if len(running) >= self.limit:
                raise ValueError(f"{len(running)} streams are running already: stop one first")
            finished = [k for k, s in self._streams.items() if not s.active]
            for k in finished[:max(0, len(finished) - 20)]:
                del self._streams[k]
            s = make()
            self._streams[s.id] = s
        return s.start()

    def get(self, id_: str) -> LiveStream:
        return self._streams[id_]

    def list(self) -> list[LiveStream]:
        with self._lock:
            return sorted(self._streams.values(), key=lambda s: -s.created)

    def remove(self, id_: str) -> None:
        with self._lock:
            s = self._streams.pop(id_, None)
        if s:
            s.stop()

    def stop_all(self) -> None:
        """Tell every stream to end, without waiting."""
        for s in self._streams.copy().values():
            s.stop(0)

    def close(self) -> None:
        self.stop_all()
        for s in self.list():
            s.join(12)


class VideoRecorder:
    """Writes annotated frames so that the video keeps the time of the source: a frame stays until the next one."""

    def __init__(self, path: str | Path, fps: float = 25.0) -> None:
        self.path, self.fps = Path(path), fps
        self._writer: Any = None
        self._start = 0.0
        self._written = 0
        self._last: np.ndarray | None = None

    def add(self, at: float, image: np.ndarray) -> None:
        from cvlib.viz import video_writer

        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._writer, self._start = video_writer(self.path, self.fps, (image.shape[1], image.shape[0])), at
            self._shape = image.shape
        elif image.shape != self._shape:  # the camera changed its resolution
            image = cv2.resize(image, (self._shape[1], self._shape[0]))
        due = int((at - self._start) * self.fps)
        while self._last is not None and self._written < due:
            self._writer.write(self._last)
            self._written += 1
        self._last = image

    def close(self) -> None:
        if self._writer is not None:
            if self._last is not None:
                self._writer.write(self._last)
            self._writer.release()

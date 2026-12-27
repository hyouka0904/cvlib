# Live streams

Runs a model on a camera, a network stream or a video file while it plays, with the annotated picture in the browser.

| File | Role |
|---|---|
| [`cvlib/stream.py`](../../../cvlib/stream.py) | `FrameSource`, `LiveStream`, `StreamManager`, `VideoRecorder` |
| [`cvlib/engine/inference.py`](../../../cvlib/engine/inference.py) | `InferenceService.renderer`: picture → annotated picture and result |
| [`web/src/pages/Live.tsx`](../../../web/src/pages/Live.tsx) | The **Live** page |

## How it works

One thread reads the source and keeps only the newest frame; a second one runs the model on it. A model that is slower than
the source skips frames, so the delay stays near one model run and never grows. The delay (`latency_ms`) runs from the
moment a frame was read to the moment its annotated picture is ready; it does not include the delay inside a camera or on
the network.

| Source | Written as | When it stops |
|---|---|---|
| Camera | a number (`0`), or `/dev/video0` on Linux | Opened again, up to five times in a row |
| Network stream | `rtsp://`, `rtmp://`, `http://`, `https://`, `udp://`, `tcp://` | The same |
| Video file | a path; played at its own speed | Ends, or starts over with `loop` |

The camera is one of the **server**, not of the device that shows the browser. Passwords in addresses are hidden in the
status. Every model that reads single pictures works, and optical flow, which compares a picture with the one before. A
keypoint model takes the whole picture as one instance. Models that need a whole video (video classification, video object
segmentation) or pose tracks are refused; tracking and actions run in [pipelines](pipelines.md).

## Command line

```bash
cvlib stream 0 configs/recipes/dfine_s_coco.yaml --weights dfine_s --seconds 30 --output live.mp4 --save live.jsonl
```

`--output` keeps the time of the source: a picture stays until the next one. `--save` writes one JSON object per processed
picture. `--frames` stops after a number of pictures, `--loop` repeats a file. The last output is the status as JSON.

## API

| Route | Effect |
|---|---|
| `POST /api/streams` | `{source, recipe, weights, conf, overrides, loop}` → status; at most four run at once (409) |
| `GET /api/streams`, `GET /api/streams/{id}` | Status; the second one with the newest `result` |
| `GET /api/streams/{id}/video` | Motion JPEG for an `<img>`; pictures are at most 1280 pixels wide or high |
| `GET /api/streams/{id}/picture` | The newest picture |
| `POST /api/streams/{id}/stop`, `DELETE /api/streams/{id}` | Stop; stop and forget |

A status holds `state` (`starting`, `running`, `ended`, `failed`, `stopped`), `error`, `frames`, `skipped`, `source_fps`,
`fps`, `latency_ms` (`mean`, `p95`) and `model_ms`; the last three cover the last 120 pictures. Streams run inside the
server and end with it. Whoever has the [server's key](server-and-gui.md) can open its cameras.

## Tests

[`tests/test_stream.py`](../../../tests/test_stream.py) covers files, a simulated camera that fails and returns, the API and the
command; a browser test watches a file. No physical camera or RTSP server was available for testing.

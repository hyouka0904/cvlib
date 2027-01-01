# Server and web GUI

A FastAPI server with the REST API under `/api`, live updates on `/api/ws`, and the React GUI served at `/`.

## Purpose and scope

- One process for the GUI: the API, the [scheduler](scheduler.md) loop in a background thread, and image
  inference. Jobs are separate processes, so restarting the server does not stop them.
- The GUI covers the whole workflow: data and annotation, models and the graph editor, experiments and
  comparison, inference, pipelines and tracking, in English and Traditional Chinese.
- Status: **single user**. Every request needs the key of the server ([below](#access)); `current_user` is a hook (user id 1)
  kept for future multi-user support.

## Source

| File | Role |
|---|---|
| [`cvlib/server/app.py`](../../../cvlib/server/app.py) | `create_app`, `ServerConfig`, jobs / catalog / predict routes, WebSocket |
| [`cvlib/server/auth.py`](../../../cvlib/server/auth.py) | `TokenAuth`: the key of the server; `server_token()` |
| [`cvlib/server/files.py`](../../../cvlib/server/files.py) | `list_folder(path, kind)`: names of folders and files, for choosing a file |
| [`cvlib/server/annotate_api.py`](../../../cvlib/server/annotate_api.py) | `/api/annotate/...` ([Annotation](annotation.md)) |
| [`cvlib/server/pipeline_api.py`](../../../cvlib/server/pipeline_api.py) | `/api/pipeline...`, `/api/pipelines...`, `/api/jobs/{id}/tracking...` ([Pipelines](pipelines.md)) |
| [`cvlib/catalog.py`](../../../cvlib/catalog.py) | Recipes, graphs, components, benchmark records, weights, leaderboard |
| [`cvlib/server/gui.py`](../../../cvlib/server/gui.py) | `mount_gui`: the built GUI on `/`, the only part of the server that knows it |
| [`cvlib/projects.py`](../../../cvlib/projects.py) | What each kind of project offers: formats, fitting models, first recipes; for the CLI and, through `GET /annotate/options`, the GUI |
| [`cvlib/server/system.py`](../../../cvlib/server/system.py) | GPU (nvidia-smi or torch), CPU and disk status |
| [`cvlib/server/compress.py`](../../../cvlib/server/compress.py) | `Compress`: gzip for text answers of a known length |
| [`cvlib/server/scenes_api.py`](../../../cvlib/server/scenes_api.py) | `/api/scenes...`, `/api/shape` ([3-D scenes](scenes.md)) |
| [`web/`](../../../web/) | The GUI (Vite, React, TypeScript); [`src/lib/http.ts`](../../../web/src/lib/http.ts) is its only way to the server |

## API

| Area | Routes |
|---|---|
| System | `GET /health`, `GET /system` |
| Catalog | `GET /recipes`, `GET /recipes/{ref}`, `POST /recipes` (derive), `GET /graphs`, `GET /graphs/{ref}`, `POST /graphs` (save), `POST /graph/validate`, `GET /components`, `GET /weights`, `GET /benchmarks`, `GET /leaderboard`, `POST /leaderboard/run` (queue evaluations of several models) |
| Comparison | `GET /compare`, `GET /compare/export` ([Comparison report](comparison-report.md)) |
| Studies | `GET /studies`, `POST /studies`, `GET /studies/parts`, `POST /studies/check`, `GET /studies/{id}`, `GET /studies/{id}/export`, `POST /studies/{id}/cancel` ([Experiment design](experiment-design.md)) |
| Analyses | `GET /analysis/options`, `POST /analysis`, `GET /analysis/{id}`, `POST /analysis/{id}/figure`, `GET /compare/samples`, `POST /explain`, `POST /explain/parts` ([Model analysis](model-analysis.md)); `POST /preview` ([Data exploration](data-exploration.md)) |
| External models | `GET /external`, `POST /external`, `POST /external/check`, `GET /external/options` (per task: `runs`, `formats`, `nms`, `resize`), `GET /external/data`, `GET /external/template` ([External models](external-models.md)) |
| 3-D scenes and files | `/scenes…`, `/colmap`, `/shape` ([3-D scenes](scenes.md#api)) |
| Jobs | `GET /jobs`, `POST /jobs`, `POST /sweeps`, `GET /jobs/{id}` (with `command`, the recipe's model `task` and `artifacts`, the report files the job has written; a training also has `checkpoint`, its best or last weights), `POST /jobs/{id}/{action}` (cancel / pause / resume), `GET /jobs/{id}/log`, `/metrics`, `/result`, `/files/{name}`, `/pictures/{name}` (the pictures of an output, which is a picture or a folder) |
| Classification reports | `GET /jobs/{id}/classification` (confusion matrix, per-class counts, every validation image's prediction; `include_predictions=false` leaves those out), `GET /jobs/{id}/classification/samples/{index}` (the image of one prediction) |
| Segmentation reports | `GET /jobs/{id}/segmentation` (metrics, per-class IoU, the mIoU rule, every validation image's scores; `include_samples=false` leaves those out), `GET /jobs/{id}/segmentation/samples/{index}/{kind}` (PNG: `image`, `gt`, `pred`, `error`, `overlay`) |
| Keypoint reports | `GET /jobs/{id}/keypoints` (PCK overall and per keypoint, the PCK rule, the box source, OKS with its sigmas when set, every validation instance; `include_samples=false` leaves those out), `GET /jobs/{id}/keypoints/samples/{index}/image` (the original image of one sample) |
| Action reports | `GET /jobs/{id}/classification` with `task: "action"`: one prediction per window, with its pose job, track and frames ([details](action-recognition.md#training-and-metrics)) |
| Actions | `GET /pose-jobs`, `/annotate/datasets/{id}/actions…`, `/annotate/actions/…`, `GET /jobs/{id}/tracking/actions`, `GET /jobs/{id}/actions` ([details](action-recognition.md#api)) |
| Inference | `POST /predict` (a classifier answers with `classification`, a segmenter with `segmentation`: classes with pixel shares and a colour mask; neither with detections; a keypoint model takes an optional `boxes` field, JSON `[[x, y, w, h], ...]`, and answers with `keypoints` per box and the `skeleton`), `POST /uploads` |
| Live streams | `POST /streams`, `GET /streams`, `GET /streams/{id}`, `/video` (Motion JPEG), `/picture`, `POST /streams/{id}/stop`, `DELETE /streams/{id}` ([details](live-stream.md#api)) |
| Annotation | `/annotate/projects…` (`task`: `detect`, `classify`, `semantic_seg`, `keypoint` with a `skeleton`, `action`, `rotated`, `ocr`, `anomaly`, `panoptic` or `vos`), `GET /annotate/skeleton-templates`, `GET /annotate/options` (per task: `import_formats`, `export_formats`, `train_tasks`, `prelabel_tasks`, `train_recipe`, `prelabel_recipe`, `own_model_only`, `analyze`, `readiness`; also `practice` and `close_weights`), `/annotate/datasets…` (item listings carry each image's accepted and pending `tags`), `/annotate/items…` (semantic segmentation: `GET/PUT /annotate/items/{id}/mask?layer=label|pending`, zlib bytes with `X-Width` / `X-Height`; `GET …/mask.png`; `POST …/assist`: the object at clicks or a box, as a mask or, with `shape`, as a box, polygon or rotated box; panoptic: `PUT …/segments`; objects in videos: `GET/POST …/mask-frames`, `GET/PUT/DELETE …/frame/{n}/mask`; keypoints in videos: `?frame=` on `GET /annotate/items/{id}` and `PUT …/annotations`, `GET …/keypoint-frames`, `POST …/tracks`, `POST /annotate/datasets/{id}/poses`), `/annotate/snapshots/{id}/train` |
| Pipelines and tracking | `/pipeline/nodes`, `/pipeline/templates`, `/pipeline/validate`, `/pipeline/run`, `/pipelines/{name}`, `/jobs/{id}/tracking…` |

All paths are under `/api`. FastAPI's generated docs are at `/docs` while the server runs.

**Config ids.** Recipes and graphs are addressed as `builtin/<path>` (the repository's `configs/`) or
`user/<path>` (`$CVLIB_HOME/configs`). The GUI writes edited graphs and derived recipes only under `user/`;
built-in files are never changed.

**WebSocket `/api/ws`.** The server pushes `{"type": "jobs"}` (changed job rows), `{"type": "metrics"}` (new
points of watched jobs) and `{"type": "gpus"}` messages. The client sends
`{"watch": {"<job id>": <last metric id it has>}}`, at most 20 jobs.

## Web GUI

```text
web/src/
├── App.tsx          routes
├── pages/           one file per page (below)
├── components/      Layout, Chart, NewJobDialog, SchemaForm, Tour (onboarding), CommandPalette, …
├── lib/             api (fetch + TanStack Query), live (WebSocket), graph / editor, annotate, editing (labels from
│                    loading to the last save, for every label editor), video, pipeline, tracking, theme, format, useJobMetrics
└── locales/         en.json, zh-TW.json
```

| Route | Page |
|---|---|
| `/` | Overview |
| `/data`, `/data/:id`, `/annotate/:id` | Datasets, dataset detail, annotation |
| `/models`, `/models/*`, `/components`, `/editor` | Recipes and graphs, model detail, component library, graph editor |
| `/experiments`, `/experiments/:id`, `/compare` | Job list, job detail (metrics, log, errors), comparison |
| `/inference` | Image inference and video predict jobs, with a published model or one trained here (`?job=ID`) |
| `/live` | A model on a camera, a network stream or a playing video ([Live streams](live-stream.md)) |
| `/pipelines`, `/pipelines/edit/:name`, `/tracking/:id` | Pipeline list, pipeline editor, tracking result viewer |
| `/settings` | Language, theme, onboarding tour |

Libraries: React Router, TanStack Query, React Flow (graph and pipeline editors), ECharts, zustand, yaml.

## Running

```bash
uv sync --extra server
cvlib serve                     # prints http://127.0.0.1:8765/?token=…
```

Options: `--host`, `--port`, `--db`, `--reserve`, `--max-cpu-jobs`, `--others-mb`, `--ignore-others`, `--no-scheduler`, `--no-gui`,
`--no-token`, `--own-modules`, `--infer-device`, `--sam` and `--sam-weights` (smart selection in the mask editor).

When another program runs the queue already ([Scheduler](scheduler.md#one-scheduler-per-queue)), the server shows it and
leaves the scheduling to that program.

### Access

All users of a machine can reach its `127.0.0.1`, so the server answers only requests with its key: 401 otherwise, also for
the pages, the API docs and the WebSocket. The key is made once and kept in `$CVLIB_HOME/server_token`, readable by its
owner only.

- Browser: open the address that `cvlib serve` prints, or enter the key on the page that asks for it. It then stays in a
  cookie (`HttpOnly`, `SameSite=Strict`) and leaves the address.
- Programs: `curl -H "Authorization: Bearer $(cat ~/.cvlib/server_token)" http://127.0.0.1:8765/api/health`
- To replace it, delete the file and restart the server. `--no-token` answers everyone who can reach the port.
- The key is not encryption: from another machine use an SSH tunnel (`ssh -L 8765:127.0.0.1:8765 <host>`).
- A new `$CVLIB_HOME` is private (mode 0700). When an existing one can be read by others, `cvlib serve` and `cvlib daemon
  start` say so and leave it as it is.

### Choosing files of the server's machine

*Browse…* beside a path field lists the folders of the machine the server runs on (`GET /api/files?path=&kind=`): names only,
hidden ones left out, files filtered by `kind` (`folder`, `image`, `video`, `media`, `python`, `weights`, `data`, `any`). The
answer has `path`, `parent`, `separator`, `folders`, `files`, `more` (cut at 2000) and `places`; an unreadable folder gives
422. A server with `--no-token` that other machines can reach refuses it (403). In the [desktop app](desktop-app.md) on this
computer the button opens the system's file window instead.

First steps and installation:

- The overview shows four steps (`FirstSteps.tsx`). `GET /api/first-steps` says which are done
  ([`cvlib/first_steps.py`](../../../cvlib/first_steps.py), the same rule as `/guide` in the terminal): a project holds something, a
  training was queued, one is done, and a comparison showed a finished one. The last step of the guided tour points at this card.
- `POST /api/annotate/practice` makes the practice dataset once and returns it.
- `GET /api/install` says whether the [installer](../guides/install.md) made this cvlib, `GET /api/install/latest` asks for the
  newest release, `POST /api/install {action: update|add|remove, package}` runs `cvlib self …` in the background; the result
  is in `GET /api/install`.

### Speed

- **Start**: `cvlib.server` loads without PyTorch. The page, `/api/health`, `/api/system` and `/api/jobs` are answered at once; the first
  other request loads the model code (`_load_modules` in `app.py`) and waits for it. A module that a request needs and that loads
  PyTorch belongs in that list: two requests must not import it at the same time.
- **Transfer**: scripts and JSON from 1 KB are sent as gzip, pictures, streams and parts of files as they are. The files in `assets/`
  have their content in the name, so a browser keeps them; `index.html` is asked for every time.
- **Pages**: every page of the GUI is a file of its own (`lazy` in [`App.tsx`](../../../web/src/App.tsx)), charts and 3-D come with the page that shows
  them. A page left open during an update asks for a file that is gone; it then loads the new version by itself, once.

### Server and GUI apart

The GUI knows the server only by its HTTP API and WebSocket, and the server's code knows the GUI only in `gui.py` ([D52](../design/decisions.md#d52-server-and-gui-meet-only-at-the-api)):

- Rules of a task (formats, fitting models, first recipes) come from the server; the GUI has no copy.
- [`web/src/contract.json`](../../../web/src/contract.json) lists every route with its parameters and fields. It is written by
  [`scripts/api_contract.py`](../../../scripts/api_contract.py); run that after changing a route. `tests/test_contract.py` fails when it is
  old, and `web/src/lib/contract.test.ts` holds every request of the GUI against it. The fields of the
  answers are in `web/src/answers.json`, made from the GUI's types and held against the real answers ([testing](../guides/testing.md#web)).
- `cvlib serve --no-gui` gives the API alone. Any web server can then serve the files of `cvlib/server/static/`: it answers unknown
  paths with `index.html` and passes `/api` (with the WebSocket `/api/ws`) on to `cvlib serve`, adding `Authorization: Bearer <key>`.
  That web server then has to decide who may come in. `VITE_API_BASE=/other/path npm run build` makes a GUI that asks under another path.

GUI development needs the key too: [Development setup](../guides/setup.md#web-gui).
`npm run build` writes the bundle to `cvlib/server/static/`, which is git-ignored; without it `/` shows a short
text hint. Setup details: [Development setup](../guides/setup.md).

## Tests

Python: [`tests/test_server.py`](../../../tests/test_server.py), [`tests/test_service.py`](../../../tests/test_service.py) (key), [`tests/test_annotate_api.py`](../../../tests/test_annotate_api.py),
[`tests/test_server_pipeline.py`](../../../tests/test_server_pipeline.py) (FastAPI `TestClient`).
Web: Vitest files next to the code (`web/src/**/*.test.ts(x)`). See [Testing](../guides/testing.md).

## Extending

- A new route: add it to the relevant router, use `HTTPException(422, …)` for invalid input, and add a typed
  call in `web/src/lib/api.ts`.
- A new page: add the component in `pages/`, the route in `App.tsx`, the navigation entry in
  `components/nav.ts`, and strings to both locale files.

## Related

[Desktop app](desktop-app.md) · [Terminal interface](terminal-interface.md) · [Scheduler](scheduler.md) · [Annotation](annotation.md) · [Pipelines](pipelines.md) · [USAGE.md](../USAGE.md)

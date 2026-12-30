# Testing

How to run and extend the test suites. Every bug fix comes with a test that fails before the fix.

## Python

```bash
uvx ruff check .                              # lint (line length 120, rules and forbidden calls in pyproject.toml)
uv run --no-sync pytest -n auto               # whole suite in parallel (pytest-xdist), CPU only
uv run --no-sync pytest tests/test_tracking.py -k bytetrack   # one file / selection
```

- Tests live in [`tests/`](../../../tests/), one file per area (`test_<area>.py`); the feature documents list the
  files for each feature.
- [`tests/conftest.py`](../../../tests/conftest.py) points `CVLIB_HOME` to a temporary folder, so that no test touches your own data, and gives each xdist worker one torch thread (N workers × N threads
  is slower than serial) and provides fixtures such as `synthetic_dataset`.
- Optional dependencies are skipped when missing: server tests need the `server` and `dev` extras
  (`fastapi`, `httpx`), the terminal interface needs `tui` (`textual`), export tests need `export` (`onnxruntime`).
- No test downloads weights or datasets. Tests use random weights, synthetic images and videos, and fixtures
  in `tests/data/`. Multi-process (DDP) tests are skipped on Windows.
- Scheduler tests use a fake launcher where real processes are not needed, and the real worker where they are.

## Web

```bash
cd web
npm run typecheck      # tsc -b, and answers.json is up to date
npm test               # Vitest (jsdom); tests next to the code: src/**/*.test.ts(x)
npm run build          # type-check + production bundle into cvlib/server/static/
```

Track editing has property tests (`videoTracks.property.test.ts`); a test checks that every locale key the code
uses exists in both `en.json` and `zh-TW.json`.

`contract.test.ts` calls every client function with all its options and compares the requests with `src/contract.json`, the
server's routes. After changing a route run `python scripts/api_contract.py` (a Python test fails until then), and give a new
client function its line in `contract.test.ts`. The answers are held against the GUI's types: `npm run answers` writes these types to
`src/answers.json`, and [`tests/answers.py`](../../../tests/answers.py) compares every answer that the Python tests and the browser flows get with it. An
answer that a flow makes up carries the header `MADE_UP` of `web/e2e/base.ts`. Tests that need the server's options take them from that file.

## Browser flows

[`web/e2e/`](../../../web/e2e/) drives the built GUI in Chromium (Playwright) against a real server, scheduler and small CPU
models:

```bash
cd web
npm run build
npx playwright install chromium   # once
npm run e2e                       # E2E_PYTHON, E2E_HOME and E2E_PORT change the defaults; E2E_NO_MODELS=1: see below
```

| Flow | Checked |
|---|---|
| Annotate | project, upload, draw a box, reload: the same box on the screen and in the API |
| Queue | a training job from the *New experiment* dialog runs and its report opens |
| Poses and actions | check and run a pose pipeline; the points on the screen equal `poses.jsonl` (smoothed and original); recognise actions; the segments on the page equal the downloaded JSONL |
| Video keypoints | send the tracks to annotation, move a point, reload: it is stored as a correction |
| Own module | add a file, use its class in the model editor, save the graph |

The server is the one behind the window of the [desktop app](../features/desktop-app.md), opened the same way.
Any error in the browser console fails the flow. [`scripts/e2e_home.py`](../../../scripts/e2e_home.py) prepares the data and
trains the models (one to two minutes, reused while `web/e2e-home/` exists; it downloads the official YOLOX-tiny weights). Only `flows.spec.ts` needs the models: with `E2E_NO_MODELS=1` the other files start at once.

## Driving the app by hand

[`.claude/skills/verify-cvlib/`](../../../.claude/skills/verify-cvlib/SKILL.md) is a skill for coding agents, usable by hand too: it starts a
disposable cvlib with its own data, port and browser, performs single user actions in the GUI, the CLI and the terminal interface, and
keeps the evidence in `runs/verify/`. Its [feature map](../../../.claude/skills/verify-cvlib/features/README.md) has the steps per feature.
It works on Linux, macOS and Windows (checked on Linux and Windows). It proves one change; a flow that should stay checked belongs in
`web/e2e/`.

```bash
.venv/bin/python .claude/skills/verify-cvlib/scripts/control.py replay labels together   # all steps of these features
.venv/bin/python .claude/skills/verify-cvlib/scripts/control.py replay all               # the whole map
```

On Windows the first word is `.venv\Scripts\python`.

## CPU regression per task

Each task trains for a few steps on synthetic data and is then evaluated, predicted, exported and used in a pipeline:

| Task | Tests |
|---|---|
| Detection | `test_train_smoke.py`, `test_yolox.py`, `test_fcos.py`, `test_rtdetr.py`, `test_dfine.py`, `test_rtmdet.py` |
| Instance segmentation | `test_instance_seg.py`, `test_mask_rcnn.py` |
| Classification | `test_classification.py`, `test_pipeline_classify.py` |
| Semantic segmentation | `test_semantic_seg.py`, `test_pipeline_semseg.py` |
| Keypoints | `test_keypoint.py`, `test_simplepose.py`, `test_pipeline_keypoint.py` |
| Tracking and poses | `test_tracking.py`, `test_pose_tracking.py`, `test_pose_association.py` |
| Actions | `test_action.py`, `test_action_pipeline.py` |
| ONNX, all tasks | `test_export.py`, `test_kit_tasks.py` |
| Queued jobs (also on Windows): start, finish, outputs, failure, cancel, rerun | `test_pipeline.py`, `test_scheduler.py` |

## Continuous integration

[`.github/workflows/ci.yml`](../../../.github/workflows/ci.yml):

| Job | Runs when | What |
|---|---|---|
| `changes` | always | decides which parts changed (`dorny/paths-filter`) |
| `lint` | Python changed | `uvx ruff check .` |
| `test` | Python changed | pytest on Ubuntu (Python 3.12 and 3.10) and Windows (3.12), CPU PyTorch, extras `dev,export,server,tui`; three shards on Ubuntu, six on Windows (its runners are slower) |
| `web` | `web/` changed | `npm ci`, typecheck, test, build (Node 22) |
| `window` | either changed | the window of the desktop app opens, shows this machine and closes ([`tests/test_app_window.py`](../../../tests/test_app_window.py)), on Ubuntu (virtual screen) and Windows |
| `e2e` | either changed | the browser flows on two machines: `story` (`flows.spec.ts`, whose tests build on each other) and `rest` (every other file, without the trained models); on failure the artifact `browser-flows-<part>` has the report with screenshots and traces, and the job logs |

[`release.yml`](../../../.github/workflows/release.yml) installs the built release on machines without Node.js, trains the
practice dataset with it and removes it again ([when it runs](install.md#making-a-release)).

[`verify-map.yml`](../../../.github/workflows/verify-map.yml) replays the whole [feature map](#driving-the-app-by-hand) on Ubuntu and
Windows when the map, its scripts, the desktop app or the scheduler change, or when started by hand. Its artifacts have the screenshots and logs of every feature.

Pushes that change only Markdown, `docs/` or `LICENSE` do not run CI. Every change of a document runs
[`docs.yml`](../../../.github/workflows/docs.yml) instead: `tests/test_docs.py`, which checks the commands, the links, the named test files and the
index in `DEVELOPMENT.md`, compares both languages, and holds `HANDOFF.md` to 150 lines and the feature map to its sections and to the
matrix of `verify-map.yml`. Pushes run CI on `main` and `claude`;
other branches are tested by their pull request, so a commit is tested once.

All jobs of a run together stay below the 20 that GitHub runs at a time for a public repository.

**Shards.** `CVLIB_SHARD=i/n` runs the i-th of n shards: tests are dealt out longest first to the shard with
the least time so far, from the times in [`tests/durations.json`](../../../tests/durations.json) (a test missing
there counts 1 s). Tests that use a fixture named in `SLOW_FIXTURES` (`tests/conftest.py`) stay in one shard, and the workers of
a run share it (`_made_once`). Refresh the file after adding slow tests:

```bash
CVLIB_RECORD_DURATIONS=1 uv run --no-sync pytest -n auto   # rewrites tests/durations.json (setup + call)
CVLIB_SHARD=1/3 uv run --no-sync pytest -n auto            # run one shard locally
```

## Cross-checks with reference implementations

- Tracking metrics against TrackEval: TrackEval needs numpy < 1.24, so run it from its own Python (3.10)
  environment with [`scripts/check_trackeval.py`](../../../scripts/check_trackeval.py):

  ```bash
  python scripts/check_trackeval.py --trackeval <TrackEval checkout> --python <venv>/bin/python
  python scripts/check_trackeval.py ... --files synth-000=gt/gt.txt,runs/x/outputs/mot/synth-000.txt
  ```

  `--write-fixture tests/data/trackeval` refreshes the stored numbers that
  [`tests/test_tracking_metrics.py`](../../../tests/test_tracking_metrics.py) checks without TrackEval.
- Detector equivalence: FCOS is compared numerically with torchvision in `tests/test_fcos.py`; official
  checkpoints are checked by `LoadReport` (nothing missing or unexpected) and by detections on a sample image.
  Downloaded reference code is untrusted: run it in its own environment, never import it into cvlib.

## Manual checks

- GUI changes: run `cvlib serve` with a built bundle (or `npm run dev`) and click through the affected pages in
  both languages; check the browser console for errors.
- Accuracy claims need a real evaluation (`cvlib eval`) on the dataset in question, recorded with its
  provenance ([Evaluation](../features/evaluation-and-benchmarks.md)).

## Next

[Development setup](setup.md) · [AGENTS.md](../../../AGENTS.md) (definition of done)

# Testing

How to run and extend the test suites. Every bug fix comes with a test that fails before the fix.

## Python

```bash
uvx ruff check .                              # lint (line length 120, rules in pyproject.toml)
uv run --no-sync pytest -n auto               # whole suite in parallel (pytest-xdist), CPU only
uv run --no-sync pytest tests/test_tracking.py -k bytetrack   # one file / selection
```

- Tests live in [`tests/`](../../tests/), one file per area (`test_<area>.py`); the feature documents list the
  files for each feature.
- [`tests/conftest.py`](../../tests/conftest.py) gives each xdist worker one torch thread (N workers × N threads
  is slower than serial) and provides fixtures such as `synthetic_dataset`.
- Optional dependencies are skipped when missing: server tests need the `server` and `dev` extras
  (`fastapi`, `httpx`), export tests need `export` (`onnxruntime`).
- No test downloads weights or datasets. Tests use random weights, synthetic images and videos, and fixtures
  in `tests/data/`. Multi-process (DDP) tests are skipped on Windows.
- Scheduler tests use a fake launcher where real processes are not needed, and the real worker where they are.

## Web

```bash
cd web
npm run typecheck      # tsc -b
npm test               # Vitest (jsdom); tests next to the code: src/**/*.test.ts(x)
npm run build          # type-check + production bundle into cvlib/server/static/
```

Track editing has property tests (`videoTracks.property.test.ts`); a test checks that every locale key the code
uses exists in both `en.json` and `zh-TW.json`.

## Continuous integration

[`.github/workflows/ci.yml`](../../.github/workflows/ci.yml):

| Job | Runs when | What |
|---|---|---|
| `changes` | always | decides which parts changed (`dorny/paths-filter`) |
| `lint` | Python changed | `uvx ruff check .` |
| `test` | Python changed | pytest on Ubuntu (Python 3.12 and 3.10) and Windows (3.12), CPU PyTorch, extras `dev,export,server`; two shards on Ubuntu, three on Windows (its runners are about 1.5x slower) |
| `web` | `web/` changed | `npm ci`, typecheck, test, build (Node 22) |

Pushes that change only Markdown, `docs/` or `LICENSE` do not run CI. Pushes run CI on `main` and `claude`;
other branches are tested by their pull request, so a commit is tested once.

**Shards.** `CVLIB_SHARD=i/n` runs the i-th of n shards: tests are dealt out longest first to the shard with
the least time so far, from the times in [`tests/durations.json`](../../tests/durations.json) (a test missing
there counts 1 s). Refresh the file after adding slow tests:

```bash
CVLIB_RECORD_DURATIONS=1 uv run --no-sync pytest -n auto   # rewrites tests/durations.json (setup + call)
CVLIB_SHARD=1/2 uv run --no-sync pytest -n auto            # run one shard locally
```

## Cross-checks with reference implementations

- Tracking metrics against TrackEval: TrackEval needs numpy < 1.24, so run it from its own Python (3.10)
  environment with [`scripts/check_trackeval.py`](../../scripts/check_trackeval.py):

  ```bash
  python scripts/check_trackeval.py --trackeval <TrackEval checkout> --python <venv>/bin/python
  python scripts/check_trackeval.py ... --files synth-000=gt/gt.txt,runs/x/outputs/mot/synth-000.txt
  ```

  `--write-fixture tests/data/trackeval` refreshes the stored numbers that
  [`tests/test_tracking_metrics.py`](../../tests/test_tracking_metrics.py) checks without TrackEval.
- Detector equivalence: FCOS is compared numerically with torchvision in `tests/test_fcos.py`; official
  checkpoints are checked by `LoadReport` (nothing missing or unexpected) and by detections on a sample image.
  Downloaded reference code is untrusted: run it in its own environment, never import it into cvlib.

## Manual checks

- GUI changes: run `cvlib serve` with a built bundle (or `npm run dev`) and click through the affected pages in
  both languages; check the browser console for errors.
- Accuracy claims need a real evaluation (`cvlib eval`) on the dataset in question, recorded with its
  provenance ([Evaluation](../features/evaluation-and-benchmarks.md)).

## Next

[Development setup](setup.md) · [AGENTS.md](../../AGENTS.md) (definition of done)

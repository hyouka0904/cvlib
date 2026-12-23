# Experiment scheduler

A job queue in SQLite that runs training, evaluation, benchmarks, inference, export, pre-labelling,
pipelines and tracking evaluation as subprocesses, hands out GPUs and survives restarts.

## Purpose and scope

- Queue many experiments on one machine and let them run without supervision: priorities, GPU
  allocation with backfilling, pause / resume / cancel, and automatic resume after a crash.
- Each job is a normal `cvlib` command in its own process, so a job behaves the same from the queue and
  from a terminal.
- The server ([Server and GUI](server-and-gui.md)) runs the scheduler loop in a thread; `cvlib queue run`
  runs it on its own.
- Status: single machine only. Multi-GPU jobs (DDP) are train-only and Linux-only.

## Source

| File | Role |
|---|---|
| [`cvlib/scheduler/scheduler.py`](../../cvlib/scheduler/scheduler.py) | `Scheduler`, `SchedulerConfig`, `JOB_KINDS`, `expand_grid`, `detect_gpus` |
| [`cvlib/scheduler/db.py`](../../cvlib/scheduler/db.py) | SQLAlchemy models `Job`, `Sweep`, `Metric`; `open_db` (default `$CVLIB_HOME/cvlib.db`) |
| [`cvlib/scheduler/worker.py`](../../cvlib/scheduler/worker.py) | Worker process: holds the job lock, runs the command, writes the exit code |
| [`cvlib/scheduler/proc.py`](../../cvlib/scheduler/proc.py) | `FileLock`, `is_locked`, `terminate_tree`, `popen_kwargs` (Linux and Windows) |

## Job lifecycle

```mermaid
stateDiagram-v2
  [*] --> queued: add (recipe checked first)
  queued --> running: tick starts it
  running --> done: exit 0
  running --> failed: exit code != 0
  running --> queued: process vanished (restarts < max_restarts, train resumes)
  running --> pausing: pause
  running --> cancelling: cancel
  pausing --> paused
  cancelling --> cancelled
  paused --> queued: resume
  queued --> cancelled: cancel
  queued --> paused: pause
```

- `add` validates before queuing: `check_recipe_file` for model jobs (graph, task, annotations),
  `check_pipeline_file` for pipelines, file existence for `track_eval`, `gpus` not negative. Errors raise `ValueError`; warnings
  are returned on the job.
- `tick()` is one round: reap finished jobs, ingest metrics (after the reap, so a job's last lines are read
  too), escalate stuck stops (SIGKILL after `kill_grace`, 30 s), then start queued jobs by priority (higher first) and id.
- A job that needs more GPUs than the machine offers fails at once. A job that does not fit yet waits, and
  smaller jobs behind it may start (backfilling). Jobs without a GPU are limited by `max_cpu_jobs` (1);
  with more than one, each gets its share of the cores through `OMP_NUM_THREADS`, unless that is set already.

- A job that exits with 0 is `done` even when it was being paused or cancelled at that moment. `resume` gives a
  job a fresh allowance of automatic restarts.

## Processes and files

Each job gets a work directory, by default `$CVLIB_HOME/runs/<id>-<name>/`:

| File | Written by | Content |
|---|---|---|
| `job.json` | scheduler | id, name and the exact command |
| `job.log` | job | stdout and stderr |
| `.job.lock` | worker | held while the job runs; lets a restarted scheduler adopt a live job |
| `.job_exit` | worker | the command's exit code |
| `metrics.jsonl` | job | read incrementally into the `metrics` table (by byte offset); damaged lines and values that are not finite are left out. Kinds other than `train` start it anew when they restart |
| `result.json`, checkpoints, outputs | job | depends on the kind |

The scheduler starts `python -m cvlib.scheduler.worker <work_dir> -- <cvlib command>` in its own process group,
with `CUDA_VISIBLE_DEVICES` set to the allocated GPUs and `CVLIB_JOB_ID`. Stopping a job stops the whole
process tree.

## Commands per kind

`Scheduler.command(job)` builds the command:

| Kind | Command adds |
|---|---|
| `train` | `--work-dir`; `--resume last.pt` when resuming; `torch.distributed.run` for more than one GPU |
| `eval` | `--save result.json --errors` |
| `bench` | `--save result.json` |
| `predict` | `--output output.<ext> --save detections.json` |
| `export` | `--output model.onnx` |
| `prelabel` | `--db <url> --progress metrics.jsonl --save result.json` |
| `pipeline` | `pipeline run <yaml> --out <work_dir> --progress metrics.jsonl` (restarts from the first frame) |
| `track_eval` | `track eval <gt> <pred> --save result.json` (never uses a GPU) |

CPU jobs get `--device cpu`. Extra arguments and `--set` overrides are appended.

## GPUs

- `detect_gpus()`: `CVLIB_GPUS` (comma list, may be empty) or every CUDA device.
- `reserved_gpus` (`--reserve`) are never handed out, e.g. to keep one free for GUI inference.
- Default `gpus` for a job: 1 if the machine has a GPU, else 0. Pipelines without a model node get 0.

## Sweeps

`add_sweep(recipe, grid)` queues one job per point of the Cartesian product; `expand_grid` turns
`{"optim.lr": [0.01, 0.02], "train.batch": [16]}` into `--set` lists. All jobs are checked first and queued in one
transaction: when one combination could not run, nothing is queued.

## Usage

Verified on CPU (`CVLIB_GPUS=` empty):

```bash
cvlib queue add configs/recipes/yolox_nano_coco.yaml --kind bench
cvlib queue run --interval 1 --exit-when-idle
cvlib queue ls --all
```

```bash
cvlib queue sweep configs/recipes/yolox_s_coco.yaml --grid optim.lr=0.01,0.02 train.batch=16
cvlib queue add configs/recipes/yolox_s_coco.yaml --kind eval -- --weights yolox_s
cvlib queue log 3 -n 100
```

Other actions: `show`, `cancel`, `pause`, `resume`. Full options: [USAGE.md](../USAGE.md).

## Tests

[`tests/test_scheduler.py`](../../tests/test_scheduler.py) (lifecycle, recovery, GPU allocation, sweeps,
commands; uses a fake launcher where processes are not needed).

## Extending

A new job kind: add it to `JOB_KINDS` and `DEFAULT_PRIORITY`, give it a validation branch in `add` and a
command branch in `command`, and make its CLI command write `metrics.jsonl` (progress) and `result.json`.
`POST /api/jobs` accepts any kind in `JOB_KINDS`; the GUI forms that queue jobs are per kind in `web/src/pages/`.

## Related

[Training](data-and-training.md) · [Server and GUI](server-and-gui.md) · [Pipelines](pipelines.md) ·
[Architecture](../architecture.md)

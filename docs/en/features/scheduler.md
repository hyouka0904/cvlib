# Experiment scheduler

A job queue in SQLite that runs training, evaluation, benchmarks, inference, export, pre-labelling,
pipelines and tracking evaluation as subprocesses, hands out GPUs and survives restarts.

## Purpose and scope

- Queue many experiments on one machine and let them run without supervision: priorities, GPU
  allocation with backfilling, pause / resume / cancel, and automatic resume after a crash.
- Each job is a normal `cvlib` command in its own process, so a job behaves the same from the queue and
  from a terminal.
- One program runs the queue: the background service (`cvlib daemon`), the server ([Server and GUI](server-and-gui.md)) or
  `cvlib queue run`. The [terminal interface](terminal-interface.md) starts the service when nobody does.
- Status: single machine only. Multi-GPU jobs (DDP) are train-only and Linux-only.

## Source

| File | Role |
|---|---|
| [`cvlib/scheduler/scheduler.py`](../../../cvlib/scheduler/scheduler.py) | `Scheduler`, `SchedulerConfig`, `expand_grid`, `detect_gpus` |
| [`cvlib/job_kinds.py`](../../../cvlib/job_kinds.py) | `KINDS`: what the queue can run, with the check, the command and the priority of each kind |
| [`cvlib/scheduler/db.py`](../../../cvlib/scheduler/db.py) | SQLAlchemy models `Job`, `Sweep`, `Metric`; `open_db` (default `$CVLIB_HOME/cvlib.db`) |
| [`cvlib/scheduler/worker.py`](../../../cvlib/scheduler/worker.py) | Worker process: holds the job lock, runs the command, writes the exit code |
| [`cvlib/scheduler/service.py`](../../../cvlib/scheduler/service.py) | `SchedulerLock`, `status`, `start`, `stop`: one scheduler per database, the background service |
| [`cvlib/scheduler/gpu.py`](../../../cvlib/scheduler/gpu.py) | `query_gpus` (nvidia-smi), `taken_by_others`, who a process belongs to |
| [`cvlib/scheduler/proc.py`](../../../cvlib/scheduler/proc.py) | `FileLock`, `is_locked`, `terminate_tree`, `popen_kwargs` (Linux and Windows) |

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

- `add` validates before queuing: `check_recipe_file` for model jobs (graph, task, annotations) and whether their `--weights` exist
  ([D61](../design/decisions.md#d61-what-a-job-kind-means-stands-in-one-record)),
  `check_pipeline_file` for pipelines, file existence for `track_eval`, the files of an `external` description, `gpus` not negative. Errors raise `ValueError`; warnings
  are returned on the job.
- A failed job's `error` holds the last error of its log. A job killed by the system (exit code -9 or 137, usually for lack of
  memory) says so and suggests a smaller batch.
- `tick()` is one round: reap finished jobs, ingest metrics (after the reap, so a job's last lines are read
  too), escalate stuck stops (SIGKILL after `kill_grace`, 30 s), then start queued jobs by priority (higher first) and id.
- A job that needs more GPUs than the machine offers fails at once. A job that does not fit yet waits, and
  smaller jobs behind it may start (backfilling). Jobs without a GPU are limited by `max_cpu_jobs` (1);
  with more than one, each gets its share of the cores through `OMP_NUM_THREADS`, unless that is set already.

- A job that exits with 0 is `done` even when it was being paused or cancelled at that moment. `resume` gives a
  job a fresh allowance of automatic restarts.

## One scheduler per queue

Whoever runs the queue holds a lock (`<database>.scheduler.lock`) that ends with the process, also after a crash. A second
one is refused with the name of the first; `cvlib serve` then runs without scheduling and takes over when the lock is free.

```bash
cvlib daemon start        # returns at once; the service outlives the terminal
cvlib daemon status       # who runs the queue; exit code 3 when nobody does
cvlib daemon stop         # running jobs keep going; the next scheduler takes them over
```

`start` and `run` (the service in the foreground) take `--reserve`, `--max-cpu-jobs`, `--others-mb`, `--ignore-others` and
`--interval`. The service writes to `<database>.scheduler.log`. Changes to jobs from other programs and a scheduling round
never overlap: both take the write lock of SQLite before they read.

Some machines end all processes of a user at logout (`KillUserProcesses=yes` of systemd-logind). `start` recognises that
setting and names the way out (`loginctl enable-linger`). On Windows the service is not guaranteed to survive a logout.

## Processes and files

Each job gets a work directory, by default `$CVLIB_HOME/runs/<id>-<name>/`:

| File | Written by | Content |
|---|---|---|
| `job.json` | scheduler | id, name and the exact command |
| `job.log` | job | stdout and stderr; a failed job's `error` quotes its last `error: …` line or the end of its traceback |
| `.job.lock` | worker | held while the job runs; lets a restarted scheduler adopt a live job |
| `.job_exit` | worker | the command's exit code |
| `metrics.jsonl` | job | read incrementally into the `metrics` table (by byte offset); damaged lines and values that are not finite are left out. Kinds other than `train` start it anew when they restart |
| `result.json`, checkpoints, outputs | job | depends on the kind |

The scheduler starts `python -m cvlib.scheduler.worker <work_dir> -- <cvlib command>` in its own process group,
with `CUDA_VISIBLE_DEVICES` set to the allocated GPUs, `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CVLIB_JOB_ID`. Stopping a job stops the whole
process tree.
The worker outlives the stop signal and ends after the command: until then the job is *cancelling* or *pausing* and keeps
its GPU.

## Commands per kind

`Scheduler.command(job)` builds the command:

| Kind | Command adds |
|---|---|
| `train` | `--work-dir`; `--resume last.pt` when resuming; `torch.distributed.run` for more than one GPU |
| `eval` | `--save result.json --errors` |
| `bench` | `--save result.json` |
| `predict` | `--output output.<ext> --save detections.json`; for a folder of pictures `--output output`, a folder too |
| `export` | `--output model.onnx` |
| `prelabel` | `--db <url> --progress metrics.jsonl --save result.json` |
| `pipeline` | `pipeline run <yaml> --out <work_dir> --progress metrics.jsonl` (restarts from the first frame) |
| `track_eval` | `track eval <gt> <pred> --save result.json` (never uses a GPU) |
| `external` | `external run <description> --save result.json --errors`; prediction files never use a GPU ([External models](external-models.md)) |
| `cameras` | `scene run-estimate <description> --out <work dir>`; no GPU unless asked for ([3-D scenes](scenes.md)) |
| `analyze` | `analyze run <description> --out <work dir>`, with `--device cpu` without a GPU ([Model analysis](model-analysis.md), [Data exploration](data-exploration.md)) |

CPU jobs get `--device cpu`. Extra arguments and `--set` overrides are appended.

## GPUs

- `detect_gpus()`: `CVLIB_GPUS` (comma list, may be empty), else the GPUs in `CUDA_VISIBLE_DEVICES`, else all of them. The
  numbers are those of `nvidia-smi`.
- A GPU on which programs outside cvlib hold more than 1000 MB (`--others-mb`) gets no job until they are gone;
  `--ignore-others` turns that off. The user's own `cvlib serve` does not count; a training started by hand does. In a container `nvidia-smi` names no
  processes; then all used memory counts. Without `nvidia-smi` nothing is held back.
- `reserved_gpus` (`--reserve`) are never handed out, e.g. to keep one free for GUI inference.
- Default `gpus` for a job: 1 if the machine has a GPU, else 0. Pipelines without a model node get 0.

## Sweeps

`add_sweep(recipe, grid)` queues one job per point of the Cartesian product; `expand_grid` turns
`{"optim.lr": [0.01, 0.02], "train.batch": [16]}` into `--set` lists. All jobs are checked first and queued in one
transaction: when one combination could not run, nothing is queued.

`add_study(plan)` queues a checked study: every variant with every seed ([Experiment design](experiment-design.md)). A sweep and a study
are the same row (`sweeps`); a study also has its `plan`, and its jobs a `variant` and a `seed`. If the study asks for it, a tick
that reads a new evaluation may end the job (`stop_reason`; state `cancelled`). A resumed job is exempt (`stop_exempt`).

## Usage

Verified on CPU (`CVLIB_GPUS=` empty):

```bash
cvlib queue add configs/recipes/yolox_nano_coco.yaml --kind bench
cvlib queue run --interval 1 --exit-when-idle
cvlib queue ls --all
```

- `Scheduler.add` refuses a recipe file that does not exist; the CLI also takes a recipe's name (`cvlib.catalog.find_recipe`) and suggests similar ones.

```bash
cvlib queue sweep configs/recipes/yolox_s_coco.yaml --grid optim.lr=0.01,0.02 train.batch=16
cvlib queue add configs/recipes/yolox_s_coco.yaml --kind eval -- --weights yolox_s
cvlib queue log 3 -n 100
```

Other actions: `show`, `cancel`, `pause`, `resume`, `priority <job> <n>` (higher runs first). Full options: [USAGE.md](../USAGE.md).

## Tests

[`tests/test_scheduler.py`](../../../tests/test_scheduler.py) (lifecycle, recovery, GPU allocation, sweeps,
commands; uses a fake launcher where processes are not needed), [`tests/test_service.py`](../../../tests/test_service.py)
(lock, background service, GPUs of others with simulated `nvidia-smi`).

## Extending

A new job kind is one `Kind` in `cvlib/job_kinds.py`: its check before it is queued, its command and its priority. The CLI command must
write `metrics.jsonl` (progress) and `result.json`. The scheduler knows no kind by name. `POST /api/jobs` accepts any kind in `KINDS`; the GUI forms that queue jobs are per kind in `web/src/pages/`.

## Related

[Terminal interface](terminal-interface.md) · [Training](data-and-training.md) · [Server and GUI](server-and-gui.md) · [Pipelines](pipelines.md) ·
[Architecture](../architecture.md)

# Terminal interface

`cvlib` alone opens a full-screen view for machines without a screen: GPUs, system, queue, the curves of a run and a command line. It works on the
same queue as the GUI.

## Sub-features

- `tui-view` shows the five panels and the jobs.
- `tui-train` queues a training with `/train`.
- `tui-compare` compares jobs with `/compare`.
- `tui-data` makes a dataset and trains on it with `/data`.
- `tui-refused` says why a job cannot be used.
- `tui-shared` shows jobs from the GUI, and the other way round.

## How to get to it (user POV)

- `cvlib` (or `cvlib ui`) in a terminal, also over SSH. `/` opens the command line; `/help` or `?` lists all commands and keys.

## Driving it with control.py

Preconditions: a fresh run; `tmux`, or Windows with its own console.

- **Two finished jobs** from the command line, for the views below.
  ```bash
  CLI queue add pose_tcn_action_synthetic_smoke --name "verify 1" --set schedule.epochs=2
  CLI queue add pose_tcn_action_synthetic_smoke --name "verify 2" --set schedule.epochs=2 optim.lr=0.0005
  B job 1
  B job 2
  ```
- **Open.** The queue panel lists the jobs that other surfaces queued.
  ```bash
  $C tui $RUN start
  $C tui $RUN show "verify 1"
  ```
- **Compare.** The page has `Can they be compared?` and one row per job.
  ```bash
  $C tui $RUN send / "compare 1 2" Enter
  $C tui $RUN show "Can they be compared?"
  ```
- **Queue a training.** The command panel says `queued job 3: verify-tui`.
  ```bash
  $C tui $RUN send Escape / "train pose_tcn_action_synthetic_smoke --name verify-tui --set schedule.epochs=2" Enter
  $C tui $RUN show "queued job 3"
  ```
- **Second view.** The GUI lists the same job, and it ends with `done`.
  ```bash
  B open /experiments
  B wait --role main --has verify-tui
  B job 3
  ```
- **A dataset and a training on it.** The run panel shows the job that `/data train` queued.
  ```bash
  $C tui $RUN send / "data practice" Enter
  $C tui $RUN show "dataset 1: Practice shapes, 66 images"
  $C tui $RUN send / "data train 1 yolox_synthetic_smoke --name verify-data --set schedule.epochs=1" Enter
  $C tui $RUN show "queued job 4: verify-data"
  $C tui $RUN show "#4 verify-data"
  B job 4
  ```
- **A job without a model.** Job 5 asks for a GPU that the run does not have and fails, so it cannot be evaluated.
  ```bash
  $C tui $RUN send / "train pose_tcn_action_synthetic_smoke --name verify-none --gpus 1" Enter
  $C tui $RUN show "queued job 5"
  $C tui $RUN send / "eval 5" Enter
  $C tui $RUN show "job 5 has no trained model yet"
  ```
- **Proof.** The screens are in `steps.jsonl` (`tui_screen`).

## Gotchas

- `/` opens the command line and is sent on its own; the line follows without it.
- On a page such as the comparison, `Escape` goes back; `/` does so too and opens the command line. In `/new` and in a question only `Escape` leaves.
- While the command line has the focus, letters are text and not shortcuts.
- `show` finds text only on the visible 160 × 48 screen; long names are cut.
- The run hides GPUs from its jobs, not from the GPU panel, which asks `nvidia-smi`. Without a GPU the panel says `no NVIDIA GPU found`.

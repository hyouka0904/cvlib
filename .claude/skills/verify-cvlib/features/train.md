# Train through the queue

A user queues a training, on labelled data of a project or with a ready recipe. The scheduler runs it, and the experiment page shows its state
and then the report.

## Sub-features

- `train-practice` makes labelled practice data from the first page.
- `train-dataset` freezes a dataset and queues a training on it.
- `train-recipe` queues a recipe from the experiments page.
- `train-report` shows metrics and curves of a finished job.
- `train-cli` queues the same from the command line.

## How to get to it (user POV)

- GUI: overview (`/`) → `Use practice data`; a project page → `Train on it`; `Experiments` (`/experiments`) → `New experiment`.
- `cvlib queue add RECIPE` and `cvlib queue ls` in a terminal.
- `/train RECIPE` in the terminal interface ([terminal](terminal.md)).

## Driving it with control.py

Preconditions: a fresh run. `pose_tcn_action_synthetic_smoke` takes under a minute on a free CPU.

- **Practice data.** A project `Practice shapes` with 60 finished files opens.
  ```bash
  B open /
  B click --role button --name "Use practice data"
  B wait --role heading --name "Practice shapes"
  ```
- **Train on the dataset.** The dialog names a recipe that fits and answers `Queued as job #1`; the job ends with `done`.
  ```bash
  B click --role button --name "Train on it"
  B wait --role dialog --has "Freezes the 60 finished files"
  B click --css '[role=dialog] button[type=submit]'
  B wait --role dialog --has "Queued as job #1"
  B job 1
  ```
- **Train a recipe.** The page of the new experiment opens.
  ```bash
  B open /experiments
  B click --role button --name "New experiment" --nth 0
  B select --css '#nj-recipe' --option pose_tcn_action_synthetic_smoke
  B fill --css '#nj-name' --value "verify 1"
  B click --css '[role=dialog] button[type=submit]'
  B wait-url '/experiments/\d+'
  B job 2
  ```
- **Read the report.** The block `Classification` has Top-1, Macro F1 and the confusion matrix.
  ```bash
  B open /experiments/2
  B wait --testid cls-metrics --has Top-1
  B snapshot train/report
  B screenshot train/report
  ```
- **Command line.** A recipe goes by its name or its path. The job is in the same list, and on the page. A name that does not exist is
  refused and nothing is queued.
  ```bash
  CLI queue add pose_tcn_action_synthetic_smoke --name "verify cli" --set schedule.epochs=2
  B job 3
  CLI --has "verify cli" -- queue ls --all
  CLI --fails --has "no recipe" -- queue add pose_tcn_action_synthetic_smok
  B api /api/jobs --get jobs.*.id --is '[3,2,1]'
  ```
- **Proof.** `train/report.*` and the line of the job in `queue ls --all`.

## Gotchas

- `Train on it` stays on the project page; `New experiment` goes to the page of the job.
- One CPU job runs at a time, the rest waits as `queued`. While another run trains its models everything takes several times as long.
- `queue ls` shows only waiting and running jobs; finished ones need `--all`.
- `B job N` prints the end of the job's log when it fails.
- Reports are written at the end: open the page again after the job is done.

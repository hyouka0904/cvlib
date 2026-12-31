# Train through the queue

A user queues a training, on labelled data of a project or with a ready recipe. The scheduler runs it, and the experiment page shows its state
and then the report.

## Sub-features

- `train-practice` makes labelled practice data from the first page.
- `train-dataset` freezes a dataset and queues a training on it.
- `train-recipe` queues a recipe from the experiments page.
- `train-report` shows metrics and curves of a finished job.
- `train-cli` queues the same from the command line.
- `train-refused` refuses an unknown recipe or start weights and queues nothing.

## How to get to it (user POV)

- GUI: overview (`/`) → `Use practice data`; a project page → `Train on it`; `Experiments` (`/experiments`) → `New experiment`.
- `cvlib queue add RECIPE`, `cvlib queue ls`, `cvlib annotate practice` and `cvlib annotate train DATASET RECIPE` in a terminal.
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
- **The dataset knows its jobs.** The card `Jobs` of the dataset links to the training.
  ```bash
  B open /data/1
  B wait --css 'a[href="/experiments/1"]' --has "#1"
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
  refused, as a recipe and as start weights, and nothing is queued.
  ```bash
  CLI queue add pose_tcn_action_synthetic_smoke --name "verify cli" --set schedule.epochs=2
  B job 3
  CLI --has "verify cli" -- queue ls --all
  CLI --fails --has "no recipe" -- queue add pose_tcn_action_synthetic_smok
  CLI --fails --has "no weights" -- queue add pose_tcn_action_synthetic_smoke -- --weights nope
  B api /api/jobs --get jobs.*.id --is '[3,2,1]'
  ```
- **A dataset from the command line.** It is frozen and trained on as with `Train on it`.
  ```bash
  CLI annotate train 1 yolox_synthetic_smoke --name "verify annotate" --set schedule.epochs=1
  B job 4
  ```
- **Proof.** `train/report.*` and the line of the job in `queue ls --all`.

## Gotchas

- `Train on it` stays on the project page; `New experiment` goes to the page of the job.
- One CPU job runs at a time, the rest waits as `queued`. While another run trains its models everything takes several times as long.
- `queue ls` shows only waiting and running jobs; finished ones need `--all`.
- `B job N` prints the end of the job's log when it fails.
- The report of a classifier appears after its first evaluation and changes while the job runs; the error analysis of a detector comes at the end.

# Plan experiments and look before training

A user compares variants with several seeds and reads mean, spread and test; and before a training starts looks at its input, its data and its
speed.

## Sub-features

- `study-queue` queues variants × seeds as one study.
- `study-table` shows the table, the figure and the export.
- `look-preview` shows pictures and labels as they go into the model.
- `look-speed` measures what takes the time.
- `look-data` finds copies and odd files, and shows a map of the data.
- `study-cli` does the same from the command line.

## How to get to it (user POV)

- GUI: `Experiments` → `New experiment` → `Seeds and ablation`; in the same dialog, for a single run,
  `Preview input`, `Measure speed` and `Explore data`; a dataset → `Explore data`; the card `Studies` on `Experiments`.
- `cvlib study`, `cvlib preview` and `cvlib analyze` in a terminal; `/study`, `/preview` and `/analyze` in the terminal interface.

## Driving it with control.py

Preconditions: a fresh run.

- **Queue a study.** Two variants with three seeds are six trainings.
  ```bash
  B open /experiments
  B click --role button --name "New experiment" --nth 0
  B select --css '#nj-recipe' --option pose_tcn_action_synthetic_smoke
  B click --role radio --name "Seeds and ablation"
  B fill --css '#st-name' --value "verify ablation"
  B fill --css '#st-seeds' --value 3
  B fill --css '#st-set' --value "schedule.epochs=1"
  B fill --css '#st-more' --value "low lr: optim.lr=0.00001"
  B click --role button --name Check --exact
  B wait --testid study-plan --has "2 variants × 3 seeds = 6 trainings"
  B click --role button --name "Queue 6 trainings"
  B wait-url '/studies/\d+'
  B api /api/studies/1 --get finished --is true --timeout 400
  ```
- **Read it.** Each row has `3/3` and `±`; the same table comes from the command line and as LaTeX.
  ```bash
  B open /studies/1
  B wait --testid study-table --has "3/3"
  B wait --testid study-table --has "±"
  B wait --role figure
  B screenshot studies/table
  CLI --has "low lr" -- study show 1
  CLI --has saved -- study table 1 '{home}/table.tex'
  ```
- **Preview.** The dialog shows the input of the model.
  ```bash
  B open /experiments
  B click --role button --name "New experiment" --nth 0
  B select --css '#nj-recipe' --option pose_tcn_action_synthetic_smoke
  B click --role button --name "Preview input"
  B wait --testid preview --has "What goes into the model" --timeout 90
  B screenshot studies/preview
  ```
- **Speed.** A job of its own says what takes the most time.
  ```bash
  B click --role button --name "Measure speed"
  B wait-url '/experiments/\d+'
  B wait --testid bottleneck --has "takes the most time" --timeout 180
  B job 7
  ```
- **Data.** The page `What is in the data` opens with a map of the pictures.
  ```bash
  B open /
  B click --role button --name "Use practice data"
  B wait-url '/data/\d+'
  B click --role button --name "Explore data"
  B wait --role dialog --has "What tells pictures apart"
  B click --role button --name Queue --exact
  B wait-url '/experiments/\d+'
  B wait --role heading --name "What is in the data" --timeout 180
  B screenshot studies/data
  ```
- **Export, and the way back.** The study is in the card `Studies`, and each of its trainings links to it.
  ```bash
  B open /studies/1
  B download --role link --name LaTeX --to studies/table.tex
  B open /experiments
  B wait --testid studies --has "verify ablation"
  B open /experiments/1
  B click --role link --name "Part of a study"
  B wait-url '/studies/1'
  ```
- **The same in a terminal.** Checking a study queues nothing.
  ```bash
  CLI --has "6 trainings" -- study check pose_tcn_action_synthetic_smoke --seeds 3 --vary optim.lr=0.0001
  CLI --has "a batch:" -- preview configs/recipes/pose_tcn_action_synthetic_smoke.yaml --output '{home}/preview.png'
  CLI --has "ms per step" -- analyze profile configs/recipes/pose_tcn_action_synthetic_smoke.yaml --out '{home}/profile'
  CLI --has "features: pixels" -- analyze explore dataset:1 --out '{home}/explore'
  ```
- **Proof.** `studies/*.png` and the table on the command line, which has the same numbers as the page.

## Gotchas

- The numbers come from seconds of training on made-up data. They show that the table works, not that a variant is better.
- `Explore data` compares pixels unless a model is chosen; the choice with DINOv2 downloads weights.
- `cvlib preview` and `cvlib analyze` write into the current folder unless told where: give `--output` or `--out`.
- A study counts as finished when all its jobs ended, failed ones too: read `3/3` in the table.

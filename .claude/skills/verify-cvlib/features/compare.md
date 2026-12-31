# Compare results

A user puts finished runs and published models next to each other. The page names the best score, says what makes them hard to compare, and
exports the table.

## Sub-features

- `compare-own` compares marked experiments.
- `compare-paper` adds a published model.
- `compare-fair` says what differs, and that other data or metrics cannot be ranked.
- `compare-samples` lists what changed sample by sample between two runs.
- `compare-export` saves the table as Markdown or CSV.
- `compare-cli` prints the same table, and the samples.

## How to get to it (user POV)

- GUI: `Experiments` → mark runs → `Compare selected (N)`; a finished training → `Compare with published models or other experiments →`;
  `Compare` in the menu.
- `cvlib compare JOB JOB [MODEL]` and `cvlib analyze compare JOB JOB` in a terminal; `/compare JOB JOB` in the terminal interface.

## Driving it with control.py

Preconditions: two finished jobs of one recipe, jobs 1 and 2. In a fresh run:

```bash
CLI queue add pose_tcn_action_synthetic_smoke --name "verify 1" --set schedule.epochs=2
CLI queue add pose_tcn_action_synthetic_smoke --name "verify 2" --set schedule.epochs=2
B job 1
B job 2
```

- **Own runs.** The address is `/compare?jobs=1,2`; the block says `Same` for metric and evaluation data.
  ```bash
  B open /experiments
  B check --role checkbox --name "#1"
  B check --role checkbox --name "#2"
  B click --role button --name "Compare selected (2)"
  B wait-url '/compare'
  B wait --role region --name "Can they be compared?" --has "Same"
  ```
- **A published model.** The block now says `different metrics: these scores cannot be compared`.
  ```bash
  B select --label "Add a published model" --option resnet50_imagenet
  B wait --role region --name "Can they be compared?" --has "different metrics"
  B screenshot compare/page
  ```
- **Sample by sample.** The card says how many samples got better and worse; two equal trainings have no difference.
  ```bash
  B wait --testid samples --has action-
  ```
- **Export.** The files have one row per run and one for the model.
  ```bash
  B download --role link --name "Export Markdown" --to compare/comparison.md
  B download --role link --name "Export CSV" --to compare/comparison.csv
  ```
- **Command line.** The rows equal those of the file.
  ```bash
  CLI --has "different metrics" -- compare 1 2 resnet50_imagenet
  CLI --has "samples:" -- analyze compare 1 2
  ```
- **Proof.** `compare/page.png`, `compare/comparison.md` and the output in `steps.jsonl`.

## Gotchas

- The names of the checkboxes are `Select #1` and so on; `#1` also fits `#10`. Use `--nth` in a run with many jobs.
- The menu of published models shows titles; `--option` also takes the recipe's name.
- `Input size` with `unknown` is right for this recipe: it has no pictures.
- The scores come from made-up data. The proof is that page, file and command agree.
- The board of published models below on the page can queue evaluations of them; those download weights and data and are not driven.

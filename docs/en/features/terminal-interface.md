# Terminal interface

`cvlib` without arguments opens a full-screen view of the machine and the experiment queue in the terminal, made for lab
machines without a screen that are reached over SSH.

![The five panels: GPUs, system, queue, run and command line](../../images/terminal.webp)

*The numbers in the picture are made up.*

## Purpose and scope

- See the GPUs, the queue and the curves of a run; queue, pause, compare and export with commands; no browser and no port.
- Training goes on after the terminal closes: the [background service](scheduler.md#one-scheduler-per-queue) runs the
  queue, the interface only shows it. Opening it starts the service when nobody runs the queue.
- One-line commands (`cvlib train …`) are unchanged. Without a terminal (a script, a pipe) `cvlib` prints its help.
- Not included: labelling and the graph editor ([Server and GUI](server-and-gui.md)).
- Checked with simulated `nvidia-smi` output only; the GPU panel has not been seen on a machine with a GPU yet.

## Source

| File | Role |
|---|---|
| [`cvlib/tui/app.py`](../../../cvlib/tui/app.py) | `CvlibApp`: layout, keys, polling, the command line; `run(db)` |
| [`cvlib/tui/pages.py`](../../../cvlib/tui/pages.py) | Log, curves, comparison, help, confirmation, the steps of a new experiment |
| [`cvlib/tui/commands.py`](../../../cvlib/tui/commands.py) | `COMMANDS`, `execute`, `suggestions`; independent of the screen (`UI` protocol) |
| [`cvlib/tui/data.py`](../../../cvlib/tui/data.py) | `Backend`: `refresh()` → `Snapshot`, `run_view(job)` → `RunView` |
| [`cvlib/tui/panels.py`](../../../cvlib/tui/panels.py), [`draw.py`](../../../cvlib/tui/draw.py) | Pure functions from data to coloured lines; meters, braille graphs, banner |
| [`cvlib/tui/theme.py`](../../../cvlib/tui/theme.py), [`i18n.py`](../../../cvlib/tui/i18n.py), [`settings.py`](../../../cvlib/tui/settings.py) | Colours, texts (English, Traditional Chinese), what is remembered |
| [`cvlib/compare.py`](../../../cvlib/compare.py) | `Results`: best value, paper number, size and speed per job ([comparison report](comparison-report.md)) |

## Using it

```bash
cvlib
```

In a [working copy](../guides/setup.md) it needs the extra `tui`. `/guide` lists the first steps from data to a comparison.

### Panels and keys

| Key | Effect |
|---|---|
| `1`–`5` | GPU, system, queue, run, command line |
| `↑` `↓`, `PgUp` `PgDn` | select a job, scroll a page |
| `Enter`, `l` | curves of the job, its log |
| `p`, `r`, `x` | pause, resume, cancel (asks first) |
| `+`, `-` | priority |
| `Space`, `c` | mark a job, compare the marked ones (none marked: the latest runs) |
| `n` | new experiment: task, recipe, data, settings, job |
| `/` | command line; `Tab` completes, `↑` `↓` choose a completion, or an earlier line when it is empty |
| `t`, `?`, `q` | next colours, help, leave |

On a page (log, curves, `/guide` …), `/` closes it and opens the command line. Letters are text while the command line has the focus; `Esc` leaves it. `Ctrl+C` empties the line, or leaves when it is empty.

From 120 columns on, all panels are visible; below that one at a time. The word art needs 34 rows. The smallest size is
80 × 24.

### Commands

| Command | Effect |
|---|---|
| `/new` | the same as `n` |
| `/train RECIPE`, `/eval`, `/predict`, `/bench`, `/export` | queue a job; the options are those of the one-line command, plus `--name`, `--gpus`, `--priority` |
| `/external FILE …` | evaluate a model from outside cvlib ([external models](external-models.md)) |
| `/sweep RECIPE optim.lr=0.01,0.02 train.batch=8,16` | one training per combination |
| `/study [ls\|parts\|check\|add\|show\|table] …` | several seeds, ablations and their table ([experiment design](experiment-design.md)) |
| `/analyze robust\|features\|pictures JOB …`, `/analyze compare JOB JOB`, `/analyze explain JOB IMAGE` … | how models behave ([model analysis](model-analysis.md)) |
| `/preview RECIPE [--count N] [--output FILE.png]`, `/analyze explore SOURCE …`, `/analyze profile RECIPE` | what goes into the model, what is in the data, where the time goes ([data exploration](data-exploration.md)) |
| `/scene ls\|import\|estimate\|check\|split\|snapshot …` | photos with cameras ([3-D scenes](scenes.md)); `estimate` becomes a job |
| `/queue [all\|active\|done\|failed]` | what the queue panel shows |
| `/pause`, `/resume`, `/cancel [JOB …]`, `/priority JOB N` | without a number: the selected job |
| `/watch [JOB]`, `/log [JOB]` | full-screen curves, log |
| `/compare [JOB … PUBLISHED_MODEL …] [--export FILE.md\|FILE.csv]` | [side by side](comparison-report.md), with what makes them hard to compare |
| `/data …` | `cvlib annotate …`: `ls`, `practice`, `new`, `add-images`, `import`, `train`, `export`, `snapshot` |
| `/try RECIPE [--set key=value …]` | one batch through a training ([own training](own-training.md#try-one-batch)) |
| `/modules [ls\|add FILE\|rm NAME\|check COMPONENT]` | [own modules](own-modules.md) |
| `/models [TASK or NAME]`, `/weights [list\|fetch NAME]` | recipes with published results, official weights |
| `/gpu`, `/service [status\|start\|stop]` | processes on the GPUs, the background service |
| `/guide` | the first steps, with the same marks as on the overview of the GUI |
| `/theme`, `/lang`, `/help`, `/exit` | settings, help, leave |

A recipe is a name (`yolox_s_coco`) or a YAML file. `/eval`, `/predict`, `/bench` and `/export` also take the number of a
training job: its recipe, overrides and `best.pt` are used. Paths are relative to the directory `cvlib` was started in.

```text
/train yolox_s_coco --set schedule.epochs=50 train.batch=16
/eval 12
/compare 12 13 --export table.md
```

### Colours, characters, language

`/theme dark | light | contrast | mono`. The number of colours follows the terminal (`COLORTERM`, `TERM`), and `NO_COLOR`
removes them. On the Linux console, or when the locale is not UTF-8, everything is drawn in ASCII and in English;
`/theme ascii` and `/theme unicode` (or `CVLIB_ASCII=1` / `0`) decide it by hand. The language follows `LANG` until `/lang`
changes it. Settings are kept in `$CVLIB_HOME/tui.json`, earlier command lines in `$CVLIB_HOME/tui_history`.

Inside tmux, start it with `tmux -u` when the locale of the machine is not UTF-8. To select text with the mouse, hold Shift.

## How it works

- `CvlibApp.poll` reads everything once a second in a thread. `PRAGMA data_version` tells whether the database changed; an
  idle queue is not read again. Metrics are read from the last seen id on. With 1000 jobs and 100 000 measurements on
  200 × 60 the interface needs about 2–3 % of a CPU core when idle.
- Slow commands (they load PyTorch or start a program) run in a thread; a mistake becomes a message, never an exit.
- The interface opens no port. Whoever can read `$CVLIB_HOME` can read the queue; a new one is private to its owner.
- The remaining time comes from the last 60 progress values of the present run.
- Paper numbers are shown for built-in recipes in the unit of the metric (0.405 is 40.5 AP).

## Tests

[`tests/test_tui.py`](../../../tests/test_tui.py): pictures at three sizes in both languages (`tests/data/tui/`;
`CVLIB_UPDATE_PICTURES=1` writes them again), every command with a right and a wrong call, the whole way from a new
experiment to the comparison with the keyboard only and with a real training job on the CPU, and four real pseudo-terminals.

## Extending

- A command: a function with `@command(name, arguments, completion, slow)` in `commands.py`, its place in `_ORDER`, and the
  text `c_<name>` in `i18n.py`.
- A panel or a page: draw it in `panels.py` as a function of data, width and height; every line must fit the width in
  terminal cells (`draw.fit`; a Chinese character takes two).

## Related

[Scheduler](scheduler.md) · [Server and GUI](server-and-gui.md) · [Evaluation and benchmarks](evaluation-and-benchmarks.md) ·
[Decisions D30–D32](../design/decisions.md)

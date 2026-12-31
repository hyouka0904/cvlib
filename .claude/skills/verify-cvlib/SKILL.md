---
name: verify-cvlib
description: Drive the real cvlib the way a user does and capture proof - the web GUI (also what the desktop app shows) in a real browser with a real server and scheduler, plus the CLI and the terminal interface. Use to prove that a change in cvlib/ or web/ works, to reproduce a bug a user would see, or before saying that a GUI, queue, labelling, comparison or tracking change is done.
---

# Verify cvlib

One script starts a disposable cvlib (own data folder, port, key, browser), drives it and stops it:

```bash
C=.claude/skills/verify-cvlib/scripts/control.py   # from the repository root
RUN=my-change                                      # a new name for every run
$C up $RUN                                         # about 10 s; add --models for tracking (1 to 3 minutes)
$C doctor $RUN
# … drive a feature from features/ …
$C down $RUN

$C replay labels together                           # or: all steps of these features, each in a run of its own
```

It works on Linux, macOS and Windows. In PowerShell write `python .claude/skills/verify-cvlib/scripts/control.py up my-change`; the steps are the same.

| Surface | Role | Driven with |
|---|---|---|
| Web GUI | primary; the desktop app shows the same pages | `$C browser $RUN …` |
| CLI `cvlib …` | second view of the same data | `$C cli $RUN -- …` |
| Terminal interface (`cvlib` alone) | shares the queue with the GUI | `$C tui $RUN …` |

This proves one change on the real thing. It does not replace the tests: `pytest`, `npm test` and the browser flows in `web/e2e`
([testing guide](../../../docs/en/guides/testing.md)). The selectors there are the best source for a page the map does not cover.

## Launch

`up` needs `.venv` (`uv sync --extra dev --extra server --extra export --extra tui`), `web/node_modules` (`npm ci` in `web/`) and
for the terminal interface `tmux` (on Windows nothing: it opens a console window). It rebuilds the GUI when `web/src` is newer than the bundle (about a minute), makes a data folder in
the system's temporary folder (`cvlib-verify-RUN-…`) with synthetic pictures and videos, starts server and scheduler through `scripts/e2e_home.py`, opens
Chromium and signs in. It returns when the API answers and the scheduler runs, and prints the doctor's lines.

- Runs are independent: several can be up at once. Each has its own CPU jobs, so they slow each other down: on 4 cores start one run with
  `--models` at a time (`replay` does its files one after another unless you give `--jobs`).
- The GPU is hidden from every run (`CUDA_VISIBLE_DEVICES=""`): jobs run on the CPU.
- `--models` trains a detector and a keypoint model and downloads the official YOLOX-tiny weights once.
  Files of the map that need it say so.
- Python changes need a new run: the server keeps the code it started with. The same holds for a changed GUI.

## Doctor

`$C doctor $RUN` only reads. All lines `ok` and exit code 0 mean: this run's own server and browser are alive, the key works and
is required, the scheduler runs, and server and GUI are built from the present sources. Run it first when anything looks off. On a
`BAD` line do not go on: `down`, then `up` under a new name. Never drive an instance that `up` did not start.

## Drive

`$C browser $RUN --help` lists the steps. Each is one user action in a browser that stays open, prints the address it ended on, and
fails (exit code 1) when the action fails or the page logs an error.

```bash
$C browser $RUN open /data
$C browser $RUN click --role button --name "New project"
$C browser $RUN wait --role status --has "Added"
```

- Prefer `--role` with `--name`, `--label` and `--testid`; the page is in English. `snapshot` shows the roles and names of a page.
- `wait` for a result instead of sleeping. `--has` minds upper and lower case.
- `api PATH` only reads. Use it to check what an action stored, never to do the action. `--get annotations.*.label_id --is '[1,2]'` waits until
  that part of the answer has this value.
- `drag` and `click-at` count in pixels of the picture in an annotation editor.
- `--who bo` does the step in the browser of a second person, with its own name and settings.
- A browser confirmation (`Remove …?`) is accepted and printed.

`$C cli $RUN -- annotate ls` runs `cvlib annotate ls` on the data of the run, from the repository root; `{home}` in an argument
is the data folder of the run. `--has TEXT` and `--fails` before the `--` check output and refusal.

`$C tui $RUN start` (returns when the command line is there), then `send` keys (`Enter`, `Escape`, `Down`; anything else is typed) and `show TEXT`, which waits up to a
minute for the text and prints the screen.

## Evidence

Everything lands in `runs/verify/RUN/` (ignored by git), and survives `down`:

- `steps.jsonl`: every step with address, result, failure and browser errors; every CLI call with output and exit code;
- what you ask for: `snapshot NAME`, `screenshot NAME`, `download TARGET --to NAME`;
- `server.log`, `browser-WHO.log`;
- after a failed `replay`: `failure.png`, the page at that moment.

What counts as proof:

1. The user's own path: buttons, keys, commands. Not a request to the API, not a call into Python.
2. The action **and** the state after it: the step that did it, then a `wait`, `snapshot` or `screenshot` of the result.
3. The side effect in a second view: `api`, `cli`, a reload of the page, or the downloaded file.
4. Look at the screenshot yourself before you report it.
5. A bug fix: the same steps fail on the code before the fix and pass after it.

Smoke recipes train for seconds on made-up pictures. They prove that things run, **never** how good a model is: report no score as a
result. Do not make up a server answer; what cannot run here (a camera, COLMAP where it is not installed, weights that cannot be fetched) is
reported as not verified, with the reason.

## Cleanup

`$C down $RUN` stops the browser, the terminal, the server and the scheduler service of that run, by the process numbers it noted, and
deletes its data folder. It fails and keeps the folder when something does not stop. Run it after a failed attempt, too. Never use
`pkill`, `taskkill /IM` or `cvlib daemon stop` by hand: the user may run a cvlib of their own. Delete old evidence only when it is yours.

## Features

[features/README.md](features/README.md) is the map: what a user can do, every way to it, the exact steps and the state that proves
it. Verify every entry point that your change touches, not only the first one. When a step no longer holds, find out whether the app or the
map is wrong, and correct the map in the same change.

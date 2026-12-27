# Installing cvlib

For using cvlib. To change its code, set up a [working copy](setup.md) instead. Why it works this way:
[decision D38](../design/decisions.md).

## What you need

- Linux (x86-64) or Windows 10/11 (64 bit), and about 5 GB of disk space, up to 10 GB with a CUDA build of PyTorch. macOS
  is written but not tested.
- Neither Python, Node.js, Docker nor administrator rights. An NVIDIA card needs only its driver.

> [!NOTE]
> The commands below download the newest [release](https://github.com/hyouka0904/cvlib/releases). As long as that page is
> empty, use a [working copy](setup.md).

## Install

Linux, also over SSH:

```bash
curl -LsSf https://github.com/hyouka0904/cvlib/releases/latest/download/install.sh | sh
```

Windows: download and open `cvlib-setup.exe` from the [releases](https://github.com/hyouka0904/cvlib/releases). It has no
signature yet, so Windows shows a warning: *More info*, *Run anyway*. Or in PowerShell:

```powershell
irm https://github.com/hyouka0904/cvlib/releases/latest/download/install.ps1 | iex
```

Then type `cvlib` in a new terminal, or open *cvlib* from the system's menu. The first page of the app and `/guide` in the
terminal lead from data to a first comparison.

The installer downloads its own Python, chooses the PyTorch build for the graphics card, and adds the desktop app if the
computer has a screen. Options go after `sh -s --`, on Windows into `$env:CVLIB_OPTIONS`:

| Option | Meaning |
|---|---|
| `--app`, `--no-app` | with or without the desktop app |
| `--torch auto` | `auto` by the card and its driver, `cpu`, a CUDA build such as `cu126`, or `pypi` for PyPI's build |
| `--version 0.2.0` | this release instead of the newest |
| `--wheel FILE` | a file instead of a release (packages are still downloaded) |

```bash
curl -LsSf https://github.com/hyouka0904/cvlib/releases/latest/download/install.sh | sh -s -- --no-app --torch cpu
```

## Update, add packages, remove

In the app under *Settings → Installation*, or:

```bash
cvlib self                  # version, folder, added packages
cvlib self update           # the newest release
cvlib self add timm         # a package for your own modules
cvlib self remove timm
cvlib self repair           # build the environment anew with the same version and packages
cvlib self uninstall        # the program only; your data in ~/.cvlib stays
```

- An update prepares the new version beside the old one and switches at the end. If it fails, the old one goes on working.
  Jobs that are running end with the version they began with.
- Added packages stay after an update. PyTorch cannot be added or replaced this way: use `--torch` when installing.
- If a server is open to other machines, packages can be added from its page only with `cvlib serve --own-modules`.

## Where things are

| | Linux | Windows |
|---|---|---|
| Program | `~/.local/share/cvlib` | `%LOCALAPPDATA%\cvlib` |
| Command | `~/.local/bin/cvlib` | `%LOCALAPPDATA%\cvlib\bin\cvlib.cmd` |
| Your data | `~/.cvlib` | `%USERPROFILE%\.cvlib` |

`CVLIB_INSTALL_DIR` changes the first, `CVLIB_BIN_DIR` (not on Windows) the second, `CVLIB_HOME` the last. `CVLIB_RELEASES` names another place
with the files of a release (a web address or `file://…`), for machines without access to GitHub.

## How it works

`install.sh` and `install.ps1` fetch [uv](https://docs.astral.sh/uv/) from GitHub, check its SHA-256, and run
[`cvlib/selfinstall.py`](../../../cvlib/selfinstall.py) with a Python that uv provides. That file uses the standard library
only; `cvlib self` and the settings page (`/api/install`) call the same functions. It reads `latest.json` of the release,
checks the wheel's SHA-256 and makes the environment `envs/<n>`. Built-in recipes of each version are kept in `share/<n>`,
because older jobs name them.

## Making a release

1. Set `__version__` in `cvlib/__init__.py`, start the *Release* workflow by hand on `claude` (a trial that publishes nothing), and
   merge into `main`.
2. Push the tag `v<version>`. [`release.yml`](../../../.github/workflows/release.yml) builds the GUI, the wheel and
   `cvlib-setup.exe`, installs them on a clean Ubuntu image and on Windows, and publishes only if that worked.

The same workflow runs without publishing when a file of the installer changes on `claude`. The files can be made by hand,
after `npm run build` in `web/`:

```bash
python packaging/make_release.py dist-release
```

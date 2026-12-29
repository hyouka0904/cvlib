# Desktop app

`cvlib app` opens the GUI in a window of its own, for this computer or for a lab machine over SSH.

![The first page: this computer, or another machine over SSH](../../images/desktop-app.webp)

## Purpose and scope

- The same pages as in the browser ([Server and GUI](server-and-gui.md)), without an address, port or key to copy.
- Files are chosen in the system's file window; a notification appears when a job ends.
- Another machine needs only SSH: it opens no port, and nothing is copied to it. cvlib with the `server` extra and the built
  GUI must be installed there.
- Closing the window does not stop training: jobs belong to the [background service](scheduler.md#one-scheduler-per-queue).
- `cvlib serve` with a browser stays available.
- Checked on Linux (virtual screen) and in CI on Ubuntu and Windows. Not checked: macOS, and the look of the notification on
  Windows.

## Use

The [installer](../guides/install.md) adds the app if the computer has a screen; in a working copy use the extra `app`.

```bash
cvlib app                          # the first page asks which machine
cvlib app --local                  # this computer at once
cvlib app me@lab-machine           # or a name from ~/.ssh/config, or host:port
cvlib app lab --command "~/envs/cv/bin/cvlib"   # how cvlib is started there, if it is not found
```

- **Signing in** uses the system's `ssh` with your keys, agent and `~/.ssh/config`. When `ssh` asks for a password, a key's
  passphrase or whether to trust a new machine, the question appears in the window. Answers are not stored.
- **Finding cvlib** on the other machine: the `PATH` of a login shell, then `~/.local/bin/cvlib`, then
  `~/cvlib/.venv/bin/cvlib`; otherwise enter the command under *More*.
- **A lost connection** is shown over the page. The app tries again by itself (at once, then after 3, 10, 30 and 60 s)
  as long as no password is needed, or use *Reconnect*. The page stays as it is, unsaved work included.
- **Switching** to another machine: the button above *Settings*.
- **File windows**: *Browse…* (or *File…* and *Folder…*) beside a path. On another machine the same button shows that
  machine's folders.
- On Linux the window needs some libraries of the system; if any is missing, `cvlib app` names the packages to install.
- Closing with unsaved changes asks first.

## Source

| File | Role |
|---|---|
| [`cvlib/app/window.py`](../../../cvlib/app/window.py) | `run()`, `App` (state, reconnecting, notifications), `Bridge` (functions the pages may call) |
| [`cvlib/app/connection.py`](../../../cvlib/app/connection.py) | `Connection`: the server process here or behind `ssh` |
| [`cvlib/app/server.py`](../../../cvlib/app/server.py) | `cvlib serve --for-app`: the server of one window |
| [`cvlib/app/askpass.py`](../../../cvlib/app/askpass.py) | Program that `ssh` runs to ask something (`cvlib-askpass`) |
| [`cvlib/app/hosts.py`](../../../cvlib/app/hosts.py) | Names of machines, `$CVLIB_HOME/app.json` |
| [`cvlib/app/notify.py`](../../../cvlib/app/notify.py) | System notifications |
| [`cvlib/app/start.html`](../../../cvlib/app/start.html), [`page.js`](../../../cvlib/app/page.js) | First page; what is added to the GUI's pages |
| [`web/src/lib/desktop.ts`](../../../web/src/lib/desktop.ts), [`Browse.tsx`](../../../web/src/components/Browse.tsx) | The GUI's side: `useAppWindow()`, the file button |

## How it works

```mermaid
flowchart LR
  W[Window] -->|HTTP with key, 127.0.0.1| P[local port]
  P -->|ssh -L| S[cvlib serve --for-app]
  S --> D[(database)]
  B[background service] --> D
```

- One `ssh` process signs in, forwards one local port and starts the server, which listens on `127.0.0.1` of its machine
  only. On this computer the server is started directly.
- The server prints one JSON line (`cvlib_app`, `port`, `token`, `version`, `host`, `pid`, or `error`) and ends when its
  input closes, so none is left behind when the connection breaks.
  On Windows it looks at the input four times a second and never waits in a read, which would stop libraries from loading.
- The port on this computer stays the same per machine (a second window takes the next one), so the pages keep their settings and go on after a reconnect.
- `ssh` starts `cvlib-askpass`, which hands the question to the window over a local socket protected by a random secret.
- Every window has its own storage folder in `$CVLIB_HOME/app/`. `app.json` (readable by its owner only) holds names,
  commands and ports of machines and the language, no passwords.
- The first page follows the language of the system until its button (top right) changes it. The pages of a machine then start in
  that language, until another one is chosen there.
- Pages can call `pick`, `home`, `reconnect` and the like, nothing else. `pick` works only when the pages come from this
  computer.
- Linux: when the system forbids programs to build a sandbox (Ubuntu 24.04 outside apt, or as root), the web engine runs
  without its own. It only shows cvlib's pages.

`CVLIB_SSH` replaces the `ssh` program (used by the tests).

## Tests

[`tests/test_app.py`](../../../tests/test_app.py) (no window; a stand-in for `ssh`),
[`tests/test_app_window.py`](../../../tests/test_app_window.py) (the real window), and the [browser flows](../guides/testing.md)
against the app's server.

## Related

[Server and GUI](server-and-gui.md) · [Scheduler](scheduler.md) · [Terminal interface](terminal-interface.md) ·
[decision D34](../design/decisions.md#d34-desktop-app-the-systems-web-view-and-the-users-ssh)

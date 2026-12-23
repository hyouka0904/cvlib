"""Job worker: holds the job lock while the job command runs, then records its exit code.

A stop signal goes to the worker and the command alike. The worker stays until the command has really ended: before that
its GPU is not free, and its files are still open.

Usage: python -m cvlib.scheduler.worker <work_dir> -- <command ...>
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

from cvlib.scheduler.proc import EXIT_NAME, LOCK_NAME, FileLock


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 3 or argv[1] != "--":
        print(__doc__, file=sys.stderr)
        return 2
    work_dir, cmd = Path(argv[0]), argv[2:]
    lock = FileLock(work_dir / LOCK_NAME)
    if not lock.acquire():
        print(f"another worker holds {work_dir / LOCK_NAME}", file=sys.stderr)
        return 75
    stopped: list[int] = []
    signals = [getattr(signal, name) for name in ("SIGTERM", "SIGBREAK") if hasattr(signal, name)]
    # (a function, not SIG_IGN, which the command would inherit)
    before = {n: signal.signal(n, lambda number, _: stopped.append(number)) for n in signals}
    try:
        (work_dir / EXIT_NAME).unlink(missing_ok=True)
        code = subprocess.call(cmd)
        if code == 0 or not stopped:
            (work_dir / EXIT_NAME).write_text(str(code))
            return code
    finally:
        lock.release()
        for n, handler in before.items():
            signal.signal(n, handler)
    # no result: when nobody asked the scheduler to stop it (the machine shuts down), the job is started again
    if sys.platform != "win32":
        os.kill(os.getpid(), stopped[0])
    return code


if __name__ == "__main__":
    raise SystemExit(main())

"""Job worker: holds the job lock while the job command runs, then records its exit code.

Usage: python -m cvlib.scheduler.worker <work_dir> -- <command ...>
"""

from __future__ import annotations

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
    try:
        (work_dir / EXIT_NAME).unlink(missing_ok=True)
        code = subprocess.call(cmd)
        (work_dir / EXIT_NAME).write_text(str(code))
        return code
    finally:
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())

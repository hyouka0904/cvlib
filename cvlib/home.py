"""Where cvlib keeps its data. Only the standard library: the interfaces start without PyTorch."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def cvlib_home() -> Path:
    """``$CVLIB_HOME`` (default ``~/.cvlib``). A new one is readable by its owner only: on a shared machine it holds
    the queue, which starts programs, and the key of the server."""
    home = Path(os.environ.get("CVLIB_HOME", Path.home() / ".cvlib"))
    if not home.exists():
        try:
            home.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError:  # a read-only place: whoever writes there says so
            pass
    return home


def share_dir() -> Path:
    """The folder with ``configs`` and ``benchmarks``: the repository, or what the installed package brings along."""
    package = Path(__file__).resolve().parent
    if (package.parent / "pyproject.toml").is_file() and (package.parent / "configs").is_dir():
        return package.parent
    # an installation of cvlib.selfinstall keeps them outside the environment, which an update removes
    env = Path(sys.prefix)
    kept = env.parent.parent / "share" / env.name
    return kept if env.parent.name == "envs" and (kept / "configs").is_dir() else package / "share"


def home_is_shared() -> bool:
    """Whether other users of this machine can look into (or write to) the cvlib home."""
    if os.name != "posix":
        return False
    try:
        st = cvlib_home().stat()
    except OSError:
        return False
    return st.st_uid == os.getuid() and bool(st.st_mode & 0o077)

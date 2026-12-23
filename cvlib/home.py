"""Where cvlib keeps its data. Only the standard library: the interfaces start without PyTorch."""

from __future__ import annotations

import os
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


def home_is_shared() -> bool:
    """Whether other users of this machine can look into (or write to) the cvlib home."""
    if os.name != "posix":
        return False
    try:
        st = cvlib_home().stat()
    except OSError:
        return False
    return st.st_uid == os.getuid() and bool(st.st_mode & 0o077)

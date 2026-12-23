"""What ``ssh`` starts to ask something (``SSH_ASKPASS``): passes the question on to the app.

The answer goes from the window to ``ssh`` and is kept nowhere. The address of the app and a secret of this one
connection are in the environment, so no other program can ask for or answer a password.
"""

from __future__ import annotations

import json
import os
import socket
import sys

ENV = "CVLIB_ASKPASS"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    port, _, secret = os.environ.get(ENV, "").partition(":")
    if not port.isdigit():
        return 1
    question = {"secret": secret, "text": " ".join(argv), "kind": os.environ.get("SSH_ASKPASS_PROMPT", "")}
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=10) as con:
            con.settimeout(None)
            with con.makefile("rw", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(question) + "\n")
                f.flush()
                answer = json.loads(f.readline() or "{}").get("answer")
    except (OSError, ValueError):
        return 1
    if answer is None:
        return 1
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")  # type: ignore[union-attr]
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

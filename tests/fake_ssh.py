"""Stands in for ``ssh`` in test_app.py: asks for a password through SSH_ASKPASS, forwards a port, runs the command."""

import os
import socket
import subprocess
import sys
import threading


def pump(a: socket.socket, b: socket.socket) -> None:
    try:
        while data := a.recv(65536):
            b.sendall(data)
        b.shutdown(socket.SHUT_WR)
    except OSError:
        pass


def forward(listener: socket.socket, port: int) -> None:
    while True:
        con, _ = listener.accept()
        try:
            to = socket.create_connection(("127.0.0.1", port))
        except OSError:
            con.close()
            continue
        for pair in ((con, to), (to, con)):
            threading.Thread(target=pump, args=pair, daemon=True).start()


def main() -> int:
    args = sys.argv[1:]
    split = args.index("--")
    host, command = args[split + 1:]
    _, local, _, remote = args[args.index("-L") + 1].split(":")
    if password := os.environ.get("FAKE_SSH_PASSWORD"):
        for _ in range(3):
            asked = subprocess.run([os.environ["SSH_ASKPASS"], f"{host}'s password: "], capture_output=True, text=True)
            if asked.returncode == 0 and asked.stdout.rstrip("\n") == password:
                break
            print("Permission denied, please try again.", file=sys.stderr)
        else:
            print(f"{host}: Permission denied (publickey,password).", file=sys.stderr)
            return 255
    listener = socket.create_server(("127.0.0.1", int(local)))
    threading.Thread(target=forward, args=(listener, int(remote)), daemon=True).start()
    print("Welcome to the lab!", flush=True)  # login scripts write too
    return subprocess.run(["sh", "-c", command]).returncode


if __name__ == "__main__":
    raise SystemExit(main())

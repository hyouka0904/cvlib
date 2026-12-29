"""Windows: read the screen of another process's console and type into it (tmux does this elsewhere).

winconsole.py PID show | send KEY. A program of its own, as a process can belong to one console only.
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

NAMED = {"Enter": "\r", "Escape": "\x1b", "Tab": "\t", "Space": " ", "BSpace": "\x7f", "Up": "\x1b[A", "Down": "\x1b[B",
         "Right": "\x1b[C", "Left": "\x1b[D", "PgUp": "\x1b[5~", "PgDn": "\x1b[6~"}


class Info(ctypes.Structure):
    _fields_ = [("size", wintypes._COORD), ("cursor", wintypes._COORD), ("attributes", wintypes.WORD),
                ("window", wintypes.SMALL_RECT), ("largest", wintypes._COORD)]


class Key(ctypes.Structure):
    _fields_ = [("down", wintypes.BOOL), ("repeat", wintypes.WORD), ("code", wintypes.WORD), ("scan", wintypes.WORD),
                ("char", wintypes.WCHAR), ("state", wintypes.DWORD)]


class Record(ctypes.Structure):
    _fields_ = [("type", wintypes.WORD), ("key", Key)]


def main() -> int:
    pid, action, *args = sys.argv[1:]
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateFileW.restype = wintypes.HANDLE
    api.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                wintypes.DWORD, wintypes.HANDLE]
    api.ReadConsoleOutputCharacterW.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes._COORD,
                                                wintypes.LPDWORD]
    api.GetConsoleScreenBufferInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Info)]
    api.WriteConsoleInputW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Record), wintypes.DWORD, wintypes.LPDWORD]

    def must(ok: object) -> None:
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())

    def console(name: str) -> int:
        h = api.CreateFileW(name, 0xC0000000, 3, None, 3, 0, None)  # read and write, shared, existing
        must(h != wintypes.HANDLE(-1).value)
        return h

    api.FreeConsole()
    must(api.AttachConsole(int(pid)))
    n = wintypes.DWORD()
    if action == "show":
        out, info = console("CONOUT$"), Info()
        must(api.GetConsoleScreenBufferInfo(out, ctypes.byref(info)))
        w = info.window
        width = w.Right - w.Left + 1
        for y in range(w.Top, w.Bottom + 1):
            line = ctypes.create_unicode_buffer(width + 1)
            must(api.ReadConsoleOutputCharacterW(out, line, width, wintypes._COORD(w.Left, y), ctypes.byref(n)))
            print(line[:n.value].rstrip())
        return 0
    key = args[0]
    text = chr(ord(key[2].upper()) - 64) if key.startswith("C-") and len(key) == 3 else NAMED.get(key, key)
    keys = [Record(1, Key(down, 1, 0, 0, c, 0)) for c in text for down in (True, False)]
    must(api.WriteConsoleInputW(console("CONIN$"), (Record * len(keys))(*keys), len(keys), ctypes.byref(n)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

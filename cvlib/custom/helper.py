"""A process of its own that loads and tries out the user's modules for the interfaces.

An endless loop, a crash or ``sys.exit()`` in the user's file ends this process, not the server or the terminal
interface; the next question starts a new one. It speaks one JSON object per line on stdin and stdout.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path
from typing import Any

from cvlib.custom.errors import CustomError
from cvlib.custom.sources import Source, check_enabled, files_stamp, sources
from cvlib.home import cvlib_home
from cvlib.scheduler.proc import popen_kwargs, terminate_tree

ENV = "CVLIB_CUSTOM_HELPER"
REMEMBER = 300.0  # seconds


def inside() -> bool:
    return os.environ.get(ENV) == "1"


class Helper:
    def __init__(self, timeout: float = 60.0) -> None:
        self.timeout = timeout
        # questions that got no answer in time, not asked again for a while unless a file changes
        self._hopeless: dict[str, tuple[Any, float, str]] = {}
        self._proc: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._home = ""
        self._lock = threading.Lock()

    def ask(self, what: str, timeout: float | None = None, **args: Any) -> Any:
        """The answer to one question; ``CustomError`` when the user's code stops the process or never returns."""
        check_enabled()
        limit = timeout or self.timeout
        question = json.dumps({"what": what, **args})
        with self._lock:
            stamp, until, message = self._hopeless.get(question, (None, 0.0, ""))
            if time.monotonic() < until and stamp == files_stamp():
                raise CustomError(message)
            proc = self._start()
            try:
                assert proc.stdin is not None
                proc.stdin.write(question + "\n")
                proc.stdin.flush()
                line = self._lines.get(timeout=limit)
            except queue.Empty:
                self._stop()
                message = (f"your code did not finish within {limit:.0f} s (does the file start something when it is "
                           "imported? put that under `if __name__ == \"__main__\":`)")
                if len(self._hopeless) > 100:
                    self._hopeless.clear()
                self._hopeless[question] = (files_stamp(), time.monotonic() + REMEMBER, message)
                raise CustomError(message) from None
            except OSError:
                line = None
            if line is None:
                self._stop()
                raise CustomError("the process that runs your code ended unexpectedly")
        answer = json.loads(line)
        if "error" in answer:
            raise CustomError(answer["error"])
        return answer["result"]

    def _start(self) -> subprocess.Popen[str]:
        home = str(cvlib_home())
        if self._proc is not None and self._proc.poll() is None:
            if home == self._home:
                return self._proc
            self._stop()  # it knows the modules of the other home
        env = {**os.environ, ENV: "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.Popen([sys.executable, "-m", "cvlib.custom.helper"], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                                env=env, **popen_kwargs())
        lines: queue.Queue[str | None] = queue.Queue()

        def read() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)

        threading.Thread(target=read, daemon=True, name="own-modules").start()
        self._proc, self._lines, self._home = proc, lines, home
        return proc

    def _stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            terminate_tree(proc.pid, force=True)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(10)

    def close(self) -> None:
        with self._lock:
            self._stop()


_helper = Helper()
atexit.register(_helper.close)


def helper() -> Helper:
    return _helper


def own_components() -> dict[str, Any]:
    """``{"sources": [{"name", "path", "stamp", "components", "problems"}, ...]}``, read again where changed. A file
    that never ends or takes the process down does not keep the others from being listed."""
    from cvlib.custom.listing import own_functions

    check_enabled()
    out = []
    for s in sources():
        try:
            if entry := helper().ask("list", name=s.name):  # none: just removed by another program
                out.append(entry)
        except CustomError as e:
            problem = {**e.problem.to_dict(), "file": e.problem.file or str(s.path)}
            out.append({"name": s.name, "path": str(s.path), "stamp": "", "components": [], "problems": [problem],
                        "experiments": [], "functions": own_functions(s)})
    return {"sources": out}


def ask_about(kinds: list[str], what: str, **args: Any) -> Any:
    """:meth:`Helper.ask` after the files of ``kinds`` were loaded: one that never ends costs its time once, not with
    every change of a graph."""
    known = {s.name for s in sources()}
    for name in dict.fromkeys(k.split(".", 1)[0] for k in kinds):
        if name in known:
            helper().ask("list", name=name)
    return helper().ask(what, **args)


# ---------------------------------------------------------------------------- inside the process
def _describe(source: Source) -> dict[str, Any]:
    from cvlib.custom.listing import describe_experiment, own_functions
    from cvlib.custom.loader import load_source

    try:
        loaded = load_source(source)
    except CustomError as e:
        return {"name": source.name, "path": str(source.path), "stamp": "", "components": [],
                "problems": [e.problem.to_dict()], "experiments": [], "functions": own_functions(source)}
    return {"name": source.name, "path": str(source.path), "stamp": f"{zlib.crc32(repr(loaded.stamp).encode()):08x}",
            "components": [c.describe() for c in loaded.components.values()],
            "problems": [p.to_dict() for p in loaded.problems], "functions": own_functions(source),
            "experiments": [describe_experiment(k, c, line) for k, (c, line) in loaded.experiments.items()]}


def answer(q: dict[str, Any]) -> Any:
    what = q.pop("what")
    if what == "list":
        return next((_describe(s) for s in sources() if s.name == q["name"]), None)
    if what == "graph_info":
        from cvlib.catalog import graph_info

        source = q["source"]
        return graph_info(Path(source["path"]) if set(source) == {"path"} else source, q.get("scale"),
                          bool(q.get("params")))
    if what == "check":
        return check(q["kind"], q.get("inputs") or [[64, 8]], q.get("args") or {})
    raise ValueError(f"unknown question {what}")


def check(kind: str, inputs: list[list[Any]], args: dict[str, Any]) -> list[dict[str, Any]]:
    """Output shapes of a component for inputs ``[channels, stride]``."""
    from fractions import Fraction

    from pydantic import ValidationError

    from cvlib.custom.loader import component
    from cvlib.graph.shapes import Shape

    c = component(kind)
    try:
        values = c.Args.model_validate(args)
    except ValidationError as e:
        raise CustomError("; ".join(f"argument '{'.'.join(map(str, x['loc']))}': {x['msg']}" for x in e.errors())
                          ) from None
    if c.ports_in != "*" and len(inputs) != c.ports_in:
        raise CustomError(f"{kind} takes {c.ports_in} input(s), not {len(inputs)}")
    shapes = c.infer_shape([Shape(int(ch), Fraction(str(st))) for ch, st in inputs], values)
    return [{"channels": s.channels, "stride": str(s.stride), "kind": s.kind, "text": str(s)} for s in shapes]


def main() -> int:
    import cvlib.modules  # noqa: F401  (before the user's files: they may use them)

    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # what the user's code prints is not an answer
    sys.stdout = sys.stderr
    source, sys.stdin = sys.stdin, open(os.devnull, encoding="utf-8")  # noqa: SIM115
    for line in iter(source.readline, ""):
        try:
            result = {"result": answer(json.loads(line))}
        except Exception as e:  # noqa: BLE001
            result = {"error": str(e) or type(e).__name__}
        out.write(json.dumps(result, default=str) + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

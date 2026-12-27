"""Every JSON answer the server gives in a test, against the types of the GUI (``web/src/answers.json``).

``web/scripts/answers.mjs`` writes that file from the GUI's own TypeScript types, as a small part of JSON Schema.
``conftest.py`` puts :func:`check` behind every ``TestClient``: a field that the server renames or leaves out fails the
test that asks for it. Fields that the GUI does not know are no fault.

The browser tests give the answers their pages got to this file as a program (``web/e2e/base.ts``): one JSON object per
line with ``method``, ``url``, ``status`` and ``body``. It prints what is wrong.

``CVLIB_ANSWERS_SEEN=<folder>`` writes which routes and fields the tests came across, one file per process.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import sys
from functools import cache
from pathlib import Path
from typing import Any
from urllib.parse import unquote

FILE = Path(__file__).parents[1] / "web" / "src" / "answers.json"
KINDS: dict[str, Any] = {"string": str, "array": list, "object": dict, "null": type(None), "boolean": bool,
                         "number": (int, float)}
seen: set[str] = set()


@cache
def load() -> tuple[dict[str, Any], dict[str, Any], list[tuple[str, re.Pattern[str], str]]]:
    """Expected answers per route, types, and the routes as patterns, those with more words of their own first."""
    data = json.loads(FILE.read_text(encoding="utf-8"))
    routes = json.loads(FILE.with_name("contract.json").read_text(encoding="utf-8"))["routes"]
    rows = []
    for key in routes:
        method, path = key.split(" ", 1)
        parts = re.split(r"(\{\w+\})", path)
        text = "".join(".+" if p in ("{name}", "{ref}") else "[^/]+" if p.startswith("{") else re.escape(p)
                       for p in parts)
        rows.append((sum(len(p) for p in parts if not p.startswith("{")), method, re.compile(text), key))
    rows.sort(key=lambda r: -r[0])
    return data["answers"], data["types"], [r[1:] for r in rows]


def faults(value: Any, schema: dict[str, Any], types: dict[str, Any], at: str = "", name: str = "") -> list[str]:
    """What is wrong with ``value``; ``name`` is the type it belongs to, for the record of what was seen."""
    if ref := schema.get("$ref"):
        name = ref.rsplit("/", 1)[1]
        return faults(value, types[name], types, at, name)
    if options := schema.get("anyOf"):
        found = [faults(value, o, types, at, name) for o in options]
        if not all(found):
            return []
        # the alternative of the right kind says more than "none of these"
        return min(found, key=lambda f: (f[0].startswith(f"{at}: is "), len(f)))
    if "enum" in schema or "const" in schema:
        allowed = schema.get("enum", [schema.get("const")])
        known = any(value == a and type(value) is type(a) for a in allowed)
        return [] if known else [f"{at}: {value!r} is not one of {allowed}"]
    kind = schema.get("type")
    if kind and (not isinstance(value, KINDS[kind]) or (kind == "number" and isinstance(value, bool))):
        return [f"{at}: is {json.dumps(value)[:60]}, not {kind}"]
    if kind == "array":
        if (parts := schema.get("prefixItems")) is not None:
            if len(parts) != len(value):
                return [f"{at}: has {len(value)} parts, not {len(parts)}"]
            both = enumerate(zip(value, parts, strict=True))
            return [f for i, (v, p) in both for f in faults(v, p, types, f"{at}[{i}]", name)]
        inner = schema.get("items")
        if not inner:
            return []
        return [f for i, v in enumerate(value) for f in faults(v, inner, types, f"{at}[{i}]", name)][:5]
    if kind == "object":
        known, more = schema.get("properties", {}), schema.get("additionalProperties")
        out = [f"{at}: has no {k!r}" for k in schema.get("required", []) if k not in value]
        for k, v in value.items():
            if (part := known.get(k, more)) is not None:
                if k in known:
                    seen.add(f"{name}.{k}")
                out += faults(v, part, types, f"{at}.{k}", f"{name}.{k}" if k in known else name)
        return out[:5]
    return []


def check(method: str, url: str, status: int, kind: str, body: bytes) -> None:
    """Raises AssertionError for an answer that the GUI could not read."""
    path = unquote(url.split("?")[0])
    if not (200 <= status < 300) or status == 204 or not path.startswith("/api/") or not FILE.is_file():
        return
    answers, types, routes = load()
    path = path.removeprefix("/api")
    key = next((k for m, pattern, k in routes if m == method and pattern.fullmatch(path)), None)
    if key is None or key not in answers or ("/files/" in key and not path.endswith("/report.json")):
        return
    if re.search(r"[?&]include_\w+=false", url):
        return  # a shorter answer, which the GUI never asks for
    if "json" not in kind:
        return  # a file, a picture or a text: nothing with fields
    seen.add(key)
    found = [faults(json.loads(body), s, types, key, key) for s in answers[key]]
    if all(found):
        raise AssertionError("the GUI expects another answer (web/src/lib/*.ts, then `npm run answers`):\n  "
                             + "\n  ".join(min(found, key=len)))


def record() -> None:
    if folder := os.environ.get("CVLIB_ANSWERS_SEEN"):
        file = Path(folder) / f"{os.getpid()}.txt"
        atexit.register(lambda: file.write_text("\n".join(sorted(seen)), encoding="utf-8"))


def watch() -> None:
    """Checks the answers of every ``TestClient`` from now on."""
    try:
        from starlette.testclient import TestClient
    except ImportError:
        return
    plain = TestClient.request

    def request(self: Any, method: str, url: Any, **kw: Any) -> Any:
        res = plain(self, method, url, **kw)
        kind = res.headers.get("content-type", "")
        check(method.upper(), res.url.raw_path.decode(), res.status_code, kind, res.content)
        return res

    TestClient.request = request
    record()


if __name__ == "__main__":
    record()
    for line in sys.stdin.buffer:
        got = json.loads(line)
        try:
            check(got["method"], got["url"], got["status"], "application/json", got["body"].encode())
        except AssertionError as e:
            print(e)

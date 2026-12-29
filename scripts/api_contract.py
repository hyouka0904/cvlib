"""Write ``web/src/contract.json``: what the GUI may ask the server, and the answers its tests use.

Routes with their query parameters and body fields come from the server's OpenAPI description, the rest from the
functions behind the routes. ``tests/test_contract.py`` fails when the file is old, and the GUI's tests hold every
request of the GUI against it. Run it after changing a route::

    python scripts/api_contract.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

FILE = Path(__file__).resolve().parents[1] / "web" / "src" / "contract.json"


def _fields(schema: dict[str, Any], parts: dict[str, Any]) -> dict[str, bool] | None:
    """The fields of a body and whether they are needed; None for a body that is not an object of fields."""
    if ref := schema.get("$ref"):
        schema = parts[ref.rsplit("/", 1)[1]]
    if "properties" not in schema:
        return None
    needed = schema.get("required") or []
    return {name: name in needed for name in sorted(schema["properties"])}


def routes(spec: dict[str, Any]) -> dict[str, Any]:
    parts = (spec.get("components") or {}).get("schemas") or {}
    out = {}
    for path, methods in spec["paths"].items():
        for method, op in methods.items():
            query = {p["name"]: bool(p.get("required")) for p in op.get("parameters") or [] if p["in"] == "query"}
            row: dict[str, Any] = {"query": dict(sorted(query.items()))}
            for content in ((op.get("requestBody") or {}).get("content") or {}).values():
                row["body"] = _fields(content["schema"], parts)
            out[f"{method.upper()} {path.removeprefix('/api')}"] = row
    return dict(sorted(out.items()))


def contract() -> dict[str, Any]:
    from cvlib.annotate.db import ITEM_STATUSES
    from cvlib.external.spec import options
    from cvlib.job_kinds import JOB_KINDS
    from cvlib.projects import project_options
    from cvlib.scheduler.scheduler import ACTIVE, FINAL
    from cvlib.server import ServerConfig, create_app

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        app = create_app(ServerConfig(db=str(Path(tmp) / "x.db"), run_scheduler=False, gui=False,
                                      annotate_dir=Path(tmp) / "annotate"))
        spec = app.openapi()
    return {"routes": routes(spec),
            "job_kinds": list(JOB_KINDS), "job_statuses": {"waiting": ["queued"], "active": list(ACTIVE),
                                                          "stopped": ["paused"], "final": list(FINAL)},
            "item_statuses": list(ITEM_STATUSES),
            "project_options": project_options(), "external_options": options()}


def text() -> str:
    return json.dumps(contract(), indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    FILE.write_text(text(), encoding="utf-8", newline="\n")
    print(f"wrote {FILE}")

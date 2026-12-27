"""The GUI's description of the API (web/src/contract.json) is the one this server gives."""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
ROOT = Path(__file__).parents[1]


def test_the_contract_is_current():
    spec = importlib.util.spec_from_file_location("api_contract", ROOT / "scripts" / "api_contract.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    if not script.FILE.is_file():
        pytest.skip("no web folder here")
    old, new = json.loads(script.FILE.read_text(encoding="utf-8")), json.loads(script.text())
    changed = sorted({k for k in old["routes"].keys() | new["routes"].keys()
                      if old["routes"].get(k) != new["routes"].get(k)}
                     | {k for k in old.keys() | new.keys() if k != "routes" and old.get(k) != new.get(k)})
    assert not changed, f"run `python scripts/api_contract.py`, then the tests in web/: {changed}"

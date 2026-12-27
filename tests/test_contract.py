"""The GUI's description of the API (web/src/contract.json) is the one this server gives."""

import importlib.util
import json
from pathlib import Path

import answers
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


TYPES = {"Row": {"type": "object", "properties": {"id": {"type": "number"}, "state": {"enum": ["a", "b"]},
                                                  "at": {"anyOf": [{"type": "null"}, {"type": "number"}]},
                                                  "xy": {"type": "array", "prefixItems": [{"type": "number"}] * 2}},
                 "required": ["id"], "additionalProperties": {"type": "string"}}}


@pytest.mark.parametrize("value, fault", [
    ({"id": 1, "state": "a", "at": None, "xy": [1, 2.5], "other": "x"}, None),
    ({"state": "a"}, "has no 'id'"),
    ({"id": True}, "id: is true, not number"),
    ({"id": 1, "state": "c"}, "'c' is not one of"),
    ({"id": 1, "at": "x"}, 'at: is "x", not'),
    ({"id": 1, "xy": [1]}, "xy: has 1 parts, not 2"),
    ({"id": 1, "other": 3}, "other: is 3, not string"),
    ([], "is [], not object"),
])
def test_an_answer_is_held_against_the_types_of_the_gui(value, fault):
    found = answers.faults(value, {"$ref": "#/types/Row"}, TYPES)
    assert (not found) if fault is None else (len(found) == 1 and fault in found[0])


def test_a_changed_answer_fails_the_test_that_asks_for_it():
    if not answers.FILE.is_file():
        pytest.skip("no web folder here")
    good = b'{"text": "", "offset": 0}'
    answers.check("GET", "/api/jobs/1/log?offset=0", 200, "application/json", good)
    with pytest.raises(AssertionError, match=r"GET /jobs/\{job_id\}/log: has no 'offset'"):
        answers.check("GET", "/api/jobs/1/log?offset=0", 200, "application/json", b'{"text": "", "at": 0}')
    answers.check("GET", "/api/jobs/1/log", 404, "application/json", b"{}")

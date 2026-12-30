"""Who may import whom: the interfaces (server, cli, tui, app) stand on the core, never the other way round."""

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1] / "cvlib"
INTERFACES = ("server", "cli", "tui", "app")
WEB = ("fastapi", "starlette", "uvicorn")
# interface -> the other ones it may use: the terminal interface runs the commands, the window starts a server
MAY_USE = {"server": (), "cli": ("server", "tui", "app"), "tui": ("cli",), "app": ("server", "cli")}


def imports(path: Path) -> list[tuple[int, str]]:
    """Every module a file imports, also inside functions."""
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out += [(node.lineno, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path}: relative import"
            out += [(node.lineno, f"{node.module}.{a.name}") for a in node.names]
    return out


def test_core_does_not_import_an_interface():
    wrong = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        layer = rel.parts[0] if rel.parts[0] in INTERFACES else "core"
        if rel.as_posix() == "__main__.py":  # python -m cvlib is the command line
            continue
        for line, name in imports(path):
            used = name.split(".")[1] if name.startswith("cvlib.") else ""
            if used in INTERFACES and used != layer and used not in MAY_USE.get(layer, ()):
                wrong.append(f"{rel}:{line} imports {name}")
            if name.split(".")[0] in WEB and layer not in ("server", "cli", "app"):
                wrong.append(f"{rel}:{line} imports {name}")
    assert not wrong, "\n".join(wrong)


def test_checkpoints_load_without_running_code():
    """``torch.load`` without ``weights_only=True`` runs whatever a downloaded file holds."""
    wrong, seen = [], 0
    for path in sorted(ROOT.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "torch.load":
                seen += 1
                safe = {k.arg: ast.unparse(k.value) for k in node.keywords}.get("weights_only")
                if safe != "True":
                    wrong.append(f"{path.relative_to(ROOT)}:{node.lineno} needs weights_only=True")
    assert seen and not wrong, "\n".join(wrong)


def test_project_rules_import_nothing_heavy():
    code = ("import sys, cvlib.projects, cvlib.evaluation, cvlib.errors; "
            "print([m for m in ('torch', 'numpy', 'sqlalchemy', 'fastapi') if m in sys.modules])")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "[]"


def test_project_rules_fit_the_recipes_and_formats():
    from cvlib import catalog
    from cvlib.projects import EXPORT_FORMATS, FORMATS, PROJECT_TASKS, project_options
    from cvlib.weights.download import SOURCES

    options = project_options()
    known = {r["id"]: r.get("task") or "detect" for r in catalog.list_recipes()}
    tasks = set(known.values())
    assert tuple(options["tasks"]) == PROJECT_TASKS
    for task, o in options["tasks"].items():
        assert set(o["import_formats"]) <= set(FORMATS) and set(o["export_formats"]) <= set(EXPORT_FORMATS)
        assert set(o["train_tasks"]) | set(o["prelabel_tasks"]) <= tasks, task
        for key, fits in (("train_recipe", "train_tasks"), ("prelabel_recipe", "prelabel_tasks")):
            assert o[key] is None or known[o[key]] in o[fits], (task, key)
    assert options["practice"]["recipe"] in known
    assert all(r in known and w in SOURCES for r, w in options["close_weights"].items())


@pytest.mark.skipif(importlib.util.find_spec("fastapi") is None, reason="needs the 'server' extra")
def test_api_without_the_gui(tmp_path):
    from fastapi.testclient import TestClient

    from cvlib.server import ServerConfig, create_app

    folder = tmp_path / "gui"
    folder.mkdir()
    (folder / "index.html").write_text("the page")
    ask = {"db": str(tmp_path / "x.db"), "run_scheduler": False, "static_dir": folder, "annotate_dir": tmp_path / "a"}
    with TestClient(create_app(ServerConfig(**ask))) as c:
        assert c.get("/data/3").text == "the page"
    key = {"Authorization": "Bearer secret"}
    with TestClient(create_app(ServerConfig(**ask, gui=False, token="secret"))) as c:
        assert c.get("/api/health").status_code == 401  # the key is asked for with and without the GUI
        assert c.get("/api/health", headers=key).status_code == 200 and c.get("/", headers=key).status_code == 404
        assert c.get("/api/annotate/options", headers=key).json()["tasks"]["vos"]["import_formats"] == ["davis"]
        assert c.get("/api/external/options", headers=key).json()["shape"] == {"runs": False, "formats": [],
                                                                               "nms": False, "resize": []}


def test_the_command_line_checks_what_the_gui_checks(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path))
    from cvlib.annotate import AnnotationStore
    from cvlib.annotate.practice import practice_dataset
    from cvlib.cli.main import main
    from cvlib.scheduler import Scheduler

    store = AnnotationStore()
    ds = str(practice_dataset(store)["id"])
    assert main(["annotate", "train", ds, "yolox_s_seg_coco"]) == 2 and "only boxes" in capsys.readouterr().err
    assert main(["annotate", "train", ds, "yolox_s_voc", "--weights", "yolox_x9"]) == 2
    assert "no weights 'yolox_x9'" in capsys.readouterr().err and not Scheduler().list()


def test_accepting_the_predictions_of_some_files(tmp_path, monkeypatch):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path))
    from cvlib.annotate import AnnotationStore
    from cvlib.annotate.practice import practice_dataset

    store = AnnotationStore()
    d = practice_dataset(store)
    label = d["project"]["labels"][0]["id"]
    first, second = (i["id"] for i in store.list_items(d["id"], limit=2)["items"])
    for item in (first, second):
        store.save_annotations(item, [{"shape_type": "bbox", "geometry": [1, 1, 9, 9], "label_id": label,
                                       "attributes": {}, "confidence": 0.9, "source": "model", "status": "pending"}])
    assert store.resolve_predictions(d["id"], True, item_ids=[first]) == 1
    assert [store.get_annotations(i)[0]["status"] for i in (first, second)] == ["accepted", "pending"]
    assert store.resolve_predictions(d["id"], False) == 1 and store.get_annotations(second) == []

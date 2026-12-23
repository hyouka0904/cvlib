from __future__ import annotations

import pytest

from cvlib.cli.main import main


def test_graph_summary(yolox_yaml, capsys):
    assert main(["graph", str(yolox_yaml), "--scale", "s", "--summary"]) == 0
    out = capsys.readouterr().out
    assert "total params: 8.97M" in out
    assert "head" in out


def test_graph_error_exit_code(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: bad\nnodes:\n  - {id: a, type: Conv, in: [x], args: {out_ch: 4}}\noutputs: [a]\n")
    assert main(["graph", str(bad)]) == 1
    assert "input 'x' does not exist" in capsys.readouterr().err


def test_weights_arg_splits_only_known_converters():
    from cvlib.engine.predictor import weights_spec

    assert weights_spec("yolox_s") == {"source": "yolox_s"}
    assert weights_spec("/m/x.pth:yolox_official") == {"path": "/m/x.pth", "converter": "yolox_official"}
    assert weights_spec("C:\\w\\x.pt") == {"path": "C:\\w\\x.pt"}  # a Windows drive is not a converter
    assert weights_spec("/runs/a:b/best.pt") == {"path": "/runs/a:b/best.pt"}


def test_wrong_input_is_one_line_and_a_defect_keeps_its_traceback(tmp_path, capsys, monkeypatch):
    import cvlib.cli.main as cli

    recipe = "configs/recipes/resnet18_cls_synthetic_smoke.yaml"
    broken = tmp_path / "broken.pt"
    broken.write_bytes(b"hello")
    assert cli.main(["export", recipe, "--weights", str(broken), "-o", str(tmp_path / "x.onnx")]) == 2
    assert "error: cannot read the weights" in capsys.readouterr().err
    assert cli.main(["predict", recipe, "x.png", "--weights", str(broken)]) == 2
    assert "error: cannot read the weights" in capsys.readouterr().err
    assert cli.main(["train", str(tmp_path / "none.yaml")]) == 2
    assert "none.yaml" in capsys.readouterr().err
    monkeypatch.setattr(cli, "cmd_export", lambda args: int("x"))
    with pytest.raises(ValueError, match="invalid literal"):
        cli.main(["export", recipe])

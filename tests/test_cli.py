from __future__ import annotations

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

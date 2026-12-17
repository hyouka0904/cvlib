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

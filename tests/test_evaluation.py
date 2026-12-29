"""cvlib.evaluation as a function: it returns what ``cvlib eval`` shows and saves, and prints nothing itself."""

import json

import pytest

from cvlib.evaluation import EvaluationError, Options, evaluate


def test_the_result_is_a_value(cls_trained, tmp_path, capsys):
    run = cls_trained[0]
    said, save = [], tmp_path / "out" / "result.json"
    done = evaluate(Options(str(run / "recipe.yaml"), str(run / "best.pt"), device="cpu", workers=0, limit=3, name="m",
                            save=save, predictions=tmp_path / "p.json"), said.append)
    assert capsys.readouterr().out == "" and len(said) == 1 and said[0].startswith("weights: ")
    assert done.task == "classify" and done.samples == 3 and done.report["metrics"] == done.metrics
    assert not save.parent.exists()  # nothing is written before the caller has seen the numbers
    done.save()
    record = json.loads(save.read_text(encoding="utf-8"))
    assert record["metrics"] == done.metrics and (record["name"], record["images"]) == ("m", 3)
    assert {p.name for p in save.parent.iterdir()} == {"result.json", "classification.json", "scores.json"}
    assert len(json.loads((tmp_path / "p.json").read_text())["predictions"]) == 3


def test_what_cannot_be_evaluated_is_raised(cls_trained):
    recipe, weights = str(cls_trained[0] / "recipe.yaml"), str(cls_trained[0] / "best.pt")
    with pytest.raises(EvaluationError, match="no data.val"):
        evaluate(Options(recipe, weights, ["data.val=null"]))
    with pytest.raises(EvaluationError, match="at least 1"):
        evaluate(Options(recipe, weights, limit=0))

from __future__ import annotations

import pytest
import torch

import cvlib.modules  # noqa: F401
from cvlib.core.schema import scale_depth, scale_width
from cvlib.graph import GraphError, build_graph_model, load_graph_spec, resolve
from cvlib.modules.layers import CSPLayerArgs


def tiny_graph(nodes, outputs):
    return load_graph_spec({"name": "t", "nodes": nodes, "outputs": outputs})


def test_scaled_fields():
    assert CSPLayerArgs.scaled_fields() == {"out_ch": "width", "n": "depth"}
    assert scale_width(256, 0.5) == 128
    assert scale_depth(9, 0.33) == 3
    assert scale_depth(3, 0.1) == 1


@pytest.mark.parametrize("scale,params_m", [("tiny", 5.06), ("s", 8.97), ("m", 25.33)])
def test_yolox_param_counts_match_official(yolox_yaml, scale, params_m):
    model = build_graph_model(load_graph_spec(yolox_yaml).with_scale(scale))
    assert round(sum(p.numel() for p in model.parameters()) / 1e6, 2) == params_m


def test_yolox_nano_param_count_matches_official(yolox_yaml):
    model = build_graph_model(load_graph_spec(yolox_yaml.with_name("yolox_nano.yaml")))
    assert round(sum(p.numel() for p in model.parameters()) / 1e6, 2) == 0.91


def test_yolox_forward_shapes(yolox_yaml):
    model = build_graph_model(load_graph_spec(yolox_yaml).with_scale("s")).eval()
    out = model(torch.zeros(1, 3, 128, 160))
    assert out.strides == [8, 16, 32]
    assert [tuple(p.shape) for p in out.preds] == [(1, 85, 16, 20), (1, 85, 8, 10), (1, 85, 4, 5)]


def test_shape_inference(yolox_yaml):
    graph = resolve(load_graph_spec(yolox_yaml).with_scale("s"))
    assert str(graph.node("dark5").out_shapes[0]) == "(C=512, stride=32)"
    assert str(graph.node("cat_p4").out_shapes[0]) == "(C=512, stride=16)"


def test_unknown_input_is_reported():
    spec = tiny_graph([{"id": "a", "type": "Conv", "in": ["nope"], "args": {"out_ch": 8}}], ["a"])
    with pytest.raises(GraphError) as e:
        resolve(spec)
    assert "[a] input 'nope' does not exist" in str(e.value)


def test_cycle_is_reported():
    spec = tiny_graph([
        {"id": "a", "type": "Conv", "in": ["b"], "args": {"out_ch": 8}},
        {"id": "b", "type": "Conv", "in": ["a"], "args": {"out_ch": 8}},
    ], ["b"])
    with pytest.raises(GraphError, match="cycle"):
        resolve(spec)


def test_concat_stride_mismatch_is_reported():
    spec = tiny_graph([
        {"id": "a", "type": "Conv", "in": ["image"], "args": {"out_ch": 8, "s": 2}},
        {"id": "cat", "type": "Concat", "in": ["a", "image"]},
    ], ["cat"])
    with pytest.raises(GraphError, match=r"\[cat\] inputs must share one stride"):
        resolve(spec)


def test_port_count_and_bad_args_are_reported():
    spec = tiny_graph([
        {"id": "a", "type": "Conv", "in": ["image", "image"], "args": {"out_ch": 8}},
        {"id": "b", "type": "Conv", "in": ["image"], "args": {"out_ch": "wide"}},
        {"id": "c", "type": "Conv", "in": ["image"], "args": {"out_ch": 8, "bogus": 1}},
    ], ["a"])
    with pytest.raises(GraphError) as e:
        resolve(spec)
    msg = str(e.value)
    assert "[a] expects 1 input(s), got 2" in msg
    assert "[b] argument 'out_ch'" in msg
    assert "[c] argument 'bogus'" in msg


def test_unknown_type_and_duplicate_id():
    spec = tiny_graph([
        {"id": "a", "type": "Nope", "in": ["image"]},
        {"id": "image", "type": "Conv", "in": ["image"], "args": {"out_ch": 8}},
    ], ["a"])
    with pytest.raises(GraphError) as e:
        resolve(spec)
    assert "unknown component type 'Nope'" in str(e.value)
    assert "[image] duplicate id" in str(e.value)


@pytest.mark.parametrize("name", ["update", "keys", "forward", "a.b"])
def test_ids_that_no_module_can_have(name):
    spec = tiny_graph([{"id": name, "type": "Conv", "in": ["image"], "args": {"out_ch": 8}}], [name])
    with pytest.raises(GraphError, match="choose another id"):
        resolve(spec)


def test_override_args_and_yaml_roundtrip(yolox_yaml):
    spec = load_graph_spec(yolox_yaml).with_scale("s").override_args({"head": {"num_classes": 3}})
    assert resolve(spec).node("head").args.num_classes == 3
    again = load_graph_spec(__import__("yaml").safe_load(spec.to_yaml()))
    assert again == spec
    with pytest.raises(KeyError):
        spec.override_args({"missing": {"x": 1}})


def test_even_kernel_at_stride_one_is_refused():
    """It would shrink the map by one pixel, which used to surface only as a size mismatch while running."""
    from cvlib.core.registry import MODULES
    from cvlib.graph.shapes import Shape

    x = [Shape(8, 8)]
    for name, args in (("Conv", {"out_ch": 8, "k": 4}), ("ConvNorm", {"out_ch": 8, "k": 2}),
                       ("Focus", {"out_ch": 8, "k": 2}), ("SCDown", {"out_ch": 8, "k": 4, "s": 1}),
                       ("HGStage", {"mid_ch": 8, "out_ch": 8, "k": 4}), ("CSPNeXtLayer", {"out_ch": 8, "k": 4})):
        cls = MODULES.get(name)
        with pytest.raises(ValueError, match="must be odd"):
            cls.infer_shape(x, cls.Args(**args))
    conv = MODULES.get("Conv")
    assert conv.infer_shape(x, conv.Args(out_ch=8, k=4, s=2))[0].stride == 16  # halves the map exactly

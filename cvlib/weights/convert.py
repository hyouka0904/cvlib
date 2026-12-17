"""Map official checkpoints onto cvlib graph parameter names.

cvlib keeps parameters under ``nodes.<node_id>.*``. Each converter rewrites the
key prefixes of an official checkpoint to those node ids.

Checkpoints are always loaded with ``weights_only=True`` so a downloaded file
cannot run code while it is read.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

Converter = Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]
CONVERTERS: dict[str, Converter] = {}


def register(name: str) -> Callable[[Converter], Converter]:
    def deco(fn: Converter) -> Converter:
        CONVERTERS[name] = fn
        return fn

    return deco


def _rename(sd: dict[str, torch.Tensor], prefixes: list[tuple[str, str]]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, value in sd.items():
        for old, new in prefixes:
            if key.startswith(old):
                out[new + key[len(old):]] = value
                break
        else:
            out["__unmapped__." + key] = value
    return out


@register("yolox_official")
def yolox_official(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    bb = "backbone.backbone."
    prefixes = [
        (bb + "stem.", "nodes.stem."),
        (bb + "dark2.0.", "nodes.dark2_down."), (bb + "dark2.1.", "nodes.dark2."),
        (bb + "dark3.0.", "nodes.dark3_down."), (bb + "dark3.1.", "nodes.dark3."),
        (bb + "dark4.0.", "nodes.dark4_down."), (bb + "dark4.1.", "nodes.dark4."),
        (bb + "dark5.0.", "nodes.dark5_down."), (bb + "dark5.1.", "nodes.spp."), (bb + "dark5.2.", "nodes.dark5."),
    ]
    for name in ("lateral_conv0", "C3_p4", "reduce_conv1", "C3_p3", "bu_conv2", "C3_n3", "bu_conv1", "C3_n4"):
        prefixes.append((f"backbone.{name}.", f"nodes.{name}."))
    prefixes.append(("head.", "nodes.head."))
    return _rename(sd, prefixes)


def _presnet_prefixes(src: str = "") -> list[tuple[str, str]]:
    return [(src + "conv1.", "nodes.stem.")] + [(f"{src}res_layers.{i}.", f"nodes.res{i + 2}.") for i in range(4)]


@register("presnet_imagenet")
def presnet_imagenet(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """ImageNet-pretrained PResNet (ResNet-vd) backbone released with RT-DETR."""
    return _rename(sd, _presnet_prefixes())


@register("rtdetr_official")
def rtdetr_official(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """RT-DETR v1 (lyuwenyu/RT-DETR, ``rtdetr_pytorch``) with a PResNet backbone."""
    prefixes = _presnet_prefixes("backbone.")
    for i, lvl in enumerate((3, 4, 5)):
        prefixes += [(f"encoder.input_proj.{i}.0.", f"nodes.proj{lvl}.conv."),
                     (f"encoder.input_proj.{i}.1.", f"nodes.proj{lvl}.norm.")]
    prefixes += [
        ("encoder.encoder.0.", "nodes.aifi."),
        ("encoder.lateral_convs.0.", "nodes.lat5."), ("encoder.lateral_convs.1.", "nodes.lat4."),
        ("encoder.fpn_blocks.0.", "nodes.fpn4."), ("encoder.fpn_blocks.1.", "nodes.fpn3."),
        ("encoder.downsample_convs.0.", "nodes.down3."), ("encoder.downsample_convs.1.", "nodes.down4."),
        ("encoder.pan_blocks.0.", "nodes.pan4."), ("encoder.pan_blocks.1.", "nodes.pan5."),
        ("decoder.decoder.", "nodes.decoder."),
        ("decoder.", "nodes.decoder."),
    ]
    # buffers that cvlib recomputes on the fly
    sd = {k: v for k, v in sd.items() if not k.endswith((".anchors", ".valid_mask")) and "pos_embed" not in k}
    return _rename(sd, prefixes)


def _hgnetv2_prefixes(src: str = "") -> list[tuple[str, str]]:
    return [(src + "stem.", "nodes.stem.")] + [(f"{src}stages.{i}.", f"nodes.stage{i + 1}.") for i in range(4)]


@register("hgnetv2_imagenet")
def hgnetv2_imagenet(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """ImageNet-pretrained HGNetv2 ("stage1") backbone released with D-FINE."""
    return _rename(sd, _hgnetv2_prefixes())


@register("dfine_official")
def dfine_official(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """D-FINE (Peterande/D-FINE) with an HGNetv2 backbone; two (N) or three (S-X) encoder levels."""
    n = len({k.split(".")[2] for k in sd if k.startswith("encoder.input_proj.")})
    levels = list(range(6 - n, 6))  # [4, 5] or [3, 4, 5]
    prefixes = _hgnetv2_prefixes("backbone.")
    prefixes += [(f"encoder.input_proj.{i}.", f"nodes.proj{lvl}.") for i, lvl in enumerate(levels)]
    prefixes.append(("encoder.encoder.0.", "nodes.aifi."))
    top_down = levels[::-1][:-1]  # 5, 4 (lateral) -> fpn 4, 3
    for i, lvl in enumerate(top_down):
        prefixes += [(f"encoder.lateral_convs.{i}.", f"nodes.lat{lvl}."),
                     (f"encoder.fpn_blocks.{i}.", f"nodes.fpn{lvl - 1}.")]
    for i, lvl in enumerate(levels[:-1]):
        prefixes += [(f"encoder.downsample_convs.{i}.0.", f"nodes.down{lvl}."),
                     (f"encoder.pan_blocks.{i}.", f"nodes.pan{lvl + 1}.")]
    prefixes += [("decoder.decoder.", "nodes.decoder."), ("decoder.", "nodes.decoder.")]
    # buffers recomputed on the fly, and up / reg_scale duplicated under decoder.decoder
    dup = ("decoder.decoder.up", "decoder.decoder.reg_scale")
    sd = {k: v for k, v in sd.items() if not k.endswith((".anchors", ".valid_mask")) and k not in dup}
    return _rename(sd, prefixes)


def read_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    """Load a checkpoint and return its model state dict (EMA weights when present)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    while isinstance(ckpt, dict):
        for key in ("ema", "model", "state_dict", "module"):  # prefer EMA weights
            if isinstance(ckpt.get(key), dict):
                ckpt = ckpt[key]
                break
        else:
            break
    return ckpt


def convert_state_dict(path: str | Path, converter: str) -> dict[str, torch.Tensor]:
    return CONVERTERS[converter](read_state_dict(path))


@dataclass
class LoadReport:
    loaded: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)  # in model, not in checkpoint
    unexpected: list[str] = field(default_factory=list)  # in checkpoint, not in model
    shape_mismatch: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not (self.missing or self.unexpected or self.shape_mismatch)

    def summary(self) -> str:
        return (f"loaded {len(self.loaded)}, missing {len(self.missing)}, "
                f"unexpected {len(self.unexpected)}, shape mismatch {len(self.shape_mismatch)}")


def load_into(model: nn.Module, sd: dict[str, torch.Tensor]) -> LoadReport:
    """Partially load ``sd`` into ``model``: matching names and shapes are loaded,
    everything else is reported (e.g. after editing the graph or changing num_classes)."""
    own = model.state_dict()
    report = LoadReport()
    to_load = {}
    for k, v in sd.items():
        if k not in own:
            report.unexpected.append(k)
        elif own[k].shape != v.shape:
            report.shape_mismatch.append(k)
        else:
            to_load[k] = v
            report.loaded.append(k)
    # BatchNorm step counters are bookkeeping only; many official checkpoints omit them
    report.missing = [k for k in own if k not in sd and not k.endswith("num_batches_tracked")]
    model.load_state_dict(to_load, strict=False)
    return report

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


def read_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict):
        for key in ("model", "ema", "state_dict"):
            if isinstance(ckpt.get(key), dict):
                return ckpt[key]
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
    report.missing = [k for k in own if k not in sd]
    model.load_state_dict(to_load, strict=False)
    return report

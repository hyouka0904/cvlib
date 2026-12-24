"""Map official checkpoints onto cvlib graph parameter names.

cvlib keeps parameters under ``nodes.<node_id>.*``. Each converter rewrites the
key prefixes of an official checkpoint to those node ids.

Checkpoints are always loaded with ``weights_only=True`` so a downloaded file
cannot run code while it is read.
"""

from __future__ import annotations

import re
import shutil
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from cvlib.weights.lora import merged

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


# COCO category ids of the 80 contiguous classes; torchvision's COCO heads index rows by category id (91 rows)
COCO80_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32,
              33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
              60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]

_TV_RESNET = re.compile(r"layer(\d)\.(\d+)\.(conv|bn)(\d)\.(.+)")
_TV_DOWN = re.compile(r"layer(\d)\.(\d+)\.downsample\.(0|1)\.(.+)")


def _tv_resnet_key(key: str) -> str | None:
    """torchvision ResNet key (without prefix) to cvlib's stem / res<k> nodes; ``None`` if not a backbone key."""
    for src, dst in (("conv1.", "nodes.stem.conv1_1.conv."), ("bn1.", "nodes.stem.conv1_1.norm.")):
        if key.startswith(src):
            return dst + key[len(src):]
    m = _TV_RESNET.fullmatch(key)
    if m:
        layer, blk, kind, j, rest = m.groups()
        part = "conv" if kind == "conv" else "norm"
        return f"nodes.res{int(layer) + 1}.blocks.{blk}.branch2{'abc'[int(j) - 1]}.{part}.{rest}"
    m = _TV_DOWN.fullmatch(key)
    if m:
        layer, blk, idx, rest = m.groups()
        return f"nodes.res{int(layer) + 1}.blocks.{blk}.short.{'conv' if idx == '0' else 'norm'}.{rest}"
    return None


@register("torchvision_resnet")
def torchvision_resnet(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """ImageNet ResNet from torchvision (``resnet50`` etc.); the classifier ``fc`` is dropped."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("fc.") or k.endswith("num_batches_tracked"):
            continue
        new = _tv_resnet_key(k)
        out[new if new else "__unmapped__." + k] = v
    return out


@register("torchvision_resnet_cls")
def torchvision_resnet_cls(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A whole torchvision ResNet classifier, ``fc`` included (as ``nodes.head.fc``): for a cvlib classifier
    with the same number of classes (1000 for the ImageNet weights)."""
    out = torchvision_resnet({k: v for k, v in sd.items() if not k.startswith("fc.")})
    for k, v in sd.items():
        if k.startswith("fc."):
            out["nodes.head.fc." + k[3:]] = v
    return out


@register("dino_vit")
def dino_vit(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The backbone of DINO and DINOv2 (``vision_transformer.py`` of both; Apache-2.0), spread over ``blocks1`` to
    ``blocks4``. The mask token serves their pretraining only."""
    depth = 1 + max((int(m[1]) for k in sd if (m := re.match(r"blocks\.(\d+)\.", k))), default=-1)
    if depth < 4 or depth % 4:
        raise ValueError("this file holds no DINO backbone with blocks in four equal parts")
    part = depth // 4
    first = {"cls_token": "cls_token", "pos_embed": "pos_embed", "register_tokens": "registers",
             "patch_embed.proj.weight": "proj.weight", "patch_embed.proj.bias": "proj.bias"}
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k in first:
            out["nodes.embed." + first[k]] = v
        elif k.startswith("norm."):
            out["nodes." + k.replace("norm.", "norm.norm.", 1)] = v
        elif k.startswith("blocks."):
            i, rest = k[len("blocks."):].split(".", 1)
            rest = rest.replace("ls1.gamma", "scale1").replace("ls2.gamma", "scale2")
            out[f"nodes.blocks{int(i) // part + 1}.layers.{int(i) % part}.{rest}"] = v
        elif k != "mask_token":
            out["__unmapped__." + k] = v
    return out


_TV_FPN = re.compile(r"backbone\.fpn\.(inner|layer)_blocks\.(\d)\.(?:0\.)?(weight|bias)")


@register("fcos_torchvision")
def fcos_torchvision(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """torchvision ``fcos_resnet50_fpn``. A 91-row COCO classifier (indexed by category id) is
    reduced to the 80 contiguous classes."""
    out: dict[str, torch.Tensor] = {}
    head = [("head.classification_head.conv.", "nodes.head.cls_tower."),
            ("head.classification_head.cls_logits.", "nodes.head.cls_logits."),
            ("head.regression_head.conv.", "nodes.head.reg_tower."),
            ("head.regression_head.bbox_reg.", "nodes.head.bbox_reg."),
            ("head.regression_head.bbox_ctrness.", "nodes.head.bbox_ctrness."),
            ("backbone.fpn.extra_blocks.p6.", "nodes.p6.conv."),
            ("backbone.fpn.extra_blocks.p7.", "nodes.p7.conv.")]
    for k, v in sd.items():
        if k.endswith("num_batches_tracked"):  # present when built without pretrained weights (plain BatchNorm)
            continue
        new = None
        if k.startswith("backbone.body."):
            new = _tv_resnet_key(k[len("backbone.body."):])
        elif (m := _TV_FPN.fullmatch(k)):
            kind, i, p = m.groups()
            new = f"nodes.{'lat' if kind == 'inner' else 'p'}{int(i) + 3}.conv.{p}"
        else:
            for src, dst in head:
                if k.startswith(src):
                    new = dst + k[len(src):]
                    break
        if new and new.startswith("nodes.head.cls_logits.") and v.shape[0] == 91:
            v = v[COCO80_IDS]
        out[new if new else "__unmapped__." + k] = v
    return out


def _cspnext_prefixes() -> list[tuple[str, str]]:
    bb = "backbone."
    prefixes = [(f"{bb}stem.{i}.", f"nodes.stem{i}.") for i in range(3)]
    for k in (1, 2, 3):
        prefixes += [(f"{bb}stage{k}.0.", f"nodes.stage{k}_down."), (f"{bb}stage{k}.1.", f"nodes.stage{k}.")]
    prefixes += [(f"{bb}stage4.0.", "nodes.stage4_down."), (f"{bb}stage4.1.", "nodes.spp."),
                 (f"{bb}stage4.2.", "nodes.stage4.")]
    return prefixes


@register("cspnext_imagenet")
def cspnext_imagenet(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """ImageNet-pretrained CSPNeXt (MMPretrain format, ``backbone.*``) released with RTMDet; the classifier is
    dropped."""
    return _rename({k: v for k, v in sd.items() if k.startswith("backbone.")}, _cspnext_prefixes())


@register("rtmdet_official")
def rtmdet_official(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """RTMDet (MMDetection 3.x) with the P5 CSPNeXt backbone."""
    n = "neck."
    prefixes = _cspnext_prefixes() + [
        (f"{n}reduce_layers.0.", "nodes.reduce5."), (f"{n}reduce_layers.1.", "nodes.reduce4."),
        (f"{n}top_down_blocks.0.", "nodes.td4."), (f"{n}top_down_blocks.1.", "nodes.td3."),
        (f"{n}downsamples.0.", "nodes.down3."), (f"{n}downsamples.1.", "nodes.down4."),
        (f"{n}bottom_up_blocks.0.", "nodes.pan4."), (f"{n}bottom_up_blocks.1.", "nodes.pan5."),
        (f"{n}out_convs.0.", "nodes.out3."), (f"{n}out_convs.1.", "nodes.out4."), (f"{n}out_convs.2.", "nodes.out5."),
        ("bbox_head.", "nodes.head."),
    ]
    return _rename(sd, prefixes)


def _gluon_name(k: str) -> str:
    """BatchNorm's weight / bias are ``gamma`` / ``beta`` in MXNet."""
    return re.sub(r"\.gamma$", ".weight", re.sub(r"\.beta$", ".bias", k))


_GLUON_STEM = {"0": "conv1_1.conv", "1": "conv1_1.norm", "3": "conv1_2.conv", "4": "conv1_2.norm", "6": "conv1_3.conv"}


@register("segmenter_gluon")
def segmenter_gluon(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """GluonCV ``fcn_resnet*`` / ``deeplab_resnet*`` (dilated ResNet-v1s with a three-convolution stem, and the
    auxiliary head)."""
    prefixes = [("bn1.", "nodes.stem.conv1_3.norm."), ("auxlayer.block.", "nodes.head.aux."),
                ("head.block.", "nodes.head.block."), ("head.aspp.project.", "nodes.head.project."),
                ("head.aspp.concurent.4.gap.1.", "nodes.head.image_pool.0."),
                ("head.aspp.concurent.4.gap.2.", "nodes.head.image_pool.1."),
                ("head.aspp.concurent.", "nodes.head.branches.")]
    prefixes += [(f"conv1.{i}.", f"nodes.stem.{n}.") for i, n in _GLUON_STEM.items()]
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        name = _gluon_name(k)
        new = _tv_resnet_key(name) if name.startswith("layer") else None
        for src, dst in prefixes if new is None else ():
            if name.startswith(src):
                new = dst + name[len(src):]
                break
        out[new if new else "__unmapped__." + k] = v
    return out


_GLUON_RCNN = {
    "box_features.1.": "box_fc1.", "box_features.3.": "box_fc2.", "class_predictor.": "cls.", "box_predictor.": "reg.",
    "rpn.rpn_head.conv1.0.": "rpn_conv.", "rpn.rpn_head.score.": "rpn_score.", "rpn.rpn_head.loc.": "rpn_loc.",
    "mask.deconv.8.": "mask_up.", "mask.mask.": "mask_out.",
    **{f"mask.deconv.{2 * i}.": f"mask_convs.{i}." for i in range(4)}}
_GLUON_FEATURE = re.compile(r"features\.resnetv1b_(?:(layers|down)(\d)_)?(conv|batchnorm)(\d+)_(\w+)")
_GLUON_FPN = re.compile(r"features\.P(\d)_conv(1|_lat)_(weight|bias)")


@register("mask_rcnn_gluon")
def mask_rcnn_gluon(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """GluonCV ``mask_rcnn_fpn_resnet*_v1b_coco``. Its backbone counts the convolutions of a whole stage."""
    per_block = 3 if any(k.startswith("features.resnetv1b_layers1_conv8_") for k in sd) else 2
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("rpn.anchor_generator."):
            continue  # constants, computed by the head
        new = None
        m, p = _GLUON_FEATURE.fullmatch(k), _GLUON_FPN.fullmatch(k)
        if m:
            kind, stage, layer, i, leaf = m.groups()
            leaf = {"gamma": "weight", "beta": "bias"}.get(leaf, leaf)
            part = "conv" if layer == "conv" else "norm"
            if kind is None:
                new = f"nodes.stem.conv1_1.{part}.{leaf}"
            elif kind == "down":
                new = f"nodes.res{int(stage) + 1}.blocks.0.short.{part}.{leaf}"
            else:
                blk, j = divmod(int(i), per_block)
                new = f"nodes.res{int(stage) + 1}.blocks.{blk}.branch2{'abc'[j]}.{part}.{leaf}"
        elif p:
            level, which, leaf = p.groups()
            new = f"nodes.{'lat' if which == '_lat' else 'p'}{level}.conv.{leaf}"
        else:
            for src, dst in _GLUON_RCNN.items():
                if k.startswith(src):
                    new = "nodes.head." + dst + k[len(src):]
                    break
        out[new if new else "__unmapped__." + k] = v
    return out


@register("simplepose_gluon")
def simplepose_gluon(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """GluonCV ``simple_pose_resnet*_v1b`` (SimpleBaseline on COCO keypoints), read from an MXNet file: Gluon numbers
    the children (0 conv1, 1 bn1, 4-7 layer1-4) and calls BatchNorm's weight / bias ``gamma`` / ``beta``."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        name = _gluon_name(k)
        new: str | None = None
        if name.startswith("resnet."):
            _, i, rest = name.split(".", 2)
            top = {"0": "conv1.", "1": "bn1."}.get(i) or (f"layer{int(i) - 3}." if i in "4567" else None)
            new = _tv_resnet_key(top + rest) if top else None
        elif name.startswith("deconv_layers."):
            _, i, rest = name.split(".", 2)
            new = f"nodes.head.up.{int(i) // 3}.{int(i) % 3}.{rest}"
        elif name.startswith("final_layer."):
            new = "nodes.head.out." + name.split(".", 1)[1]
        out[new if new else "__unmapped__." + k] = v
    return out


def _packed_checkpoint(path: str | Path) -> str | None:
    """The name of the one ``.pth`` / ``.pt`` file in an archive, as EasyOCR publishes them; ``None`` for anything
    else (a checkpoint itself is a zip archive, but holds no such file)."""
    if not zipfile.is_zipfile(path):
        return None
    with zipfile.ZipFile(path) as z:
        found = [n for n in z.namelist() if n.endswith((".pth", ".pt"))]
    return found[0] if len(found) == 1 else None


def checkpoint_contents(path: str | Path) -> dict[str, Any]:
    """Everything a checkpoint file holds, or ``{}`` for no file and for formats that hold weights only."""
    if not path or not Path(path).is_file():
        return {}
    from cvlib.weights.legacy import read_checkpoint
    from cvlib.weights.mxnet import is_params

    if is_params(path) or _packed_checkpoint(path) is not None:
        return {}
    ckpt = read_checkpoint(path)
    return ckpt if isinstance(ckpt, dict) else {}


def read_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    """Load a checkpoint and return its model state dict (EMA weights when present)."""
    from cvlib.weights.legacy import read_checkpoint
    from cvlib.weights.mxnet import is_params, read_params

    if is_params(path):
        return read_params(path)
    inner = _packed_checkpoint(path)
    if inner is not None:
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "checkpoint.pth"
            with zipfile.ZipFile(path) as z, z.open(inner) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            return read_state_dict(out)
    ckpt = read_checkpoint(path)
    while isinstance(ckpt, dict):
        for key in ("ema", "model", "state_dict", "module"):  # prefer EMA weights
            if isinstance(ckpt.get(key), dict):
                ckpt = ckpt[key]
                break
        else:
            break
    return merged(ckpt)


def convert_state_dict(path: str | Path, converter: str) -> dict[str, torch.Tensor]:
    return CONVERTERS[converter](read_state_dict(path))


_MIDAS_STAGES = {"layer1.3": "s1", "layer1.4": "s2", "layer2.0": "s3", "layer3.0": "s4", "layer3.1": "s5",
                 "layer4.0": "s6", "layer4.1": "s7"}


@register("midas_small")
def midas_small(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """MiDaS v2.1 small. The blocks number their norms in order: a block without expansion has two, others three."""
    out: dict[str, torch.Tensor] = {}
    names = {"0": "conv", "1": "bn"}
    for k, v in sd.items():
        if k.endswith("num_batches_tracked"):
            continue
        new = None
        if m := re.fullmatch(r"pretrained\.layer1\.([01])\.(.+)", k):
            new = f"nodes.stem.{names[m[1]]}.{m[2]}"
        elif m := re.fullmatch(r"pretrained\.(layer\d\.\d)\.(\d+)\.(\w+)\.(.+)", k):
            stage, part = _MIDAS_STAGES[m[1]], m[3]
            if stage == "s1":  # the depthwise-separable block: conv_dw, bn1, conv_pw, bn2
                part = {"conv_pw": "conv_pwl", "bn1": "bn_dw", "bn2": "bn_pwl"}.get(part, part)
            else:
                part = {"bn1": "bn_pw", "bn2": "bn_dw", "bn3": "bn_pwl"}.get(part, part)
            new = f"nodes.{stage}.blocks.{m[2]}.{part}.{m[4]}"
        elif m := re.fullmatch(r"scratch\.layer(\d)_rn\.(.+)", k):
            new = f"nodes.head.rn.{int(m[1]) - 1}.{m[2]}"
        elif m := re.fullmatch(r"scratch\.refinenet(\d)\.(.+)", k):
            if m[1] == "4" and m[2].startswith("resConfUnit1"):
                continue  # never used: the coarsest fusion has no skip input
            new = f"nodes.head.refine.{int(m[1]) - 1}.{m[2]}"
        elif m := re.fullmatch(r"scratch\.output_conv\.([024])\.(.+)", k):
            new = f"nodes.head.out.{int(m[1]) // 2}.{m[2]}"
        out[new or "__unmapped__." + k] = v
    return out


@register("raft")
def raft(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """RAFT from the authors or ptlflow. The norm of a shortcut is stored twice (``norm3`` and ``downsample.1``)."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        k = k.removeprefix("module.")
        if k.endswith("num_batches_tracked") or ".norm3." in k:
            continue
        out["nodes." + ("refine." + k[len("update_block."):] if k.startswith("update_block.") else k)] = v
    return out


@register("r2plus1d_gluon")
def r2plus1d_gluon(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """GluonCV ``r2plus1d_v1_resnet18_kinetics400``."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        name = _gluon_name(k)
        if name.startswith("fc."):
            new = "nodes.head." + name
        elif m := re.fullmatch(r"layer(\d)\.(\d+)\.(.+)", name):
            new = f"nodes.res{int(m[1]) + 1}.blocks.{m[2]}.{m[3]}"
        else:
            new = "nodes.stem." + name
        out[new] = v
    return out


@register("crnn_easyocr")
def crnn_easyocr(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """EasyOCR's second-generation recognition models (VGG, two BiLSTM layers, CTC)."""
    return _rename({k.removeprefix("module."): v for k, v in sd.items()}, [
        ("FeatureExtraction.ConvNet.", "nodes.backbone.layers."), ("Prediction.", "nodes.head.fc."),
        *((f"SequenceModeling.{i}.{a}.", f"nodes.head.{b}.{i}.") for i in range(2)
          for a, b in (("rnn", "rnn"), ("linear", "project")))])


@register("stcn")
def stcn(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The authors' STCN checkpoint; the component keeps its names."""
    return {"nodes.stcn." + k.removeprefix("module."): v for k, v in sd.items()}


@register("craft")
def craft(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The authors' CRAFT checkpoint. Its VGG layers keep their numbers in the whole network."""
    out: dict[str, torch.Tensor] = {}
    first = {1: 0, 2: 12, 3: 19, 4: 29}
    for k, v in sd.items():
        name = k.removeprefix("module.")
        if m := re.fullmatch(r"basenet\.slice(\d)\.(\d+)\.(\w+)", name):
            i, n = int(m[1]), int(m[2])
            new = f"context.{n}.{m[3]}" if i == 5 else f"vgg.{i - 1}.{n - first[i]}.{m[3]}"
        elif m := re.fullmatch(r"upconv(\d)\.conv\.(.+)", name):
            new = f"up.{int(m[1]) - 1}.{m[2]}"
        else:
            new = name.replace("conv_cls.", "out.", 1)
        out["nodes.craft." + new] = v
    return out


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

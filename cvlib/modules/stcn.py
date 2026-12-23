"""STCN (Cheng et al., NeurIPS 2021): the objects of a video's first frame, found again in every later frame.

Follows the authors' implementation (https://github.com/hkchengrex/STCN, MIT License) and keeps its parameter names, so
that the published weights load."""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn
from torchvision.models import resnet18, resnet50

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args
from cvlib.graph.shapes import Shape


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.downsample = nn.Conv2d(c_in, c_out, 3, padding=1) if c_in != c_out else None
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv2(F.relu(self.conv1(F.relu(x))))
        return (x if self.downsample is None else self.downsample(x)) + y


class _ChannelGate(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Flatten(), nn.Linear(c, c // 16), nn.ReLU(), nn.Linear(c // 16, c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (self.mlp(x.mean((2, 3))) + self.mlp(x.amax((2, 3)))).sigmoid()[..., None, None]


class _SpatialGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.spatial = nn.ModuleDict({"conv": nn.Conv2d(2, 1, 7, padding=3)})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.spatial["conv"](torch.cat([x.amax(1, True), x.mean(1, True)], 1)).sigmoid()


class CBAM(nn.Module):
    """Channel, then spatial attention (Woo et al., ECCV 2018)."""

    def __init__(self, c: int) -> None:
        super().__init__()
        self.ChannelGate, self.SpatialGate = _ChannelGate(c), _SpatialGate()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.SpatialGate(self.ChannelGate(x))


class _Fuser(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.block1, self.attention, self.block2 = ResBlock(c_in, c_out), CBAM(c_out), ResBlock(c_out, c_out)

    def forward(self, x: torch.Tensor, f16: torch.Tensor) -> torch.Tensor:
        x = self.block1(torch.cat([x, f16], 1))
        return self.block2(x + self.attention(x))


class _KeyEncoder(nn.Module):
    def __init__(self, depth: str) -> None:
        super().__init__()
        r = (resnet50 if depth == "resnet50" else resnet18)(weights=None)
        self.conv1, self.bn1, self.maxpool, self.res2 = r.conv1, r.bn1, r.maxpool, r.layer1
        self.layer2, self.layer3 = r.layer2, r.layer3

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f4 = self.res2(self.maxpool(F.relu(self.bn1(self.conv1(x)))))
        f8 = self.layer2(f4)
        return self.layer3(f8), f8, f4


class _ValueEncoder(nn.Module):
    def __init__(self, c16: int, width: int) -> None:
        super().__init__()
        r = resnet18(weights=None)
        self.conv1 = nn.Conv2d(5, 64, 7, 2, 3)
        self.bn1, self.maxpool, self.layer1, self.layer2, self.layer3 = r.bn1, r.maxpool, r.layer1, r.layer2, r.layer3
        for layer in (self.layer1, self.layer2, self.layer3):  # the authors' blocks have biases
            for m in layer.modules():
                if isinstance(m, nn.Conv2d):
                    m.bias = nn.Parameter(torch.zeros(m.out_channels))
        self.fuser = _Fuser(256 + c16, width)

    def forward(self, x: torch.Tensor, f16: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        return self.fuser(self.layer3(self.layer2(self.layer1(x))), f16)


class _Up(nn.Module):
    def __init__(self, c_skip: int, c_up: int, c_out: int) -> None:
        super().__init__()
        self.skip_conv = nn.Conv2d(c_skip, c_up, 3, padding=1)
        self.out_conv = ResBlock(c_up, c_out)

    def forward(self, skip: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.out_conv(self.skip_conv(skip) + F.interpolate(x, scale_factor=2, mode="bilinear",
                                                                  align_corners=False))


class _Decoder(nn.Module):
    def __init__(self, c8: int, c4: int, width: int) -> None:
        super().__init__()
        self.compress = ResBlock(2 * width, width)
        self.up_16_8 = _Up(c8, width, width // 2)
        self.up_8_4 = _Up(c4, width // 2, width // 2)
        self.pred = nn.Conv2d(width // 2, 1, 3, padding=1)

    def forward(self, f16: torch.Tensor, f8: torch.Tensor, f4: torch.Tensor) -> torch.Tensor:
        x = self.up_8_4(f4, self.up_16_8(f8, self.compress(f16)))
        return F.interpolate(self.pred(F.relu(x)), scale_factor=4, mode="bilinear", align_corners=False)


class STCNArgs(Args):
    key: Literal["resnet50", "resnet18"] = Field("resnet50", description="Backbone of the key encoder")
    key_dim: int = Field(64, ge=8, description="Channels of the keys that are compared")
    width: int = Field(512, ge=32, multiple_of=32, description="Channels of the values")


def soft_aggregate(prob: torch.Tensor) -> torch.Tensor:
    """Object probabilities [O, ...] -> logits [O + 1, ...] with the background first."""
    p = torch.cat([(1 - prob).prod(0, keepdim=True), prob]).float().clamp(1e-7, 1 - 1e-7)
    return (p / (1 - p)).log()


@MODULES.register("STCN", category="head")
class STCN(nn.Module):
    """Space-time correspondence network. Frames are compared by keys that do not depend on the objects; what was at the
    matching places of the remembered frames is read out and decoded, object by object.

    In training the input is a clip [B, 3, T, H, W], and ``targets`` hold the ``masks`` [O, T, H, W]; the output is a
    list with logits [T - 1, O + 1, H, W] per clip, background first. Otherwise the methods are used one by one
    (``cvlib.kits.vos.Propagator``). BatchNorm always uses its stored statistics."""

    Args = STCNArgs
    ports_in = 1
    ports_out = 1
    uses_targets = True

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: STCNArgs) -> list[Shape]:
        return [Shape(1, in_shapes[0].stride, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: STCNArgs):
        super().__init__()
        c16, c8, c4 = (1024, 512, 256) if args.key == "resnet50" else (256, 128, 64)
        self.key_encoder = _KeyEncoder(args.key)
        self.value_encoder = _ValueEncoder(c16, args.width)
        self.key_proj = nn.ModuleDict({"key_proj": nn.Conv2d(c16, args.key_dim, 3, padding=1)})
        nn.init.orthogonal_(self.key_proj["key_proj"].weight)
        nn.init.zeros_(self.key_proj["key_proj"].bias)
        self.key_comp = nn.Conv2d(c16, args.width, 3, padding=1)
        self.decoder = _Decoder(c8, c4, args.width)

    def train(self, mode: bool = True) -> STCN:
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def encode_key(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """``(key, context, f16, f8, f4)`` of frames [B, 3, H, W] whose sides are multiples of 16."""
        f16, f8, f4 = self.key_encoder(x)
        return self.key_proj["key_proj"](f16), self.key_comp(f16), f16, f8, f4

    def encode_value(self, x: torch.Tensor, f16: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
        """Values [O, width, h, w] of one frame [1, 3, H, W] for object probabilities [O, H, W]."""
        others = prob.sum(0, keepdim=True) - prob
        n = len(prob)
        return self.value_encoder(torch.cat([x.expand(n, -1, -1, -1), prob[:, None], others[:, None]], 1),
                                  f16.expand(n, -1, -1, -1))

    @staticmethod
    def read(mk: torch.Tensor, qk: torch.Tensor, mv: torch.Tensor, top_k: int = 0) -> torch.Tensor:
        """Memory keys [C, M], query key [C, h, w] and memory values [O, V, M] -> values [O, V, h, w] of the query,
        weighted by the negative squared distance of the keys (over the ``top_k`` nearest places)."""
        h, w = qk.shape[-2:]
        q = qk.flatten(1)
        with torch.autocast(qk.device.type, enabled=False):
            sim = (2 * mk.float().T @ q.float() - mk.float().pow(2).sum(0)[:, None]) / math.sqrt(len(mk))
            if top_k and top_k < len(sim):
                best, idx = sim.topk(top_k, 0)
                weight = torch.zeros_like(sim).scatter_(0, idx, best.softmax(0))
            else:
                weight = sim.softmax(0)
            return (mv.float() @ weight).view(len(mv), -1, h, w)

    def decode(self, value: torch.Tensor, context: torch.Tensor, f8: torch.Tensor, f4: torch.Tensor) -> torch.Tensor:
        """Object probabilities [O, H, W]."""
        n = len(value)
        y = self.decoder(torch.cat([value.to(context.dtype), context.expand(n, -1, -1, -1)], 1),
                         f8.expand(n, -1, -1, -1), f4.expand(n, -1, -1, -1))
        return y[:, 0].float().sigmoid()

    def forward(self, clip: torch.Tensor, targets: list[dict[str, torch.Tensor]] | None = None,
                image_size: Any = None) -> Any:
        b, _, t = clip.shape[:3]
        k, c, f16, f8, f4 = (v.unflatten(0, (b, t)) for v in self.encode_key(clip.transpose(1, 2).flatten(0, 1)))
        out = []
        for i in range(b):
            masks = targets[i]["masks"].to(clip.device).float() if targets else clip.new_zeros(1, t, *clip.shape[-2:])
            prob, keys, values, logits = masks[:, 0], [], [], []
            for n in range(1, t):
                keys.append(k[i, n - 1].flatten(1))
                values.append(self.encode_value(clip[i:i + 1, :, n - 1], f16[i, n - 1][None], prob).flatten(2))
                read = self.read(torch.cat(keys, 1), k[i, n], torch.cat(values, 2))
                y = soft_aggregate(self.decode(read, c[i, n][None], f8[i, n][None], f4[i, n][None]))
                logits.append(y)
                prob = y.softmax(0)[1:]
            out.append(torch.stack(logits))
        return out if targets else torch.stack([o[-1] for o in out])

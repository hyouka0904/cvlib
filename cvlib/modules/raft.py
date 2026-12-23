"""RAFT (Teed & Deng, "Recurrent All-Pairs Field Transforms for Optical Flow", ECCV 2020).

The input is a pair of images as a clip [B, 3, 2, H, W] with sides that are multiples of 8.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args
from cvlib.graph.shapes import Shape


def _norm(kind: str, c: int) -> nn.Module:
    return nn.BatchNorm2d(c) if kind == "batch" else nn.InstanceNorm2d(c)


class _Block(nn.Module):
    def __init__(self, c_in: int, c: int, norm: str, s: int) -> None:
        super().__init__()
        self.conv1, self.norm1 = nn.Conv2d(c_in, c, 3, s, 1), _norm(norm, c)
        self.conv2, self.norm2 = nn.Conv2d(c, c, 3, 1, 1), _norm(norm, c)
        self.downsample = nn.Sequential(nn.Conv2d(c_in, c, 1, s), _norm(norm, c)) if s != 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.norm2(self.conv2(F.relu(self.norm1(self.conv1(x))))))
        return F.relu((x if self.downsample is None else self.downsample(x)) + y)


class FlowEncoderArgs(Args):
    out_ch: int = Field(256, ge=8)
    norm: Literal["instance", "batch"] = "instance"
    frames: Literal["both", "first"] = Field("both", description="both: features for matching; first: context")
    freeze_norm: bool = Field(False, description="Keep the batch-norm statistics fixed (every stage after the first)")


@MODULES.register("RAFTEncoder", category="backbone")
class RAFTEncoder(nn.Module):
    """Residual encoder at 1/8 of the input size: [B, 3, 2, H, W] -> [B, C, 2, H/8, W/8], or [B, C, H/8, W/8] of the
    first image."""

    Args = FlowEncoderArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: FlowEncoderArgs) -> list[Shape]:
        return [Shape(args.out_ch, in_shapes[0].stride * 8, kind="clip" if args.frames == "both" else "feature")]

    def __init__(self, in_shapes: list[Shape], args: FlowEncoderArgs):
        super().__init__()
        self.both, self.frozen = args.frames == "both", args.freeze_norm
        self.conv1, self.norm1 = nn.Conv2d(in_shapes[0].channels, 64, 7, 2, 3), _norm(args.norm, 64)
        for i, (c_in, c, s) in enumerate(((64, 64, 1), (64, 96, 2), (96, 128, 2)), 1):
            self.add_module(f"layer{i}", nn.Sequential(_Block(c_in, c, args.norm, s), _Block(c, c, args.norm, 1)))
        self.conv2 = nn.Conv2d(128, args.out_ch, 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def train(self, mode: bool = True) -> RAFTEncoder:
        super().train(mode)
        if self.frozen:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        if x.dim() != 5 or x.shape[2] != 2:
            raise ValueError(f"RAFT needs pairs of images [B, 3, 2, H, W], got {tuple(x.shape)}")
        x = torch.cat([x[:, :, 0], x[:, :, 1]]) if self.both else x[:, :, 0]
        x = F.relu(self.norm1(self.conv1(x)))
        x = self.conv2(self.layer3(self.layer2(self.layer1(x))))
        return torch.stack([x[:b], x[b:]], 2) if self.both else x


def _grid(b: int, h: int, w: int, like: torch.Tensor) -> torch.Tensor:
    y, x = torch.meshgrid(torch.arange(h).to(like), torch.arange(w).to(like), indexing="ij")
    return torch.stack([x, y])[None].expand(b, -1, -1, -1)


def _pyramid(f1: torch.Tensor, f2: torch.Tensor, levels: int) -> list[torch.Tensor]:
    """Correlation of every position of ``f1`` with every position of ``f2``, at ``levels`` resolutions of ``f2``."""
    b, c, h, w = f1.shape
    corr = torch.einsum("bci,bcj->bij", f1.flatten(2), f2.flatten(2)) / c ** 0.5
    out = [corr.reshape(b * h * w, 1, h, w)]
    for _ in range(levels - 1):
        prev = out[-1]
        out.append(F.avg_pool2d(prev, 2, 2) if min(prev.shape[-2:]) >= 2 else prev)  # tiny inputs keep the last map
    return out


def _lookup(pyramid: list[torch.Tensor], coords: torch.Tensor, r: int) -> torch.Tensor:
    b, _, h, w = coords.shape
    at = coords.permute(0, 2, 3, 1).reshape(b * h * w, 1, 1, 2)
    d = torch.arange(-r, r + 1).to(coords)
    delta = torch.stack(torch.meshgrid(d, d, indexing="ij"), -1)  # as in the authors' code: first axis moves x
    out = []
    for i, corr in enumerate(pyramid):
        hh, ww = corr.shape[-2:]
        p = at / 2 ** i + delta
        size = torch.tensor([max(ww - 1, 1), max(hh - 1, 1)]).to(coords)
        out.append(F.grid_sample(corr, 2 * p / size - 1, align_corners=True).reshape(b, h, w, -1))
    return torch.cat(out, -1).permute(0, 3, 1, 2)


class _MotionEncoder(nn.Module):
    def __init__(self, c_corr: int) -> None:
        super().__init__()
        self.convc1, self.convc2 = nn.Conv2d(c_corr, 256, 1), nn.Conv2d(256, 192, 3, 1, 1)
        self.convf1, self.convf2 = nn.Conv2d(2, 128, 7, 1, 3), nn.Conv2d(128, 64, 3, 1, 1)
        self.conv = nn.Conv2d(256, 126, 3, 1, 1)

    def forward(self, flow: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
        c = F.relu(self.convc2(F.relu(self.convc1(corr))))
        f = F.relu(self.convf2(F.relu(self.convf1(flow))))
        return torch.cat([F.relu(self.conv(torch.cat([c, f], 1))), flow], 1)


class _SepConvGRU(nn.Module):
    """A GRU step along the rows, then one along the columns."""

    def __init__(self, c: int, c_in: int) -> None:
        super().__init__()
        for i, (k, p) in enumerate((((1, 5), (0, 2)), ((5, 1), (2, 0))), 1):
            for name in "zrq":
                self.add_module(f"conv{name}{i}", nn.Conv2d(c + c_in, c, k, 1, p))

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        for z, r, q in ((self.convz1, self.convr1, self.convq1), (self.convz2, self.convr2, self.convq2)):
            hx = torch.cat([h, x], 1)
            zt, rt = torch.sigmoid(z(hx)), torch.sigmoid(r(hx))
            h = (1 - zt) * h + zt * torch.tanh(q(torch.cat([rt * h, x], 1)))
        return h


class _FlowHead(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.conv1, self.conv2 = nn.Conv2d(c, 256, 3, 1, 1), nn.Conv2d(256, 2, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(F.relu(self.conv1(x)))


class RAFTUpdateArgs(Args):
    levels: int = Field(4, ge=1, description="Levels of the correlation pyramid")
    radius: int = Field(4, ge=1, description="Look-up radius around the current estimate")
    iters: int = Field(12, ge=1, description="Updates during training")
    test_iters: int = Field(24, ge=1, description="Updates during evaluation and prediction")


@MODULES.register("RAFTUpdate", category="head")
class RAFTUpdate(nn.Module):
    """(features of both images, context of the first) -> flow [B, 2, H, W] in pixels; while training the list of the
    estimates after every update."""

    Args = RAFTUpdateArgs
    ports_in = 2
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: RAFTUpdateArgs) -> list[Shape]:
        f, c = in_shapes
        if f.kind != "clip" or c.kind != "feature" or f.stride != 8 or c.stride != 8:
            raise ValueError("RAFTUpdate needs the features of both images and the context of the first, at stride 8")
        if c.channels != 256:
            raise ValueError(f"RAFTUpdate needs a context with 256 channels (128 state, 128 input), got {c.channels}")
        return [Shape(2, f.stride / 8, kind="head_output")]

    def __init__(self, in_shapes: list[Shape], args: RAFTUpdateArgs):
        super().__init__()
        self.levels, self.radius = args.levels, args.radius
        self.iters, self.test_iters = args.iters, args.test_iters
        self.encoder = _MotionEncoder(args.levels * (2 * args.radius + 1) ** 2)
        self.gru = _SepConvGRU(128, 256)
        self.flow_head = _FlowHead(128)
        self.mask = nn.Sequential(nn.Conv2d(128, 256, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(256, 64 * 9, 1))

    @staticmethod
    def upsample(flow: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Every fine position is a convex combination of the 3x3 coarse ones around it."""
        b, _, h, w = flow.shape
        m = mask.view(b, 1, 9, 8, 8, h, w).softmax(2)
        up = F.unfold(8 * flow, 3, padding=1).view(b, 2, 9, 1, 1, h, w)
        return (m * up).sum(2).permute(0, 1, 4, 2, 5, 3).reshape(b, 2, 8 * h, 8 * w)

    def forward(self, feats: torch.Tensor, context: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        with torch.autocast(feats.device.type, enabled=False):  # the correlation overflows in half precision
            pyramid = _pyramid(feats[:, :, 0].float(), feats[:, :, 1].float(), self.levels)
        net, inp = torch.tanh(context[:, :128]), torch.relu(context[:, 128:])
        b, _, h, w = context.shape
        start = _grid(b, h, w, feats.float())
        coords, out = start, []
        n = self.iters if self.training else self.test_iters
        for i in range(n):
            coords = coords.detach()
            with torch.autocast(feats.device.type, enabled=False):
                corr = _lookup(pyramid, coords, self.radius)
            motion = self.encoder(coords - start, corr)
            net = self.gru(net, torch.cat([inp, motion], 1))
            coords = coords + self.flow_head(net).float()
            if self.training or i == n - 1:
                out.append(self.upsample(coords - start, 0.25 * self.mask(net).float()))
        return out if self.training else out[-1]

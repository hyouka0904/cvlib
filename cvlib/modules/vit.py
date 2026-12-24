"""Vision Transformer components (Dosovitskiy et al., 2021): the picture as a row of tokens.

:class:`ViTEmbed` cuts the picture into patches, :class:`ViTBlocks` are transformer blocks, :class:`TokenNorm` is the
norm after the last one. :class:`TokensToMap` and :class:`TokensToVector` turn tokens into what every other component
reads, a feature map or a vector; :class:`MapPyramid` makes the strides that a detector needs out of the one stride of
a ViT (Li et al., ViTDet, 2022).

Tokens are ``[B, N, C]`` (shape kind ``tokens``): the class token, the registers, then the patches row by row.

The layout of the parameters and the rules for other picture sizes follow the public DINO and DINOv2 models (Meta
Platforms, Apache License 2.0), so their weights give the same numbers here; the code is written for cvlib.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from cvlib.core.registry import MODULES
from cvlib.core.schema import Args, depth_field, width_field
from cvlib.graph.shapes import Shape

EPS = 1e-6  # of every LayerNorm


def _init(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def _tokens(name: str, in_shapes: list[Shape]) -> Shape:
    if in_shapes[0].kind != "tokens":
        raise ValueError(f"{name} needs tokens (from ViTEmbed or ViTBlocks), got {in_shapes[0]}")
    return in_shapes[0]


# --------------------------------------------------------------------------- picture -> tokens
class ViTEmbedArgs(Args):
    dim: int = width_field(384, ge=8, description="Channels of a token")
    patch: int = Field(16, ge=2, description="Side of a patch in pixels; the input size has to be a multiple of it")
    grid: int = Field(14, ge=1, description="Side of the learned position grid in patches (training size / patch)")
    registers: int = Field(0, ge=0, le=64, description="Extra learned tokens (DINOv2 with registers: 4)")
    offset: float = Field(0.1, ge=0, lt=1, description="Added to the size when positions are resized: 0.1 as in DINO "
                                                      "and DINOv2, 0 in DINOv2 with registers")
    antialias: bool = Field(False, description="Smooth the positions when they shrink (DINOv2 with registers)")


@MODULES.register("ViTEmbed", category="backbone")
class ViTEmbed(nn.Module):
    """Patches, a class token and learned positions, which are resized (bicubic) to the size of the input."""

    Args = ViTEmbedArgs
    ports_in = 1
    ports_out = 1
    no_decay = ("cls_token", "pos_embed", "registers")

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: ViTEmbedArgs) -> list[Shape]:
        if in_shapes[0].kind != "feature":
            raise ValueError(f"ViTEmbed needs a picture or a feature map, got {in_shapes[0]}")
        return [Shape(args.dim, in_shapes[0].stride * args.patch, kind="tokens")]

    def __init__(self, in_shapes: list[Shape], args: ViTEmbedArgs):
        super().__init__()
        self.patch, self.offset, self.antialias = args.patch, args.offset, args.antialias
        self.proj = nn.Conv2d(in_shapes[0].channels, args.dim, args.patch, args.patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, args.dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + args.grid ** 2, args.dim))
        self.registers = nn.Parameter(torch.zeros(1, args.registers, args.dim)) if args.registers else None
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=1e-6)
        if self.registers is not None:
            nn.init.normal_(self.registers, std=1e-6)
        nn.init.trunc_normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def positions(self, h: int, w: int) -> torch.Tensor:
        side = round((self.pos_embed.shape[1] - 1) ** 0.5)
        if (h, w) == (side, side):
            return self.pos_embed
        pos = self.pos_embed.float()
        maps = pos[:, 1:].reshape(1, side, side, -1).permute(0, 3, 1, 2)
        # the published models were trained with a scale slightly off h / side, and bicubic weights depend on it
        to = ({"scale_factor": ((h + self.offset) / side, (w + self.offset) / side)} if self.offset
              else {"size": (h, w)})
        maps = F.interpolate(maps, mode="bicubic", antialias=self.antialias, **to)
        return torch.cat([pos[:, :1], maps.flatten(2).transpose(1, 2)], 1).to(self.pos_embed.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = int(x.shape[-2]), int(x.shape[-1])
        if h % self.patch or w % self.patch:
            raise ValueError(f"the input of {h}x{w} pixels does not divide into patches of {self.patch}: choose a "
                             f"data.img_size that is a multiple of {self.patch}")
        x = self.proj(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], 1)
        x = x + self.positions(h // self.patch, w // self.patch)
        if self.registers is not None:
            x = torch.cat([x[:, :1], self.registers.expand(x.shape[0], -1, -1), x[:, 1:]], 1)
        return x


# --------------------------------------------------------------------------- transformer blocks
class ViTBlocksArgs(Args):
    n: int = depth_field(3, ge=1, description="Number of blocks")
    head_dim: int = Field(64, ge=1, description="Channels of one attention head (number of heads = channels / this)")
    mlp_ratio: float = Field(4.0, gt=0, description="Hidden width of the MLP relative to the channels")
    layer_scale: float = Field(0.0, ge=0, description="Start value of a learned factor on each branch (0: none; "
                                                      "DINOv2 has one)")
    drop_path: float = Field(0.0, ge=0, lt=1, description="Chance to leave a branch out while training")
    dropout: float = Field(0.0, ge=0, lt=1, description="Dropout after each linear layer")


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        return self.drop(self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(F.gelu(self.fc1(x)))))


class Block(nn.Module):
    no_decay = ("scale1", "scale2")

    def __init__(self, dim: int, args: ViTBlocksArgs) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=EPS)
        self.attn = Attention(dim, dim // args.head_dim, args.dropout)
        self.norm2 = nn.LayerNorm(dim, eps=EPS)
        self.mlp = Mlp(dim, int(dim * args.mlp_ratio), args.dropout)
        on = args.layer_scale > 0
        self.scale1 = nn.Parameter(torch.full((dim,), args.layer_scale)) if on else None
        self.scale2 = nn.Parameter(torch.full((dim,), args.layer_scale)) if on else None
        self.drop_path = args.drop_path

    def _branch(self, x: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
        if scale is not None:
            x = x * scale
        if self.drop_path and self.training:  # whole samples, the others scaled up
            keep = 1 - self.drop_path
            x = x * (torch.rand(x.shape[0], 1, 1, device=x.device) < keep).to(x.dtype) / keep
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self._branch(self.attn(self.norm1(x)), self.scale1)
        return x + self._branch(self.mlp(self.norm2(x)), self.scale2)


@MODULES.register("ViTBlocks", category="backbone")
class ViTBlocks(nn.Module):
    """``n`` transformer blocks with the norm before each branch. Several in a row make a ViT whose parts can be
    frozen, tapped or exchanged by themselves."""

    Args = ViTBlocksArgs
    ports_in = 1
    ports_out = 1
    takes_tokens = True

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: ViTBlocksArgs) -> list[Shape]:
        s = _tokens("ViTBlocks", in_shapes)
        if s.channels % args.head_dim:
            raise ValueError(f"the {s.channels} channels of the tokens are no multiple of head_dim {args.head_dim}")
        return [s]

    def __init__(self, in_shapes: list[Shape], args: ViTBlocksArgs):
        super().__init__()
        self.layers = nn.ModuleList(Block(in_shapes[0].channels, args) for _ in range(args.n))
        self.apply(_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class TokenNormArgs(Args):
    pass


@MODULES.register("TokenNorm", category="backbone")
class TokenNorm(nn.Module):
    """LayerNorm of tokens; a ViT ends with one."""

    Args = TokenNormArgs
    ports_in = 1
    ports_out = 1
    takes_tokens = True

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: TokenNormArgs) -> list[Shape]:
        return [_tokens("TokenNorm", in_shapes)]

    def __init__(self, in_shapes: list[Shape], args: TokenNormArgs):
        super().__init__()
        self.norm = nn.LayerNorm(in_shapes[0].channels, eps=EPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


# --------------------------------------------------------------------------- tokens -> maps and vectors
class TokensToMapArgs(Args):
    pass


@MODULES.register("TokensToMap", category="layer")
class TokensToMap(nn.Module):
    """The patch tokens as a feature map ``[B, C, H, W]`` whose stride is the patch size."""

    Args = TokensToMapArgs
    ports_in = 1
    ports_out = 1
    takes_tokens = True
    uses_targets = True  # only to receive the input image size

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: TokensToMapArgs) -> list[Shape]:
        s = _tokens("TokensToMap", in_shapes)
        return [Shape(s.channels, s.stride)]

    def __init__(self, in_shapes: list[Shape], args: TokensToMapArgs):
        super().__init__()
        self.stride = in_shapes[0].stride

    def forward(self, x: torch.Tensor, targets: object = None,
                image_size: tuple[int, int] | None = None) -> torch.Tensor:
        if image_size is None:
            raise ValueError("TokensToMap needs the size of the input")
        h, w = int(image_size[0] / self.stride), int(image_size[1] / self.stride)
        b, n, c = x.shape
        return x[:, n - h * w:].transpose(1, 2).reshape(b, c, h, w)


class TokensToVectorArgs(Args):
    use: str = Field("cls", pattern="^(cls|mean|cls_mean)$",
                     description="cls: the class token; mean: the mean of the patches; cls_mean: both, side by side")


@MODULES.register("TokensToVector", category="layer")
class TokensToVector(nn.Module):
    """One vector for the whole picture. ``cls_mean`` is what the linear classifiers of DINOv2 read."""

    Args = TokensToVectorArgs
    ports_in = 1
    ports_out = 1
    takes_tokens = True
    uses_targets = True  # only to receive the input image size

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: TokensToVectorArgs) -> list[Shape]:
        s = _tokens("TokensToVector", in_shapes)
        return [Shape(s.channels * (2 if args.use == "cls_mean" else 1), s.stride, kind="vector")]

    def __init__(self, in_shapes: list[Shape], args: TokensToVectorArgs):
        super().__init__()
        self.use, self.stride = args.use, in_shapes[0].stride

    def forward(self, x: torch.Tensor, targets: object = None,
                image_size: tuple[int, int] | None = None) -> torch.Tensor:
        if self.use == "cls":
            return x[:, 0]
        if image_size is None:
            raise ValueError("TokensToVector needs the size of the input")
        patches = int(image_size[0] / self.stride) * int(image_size[1] / self.stride)
        mean = x[:, x.shape[1] - patches:].mean(1)
        return mean if self.use == "mean" else torch.cat([x[:, 0], mean], 1)


# --------------------------------------------------------------------------- one stride -> several
class ChannelNorm(nn.Module):
    """LayerNorm over the channels of a feature map."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=EPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class MapPyramidArgs(Args):
    out_ch: int = Field(256, ge=1, description="Output channels")
    zoom: float = Field(1.0, description="Size of the output relative to the input: 4, 2, 1 or 0.5")


@MODULES.register("MapPyramid", category="neck")
class MapPyramid(nn.Module):
    """One level of the simple feature pyramid of ViTDet: the map made larger or smaller, then a 1x1 and a 3x3
    convolution. One component per level, all on the same map."""

    Args = MapPyramidArgs
    ports_in = 1
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: MapPyramidArgs) -> list[Shape]:
        s = in_shapes[0]
        if s.kind != "feature":
            raise ValueError(f"MapPyramid needs a feature map, got {s}")
        if args.zoom not in (4, 2, 1, 0.5):
            raise ValueError(f"zoom has to be 4, 2, 1 or 0.5, not {args.zoom:g}")
        if s.channels < args.zoom:
            raise ValueError(f"MapPyramid needs at least {args.zoom:g} channels")
        return [Shape(args.out_ch, s.stride * 2 if args.zoom == 0.5 else s.stride / int(args.zoom))]

    def __init__(self, in_shapes: list[Shape], args: MapPyramidArgs):
        super().__init__()
        c = in_shapes[0].channels
        layers: list[nn.Module] = []
        if args.zoom == 4:
            layers += [nn.ConvTranspose2d(c, c // 2, 2, 2), ChannelNorm(c // 2), nn.GELU(),
                       nn.ConvTranspose2d(c // 2, c // 4, 2, 2)]
            c //= 4
        elif args.zoom == 2:
            layers.append(nn.ConvTranspose2d(c, c // 2, 2, 2))
            c //= 2
        elif args.zoom == 0.5:
            layers.append(nn.MaxPool2d(2, 2, ceil_mode=True))
        layers += [nn.Conv2d(c, args.out_ch, 1, bias=False), ChannelNorm(args.out_ch),
                   nn.Conv2d(args.out_ch, args.out_ch, 3, 1, 1, bias=False), ChannelNorm(args.out_ch)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

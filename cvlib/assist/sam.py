"""Segment Anything (Kirillov et al., ICCV 2023) for labelling: clicks or a box in, a mask out.

The network follows Meta's implementation (https://github.com/facebookresearch/segment-anything, Copyright (c) Meta
Platforms, Inc. and affiliates, Apache License 2.0), rewritten for cvlib; parameter names are the same, so the
official checkpoints load as they are. The image encoder runs once per image, a click only runs the small decoder.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

PIXEL_MEAN, PIXEL_STD = (123.675, 116.28, 103.53), (58.395, 57.12, 57.375)  # RGB


class _Norm2d(nn.Module):
    """LayerNorm over the channels of ``[B, C, H, W]``."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x - x.mean(1, keepdim=True)
        x = x / torch.sqrt(x.pow(2).mean(1, keepdim=True) + 1e-6)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class _Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int, act: type[nn.Module]) -> None:
        super().__init__()
        self.lin1, self.lin2, self.act = nn.Linear(dim, hidden), nn.Linear(hidden, dim), act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(self.act(self.lin1(x)))


# ---------------------------------------------------------------- image encoder (ViT with window attention)
class _ViTAttention(nn.Module):
    def __init__(self, dim: int, heads: int, size: int) -> None:
        super().__init__()
        self.heads, self.size = heads, size
        self.qkv, self.proj = nn.Linear(dim, dim * 3), nn.Linear(dim, dim)
        self.rel_pos_h = nn.Parameter(torch.zeros(2 * size - 1, dim // heads))
        self.rel_pos_w = nn.Parameter(torch.zeros(2 * size - 1, dim // heads))
        offsets = torch.arange(size)[:, None] - torch.arange(size)[None] + size - 1
        self.register_buffer("offsets", offsets, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        q, k, v = self.qkv(x).reshape(b, h * w, 3, self.heads, -1).permute(2, 0, 3, 1, 4).flatten(1, 2).unbind(0)
        grid = q.view(-1, h, w, c // self.heads)
        rel_h = torch.einsum("bhwc,hkc->bhwk", grid, self.rel_pos_h[self.offsets])
        rel_w = torch.einsum("bhwc,wkc->bhwk", grid, self.rel_pos_w[self.offsets])
        bias = (rel_h[..., :, None] + rel_w[..., None, :]).reshape(-1, h * w, h * w)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.proj(x.view(b, self.heads, h * w, -1).transpose(1, 2).reshape(b, h, w, c))


class _ViTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, window: int, grid: int) -> None:
        super().__init__()
        norm = partial(nn.LayerNorm, eps=1e-6)
        self.window = window
        self.norm1, self.norm2 = norm(dim), norm(dim)
        self.attn = _ViTAttention(dim, heads, window or grid)
        self.mlp = _Mlp(dim, dim * 4, nn.GELU)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, s = self.norm1(x), self.window
        if s:
            b, h, w, c = y.shape
            y = F.pad(y, (0, 0, 0, -w % s, 0, -h % s))
            nh, nw = y.shape[1] // s, y.shape[2] // s
            y = y.view(b, nh, s, nw, s, c).transpose(2, 3).reshape(-1, s, s, c)
            y = self.attn(y).view(b, nh, nw, s, s, c).transpose(2, 3).reshape(b, nh * s, nw * s, c)[:, :h, :w]
        else:
            y = self.attn(y)
        x = x + y
        return x + self.mlp(self.norm2(x))


class _PatchEmbed(nn.Module):
    def __init__(self, dim: int, patch: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, patch, patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).permute(0, 2, 3, 1)


class _ImageEncoder(nn.Module):
    def __init__(self, size: int, dim: int, depth: int, heads: int, global_blocks: tuple[int, ...], out: int,
                 window: int = 14, patch: int = 16) -> None:
        super().__init__()
        grid = size // patch
        self.patch_embed = _PatchEmbed(dim, patch)
        self.pos_embed = nn.Parameter(torch.zeros(1, grid, grid, dim))
        self.blocks = nn.ModuleList(_ViTBlock(dim, heads, 0 if i in global_blocks else window, grid)
                                    for i in range(depth))
        self.neck = nn.Sequential(nn.Conv2d(dim, out, 1, bias=False), _Norm2d(out),
                                  nn.Conv2d(out, out, 3, padding=1, bias=False), _Norm2d(out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.neck(x.permute(0, 3, 1, 2))


# ---------------------------------------------------------------- prompts
class _PositionCode(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.register_buffer("positional_encoding_gaussian_matrix", torch.randn(2, features))

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        """``[..., 2]`` positions in 0..1 -> ``[..., 2 * features]``."""
        a = 2 * math.pi * ((2 * xy - 1) @ self.positional_encoding_gaussian_matrix)
        return torch.cat([a.sin(), a.cos()], -1)


class _PromptEncoder(nn.Module):
    def __init__(self, dim: int, size: int, grid: int) -> None:
        super().__init__()
        self.size, self.grid = size, grid
        self.pe_layer = _PositionCode(dim // 2)
        self.point_embeddings = nn.ModuleList(nn.Embedding(1, dim) for _ in range(4))  # out, in, box corners
        self.not_a_point_embed = nn.Embedding(1, dim)
        self.no_mask_embed = nn.Embedding(1, dim)
        # reads an earlier mask as a prompt; cvlib always starts from the clicks, the weights are kept to load whole
        self.mask_downscaling = nn.Sequential(nn.Conv2d(1, 4, 2, 2), _Norm2d(4), nn.GELU(), nn.Conv2d(4, 16, 2, 2),
                                              _Norm2d(16), nn.GELU(), nn.Conv2d(16, dim, 1))

    def grid_code(self) -> torch.Tensor:
        c = (torch.arange(self.grid, device=self.no_mask_embed.weight.device) + 0.5) / self.grid
        y, x = torch.meshgrid(c, c, indexing="ij")
        return self.pe_layer(torch.stack([x, y], -1)).permute(2, 0, 1)[None]

    def forward(self, points: torch.Tensor, labels: torch.Tensor, box: torch.Tensor | None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """``points`` ``[N, 2]`` and ``box`` ``[4]`` in network pixels, ``labels`` 1 inside / 0 outside."""
        embed = torch.cat([e.weight for e in self.point_embeddings])
        tokens = []
        if len(points):
            tokens.append(self.pe_layer((points + 0.5) / self.size) + embed[labels.long()])
            if box is None:
                tokens.append(self.not_a_point_embed.weight)
        if box is not None:
            tokens.append(self.pe_layer((box.view(2, 2) + 0.5) / self.size) + embed[2:])
        dense = self.no_mask_embed.weight.view(1, -1, 1, 1).expand(1, -1, self.grid, self.grid)
        return torch.cat(tokens)[None], dense


# ---------------------------------------------------------------- mask decoder
class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int, shrink: int = 1) -> None:
        super().__init__()
        self.heads, inner = heads, dim // shrink
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(dim, inner) for _ in range(3))
        self.out_proj = nn.Linear(inner, dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        q, k, v = (p(x).unflatten(-1, (self.heads, -1)).transpose(1, 2)
                   for p, x in ((self.q_proj, q), (self.k_proj, k), (self.v_proj, v)))
        return self.out_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))


class _TwoWayBlock(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int, first: bool) -> None:
        super().__init__()
        self.first = first
        self.self_attn = _Attention(dim, heads)
        self.cross_attn_token_to_image = _Attention(dim, heads, 2)
        self.cross_attn_image_to_token = _Attention(dim, heads, 2)
        self.mlp = _Mlp(dim, hidden, nn.ReLU)
        self.norm1, self.norm2, self.norm3, self.norm4 = (nn.LayerNorm(dim) for _ in range(4))

    def forward(self, tok: torch.Tensor, img: torch.Tensor, tok_pe: torch.Tensor, img_pe: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.first:  # as in the paper's code: no residual and no position code here
            tok = self.self_attn(tok, tok, tok)
        else:
            tok = tok + self.self_attn(tok + tok_pe, tok + tok_pe, tok)
        tok = self.norm1(tok)
        tok = self.norm2(tok + self.cross_attn_token_to_image(tok + tok_pe, img + img_pe, img))
        tok = self.norm3(tok + self.mlp(tok))
        img = self.norm4(img + self.cross_attn_image_to_token(img + img_pe, tok + tok_pe, tok))
        return tok, img


class _TwoWay(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int, depth: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_TwoWayBlock(dim, heads, hidden, i == 0) for i in range(depth))
        self.final_attn_token_to_image = _Attention(dim, heads, 2)
        self.norm_final_attn = nn.LayerNorm(dim)

    def forward(self, img: torch.Tensor, img_pe: torch.Tensor, tokens: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        img, img_pe, tok = img.flatten(2).transpose(1, 2), img_pe.flatten(2).transpose(1, 2), tokens
        for layer in self.layers:
            tok, img = layer(tok, img, tokens, img_pe)
        return self.norm_final_attn(tok + self.final_attn_token_to_image(tok + tokens, img + img_pe, img)), img


class _Perceptron(nn.Module):
    def __init__(self, dims: list[int]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)


class _MaskDecoder(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.transformer = _TwoWay(dim, 8, hidden, 2)
        self.iou_token, self.mask_tokens = nn.Embedding(1, dim), nn.Embedding(4, dim)
        self.output_upscaling = nn.Sequential(nn.ConvTranspose2d(dim, dim // 4, 2, 2), _Norm2d(dim // 4), nn.GELU(),
                                              nn.ConvTranspose2d(dim // 4, dim // 8, 2, 2), nn.GELU())
        self.output_hypernetworks_mlps = nn.ModuleList(_Perceptron([dim, dim, dim, dim // 8]) for _ in range(4))
        self.iou_prediction_head = _Perceptron([dim, dim, dim, 4])

    def forward(self, img: torch.Tensor, img_pe: torch.Tensor, sparse: torch.Tensor, dense: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """Four mask logits ``[1, 4, 4g, 4g]`` (one for clear prompts, three for ambiguous ones) and their
        predicted IoU ``[1, 4]``."""
        tokens = torch.cat([self.iou_token.weight, self.mask_tokens.weight])[None]
        tok, feat = self.transformer(img + dense, img_pe, torch.cat([tokens, sparse], 1))
        up = self.output_upscaling(feat.transpose(1, 2).view_as(img))
        kernels = torch.stack([m(tok[:, 1 + i]) for i, m in enumerate(self.output_hypernetworks_mlps)], 1)
        return torch.einsum("bnc,bchw->bnhw", kernels, up), self.iou_prediction_head(tok[:, 0])


@dataclass
class ImageEmbedding:
    features: torch.Tensor
    size: tuple[int, int]  # the image's (H, W)
    scaled: tuple[int, int]  # its size on the network's input


class Sam(nn.Module):
    def __init__(self, size: int = 1024, dim: int = 768, depth: int = 12, heads: int = 12,
                 global_blocks: tuple[int, ...] = (2, 5, 8, 11), prompt_dim: int = 256, hidden: int = 2048) -> None:
        super().__init__()
        self.size = size
        self.image_encoder = _ImageEncoder(size, dim, depth, heads, global_blocks, prompt_dim)
        self.prompt_encoder = _PromptEncoder(prompt_dim, size, size // 16)
        self.mask_decoder = _MaskDecoder(prompt_dim, hidden)

    @torch.inference_mode()
    def embed(self, image: np.ndarray) -> ImageEmbedding:
        """Encode a BGR ``uint8`` image (the slow part)."""
        from PIL import Image

        h, w = image.shape[:2]
        r = self.size / max(h, w)
        nh, nw = max(1, int(h * r + 0.5)), max(1, int(w * r + 0.5))
        rgb = np.asarray(Image.fromarray(image[..., ::-1].copy()).resize((nw, nh), Image.Resampling.BILINEAR))
        device = self.mask_decoder.iou_token.weight.device
        x = torch.from_numpy(rgb.copy()).to(device).permute(2, 0, 1).float()
        mean, std = (torch.tensor(v, device=device)[:, None, None] for v in (PIXEL_MEAN, PIXEL_STD))
        x = F.pad((x - mean) / std, (0, self.size - nw, 0, self.size - nh))
        return ImageEmbedding(self.image_encoder(x[None]), (h, w), (nh, nw))

    @torch.inference_mode()
    def segment(self, image: ImageEmbedding, points: np.ndarray, labels: np.ndarray, box: np.ndarray | None = None
                ) -> tuple[np.ndarray, float]:
        """``(mask bool [H, W], predicted IoU)`` for clicks ``[N, 2]`` (image pixels; label 1 = part of the object,
        0 = not) and / or a box ``xyxy``. A single click is ambiguous: of three answers the best rated one wins."""
        if not len(points) and box is None:
            raise ValueError("SAM needs at least one click or a box")
        (h, w), (nh, nw) = image.size, image.scaled
        device = image.features.device
        scale = torch.tensor([nw / w, nh / h], device=device)
        pts = torch.as_tensor(np.asarray(points, np.float32).reshape(-1, 2), device=device) * scale
        lab = torch.as_tensor(np.asarray(labels, np.int64).reshape(-1), device=device)
        corners = None if box is None else torch.as_tensor(np.asarray(box, np.float32), device=device) * scale.repeat(2)
        sparse, dense = self.prompt_encoder(pts, lab, corners)
        logits, iou = self.mask_decoder(image.features, self.prompt_encoder.grid_code(), sparse, dense)
        best = 1 + int(iou[0, 1:].argmax()) if len(pts) == 1 and corners is None else 0
        m = F.interpolate(logits[:, best:best + 1], (self.size, self.size), mode="bilinear", align_corners=False)
        m = F.interpolate(m[..., :nh, :nw], (h, w), mode="bilinear", align_corners=False)
        return (m[0, 0] > 0).cpu().numpy(), float(iou[0, best])


VARIANTS: dict[str, dict[str, Any]] = {
    "sam_vit_b": {},
    "sam_vit_l": {"dim": 1024, "depth": 24, "heads": 16, "global_blocks": (5, 11, 17, 23)},
    "sam_vit_h": {"dim": 1280, "depth": 32, "heads": 16, "global_blocks": (7, 15, 23, 31)},
}


def build_sam(variant: str = "sam_vit_b", weights: str | Path | None = None) -> Sam:
    """``weights``: a local official checkpoint; without it the registered official file is fetched."""
    from cvlib.weights.convert import read_state_dict
    from cvlib.weights.download import SOURCES, fetch

    if variant not in VARIANTS:
        raise ValueError(f"unknown SAM variant '{variant}' (one of {', '.join(VARIANTS)})")
    if weights is None and variant not in SOURCES:
        raise RuntimeError(f"{variant} needs its checkpoint file (only sam_vit_b is downloaded)")
    model = Sam(**VARIANTS[variant])
    model.load_state_dict(read_state_dict(weights or fetch(variant)))
    return model.eval()


class SamAssistant:
    """SAM for the annotation server: loads the model on first use and remembers the last images' embeddings."""

    def __init__(self, variant: str = "sam_vit_b", weights: str | Path | None = None, device: str | None = None,
                 keep: int = 8) -> None:
        self.variant, self.weights, self.device, self.keep = variant, weights, device, keep
        self.model: Sam | None = None
        self._embeddings: OrderedDict[Any, ImageEmbedding] = OrderedDict()
        self._lock = threading.Lock()

    def segment(self, key: Any, read: Any, points: list[list[float]], box: list[float] | None = None
                ) -> tuple[np.ndarray, float]:
        """``points`` are ``[x, y, 1 or 0]``; ``read()`` returns the image, called only when ``key`` is new."""
        from cvlib.engine.predictor import pick_device

        with self._lock:  # one image at a time: an encoder pass takes all cores or the GPU anyway
            if self.model is None:
                self.model = build_sam(self.variant, self.weights).to(pick_device(self.device))
            emb = self._embeddings.get(key)
            if emb is None:
                emb = self._embeddings[key] = self.model.embed(read())
            self._embeddings.move_to_end(key)
            while len(self._embeddings) > self.keep:
                self._embeddings.popitem(last=False)
            p = np.asarray(points, np.float32).reshape(-1, 3)
            return self.model.segment(emb, p[:, :2], p[:, 2], None if box is None else np.asarray(box, np.float32))

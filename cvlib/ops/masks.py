"""Instance-mask utilities shared by the data pipeline, inference, evaluation and pre-labelling.

Conventions:

* A polygon is a float array ``[K, 2]`` of ``(x, y)`` pixel coordinates (COCO's flat
  ``[x1, y1, x2, y2, ...]`` lists are converted on load).
* A mask is a 2-D array or tensor the size of the image it belongs to; ``True`` / 1 inside.
* Network masks come out of a model at ``stride`` (a prototype map at 1/4 of the input, for
  example) and are pasted back to the original image with the resize ratio of the transform.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    import torch


def segmentation_to_polygons(seg: Any, height: int, width: int) -> list[np.ndarray]:
    """COCO ``segmentation`` (polygon lists or an RLE dict) -> polygons. Degenerate parts are dropped."""
    if seg is None:
        return []
    if isinstance(seg, dict):  # RLE: decode, then trace the outlines
        from pycocotools import mask as mask_utils

        rle = seg if isinstance(seg.get("counts"), (str, bytes)) else mask_utils.frPyObjects(seg, height, width)
        m = mask_utils.decode(rle).astype(np.uint8)
        return [p for p in _contours(m) if len(p) >= 3]
    out = []
    for flat in seg:
        p = np.asarray(flat, np.float32).reshape(-1, 2)
        if len(p) >= 3 and polygon_area(p) > 0:
            out.append(p)
    return out


def polygon_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2)


def rasterize(polygons: list[np.ndarray], height: int, width: int) -> np.ndarray:
    """Fill ``polygons`` (pixel coordinates) into a ``uint8`` mask of ``height`` x ``width``.

    Uses pycocotools' polygon rasteriser, the one COCO evaluation applies to ground-truth polygons, so
    training targets and evaluation agree. Parts outside the canvas are clipped."""
    from pycocotools import mask as mask_utils

    flat = [p.reshape(-1).astype(np.float64).tolist() for p in polygons if len(p) >= 3]
    if not flat:
        return np.zeros((height, width), np.uint8)
    rle = mask_utils.merge(mask_utils.frPyObjects(flat, height, width))
    return mask_utils.decode(rle).astype(np.uint8)


def outline_mask(seg: Any, height: int, width: int) -> np.ndarray:
    """The pixels (bool) of a COCO ``segmentation``: polygons, or an RLE of the picture's size."""
    from pycocotools import mask as mask_utils

    if not isinstance(seg, dict):
        return rasterize([np.asarray(p, np.float64).reshape(-1, 2) for p in seg], height, width).astype(bool)
    if list(seg["size"]) != [height, width]:
        raise ValueError(f"a mask of {seg['size'][1]}x{seg['size'][0]} on a picture of {width}x{height}")
    rle = seg if isinstance(seg["counts"], (str, bytes)) else mask_utils.frPyObjects(seg, height, width)
    return mask_utils.decode(rle).astype(bool)


def mask_box(mask: np.ndarray) -> np.ndarray | None:
    """Tight ``xyxy`` box of a mask in pixel-edge coordinates, or None when it is empty."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)


def downsample(mask: np.ndarray, stride: int) -> np.ndarray:
    """Area-average a full-resolution mask to 1/``stride`` and threshold at 0.5 (training targets)."""
    if stride == 1:
        return mask
    h, w = mask.shape
    hs, ws = math.ceil(h / stride), math.ceil(w / stride)
    padded = np.zeros((hs * stride, ws * stride), np.float32)
    padded[:h, :w] = mask
    small = padded.reshape(hs, stride, ws, stride).mean((1, 3))
    return (small >= 0.5).astype(np.uint8)


def paste_masks(probs: torch.Tensor, stride: int, ratio: float | tuple[float, float],
                orig_size: tuple[int, int], boxes: torch.Tensor | None = None,
                threshold: float = 0.5) -> torch.Tensor:
    """Map network mask probabilities ``[N, Hm, Wm]`` (at ``stride`` of the network input) back to the
    original image: ``bool [N, H, W]``.

    Every resize mode places the image at the top-left of the network input, so the original image is
    the top-left ``H * ry`` x ``W * rx`` region; it is cropped (in mask cells), resized to ``H x W``
    and thresholded. With ``boxes`` (``xyxy``, original pixels) pixels outside each box are cleared,
    as YOLACT does."""
    import torch
    import torch.nn.functional as F

    h, w = orig_size
    rx, ry = ratio if isinstance(ratio, (tuple, list)) else (ratio, ratio)
    n = probs.shape[0]
    if n == 0:
        return torch.zeros((0, h, w), dtype=torch.bool, device=probs.device)
    hc = min(probs.shape[1], max(1, math.ceil(h * ry / stride)))
    wc = min(probs.shape[2], max(1, math.ceil(w * rx / stride)))
    crop = probs[:, :hc, :wc].float()
    # the crop spans hc * stride network pixels = hc * stride / ry original pixels
    th, tw = max(h, round(hc * stride / ry)), max(w, round(wc * stride / rx))
    out = []
    for chunk in crop.split(32):  # bounded memory for many detections on large images
        m = F.interpolate(chunk[:, None], size=(th, tw), mode="bilinear", align_corners=False)[:, 0, :h, :w]
        out.append(m > threshold)
    masks = torch.cat(out, 0)
    if boxes is not None and len(boxes):
        ys = torch.arange(h, device=masks.device, dtype=torch.float32)[None, :, None]
        xs = torch.arange(w, device=masks.device, dtype=torch.float32)[None, None, :]
        b = boxes.to(masks.device, torch.float32)
        inside = ((xs + 0.5 >= b[:, 0, None, None]) & (xs + 0.5 <= b[:, 2, None, None])
                  & (ys + 0.5 >= b[:, 1, None, None]) & (ys + 0.5 <= b[:, 3, None, None]))
        masks &= inside
    return masks


def paste_roi_masks(probs: torch.Tensor, boxes: torch.Tensor, orig_size: tuple[int, int],
                    threshold: float = 0.5) -> torch.Tensor:
    """Mask probabilities ``[N, m, m]`` that span their boxes (``xyxy``, original pixels) -> ``bool [N, H, W]``.
    Sampled at the pixel centres; outside its box a mask is empty."""
    import torch
    import torch.nn.functional as F

    h, w = orig_size
    out = torch.zeros((len(probs), h, w), dtype=torch.bool, device=probs.device)
    for i, (p, b) in enumerate(zip(probs.float(), boxes.tolist())):
        x0, y0, x1, y1 = b
        cx0, cy0 = max(0, math.floor(x0)), max(0, math.floor(y0))
        cx1, cy1 = min(w, math.ceil(x1)), min(h, math.ceil(y1))
        if cx1 <= cx0 or cy1 <= cy0 or x1 <= x0 or y1 <= y0:
            continue
        xs = (torch.arange(cx0, cx1, device=p.device) + 0.5 - x0) / (x1 - x0) * 2 - 1
        ys = (torch.arange(cy0, cy1, device=p.device) + 0.5 - y0) / (y1 - y0) * 2 - 1
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        m = F.grid_sample(p[None, None], torch.stack([gx, gy], -1)[None].float(), mode="bilinear",
                          padding_mode="zeros", align_corners=False)[0, 0]
        out[i, cy0:cy1, cx0:cx1] = m > threshold
    return out


def encode_rle(mask: np.ndarray) -> dict[str, Any]:
    """COCO RLE of a 2-D mask, with ``counts`` as a str (JSON-ready)."""
    from pycocotools import mask as mask_utils

    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def _to_pixel_edges(c: np.ndarray, h: int, w: int) -> np.ndarray:
    """Contour points are the indices of boundary pixels; move each half a pixel outwards (away from the
    contour's centre, per axis) so the polygon runs along the pixels' outer edges and encloses them."""
    d = c - c.mean(0)
    c = c + 0.5 + 0.5 * np.sign(d)
    c[:, 0] = c[:, 0].clip(0, w)
    c[:, 1] = c[:, 1].clip(0, h)
    return c


def _contours(mask: np.ndarray, mode: int = cv2.RETR_EXTERNAL) -> list[np.ndarray]:
    found = cv2.findContours(mask.astype(np.uint8), mode, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]
    return [_to_pixel_edges(c.reshape(-1, 2).astype(np.float32), *mask.shape) for c in contours]


def mask_to_polygon(mask: np.ndarray, tolerance: float = 1.0) -> tuple[list[float] | None, dict[str, int]]:
    """Outline of a mask as one polygon (flat ``[x1, y1, ...]``, original pixels) for the annotation editor.

    Limits of the conversion (an annotation shape holds a single simple polygon):

    * only the largest connected part is kept; other parts are counted in ``info["dropped_parts"]``;
    * holes are filled (``info["holes"]`` counts them);
    * the outline is simplified with Douglas-Peucker at ``tolerance`` pixels and moved to the boundary
      pixels' outer edges, so it can differ from the mask by about a pixel.

    Returns ``(None, info)`` when no part has three or more points and a positive area."""
    m = mask.astype(np.uint8)
    found = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    contours, hierarchy = (found[0], found[1]) if len(found) == 2 else (found[1], found[2])
    info = {"dropped_parts": 0, "holes": 0}
    if not contours:
        return None, info
    outer = [i for i in range(len(contours)) if hierarchy[0][i][3] < 0]
    info["holes"] = len(contours) - len(outer)
    best = max(outer, key=lambda i: cv2.contourArea(contours[i]))
    info["dropped_parts"] = len(outer) - 1
    c = cv2.approxPolyDP(contours[best], tolerance, True).reshape(-1, 2).astype(np.float32)
    if len(c) < 3:
        return None, info
    c = _to_pixel_edges(c, *m.shape)
    if polygon_area(c) <= 0:
        return None, info
    return [round(float(v), 2) for v in c.reshape(-1)], info

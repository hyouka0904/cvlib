"""ONNX export.

The exported graph takes ``images``: float32 ``[B, 3, H, W]``, BGR, 0-255 (the
same input as the PyTorch detector; normalisation is inside the graph) and
returns the postprocess's deploy outputs:

* YOLOX: ``predictions`` ``[B, A, 4 + 1 + C]``, boxes as cxcywh in input
  pixels, objectness and class probabilities (NMS is left to the runtime).
* RT-DETR: ``labels`` ``[B, K]``, ``boxes`` ``[B, K, 4]`` (xyxy, input pixels)
  and ``scores`` ``[B, K]`` (no NMS needed).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


class ExportWrapper(nn.Module):
    def __init__(self, detector: nn.Module) -> None:
        super().__init__()
        if not hasattr(detector.postprocess, "deploy"):
            raise TypeError(f"{type(detector.postprocess).__name__} does not support export (no deploy method)")
        self.detector = detector

    def forward(self, images: torch.Tensor) -> Any:
        return self.detector.postprocess.deploy(self.detector.model(self.detector.normalize(images)))


def output_names(detector: nn.Module) -> list[str]:
    return list(getattr(detector.postprocess, "deploy_outputs", ["output"]))


def export_onnx(detector: nn.Module, path: str | Path, size: int | tuple[int, int] = 640, batch: int = 1,
                opset: int = 18) -> Path:
    """Export ``detector`` (eval mode, CPU) for a fixed input size."""
    h, w = (size, size) if isinstance(size, int) else size
    detector = detector.eval().cpu()
    wrapper = ExportWrapper(detector).eval()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = torch.rand(batch, 3, h, w) * 255
    with torch.no_grad():
        torch.onnx.export(wrapper, (x,), str(path), input_names=["images"], output_names=output_names(detector),
                          opset_version=opset, dynamo=True, external_data=False)
    return path


def check_onnx(detector: nn.Module, path: str | Path, size: int | tuple[int, int] = 640,
               seed: int = 0, image: str | Path | None = None) -> dict[str, float]:
    """Run the ONNX file with onnxruntime and return the max abs difference per output.

    Without ``image`` the input is uniform noise. Noise is fine for dense outputs
    but makes a top-k detector's scores nearly tied, so positions can swap; pass a
    real image to compare top-k outputs element by element.
    """
    import numpy as np
    import onnxruntime as ort

    h, w = (size, size) if isinstance(size, int) else size
    if image is not None:
        from cvlib.data.transforms import resize_image
        from cvlib.imageio import imread

        resize = getattr(getattr(detector, "input_spec", None), "resize", "letterbox")
        if resize == "keep_ratio":  # the export has a fixed input size
            resize = "letterbox"
        img, _ = resize_image(imread(str(image)), (h, w), resize)
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()[None]
    else:
        g = torch.Generator().manual_seed(seed)
        x = torch.rand(1, 3, h, w, generator=g) * 255
    with torch.no_grad():
        ref = ExportWrapper(detector.eval().cpu())(x)
    ref = ref if isinstance(ref, (tuple, list)) else (ref,)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    outs = sess.run(None, {"images": x.numpy()})
    return {name: float(np.abs(o.astype(np.float64) - r.double().numpy()).max())
            for name, o, r in zip(output_names(detector), outs, ref)}

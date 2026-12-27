"""Own models that learn a scene from its photos: NeRF, Gaussian Splatting and whatever comes next.

.. code-block:: python

    from cvlib.scene.experiment import SceneExperiment

    class Mine(SceneExperiment):
        def training_step(self, batch):
            rays = self.rays(1024)                                  # from the training photos
            return ((self.render_rays(rays.origins, rays.directions) - rays.colors) ** 2).mean()

        def render_rays(self, origins, directions):                 # or render(self, view): a whole picture
            ...                                                     # [N, 3], from 0 to 1

The recipe names the scene (``data: {train: {scene: my-scene}, val: {scene: my-scene}}``) and says how long to train
(``train: {steps: 20000}``). The test photos are never given to the training, and are measured by the same code as
results from outside cvlib, so that the scores compare. See docs/en/features/scenes.md.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from cvlib.experiment import Experiment
from cvlib.scene import SceneError
from cvlib.scene.cameras import View
from cvlib.scene.evaluate import VIEW_METRICS, measure_views
from cvlib.scene.scene import Scene

__all__ = ["Rays", "SceneExperiment", "TensorView"]


@dataclass
class Rays:
    origins: Tensor  # [N, 3]
    directions: Tensor  # [N, 3], of length 1
    colors: Tensor  # [N, 3], from 0 to 1


@dataclass
class TensorView:
    """A photo with its camera as tensors; ``x_cam = R @ x_world + t``, x right, y down, z forwards."""

    name: str
    image: Tensor  # [3, H, W], from 0 to 1
    K: Tensor  # [3, 3]
    R: Tensor
    t: Tensor
    width: int
    height: int
    distortion: tuple[float, ...]  # k1, k2, p1, p2, k3, ... of the photo; empty: none
    source: View

    @property
    def world_to_camera(self) -> Tensor:
        m = torch.eye(4, device=self.R.device)
        m[:3, :3], m[:3, 3] = self.R, self.t
        return m


class SceneExperiment(Experiment):
    metrics = {k: m.better for k, m in VIEW_METRICS.items()}
    measured_by_cvlib = True  # evaluate() is cvlib's own: its scores compare with those of any other model
    chunk = 32768  # rays that render_rays gets at once in an evaluation

    # ------------------------------------------------------------------ data
    def dataset(self, split: str, data: dict[str, Any]) -> Any:
        from cvlib.scene.evaluate import frozen

        if not data.get("scene"):
            raise SceneError(f"the recipe names no scene: data.{split}.scene")
        scene = frozen(str(data["scene"]))
        if split == "train":
            self.scene = scene
            return None
        self._val = (scene, scene.split("test"), dict(data))
        if not hasattr(self, "scene"):
            self.scene = scene
        elif self.scene.hash != scene.hash:
            raise SceneError("training and evaluation name different scenes")
        return list(range(len(self._val[1])))

    @property
    def data_key(self) -> str:
        return f"scene {self._val[0].hash} test"

    def tensors(self, view: View, scene: Scene | None = None) -> TensorView:
        scene = scene or self.scene
        c, dev = scene.camera(view), self.run.device
        img = torch.from_numpy(scene.image(view).copy()).to(dev).permute(2, 0, 1).float() / 255
        k, r, t = (torch.tensor(np.asarray(x), dtype=torch.float32, device=dev) for x in (c.K, view.R, view.t))
        return TensorView(view.name, img, k, r, t, c.width, c.height, c.k, view)

    def train_views(self) -> list[TensorView]:
        """The training photos, on the device; read once."""
        if not hasattr(self, "_views"):
            self._views = [self.tensors(v) for v in self.scene.split("train")]
        return self._views

    def rays(self, count: int) -> Rays:
        """Rays through random pixels of the training photos. They come from PyTorch's random numbers, which a
        checkpoint keeps: a resumed training sees the same ones."""
        if not hasattr(self, "_pixels"):
            self._pixels = _Pixels(self.scene, self.scene.split("train"), self.run.device)
        return self._pixels.draw(count)

    # ------------------------------------------------------------------ to write
    def render_rays(self, origins: Tensor, directions: Tensor) -> Tensor:
        """Colours ``[N, 3]`` from 0 to 1."""
        raise NotImplementedError("a scene experiment needs render_rays(origins, directions) or render(view)")

    def render(self, view: View) -> Tensor:
        """A whole picture ``[H, W, 3]`` from 0 to 1, as ``view`` of ``self.scene`` sees it."""
        o, d = (torch.from_numpy(x).float().to(self.run.device) for x in self.scene.rays(view))
        c = self.scene.camera(view)
        parts = [self.render_rays(o[i:i + self.chunk], d[i:i + self.chunk]) for i in range(0, len(o), self.chunk)]
        return torch.cat(parts).reshape(c.height, c.width, 3)

    # ------------------------------------------------------------------ results
    def shrink(self, longest: int = 96) -> None:
        """Evaluate on small test photos from now on, for a trial of the code."""
        full, _, how = self._val
        small = copy.copy(full)
        small.cameras = [c.resized(*(max(16, round(x * min(1.0, longest / max(c.width, c.height))))
                                     for x in (c.width, c.height))) for c in full.cameras]

        def image(v: View, background: float | None = 1.0) -> np.ndarray:
            import cv2

            c = small.camera(v)
            return cv2.resize(full.image(v, background), (c.width, c.height), interpolation=cv2.INTER_AREA)

        small.image = image  # type: ignore[method-assign]
        self._val = (small, small.split("test"), how)

    def evaluate(self, loader: Iterable[Any]) -> dict[str, Any]:
        scene, views, how = self._val
        self.scene = scene
        chosen = [views[int(i)] for batch in loader for i in batch]

        def picture(v: View) -> np.ndarray:
            c = self.render(v).detach().float().cpu().clamp(0, 1)
            return (c.numpy() * 255 + 0.5).astype(np.uint8)

        m = measure_views(scene, chosen, picture, str(how.get("ssim", "valid")), str(how.get("lpips", "none")),
                          self.run.device, keep=24)
        for w in m.warnings:
            print(f"warning: {w}", flush=True)
        return {**m.metrics, "tables": [m.table()], "scores": {v.name: r["PSNR"] for v, r in zip(chosen, m.rows)},
                "images": [{"name": s.name, "score": s.score, "note": s.note, "image": s.pictures[1],
                            "truth": s.pictures[0]} for s in m.shown]}


class _Pixels:
    """All training pixels on the device."""

    def __init__(self, scene: Scene, views: list[View], device: torch.device) -> None:
        used = sorted({v.camera for v in views})
        dirs, start, at = [], {}, 0
        for i in used:
            c = scene.cameras[i]
            x, y = np.meshgrid(np.arange(c.width) + 0.5, np.arange(c.height) + 0.5)
            xy = c.unproject(np.stack([x.ravel(), y.ravel()], 1))
            d = np.concatenate([xy, np.ones((len(xy), 1))], 1)
            dirs.append((d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32))
            start[i] = at
            at += len(d)
        images = [scene.image(v).reshape(-1, 3) for v in views]
        sizes = np.array([len(x) for x in images])
        self.dirs = torch.from_numpy(np.concatenate(dirs)).to(device)
        self.rgb = torch.from_numpy(np.concatenate(images)).to(device)
        self.ends = torch.from_numpy(np.cumsum(sizes)).to(device)
        self.first = torch.from_numpy(np.cumsum(sizes) - sizes).to(device)
        self.camera = torch.tensor([start[v.camera] for v in views], device=device)
        self.R = torch.tensor(np.array([v.R for v in views]), dtype=torch.float32, device=device)
        self.o = torch.tensor(np.array([v.center for v in views]), dtype=torch.float32, device=device)

    def draw(self, n: int) -> Rays:
        i = torch.randint(len(self.rgb), (n,), device=self.rgb.device)
        v = torch.searchsorted(self.ends, i, right=True)
        d = self.dirs[self.camera[v] + i - self.first[v]]
        return Rays(self.o[v], (d[:, None] @ self.R[v])[:, 0], self.rgb[i].float() / 255)

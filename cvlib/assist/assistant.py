"""The labelling assistant of the server: Segment Anything, loaded with the first click."""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from cvlib.assist.sam import ImageEmbedding, Sam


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
        from cvlib.assist.sam import build_sam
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

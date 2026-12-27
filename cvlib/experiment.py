"""Research outside the built-in tasks: a class brings the data, the training step and the evaluation; cvlib brings the
queue, checkpoints, resuming, curves, reports and comparisons.

.. code-block:: python

    import torch
    from cvlib.experiment import Experiment

    class Regression(Experiment):
        metrics = {"mse": "lower"}                    # the first one chooses best.pt

        def __init__(self, width=64):
            super().__init__()
            self.net = torch.nn.Sequential(torch.nn.Linear(1, width), torch.nn.ReLU(), torch.nn.Linear(width, 1))

        def dataset(self, split, data):               # split: "train" or "val"; data: the recipe's data.<split>
            x = torch.linspace(-3, 3, 200 if split == "train" else 50)[:, None]
            return torch.utils.data.TensorDataset(x, x.sin())

        def training_step(self, batch):
            x, y = batch
            return ((self.net(x) - y) ** 2).mean()

        def validation_step(self, batch):
            x, y = batch
            return {"mse": ((self.net(x) - y) ** 2).mean()}

An experiment is an ``nn.Module``: what is a parameter, a buffer or in ``get_extra_state`` is in the checkpoint. The
recipe names it with ``experiment: <file>.<Class>``. See docs/en/features/own-training.md.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import torch
from torch import nn

__all__ = ["Experiment", "Run", "resize_parameter"]


@dataclass
class Run:
    """Where a run is; ``self.run`` of an experiment."""

    recipe: dict[str, Any] = field(default_factory=dict)
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    seed: int = 0
    epoch: int = 0
    step: int = 0  # training steps done
    steps: int = 0  # of the whole training
    work_dir: Path | None = None

    @property
    def progress(self) -> float:
        return min(self.step / self.steps, 1.0) if self.steps else 0.0


class Experiment(nn.Module):
    """Base class; only :meth:`training_step` is needed. A class that is a plain ``nn.Module`` with a
    ``training_step`` works too."""

    metrics: ClassVar[dict[str, str]] = {}  # {name: "higher" or "lower"}: which way is better
    run: Run

    # ------------------------------------------------------------------ data
    def dataset(self, split: str, data: dict[str, Any]) -> Any:
        """A PyTorch dataset for ``split`` ("train" or "val"). ``None``: no data; the training step then gets ``None``
        and the recipe must say ``train.steps``."""
        return None

    def collate(self, items: list[Any]) -> Any:
        """A batch from a list of items."""
        return torch.utils.data.default_collate(items)

    def setup(self) -> None:
        """Before a training starts, on its device; ``self.run`` is known. Not called for an evaluation: layers belong
        in ``__init__``."""

    # ------------------------------------------------------------------ training
    def optimizers(self) -> Any:
        """One optimizer, a dictionary of them, or ``None`` for the one in the recipe's ``optim`` section. With several,
        :meth:`training_step` is called once for each of them in every step, with ``optimizer`` as a second argument,
        and only the parameters of that one get gradients."""
        return None

    def training_step(self, batch: Any, *optimizer: str) -> Any:
        """The loss: a number, or a dictionary (its ``loss``, else the sum, is minimised; all are logged). ``None``
        leaves this optimizer out of this step."""
        raise NotImplementedError("an experiment needs a training_step")

    def after_step(self, optimizers: Any) -> None:
        """After every step, without gradients: change parameters (:func:`resize_parameter`), learning rates, ..."""

    # ------------------------------------------------------------------ results
    def validation_step(self, batch: Any) -> dict[str, Any]:
        """Metrics of a batch: means, or tensors with one value per sample ``[B]`` (kept to compare two models sample
        by sample). Averaged over all samples. Or write :meth:`evaluate`."""
        raise NotImplementedError

    def evaluate(self, loader: Iterable[Any]) -> dict[str, Any]:
        """Metrics over the whole validation set. The dictionary may also hold

        * ``images``: ``[{"name", "image", "score", "note"}, ...]``, RGB pictures (``[H, W, 3]`` or ``[3, H, W]``;
          bytes, or floats from 0 to 1). ``input`` and ``truth`` (pictures, or a text) stand beside the results when
          models are compared (``cvlib analyze pictures``);
        * ``tables``: ``[{"title", "columns", "rows"}, ...]``;
        * ``scores``: the first metric of every sample, ``{name: number}`` or a list in the order of the set;
        * ``files``: ``{"mesh.ply": bytes, a path, or a function that writes to the path it gets}``.
        """
        raise NotImplementedError

    def predict(self, image: Any) -> dict[str, Any]:
        """For ``cvlib predict`` and the inference page: an RGB picture ``[H, W, 3]`` of bytes goes in; what comes out
        is shown, its ``image`` as a picture."""
        raise NotImplementedError


@torch.no_grad()
def resize_parameter(optimizer: torch.optim.Optimizer, param: nn.Parameter, value: torch.Tensor,
                     source: torch.Tensor) -> None:
    """Give ``param`` another number of rows, as when points are added or removed during training.

    ``source[i]`` is the old row that the new row ``i`` continues, or -1 for a new one. The optimizer's memory of the
    rows that stay moves along; that of new rows starts at zero."""
    source = source.to(param.device).long()
    if source.dim() != 1 or len(source) != len(value) or value.shape[1:] != param.shape[1:]:
        raise ValueError(f"resize_parameter: {list(param.shape)} cannot become {list(value.shape)} with a source of "
                         f"{list(source.shape)}; only the first dimension changes, with one source per row")
    if len(source) and (int(source.max()) >= len(param) or int(source.min()) < -1):
        raise ValueError("resize_parameter: a source is not a row of the old parameter")
    if not any(p is param for g in optimizer.param_groups for p in g["params"]):
        raise ValueError("resize_parameter: the optimizer does not have this parameter")
    kept, state = source >= 0, optimizer.state.get(param, {})
    for k, v in list(state.items()):
        if isinstance(v, torch.Tensor) and v.dim() and v.shape == param.shape:
            new = v.new_zeros(value.shape)
            new[kept] = v[source[kept]]
            state[k] = new
    param.data = value.detach().to(param.device, param.dtype).clone()
    param.grad = None

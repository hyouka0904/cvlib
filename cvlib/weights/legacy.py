"""Read PyTorch checkpoints of the format before 1.6 (not a zip archive) without running code from the file.

``torch.load(weights_only=True)`` refuses this format, and switching the check off would let a downloaded file run
code. The format is a row of pickles followed by raw data::

    magic number, protocol version, system info, the object, list of storage keys,
    then for each key: int64 element count, elements (little-endian)

The pickles are read by an unpickler that knows only the names in :data:`ALLOWED`: containers and tensors. Any other
name stops the load.
"""

from __future__ import annotations

import io
import pickle
import re
import struct
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

MAGIC = 0x1950A86A20F9469CFC6C
PROTOCOL = 1001
STORAGES = {"FloatStorage": ("<f4", torch.float32), "DoubleStorage": ("<f8", torch.float64),
            "HalfStorage": ("<f2", torch.float16), "LongStorage": ("<i8", torch.int64),
            "IntStorage": ("<i4", torch.int32), "ShortStorage": ("<i2", torch.int16),
            "CharStorage": ("i1", torch.int8), "ByteStorage": ("u1", torch.uint8), "BoolStorage": ("?", torch.bool)}


class _Storage:
    """Elements of one storage; the data is filled in after the object has been read."""

    def __init__(self, kind: str, numel: int) -> None:
        self.kind, self.numel = kind, int(numel)
        self.tensor = torch.empty(self.numel, dtype=STORAGES[kind][1])


def _tensor(storage: Any, offset: int, size: tuple[int, ...], stride: tuple[int, ...], *_: Any) -> torch.Tensor:
    if not isinstance(storage, _Storage):
        raise pickle.UnpicklingError("a tensor without a storage")
    return storage.tensor.as_strided(tuple(size), tuple(stride), int(offset))  # checks the bounds


def _parameter(data: torch.Tensor, *_: Any) -> torch.Tensor:
    return data


ALLOWED = {("collections", "OrderedDict"): OrderedDict, ("torch._utils", "_rebuild_tensor"): _tensor,
           ("torch._utils", "_rebuild_tensor_v2"): _tensor, ("torch._utils", "_rebuild_parameter"): _parameter,
           **{("torch", n): n for n in STORAGES}}


class _Unpickler(pickle.Unpickler):
    def __init__(self, f: io.BufferedIOBase, name: str) -> None:
        super().__init__(f, encoding="latin1")
        self.name, self.storages = name, {}

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"{self.name}: refused, it asks for {module}.{name} (only tensors and "
                                         "containers are read)")
        return ALLOWED[(module, name)]

    def persistent_load(self, pid: Any) -> Any:
        if not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage" or pid[1] not in STORAGES:
            raise pickle.UnpicklingError(f"{self.name}: unknown storage entry")
        if len(pid) > 5 and pid[5] is not None:
            raise pickle.UnpicklingError(f"{self.name}: storage views are not supported")
        kind, key, numel = pid[1], str(pid[2]), int(pid[4])
        if not 0 <= numel <= 1 << 33:
            raise pickle.UnpicklingError(f"{self.name}: storage of {numel} elements")
        return self.storages.setdefault(key, _Storage(kind, numel))


def read_checkpoint(path: str | Path) -> Any:
    """A checkpoint file of either format, read without running code from it. A file that cannot be read is a
    ``ValueError`` in our words: those of torch advise to switch the check off."""
    try:
        return load_legacy(path) if is_legacy(path) else torch.load(path, map_location="cpu", weights_only=True)
    except OSError:
        raise
    except Exception as e:  # noqa: BLE001  (torch raises many kinds)
        found = re.search(r"Unsupported (?:global|class|operand).*?([A-Za-z_][\w.]*\.\w+)", str(e))
        why = (f"it holds {found[1]}, and only tensors and containers are read" if found
               else str(e) if isinstance(e, pickle.UnpicklingError) and str(e).startswith(Path(path).name)
               else "the file is damaged or not a PyTorch checkpoint")
        raise ValueError(f"cannot read the weights {path}: {why}") from None


def is_legacy(path: str | Path) -> bool:
    """Whether the file starts with the old format's magic number."""
    with open(path, "rb") as f:
        head = f.read(32)
    return head[:2] == b"\x80\x02" and MAGIC.to_bytes(10, "little") in head


def load_legacy(path: str | Path) -> Any:
    """The object of an old-format checkpoint, tensors on the CPU."""
    name = Path(path).name
    with open(path, "rb") as f:
        magic, protocol = _Unpickler(f, name).load(), _Unpickler(f, name).load()
        info = _Unpickler(f, name).load()
        if magic != MAGIC or protocol != PROTOCOL or not (isinstance(info, dict) and info.get("little_endian", True)):
            raise pickle.UnpicklingError(f"{name} is not a little-endian PyTorch checkpoint of the old format")
        reader = _Unpickler(f, name)
        obj = reader.load()
        keys = _Unpickler(f, name).load()
        if sorted(map(str, keys)) != sorted(reader.storages):
            raise pickle.UnpicklingError(f"{name}: its storages do not match its tensors")
        for key in keys:
            st = reader.storages[str(key)]
            dt = np.dtype(STORAGES[st.kind][0])
            head = f.read(8)
            data = f.read(st.numel * dt.itemsize)
            if len(head) != 8 or struct.unpack("<q", head)[0] != st.numel or len(data) != st.numel * dt.itemsize:
                raise pickle.UnpicklingError(f"{name} is cut short")
            if st.numel:
                st.tensor.copy_(torch.from_numpy(np.frombuffer(data, dt).copy()))
    return obj

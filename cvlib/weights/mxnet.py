"""Read MXNet ``.params`` files (GluonCV's model zoo) without MXNet.

The format is a list of dense arrays followed by their names, all little-endian::

    uint64 0x112, uint64 reserved, uint64 n
    n x [uint32 0xF993FAC9, int32 storage (0 = dense), uint32 ndim, ndim x int64 shape,
         int32 device type, int32 device id, int32 dtype, data]
    uint64 n, n x [uint64 length, name]

Nothing in the file is executed, and every length is checked against the file's size before it is used.
"""

from __future__ import annotations

import math
import struct
import zipfile
from pathlib import Path

import numpy as np
import torch

LIST_MAGIC = 0x112
ARRAY_MAGIC = 0xF993FAC9
DTYPES = {0: "<f4", 1: "<f8", 2: "<f2", 3: "u1", 4: "<i4", 5: "i1", 6: "<i8"}


class _Reader:
    def __init__(self, data: bytes, name: str) -> None:
        self.data, self.name, self.at = memoryview(data), name, 0

    def take(self, n: int) -> memoryview:
        if n < 0 or self.at + n > len(self.data):
            raise ValueError(f"{self.name} is cut short or not an MXNet .params file")
        out = self.data[self.at:self.at + n]
        self.at += n
        return out

    def get(self, fmt: str) -> int:
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]


def parse_params(data: bytes, name: str = "the file") -> dict[str, torch.Tensor]:
    r = _Reader(data, name)
    if r.get("Q") != LIST_MAGIC:
        raise ValueError(f"{name} is not an MXNet .params file")
    r.get("Q")
    arrays = []
    for _ in range(r.get("Q")):
        magic, storage = r.get("I"), r.get("i")
        if magic != ARRAY_MAGIC or storage != 0:
            raise ValueError(f"{name}: only dense arrays of the current MXNet format can be read")
        ndim = r.get("I")
        shape = struct.unpack(f"<{ndim}q", r.take(8 * ndim))
        r.take(8)  # the device it was saved from
        dtype = r.get("i")
        if dtype not in DTYPES or any(s < 0 for s in shape):
            raise ValueError(f"{name}: an array has an unknown type ({dtype}) or shape {shape}")
        dt = np.dtype(DTYPES[dtype])
        arrays.append(np.frombuffer(r.take(math.prod(shape) * dt.itemsize), dt).reshape(shape).copy())
    names = [bytes(r.take(r.get("Q"))).decode("utf-8") for _ in range(r.get("Q"))]
    if len(names) != len(arrays):
        raise ValueError(f"{name} holds {len(arrays)} arrays but {len(names)} names")
    return {n: torch.from_numpy(a) for n, a in zip(names, arrays)}


def is_params(path: str | Path) -> bool:
    """Whether the file is a ``.params`` file or an archive of one (a PyTorch checkpoint is a zip archive too)."""
    p = Path(path)
    if p.suffix == ".params":
        return True
    if not zipfile.is_zipfile(p):
        return False
    with zipfile.ZipFile(p) as z:
        return any(n.endswith(".params") for n in z.namelist())


def read_params(path: str | Path) -> dict[str, torch.Tensor]:
    """A ``.params`` file, or a zip archive with exactly one (as GluonCV publishes them)."""
    p = Path(path)
    if not zipfile.is_zipfile(p):
        return parse_params(p.read_bytes(), p.name)
    with zipfile.ZipFile(p) as z:
        found = [n for n in z.namelist() if n.endswith(".params")]
        if len(found) != 1:
            raise ValueError(f"{p.name} holds {len(found)} .params files, expected one")
        return parse_params(z.read(found[0]), found[0])

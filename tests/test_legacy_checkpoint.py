"""Old-format PyTorch checkpoints: same tensors as torch wrote, and no code from the file runs."""

import os
import pickle

import pytest
import torch

from cvlib.weights.convert import read_state_dict
from cvlib.weights.legacy import is_legacy, load_legacy


def test_reads_what_torch_saved(tmp_path):
    base = torch.arange(24.0).reshape(4, 6)
    sd = {"w": base, "view": base[1:3, ::2], "t": base.t(), "n": torch.tensor(7), "h": torch.ones(3).half(),
          "b": torch.tensor([True, False]), "p": torch.nn.Parameter(torch.randn(2, 2)), "empty": torch.zeros(0, 3)}
    f = tmp_path / "old.pth"
    torch.save(sd, f, _use_new_zipfile_serialization=False)
    assert is_legacy(f)
    got = read_state_dict(f)
    assert set(got) == set(sd) and all(torch.equal(got[k], v) and got[k].dtype == v.dtype for k, v in sd.items())
    torch.save(sd, tmp_path / "new.pth")
    assert not is_legacy(tmp_path / "new.pth")


def test_refuses_code_and_cut_files(tmp_path):
    class Evil:
        def __reduce__(self):
            return os.mkdir, (str(tmp_path / "ran"),)

    f = tmp_path / "evil.pth"
    torch.save({"x": Evil()}, f, _use_new_zipfile_serialization=False)
    with pytest.raises(pickle.UnpicklingError, match="refused"):
        load_legacy(f)
    assert not (tmp_path / "ran").exists()
    g = tmp_path / "cut.pth"
    torch.save({"x": torch.zeros(1000)}, g, _use_new_zipfile_serialization=False)
    g.write_bytes(g.read_bytes()[:-50])
    with pytest.raises(pickle.UnpicklingError, match="cut short"):
        load_legacy(g)

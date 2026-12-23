"""Old-format PyTorch checkpoints: same tensors as torch wrote, and no code from the file runs."""

import os
import pickle
from pathlib import Path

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


def test_unreadable_weights_are_named_and_never_advise_to_switch_the_check_off(tmp_path):
    from cvlib.weights.legacy import read_checkpoint

    good = tmp_path / "good.pt"
    torch.save({"model": {"w": torch.arange(5000)}}, good)
    assert len(read_checkpoint(good)["model"]["w"]) == 5000
    for name, data in (("half", good.read_bytes()[:3000]), ("text", b"hello"), ("empty", b"")):
        p = tmp_path / f"{name}.pt"
        p.write_bytes(data)
        with pytest.raises(ValueError, match=f"{name}.pt: the file is damaged or not a PyTorch checkpoint") as e:
            read_checkpoint(p)
        assert "weights_only" not in str(e.value)
    code = tmp_path / "code.pt"
    torch.save({"f": Path}, code)
    with pytest.raises(ValueError, match="it holds pathlib.*Path, and only tensors"):
        read_checkpoint(code)
    with pytest.raises(FileNotFoundError):
        read_checkpoint(tmp_path / "none.pt")

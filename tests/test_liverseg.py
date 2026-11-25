"""Liver segmentation runner: what it reports and how it hands files to the model, without running the model."""
import os
import sys
import types
from pathlib import Path

from livernoduleclf import cli, io, liverseg


def test_link_or_copy_copies_where_links_are_refused(tmp_path, monkeypatch):
    source = tmp_path / "image.nii.gz"
    source.write_bytes(b"volume")

    def refuse(*args, **kwargs):                       # Windows without the privilege to make links
        raise OSError(1314, "A required privilege is not held by the client")

    monkeypatch.setattr(os, "symlink", refuse)
    io.link_or_copy(source, tmp_path / "copy.nii.gz")
    assert (tmp_path / "copy.nii.gz").read_bytes() == b"volume" and not (tmp_path / "copy.nii.gz").is_symlink()


def test_compute_says_when_a_graphics_card_is_not_used(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(liverseg, "graphics_cards", lambda: ["NVIDIA GeForce RTX 3090"])
    found = liverseg.compute()
    assert found["device"] == "cpu" and not found["fast"]
    assert "NVIDIA GeForce RTX 3090" in found["advice"] and "cannot use it" in found["advice"] and "cu126" in found["advice"]

    monkeypatch.setattr(liverseg, "graphics_cards", lambda: [])
    assert "No NVIDIA graphics card" in liverseg.compute()["advice"]


def test_model_process_reports_when_the_model_is_loaded(tmp_path, monkeypatch, capsys):
    seen = []

    class Model:
        def __init__(self, device, folds):
            seen.append((device, folds))

        def predict(self, images, out, suffix):
            seen.append(tuple(images))

    package = types.ModuleType("liversegmri")
    package.inference = types.ModuleType("liversegmri.inference")
    package.inference.LiverSegMRI = Model
    monkeypatch.setitem(sys.modules, "liversegmri", package)
    monkeypatch.setitem(sys.modules, "liversegmri.inference", package.inference)
    liverseg.main(["a.nii.gz", "b.nii.gz", "--out", str(tmp_path), "--device", "cpu", "--folds", "0"])
    assert capsys.readouterr().out.splitlines() == [f"{liverseg.MARK} model loaded"]
    assert seen == [("cpu", (0,)), ("a.nii.gz", "b.nii.gz")]


def test_one_pytorch_version_everywhere():
    """The installer, the advice of the app and the constraints name the same PyTorch, or one would undo the other."""
    root = Path(__file__).resolve().parents[1]
    pinned = [line.split(";")[0].strip() for line in (root / "constraints.txt").read_text().splitlines() if line.startswith("torch")]
    assert len(pinned) == 2 and all(pin in liverseg.TORCH_FOR_GPU for pin in pinned)
    assert f'set "TORCH={" ".join(pinned)}"' in (root / "install_windows.bat").read_text()


def test_check_command(models_dir, capsys):
    cli.main(["check", "--models-dir", str(models_dir)])
    out = capsys.readouterr().out
    assert "PyRadiomics" in out and "Liver segmentation runs on:" in out and "The installation is complete." in out

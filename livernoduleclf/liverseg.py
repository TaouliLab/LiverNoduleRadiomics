"""Whole-liver segmentation with LiverSegMRI (https://github.com/TaouliLab/LiverSegMRI).

The model runs in a separate process so its memory is released when it finishes. Weights are downloaded
from Hugging Face on first use.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

SUFFIX = "_liver"
EXTENSIONS = (".nii.gz", ".nii", ".nrrd", ".mha", ".mhd")


class Stopped(Exception):
    """Segmentation was stopped through the `cancel` event."""


MIN_FREE_GPU_MB = 8000


def default_device() -> str:
    """The GPU with the most free memory, or the CPU when there is none with enough room.

    On a shared machine this avoids the first GPU, which is usually the one already in use."""
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu"
    except ImportError:
        return "cpu"
    try:
        listing = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20, check=True).stdout
        free = {int(index): int(megabytes) for index, megabytes in (line.split(",") for line in listing.strip().splitlines())}
    except (OSError, subprocess.SubprocessError, ValueError):
        return "cuda"
    visible = torch.cuda.device_count()
    if len(free) != visible:          # CUDA_VISIBLE_DEVICES is set: the user has already chosen
        return "cuda"
    best = max(free, key=free.get)
    return f"cuda:{best}" if free[best] >= MIN_FREE_GPU_MB else "cpu"


def default_folds(device: str) -> tuple:
    """All five ensemble members on a GPU; one on a CPU, where the full ensemble takes very long."""
    return (0, 1, 2, 3, 4) if device.startswith("cuda") else (0,)


def segment(images: dict, out_dir, device: str = "auto", folds=None, on_line=None,
            cancel: threading.Event | None = None) -> dict:
    """Segment the liver on each image. `images` maps a name to an image file; returns name -> mask file.

    Masks are named after the dictionary keys (`<name>_liver.nii.gz`), so input files may share a file name.
    `on_line` receives the model's console output line by line; setting `cancel` stops the run (raises Stopped).
    """
    out_dir = Path(out_dir)
    links = out_dir / "_inputs"
    links.mkdir(parents=True, exist_ok=True)
    device = default_device() if device == "auto" else device
    folds = tuple(folds) if folds else default_folds(device)
    stems = {}
    for name, path in images.items():
        extension = next((e for e in EXTENSIONS if str(path).endswith(e)), Path(path).suffix)
        stems[name] = re.sub(r"[^A-Za-z0-9_-]", "_", str(name))
        link = links / f"{stems[name]}{extension}"
        link.unlink(missing_ok=True)
        link.symlink_to(Path(path).resolve())
    command = [sys.executable, "-m", "livernoduleclf.liverseg", "--out", str(out_dir), "--device", device,
               "--folds", ",".join(map(str, folds))] + [str(p) for p in sorted(links.iterdir())]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []

    def read() -> None:
        for line in process.stdout:
            tail.append(line.rstrip())
            del tail[:-20]
            if on_line:
                on_line(line.rstrip())

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        while process.poll() is None:
            if cancel is not None and cancel.is_set():
                process.terminate()
                process.wait(timeout=30)
                raise Stopped()
            time.sleep(0.3)
        reader.join(timeout=5)
        if process.returncode != 0:
            raise RuntimeError("liver segmentation failed:\n" + "\n".join(tail))
    finally:
        shutil.rmtree(links, ignore_errors=True)
    return {name: out_dir / f"{stem}{SUFFIX}.nii.gz" for name, stem in stems.items()}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Segment the liver on MRI volumes with LiverSegMRI")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--folds", default="0,1,2,3,4")
    args = parser.parse_args(argv)
    from liversegmri.inference import LiverSegMRI

    model = LiverSegMRI(device=args.device, folds=tuple(int(f) for f in args.folds.split(",")))
    model.predict(args.images, args.out, suffix=SUFFIX)


if __name__ == "__main__":
    main()

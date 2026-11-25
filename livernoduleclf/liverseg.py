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

from .io import link_or_copy

SUFFIX = "_liver"
EXTENSIONS = (".nii.gz", ".nii", ".nrrd", ".mha", ".mhd")


class Stopped(Exception):
    """Segmentation was stopped through the `cancel` event."""


MIN_FREE_GPU_MB = 8000
MARK = "[livernoduleclf]"                     # starts the line with which the model process reports that it is ready
TORCH_FOR_GPU = ("pip install --force-reinstall --no-deps torch==2.8.0 torchvision==0.23.0 "
                 "--index-url https://download.pytorch.org/whl/cu126")


def graphics_cards() -> list[str]:
    """Names of the NVIDIA graphics cards of this computer, whether or not PyTorch can use them."""
    try:
        listing = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                                 timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in listing.splitlines() if line.strip()]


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


def compute(device: str = "auto") -> dict:
    """What liver segmentation will run on, in words for the user: {"device", "name", "fast", "advice"}.
    `advice` says why it is slow and what to do about it; it is empty when a graphics card is used."""
    try:
        import torch
        usable = torch.cuda.is_available()
    except ImportError:
        torch, usable = None, False
    chosen = default_device() if device == "auto" else device
    if chosen.startswith("cuda") and usable:
        index = int(chosen.split(":")[1]) if ":" in chosen else 0
        return {"device": chosen, "name": torch.cuda.get_device_name(index), "fast": True, "advice": ""}
    slow = "Liver segmentation runs on the processor and takes several minutes per sequence."
    cards = graphics_cards()
    if cards and not usable:
        again = "run install_windows.bat again, or " if sys.platform == "win32" else ""
        advice = (f"This computer has an NVIDIA graphics card ({cards[0]}), but the installed PyTorch cannot use it. {slow} "
                  f"To use the graphics card, close the app and {again}run: {TORCH_FOR_GPU}")
    elif cards and device == "auto":
        advice = f"The graphics card ({cards[0]}) has less than {MIN_FREE_GPU_MB // 1000} GB of free memory. {slow}"
    elif cards:
        advice = slow
    else:
        advice = f"No NVIDIA graphics card was found. {slow}"
    return {"device": "cpu", "name": "processor (CPU)", "fast": False, "advice": advice}


def segment(images: dict, out_dir, device: str = "auto", folds=None, on_line=None,
            cancel: threading.Event | None = None, progress=None) -> dict:
    """Segment the liver on each image. `images` maps a name to an image file; returns name -> mask file.

    Masks are named after the dictionary keys (`<name>_liver.nii.gz`), so input files may share a file name.
    `on_line` receives the model's console output line by line, which is also kept in `<out_dir>/segmentation.log`;
    `progress` is called with (fraction, message) as the model loads and as the mask of each volume appears; setting
    `cancel` stops the run (raises Stopped).
    """
    out_dir = Path(out_dir)
    links = out_dir / "_inputs"
    links.mkdir(parents=True, exist_ok=True)
    device = default_device() if device == "auto" else device
    folds = tuple(folds) if folds else default_folds(device)
    where = "graphics card" if device.startswith("cuda") else "processor, which is slow"
    stems = {}
    for name, path in images.items():
        extension = next((e for e in EXTENSIONS if str(path).endswith(e)), Path(path).suffix)
        stems[name] = re.sub(r"[^A-Za-z0-9_-]", "_", str(name))
        link = links / f"{stems[name]}{extension}"
        link.unlink(missing_ok=True)
        link_or_copy(path, link)
    masks = {name: out_dir / f"{stem}{SUFFIX}.nii.gz" for name, stem in stems.items()}
    for mask in masks.values():                              # a mask of an earlier run would count as finished
        mask.unlink(missing_ok=True)
    command = [sys.executable, "-m", "livernoduleclf.liverseg", "--out", str(out_dir), "--device", device,
               "--folds", ",".join(map(str, folds))] + [str(p) for p in sorted(links.iterdir())]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    tail, loaded = [], threading.Event()

    def read() -> None:
        with open(out_dir / "segmentation.log", "a", encoding="utf-8") as record:
            record.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {len(images)} volume(s) on {device}, folds {folds}\n")
            for line in process.stdout:
                line = line.rstrip()
                record.write(line + "\n")
                record.flush()
                tail.append(line)
                del tail[:-20]
                if on_line:
                    on_line(line)
                if line == f"{MARK} model loaded":
                    loaded.set()

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    shown = -1
    try:
        while process.poll() is None:
            if cancel is not None and cancel.is_set():
                process.terminate()
                process.wait(timeout=30)
                raise Stopped()
            finished = sum(mask.is_file() for mask in masks.values()) if loaded.is_set() else None    # the model writes one mask per volume
            if progress and finished != shown and (finished is None or finished < len(masks)):
                shown = finished
                if finished is None:
                    progress(0.02, "Loading the liver segmentation model (it is downloaded the first time)")
                else:
                    progress(0.05 + 0.9 * finished / len(masks), f"Segmenting the liver: volume {finished + 1} of {len(masks)} ({where})")
            time.sleep(0.3)
        reader.join(timeout=5)
        if process.returncode != 0:
            raise RuntimeError("liver segmentation failed:\n" + "\n".join(tail))
    finally:
        shutil.rmtree(links, ignore_errors=True)
    return masks


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Segment the liver on MRI volumes with LiverSegMRI")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--folds", default="0,1,2,3,4")
    args = parser.parse_args(argv)
    from liversegmri.inference import LiverSegMRI

    model = LiverSegMRI(device=args.device, folds=tuple(int(f) for f in args.folds.split(",")))
    print(f"{MARK} model loaded", flush=True)                # from here on, each mask that appears is a volume done
    model.predict(args.images, args.out, suffix=SUFFIX)


if __name__ == "__main__":
    main()
